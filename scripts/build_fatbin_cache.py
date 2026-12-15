#!/usr/bin/env python3
"""Multi-architecture CUDA fatbin precompiler and manifest generator for BitLoom.

Precompiles all 7 BitLoom CUDA/C++ extensions (`escape_int6`, `bitmap_bf16`,
`bitmap_fp8`, `afp8_prefill`, `qat_mxfp4`, `lut5_sel`, `lut4_silver`) into a relocatable cache
with a `manifest.json` index so runtime containers (including Open-Core images
with `csrc/` stripped and no `nvcc` installed) boot with zero compilation delay.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "kernels"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path and Path(_pkg_src).is_dir():
        sys.path.insert(0, _pkg_src)

from bitloom_kernels.jit import (  # noqa: E402
    DEFAULT_FATBIN_ARCHS,
    JIT_CACHE_ENV,
    KERNEL_EXTENSION_SPECS,
    MANIFEST_FILENAME,
    PREBUILT_KERNELS_ENV,
    KernelExtensionSpec,
    _compute_source_content_sha256,
    _compute_source_fingerprint,
    _normalize_arch,
    build_gencode_flags,
    compile_kernel_extension,
    csrc_dir_for,
    get_kernel_extension_spec,
    parse_arch_specs,
)

ALL_EXTENSION_NAMES: tuple[str, ...] = tuple(spec.name for spec in KERNEL_EXTENSION_SPECS)

# Phase 7 Format v2 `torch.ops.bitloom.*` bindings compiled into the existing 5 extensions.
# Checked during build-time load verification alongside `spec.op_names` without altering
# the schema-v1 dry-run plan contract.
_V2_VERIFIED_OPS: dict[str, tuple[str, ...]] = {
    "escape_int6": (
        "escape_int7_v2_gemm",
        "escape_int7_v2_moe_gemm",
        "escape_int7_v2_moe_gemm_out",
    ),
    "bitmap_bf16": (
        "bitmap_bf16_v2_gemm",
        "bitmap_bf16_v2_merged_gemm",
    ),
    "qat_mxfp4": ("qat_mxfp4_v2_gemm",),
}


def default_cache_dir() -> Path:
    """Resolve the default output directory for precompiled BitLoom `.so` libraries."""
    for env_key in (PREBUILT_KERNELS_ENV, JIT_CACHE_ENV):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            first = raw.split(os.pathsep)[0].strip()
            if first:
                return Path(first)
    return Path.home() / ".cache" / "bitloom" / "jit"


def resolve_extension_specs(raw_extensions: Sequence[str] | None) -> list[KernelExtensionSpec]:
    """Parse `--extensions` tokens into an ordered, deduplicated list of specs."""
    if not raw_extensions:
        return list(KERNEL_EXTENSION_SPECS)

    tokens: list[str] = []
    for item in raw_extensions:
        for part in item.replace(",", " ").split():
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)

    if not tokens or any(tok.lower() == "all" for tok in tokens):
        return list(KERNEL_EXTENSION_SPECS)

    specs: list[KernelExtensionSpec] = []
    seen: set[str] = set()
    for tok in tokens:
        spec = get_kernel_extension_spec(tok)
        if spec.name not in seen:
            seen.add(spec.name)
            specs.append(spec)
    return specs


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _clean_build_intermediates(build_dir: Path, keep_so: Path) -> int:
    """Remove `.o` / ninja intermediates from `build_dir`, keeping only `keep_so`."""
    removed = 0
    keep_resolved = keep_so.resolve()
    for child in list(build_dir.iterdir()):
        try:
            if child.resolve() == keep_resolved:
                continue
        except OSError:
            pass
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
            removed += 1
        else:
            child.unlink(missing_ok=True)
            removed += 1
    return removed


def _verify_ops_registered(spec: KernelExtensionSpec) -> list[str]:
    """Verify all expected v1 & Phase 7 v2 `torch.ops.bitloom.<op>` bindings after load."""
    import torch  # noqa: PLC0415

    missing: list[str] = []
    expected_ops = (*spec.op_names, *_V2_VERIFIED_OPS.get(spec.name, ()))
    for op_name in expected_ops:
        if not hasattr(torch.ops.bitloom, op_name):
            missing.append(op_name)
    return missing


def build_plan(
    *,
    archs: str,
    cache_dir: Path,
    specs: Sequence[KernelExtensionSpec],
    manifest_path: Path,
    torch_version: str | None = None,
    cuda_version: str | None = None,
) -> dict[str, Any]:
    """Validate sources + arch specs and produce a deterministic pure-CPU build plan."""
    parsed_archs = parse_arch_specs(archs)
    sm_tag, torch_arch_list = _normalize_arch(archs)
    gencode_flags = build_gencode_flags(archs)

    eff_torch = torch_version
    eff_cuda = cuda_version
    if eff_torch is None and importlib.util.find_spec("torch") is not None:
        try:
            import torch  # noqa: PLC0415

            eff_torch = torch.__version__
            eff_cuda = getattr(torch.version, "cuda", None) or "unknown"
        except Exception:
            eff_torch = None
            eff_cuda = None

    plan_extensions: dict[str, dict[str, Any]] = {}
    for spec in specs:
        src_dir = csrc_dir_for(spec.csrc_subdir)
        missing = [fname for fname in spec.required_files if not (src_dir / fname).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Extension {spec.name!r} is missing required CUDA source files in {src_dir}: "
                f"{', '.join(missing)}"
            )
        source_sha256 = _compute_source_content_sha256(src_dir)
        fp_torch = eff_torch or "dryrun"
        fp_cuda = eff_cuda or "dryrun"
        fingerprint = _compute_source_fingerprint(
            src_dir,
            arch=sm_tag,
            torch_version=fp_torch,
            cuda_version=fp_cuda,
        )
        ext_name = f"bitloom_{spec.name}_{sm_tag}_{fingerprint}"
        so_relpath = f"{ext_name}/{ext_name}.so"
        plan_extensions[spec.name] = {
            "name": spec.name,
            "csrc_subdir": spec.csrc_subdir,
            "source_files": list(spec.source_files),
            "source_sha256": source_sha256,
            "ext_name": ext_name,
            "so_relpath": so_relpath,
            "archs": [tag for tag, _ in parsed_archs],
            "gencode_flags": gencode_flags,
            "ops": list(spec.op_names),
            "min_runtime_sm": spec.min_runtime_sm,
        }

    return {
        "schema_version": 1,
        "generator": "bitloom.build_fatbin_cache",
        "dry_run": True,
        "archs": [tag for tag, _ in parsed_archs],
        "arch_tag": sm_tag,
        "torch_cuda_arch_list": torch_arch_list,
        "gencode_flags": gencode_flags,
        "torch_version": eff_torch,
        "cuda_version": eff_cuda,
        "cache_dir": str(cache_dir),
        "manifest_path": str(manifest_path),
        "extensions": plan_extensions,
    }


def build_fatbin_cache(
    *,
    archs: str = DEFAULT_FATBIN_ARCHS,
    cache_dir: Path | None = None,
    extensions: Sequence[str] | None = None,
    manifest_path: Path | None = None,
    dry_run: bool = False,
    force_rebuild: bool = False,
    clean_intermediates: bool = False,
    verify_load: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compile BitLoom CUDA extensions for `archs` and emit a relocatable `manifest.json`."""
    target_cache_dir = (cache_dir or default_cache_dir()).expanduser().resolve()
    target_manifest = (
        manifest_path.expanduser().resolve()
        if manifest_path is not None
        else target_cache_dir / MANIFEST_FILENAME
    )
    specs = resolve_extension_specs(extensions)
    plan = build_plan(
        archs=archs,
        cache_dir=target_cache_dir,
        specs=specs,
        manifest_path=target_manifest,
    )
    if dry_run:
        return plan

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(
            "PyTorch is required to compile BitLoom CUDA extensions (use `--dry-run` on pure CPU)."
        )
    import torch  # noqa: PLC0415

    torch_version = torch.__version__
    cuda_version = getattr(torch.version, "cuda", None) or "unknown"
    target_cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_extensions: dict[str, dict[str, Any]] = {}
    if target_manifest.is_file() and not force_rebuild:
        try:
            existing = json.loads(target_manifest.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("extensions"), dict):
                manifest_extensions.update(existing["extensions"])
        except (OSError, ValueError):
            pass

    parsed_archs = parse_arch_specs(archs)
    sm_tag, torch_arch_list = _normalize_arch(archs)
    gencode_flags = build_gencode_flags(archs)

    for spec in specs:
        t0 = time.perf_counter()
        so_path = compile_kernel_extension(
            spec,
            arch=archs,
            cache_dir=target_cache_dir,
            verbose=verbose,
            force_rebuild=force_rebuild,
            require_gpu=False,
        )
        elapsed = time.perf_counter() - t0
        if not so_path.is_file():
            raise RuntimeError(f"Expected compiled extension `.so` at {so_path}, but file missing.")

        verified_ops = False
        if verify_load:
            missing_ops = _verify_ops_registered(spec)
            if missing_ops:
                raise RuntimeError(
                    f"Extension {spec.name!r} loaded from {so_path}, but expected torch.ops "
                    f"bindings were missing: {', '.join(missing_ops)}"
                )
            verified_ops = True

        removed_intermediates = 0
        if clean_intermediates:
            removed_intermediates = _clean_build_intermediates(so_path.parent, so_path)

        so_relpath = so_path.relative_to(target_cache_dir).as_posix()
        src_dir = csrc_dir_for(spec.csrc_subdir)
        manifest_extensions[spec.name] = {
            "name": spec.name,
            "ext_name": so_path.stem,
            "so_relpath": so_relpath,
            "so_sha256": _file_sha256(so_path),
            "so_size_bytes": so_path.stat().st_size,
            "source_sha256": _compute_source_content_sha256(src_dir),
            "archs": [tag for tag, _ in parsed_archs],
            "gencode_flags": gencode_flags,
            "torch_version": torch_version,
            "cuda_version": cuda_version,
            "ops": list(spec.op_names),
            "verified_ops": verified_ops,
            "build_seconds": round(elapsed, 3),
            "cleaned_intermediates": removed_intermediates,
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generator": "bitloom.build_fatbin_cache",
        "archs": [tag for tag, _ in parsed_archs],
        "arch_tag": sm_tag,
        "torch_cuda_arch_list": torch_arch_list,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "extensions": manifest_extensions,
    }
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = target_manifest.with_suffix(target_manifest.suffix + ".tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, target_manifest)
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Precompile all 7 BitLoom CUDA extensions into a multi-SM fatbin cache "
            "and export a relocatable manifest.json."
        )
    )
    parser.add_argument(
        "--archs",
        default=os.environ.get("BITLOOM_CUDA_ARCHS", DEFAULT_FATBIN_ARCHS),
        help=(
            "Semicolon- or comma-separated SM architecture list "
            f"(default: {DEFAULT_FATBIN_ARCHS!r})."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            f"Target directory for precompiled `.so` outputs and `{MANIFEST_FILENAME}` "
            f"(default: ${PREBUILT_KERNELS_ENV} or ${JIT_CACHE_ENV} or ~/.cache/bitloom/jit)."
        ),
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=None,
        help=(
            "Subset of extensions to build (default: all 7 -> "
            + ", ".join(ALL_EXTENSION_NAMES)
            + ")."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            f"Optional explicit path for manifest JSON (default: <cache-dir>/{MANIFEST_FILENAME})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate sources and architecture flags and print the build plan without compiling.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force recompilation even if cached `.so` files already exist.",
    )
    parser.add_argument(
        "--clean-intermediates",
        action="store_true",
        help="Delete `.o` and ninja build artifacts after compilation, retaining only `.so` files.",
    )
    parser.add_argument(
        "--no-verify-load",
        action="store_true",
        help="Skip verifying `torch.ops.bitloom.*` symbol registration after compilation.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose nvcc/ninja compiler output.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Emit the plan or manifest as JSON on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    result = build_fatbin_cache(
        archs=args.archs,
        cache_dir=args.cache_dir,
        extensions=args.extensions,
        manifest_path=args.manifest,
        dry_run=args.dry_run,
        force_rebuild=args.force_rebuild,
        clean_intermediates=args.clean_intermediates,
        verify_load=not args.no_verify_load,
        verbose=args.verbose,
    )

    if args.emit_json:
        print(json.dumps(result, indent=2, sort_keys=True))
    elif args.dry_run:
        print(
            f"[bitloom-fatbin] DRY-RUN archs={';'.join(result['archs'])} "
            f"({len(result['extensions'])} extensions) -> {result['cache_dir']}"
        )
        for name, info in result["extensions"].items():
            print(
                f"  - {name:14s} ops={len(info['ops']):2d} "
                f"src={info['source_sha256'][:12]} -> {info['so_relpath']}"
            )
        print(f"[bitloom-fatbin] Manifest path: {result['manifest_path']}")
    else:
        print(
            f"[bitloom-fatbin] BUILT archs={';'.join(result['archs'])} "
            f"torch={result['torch_version']} cuda={result['cuda_version']}"
        )
        for name, info in result["extensions"].items():
            size_kib = info["so_size_bytes"] / 1024.0
            print(
                f"  - {name:14s} {size_kib:7.1f} KiB  {info['build_seconds']:5.2f}s  "
                f"verified={info['verified_ops']}  {info['so_relpath']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
