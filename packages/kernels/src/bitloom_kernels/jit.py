"""JIT compilation and CUDA toolkit discovery for BitLoom SM86+ kernels.

This module strictly avoids top-level `torch` imports so the pure-CPU workspace
gate (`./scripts/verify.sh`) runs without PyTorch installed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import site
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_LOADED_SO_PATH: Path | None = None
_DEFAULT_ARCH = "sm_86"
_LAST_PREBUILT_REJECTION_REASONS: dict[str, list[str]] = {}

DEFAULT_FATBIN_ARCHS = "sm_80;sm_86;sm_89;sm_90;sm_120"
OFFICIAL_RUNTIME_IMAGE = "ghcr.io/zji996/vllm-bitloom:v0.35.0"
PREBUILT_KERNELS_ENV = "BITLOOM_PREBUILT_KERNELS_DIR"
JIT_CACHE_ENV = "BITLOOM_JIT_CACHE_DIR"
CSRC_DIR_ENV = "BITLOOM_CSRC_DIR"
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class KernelExtensionSpec:
    """Declarative specification for one BitLoom CUDA/C++ extension."""

    name: str
    csrc_subdir: str
    source_files: tuple[str, ...]
    required_files: tuple[str, ...]
    op_names: tuple[str, ...]
    min_runtime_sm: int = 80


KERNEL_EXTENSION_SPECS: tuple[KernelExtensionSpec, ...] = (
    KernelExtensionSpec(
        name="escape_int6",
        csrc_subdir="escape_int6",
        source_files=(
            "bindings.cpp",
            "escape_int6_cuda.cu",
            "escape_int6_esc6_cuda.cu",
            "escape_int6_moe_cuda.cu",
            "escape_int6_moe_aux_cuda.cu",
            "escape_int7_v2_dense_cuda.cu",
            "escape_int7_v2_dense_e1_cuda.cu",
            "escape_int7_v2_dense_e2_cuda.cu",
            "escape_int7_v2_moe_cuda.cu",
        ),
        required_files=(
            "bindings.cpp",
            "_cuda_common.cuh",
            "escape_int6_cuda.cu",
            "escape_int6_esc6_cuda.cu",
            "escape_int6_moe_cuda.cu",
            "escape_int6_moe_aux_cuda.cu",
            "escape_int7_v2_dense_cuda.cu",
            "escape_int7_v2_dense_e1_cuda.cu",
            "escape_int7_v2_dense_e2_cuda.cu",
            "escape_int7_v2_moe_cuda.cu",
            "escape_int6_kernels.cuh",
            "_v1_primitives.cuh",
            "_v1_decode.cuh",
            "_v1_prefill.cuh",
            "_v1_dense_common.cuh",
            "_v1_moe.cuh",
            "_v1_moe_groups.cuh",
            "_v1_moe_indexed.cuh",
            "_v1_moe_grouped.cuh",
            "_v1_moe_aux.cuh",
            "escape_int7_v2_kernels.cuh",
            "_v2_primitives.cuh",
            "_v2_decode_cp16.cuh",
            "_v2_tc_smallm.cuh",
            "_v2_prefill_tc.cuh",
            "_v2_dense_dispatch.cuh",
            "escape_int7_v2_moe_kernels.cuh",
        ),
        op_names=(
            "escape_int6_gemm",
            "escape_int6_esc6_gemm",
            "escape_int6_moe_gemm",
            "escape_int6_esc6_moe_gemm",
            "bf16_indexed_moe_gemm",
            "moe_route_prepare",
            "moe_gated_act",
            "moe_weighted_combine",
        ),
        min_runtime_sm=80,
    ),
    KernelExtensionSpec(
        name="bitmap_bf16",
        csrc_subdir="bitmap_bf16",
        source_files=("bindings.cpp", "bitmap_bf16_cuda.cu"),
        required_files=("bindings.cpp", "bitmap_bf16_cuda.cu", "bitmap_bf16_kernels.cuh"),
        op_names=("bitmap_bf16_gemm", "bitmap_bf16_embedding"),
        min_runtime_sm=80,
    ),
    KernelExtensionSpec(
        name="bitmap_fp8",
        csrc_subdir="bitmap_fp8",
        source_files=("bindings.cpp", "bitmap_fp8_cuda.cu"),
        required_files=(
            "bindings.cpp",
            "bitmap_fp8_cuda.cu",
            "bitmap_fp8_kernels.cuh",
            "_bmfp8_primitives.cuh",
            "_bmfp8_kernels_impl.cuh",
        ),
        op_names=("bitmap_fp8_gemm",),
        min_runtime_sm=80,
    ),
    KernelExtensionSpec(
        name="afp8_prefill",
        csrc_subdir="afp8_prefill",
        source_files=(
            "bindings.cpp",
            "afp8_prefill_cuda.cu",
            "afp8_v2_dense_cuda.cu",
            "afp8_v2_moe_cuda.cu",
        ),
        required_files=(
            "bindings.cpp",
            "_afp8_cuda_common.cuh",
            "afp8_prefill_cuda.cu",
            "afp8_v2_dense_cuda.cu",
            "afp8_v2_moe_cuda.cu",
            "afp8_prefill_kernels.cuh",
            "_afp8_primitives.cuh",
            "_afp8_v1_kernels.cuh",
            "_afp8_v2_dense_kernels.cuh",
            "_afp8_v2_moe_kernels.cuh",
        ),
        op_names=(
            "escape_int6_esc6_afp8_prefill_gemm",
            "bitmap_fp8_afp8_prefill_gemm",
            "escape_int6_esc6_afp8_moe_gemm",
            "afp8_escape_int7_v2_gemm",
            "afp8_escape_int7_v2_moe_gemm",
        ),
        min_runtime_sm=89,
    ),
    KernelExtensionSpec(
        name="qat_mxfp4",
        csrc_subdir="qat_mxfp4",
        source_files=("bindings.cpp", "qat_mxfp4_cuda.cu"),
        required_files=("bindings.cpp", "qat_mxfp4_cuda.cu", "qat_mxfp4_kernels.cuh"),
        op_names=("qat_mxfp4_gemm",),
        min_runtime_sm=80,
    ),
    KernelExtensionSpec(
        name="lut5_sel",
        csrc_subdir="lut5_sel",
        source_files=("bindings.cpp", "lut5_sel_cuda.cu"),
        required_files=(
            "bindings.cpp",
            "lut5_sel_cuda.cu",
            "_lut5_sel_primitives.cuh",
            "lut5_sel_dense_kernels.cuh",
            "lut5_sel_moe_kernels.cuh",
        ),
        op_names=(
            "lut5_sel_pack",
            "lut5_sel_dequant_fp8",
            "lut5_sel_dequant_bf16",
            "lut5_sel_gemm",
            "lut5_sel_afp8_gemm",
            "lut5_sel_moe_build_groups",
            "lut5_sel_moe_gemm",
        ),
        min_runtime_sm=80,
    ),
    KernelExtensionSpec(
        name="lut4_silver",
        csrc_subdir="lut4_silver",
        source_files=("bindings.cpp", "lut4_silver_cuda.cu"),
        required_files=(
            "bindings.cpp",
            "lut4_silver_cuda.cu",
            "_lut4_silver_primitives.cuh",
            "lut4_silver_moe_kernels.cuh",
        ),
        op_names=(
            "lut4_silver_pack",
            "lut4_silver_dequant_fp8",
            "lut4_silver_dequant_bf16",
            "lut4_silver_moe_build_groups",
            "lut4_silver_moe_gemm",
            "lut4_silver_moe_afp8_gemm",
        ),
        min_runtime_sm=80,
    ),
)

_SPEC_BY_NAME: dict[str, KernelExtensionSpec] = {spec.name: spec for spec in KERNEL_EXTENSION_SPECS}


def get_kernel_extension_spec(name: str) -> KernelExtensionSpec:
    """Return the `KernelExtensionSpec` for `name` or raise `KeyError`."""
    try:
        return _SPEC_BY_NAME[name]
    except KeyError as exc:
        valid = ", ".join(sorted(_SPEC_BY_NAME))
        raise KeyError(
            f"Unknown BitLoom kernel extension {name!r}; expected one of: {valid}"
        ) from exc


def csrc_root_dir() -> Path:
    """Return the root `csrc/` directory (honoring `BITLOOM_CSRC_DIR` override)."""
    override = os.environ.get(CSRC_DIR_ENV, "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "csrc"


def csrc_dir_for(subdir: str) -> Path:
    """Return the CUDA/C++ extension source directory for `subdir`."""
    return csrc_root_dir() / subdir


def csrc_escape_int6_dir() -> Path:
    """Return the directory containing escape_int6 CUDA/C++ extension sources."""
    return csrc_dir_for("escape_int6")


def _parse_cuda_major(version: str | None) -> str | None:
    if not version:
        return None
    m = re.match(r"^\s*(\d+)", version)
    return m.group(1) if m else None


def _is_valid_cuda_home(path: Path) -> bool:
    return (path / "bin" / "nvcc").is_file() and (path / "include" / "cuda_bf16.h").is_file()


def _is_split_cu12_nvcc_home(nvidia_dir: Path) -> bool:
    """Detect split pip CUDA 12 wheels (`nvidia/cuda_nvcc` + `nvidia/cuda_runtime`)."""
    nvcc_dir = nvidia_dir / "cuda_nvcc"
    if not (nvcc_dir / "bin" / "nvcc").is_file():
        return False
    return (nvcc_dir / "include" / "cuda_bf16.h").is_file() or (
        nvidia_dir / "cuda_runtime" / "include" / "cuda_bf16.h"
    ).is_file()


def collect_cuda_include_paths(
    cuda_home: Path | None,
    *,
    search_roots: Sequence[Path] | None = None,
) -> list[str]:
    """Return include directories required for CUDA 12.x / 13.x pip or system toolkits."""
    includes: list[str] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        if p.is_dir():
            s = str(p.resolve())
            if s not in seen:
                seen.add(s)
                includes.append(s)

    if cuda_home is not None:
        _add(cuda_home / "include")
        # Split CUDA 12 pip wheels spread headers across sibling packages under
        # `nvidia/{cuda_runtime,cublas,cusparse,cusolver,cuda_cccl,...}/include`.
        if cuda_home.name == "cuda_nvcc":
            _add(cuda_home.parent / "cuda_runtime" / "include")
            for sibling_inc in sorted(cuda_home.parent.glob("*/include")):
                _add(sibling_inc)

    if search_roots is not None:
        for root in _candidate_site_roots(search_roots):
            _add(root / "nvidia" / "cuda_runtime" / "include")

    return includes


def _candidate_site_roots(extra_roots: Sequence[Path] | None = None) -> list[Path]:
    roots: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp not in seen and rp.is_dir():
            seen.add(rp)
            roots.append(rp)

    if extra_roots is not None:
        for r in extra_roots:
            _add(Path(r))
        return roots

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # noqa: PLC0415

            _add(Path(torch.__file__).resolve().parent.parent)
        except Exception:
            pass

    for sp in site.getsitepackages():
        _add(Path(sp))
    for entry in sys.path:
        if entry:
            _add(Path(entry))
    return roots


def detect_nvidia_cuda_home(
    torch_cuda_version: str | None = None,
    *,
    search_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Locate a CUDA 12.x / 13.x toolkit matching `torch.version.cuda`.

    Search priority:
      1. Pip-installed unified toolkit (`nvidia/cu{major}`, e.g., CUDA 13 `nvidia/cu13`).
      2. Pip-installed split CUDA 12 toolkit (`nvidia/cuda_nvcc` + `nvidia/cuda_runtime`).
      3. Explicit `CUDA_HOME` / `CUDA_PATH` environment variable.
      4. Standard Linux system toolkit (`/usr/local/cuda-{major}`, `/usr/local/cuda`).
    """
    major = _parse_cuda_major(torch_cuda_version)
    roots = _candidate_site_roots(search_roots)

    for root in roots:
        nvidia_dir = root / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        if major is not None:
            exact = nvidia_dir / f"cu{major}"
            if _is_valid_cuda_home(exact):
                return exact.resolve()
            if major == "12" and _is_split_cu12_nvcc_home(nvidia_dir):
                return (nvidia_dir / "cuda_nvcc").resolve()
        else:
            candidates = sorted(
                (p for p in nvidia_dir.glob("cu*") if p.is_dir()),
                key=lambda p: p.name,
                reverse=True,
            )
            for cand in candidates:
                if _is_valid_cuda_home(cand):
                    return cand.resolve()
            if _is_split_cu12_nvcc_home(nvidia_dir):
                return (nvidia_dir / "cuda_nvcc").resolve()

    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        env_home = os.environ.get(env_key)
        if env_home:
            env_path = Path(env_home)
            if _is_valid_cuda_home(env_path):
                if (
                    major is None
                    or f"cu{major}" in str(env_path)
                    or f"cuda-{major}" in str(env_path)
                    or env_path.name == "cuda"
                ):
                    return env_path.resolve()

    if search_roots is None:
        sys_candidates: list[Path] = []
        if torch_cuda_version:
            sys_candidates.append(Path(f"/usr/local/cuda-{torch_cuda_version}"))
        if major is not None:
            sys_candidates.extend(sorted(Path("/usr/local").glob(f"cuda-{major}*"), reverse=True))
        sys_candidates.append(Path("/usr/local/cuda"))
        for cand in sys_candidates:
            if _is_valid_cuda_home(cand):
                return cand.resolve()

    return None


def ensure_cuda_build_toolchain(
    cuda_home: Path | None,
    *,
    torch_cuda_version: str | None = None,
    require_ninja: bool = True,
) -> tuple[Path, Path | None]:
    """Validate `nvcc` and `ninja` before invoking `torch.utils.cpp_extension.load`.

    Raises a clear, actionable `RuntimeError` with remediation hints for CUDA 12.x/13.x
    if either build tool is missing.
    """
    major = _parse_cuda_major(torch_cuda_version) or "12"
    nvcc_path: Path | None = None
    if cuda_home is not None and (cuda_home / "bin" / "nvcc").is_file():
        nvcc_path = (cuda_home / "bin" / "nvcc").resolve()
    else:
        which_nvcc = shutil.which("nvcc")
        if which_nvcc:
            nvcc_path = Path(which_nvcc).resolve()

    if nvcc_path is None:
        pip_hint = (
            "pip install nvidia-cuda-nvcc-cu13"
            if major == "13"
            else f"pip install nvidia-cuda-nvcc-cu{major} nvidia-cuda-runtime-cu{major}"
        )
        raise RuntimeError(
            "BitLoom CUDA JIT compilation requires `nvcc`, but no matching CUDA toolkit "
            f"(PyTorch CUDA={torch_cuda_version or 'unknown'}) was found.\n"
            f"Fix: export CUDA_HOME=/usr/local/cuda-{major}.x (containing bin/nvcc and "
            f"include/cuda_bf16.h), or install the pip toolkit via `{pip_hint}`."
        )

    ninja_path: Path | None = None
    if require_ninja:
        py_ninja = Path(sys.executable).parent / "ninja"
        which_ninja = shutil.which("ninja")
        if py_ninja.is_file():
            ninja_path = py_ninja.resolve()
        elif which_ninja:
            ninja_path = Path(which_ninja).resolve()
        if ninja_path is None:
            raise RuntimeError(
                "BitLoom CUDA JIT compilation requires `ninja` for `torch.utils.cpp_extension`, "
                "but `ninja` was not found on PATH or in the active Python environment.\n"
                "Fix: install it via `pip install ninja` (or system package `ninja-build`)."
            )

    return nvcc_path, ninja_path


def configure_cuda_env(
    torch_cuda_version: str | None = None,
    *,
    search_roots: Sequence[Path] | None = None,
) -> Path | None:
    """Configure `CUDA_HOME` and `PATH` for JIT compilation with the matching toolkit."""
    if torch_cuda_version is None and search_roots is None:
        if importlib.util.find_spec("torch") is not None:
            import torch  # noqa: PLC0415

            torch_cuda_version = getattr(torch.version, "cuda", None)

    cuda_home = detect_nvidia_cuda_home(torch_cuda_version, search_roots=search_roots)

    # Ensure active venv bin (for pip `ninja`) and matching `nvcc` bin are on PATH.
    prepend_dirs: list[str] = []
    if cuda_home is not None:
        os.environ["CUDA_HOME"] = str(cuda_home)
        prepend_dirs.append(str(cuda_home / "bin"))

    py_bin_dir = str(Path(sys.executable).parent)
    if (Path(py_bin_dir) / "ninja").is_file():
        prepend_dirs.append(py_bin_dir)

    if prepend_dirs:
        current_path = os.environ.get("PATH", "")
        path_parts = [p for p in current_path.split(os.pathsep) if p]
        filtered = [p for p in path_parts if p not in prepend_dirs]
        os.environ["PATH"] = os.pathsep.join([*prepend_dirs, *filtered])

    # If torch.utils.cpp_extension was already imported before us, refresh its cached CUDA_HOME.
    if cuda_home is not None:
        cpp_ext = sys.modules.get("torch.utils.cpp_extension")
        if cpp_ext is not None:
            cpp_ext.CUDA_HOME = str(cuda_home)

    return cuda_home


def _prepare_cudart_ldflags(cuda_home: Path | None, build_dir: Path) -> list[str]:
    """Ensure `-lcudart` resolves even when pip wheels only ship `libcudart.so.<major>`."""
    if cuda_home is None:
        return []
    candidates = [cuda_home / "lib64", cuda_home / "lib"]
    if cuda_home.name == "cuda_nvcc":
        runtime_dir = cuda_home.parent / "cuda_runtime"
        candidates.extend([runtime_dir / "lib64", runtime_dir / "lib"])

    lib_dir: Path | None = None
    for cand in candidates:
        if cand.is_dir() and ((cand / "libcudart.so").exists() or any(cand.glob("libcudart.so.*"))):
            lib_dir = cand.resolve()
            break
    if lib_dir is None:
        for cand in candidates:
            if cand.is_dir():
                lib_dir = cand.resolve()
                break
    if lib_dir is None:
        return []

    flags = [f"-Wl,-rpath,{lib_dir}"]
    if (lib_dir / "libcudart.so").exists():
        return [f"-L{lib_dir}", *flags]

    versioned = sorted(lib_dir.glob("libcudart.so.*"))
    if not versioned:
        return flags

    shim_dir = build_dir / "lib_shims"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_link = shim_dir / "libcudart.so"
    target = versioned[0].resolve()
    if shim_link.is_symlink() or shim_link.exists():
        if not (shim_link.is_symlink() and shim_link.resolve() == target):
            shim_link.unlink()
    if not shim_link.exists():
        shim_link.symlink_to(target)

    return [f"-L{shim_dir}", *flags]


def _compute_source_content_sha256(source_dir: Path | None) -> str | None:
    """Compute a deterministic SHA-256 hex digest of all C/CUDA source files in `source_dir`."""
    if source_dir is None or not source_dir.is_dir():
        return None
    files = [
        path
        for path in sorted(source_dir.iterdir())
        if path.is_file() and path.suffix in {".cpp", ".cu", ".cuh", ".h", ".hpp"}
    ]
    if not files:
        return None
    hasher = hashlib.sha256()
    for path in files:
        hasher.update(path.name.encode())
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _compute_source_fingerprint(
    source_dir: Path,
    *,
    arch: str,
    torch_version: str,
    cuda_version: str,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"arch={arch}|torch={torch_version}|cuda={cuda_version}\n".encode())
    for path in sorted(source_dir.iterdir()):
        if path.is_file() and path.suffix in {".cpp", ".cu", ".cuh", ".h", ".hpp"}:
            hasher.update(path.name.encode())
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
            hasher.update(b"\0")
    return hasher.hexdigest()[:12]


def _parse_single_arch(token: str) -> tuple[str, str]:
    cleaned = token.strip()
    m_dotted = re.match(r"^(\d+)\.(\d)$", cleaned)
    if m_dotted:
        major_s, minor_s = m_dotted.group(1), m_dotted.group(2)
        return f"sm_{major_s}{minor_s}", f"{major_s}.{minor_s}"

    m = re.match(r"^(?:sm_)?(\d+)(\d)$", cleaned)
    if not m:
        raise ValueError(
            f"Unsupported CUDA architecture spec: {token!r} "
            "(expected e.g. 'sm_86', 'sm_120', '8.6', or 'sm_80;sm_86;sm_89;sm_90;sm_120')"
        )
    major_s, minor_s = m.group(1), m.group(2)
    return f"sm_{major_s}{minor_s}", f"{major_s}.{minor_s}"


def parse_arch_specs(arch: str | None) -> list[tuple[str, str]]:
    """Parse a single or `;`/`,`-separated multi-SM spec into `[(sm_tag, dotted), ...]`.

    Supports single targets (`'sm_86'`, `'120'`, `'8.9'`) as well as multi-SM fatbin lists
    such as `'sm_80;sm_86;sm_89;sm_90;sm_120'`.
    """
    if arch is None:
        env_arch = os.environ.get("BITLOOM_CUDA_ARCH_LIST")
        if env_arch and env_arch.strip():
            arch = env_arch
        else:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                if major >= 8:
                    return [(f"sm_{major}{minor}", f"{major}.{minor}")]
            arch = _DEFAULT_ARCH

    raw = arch.strip()
    if not raw:
        raise ValueError(
            f"Unsupported CUDA architecture spec: {arch!r} "
            "(expected e.g. 'sm_86' or 'sm_80;sm_86;sm_89;sm_90;sm_120')"
        )

    parts = [part for part in re.split(r"[;,\s]+", raw) if part]
    if not parts:
        raise ValueError(
            f"Unsupported CUDA architecture spec: {arch!r} "
            "(expected e.g. 'sm_86' or 'sm_80;sm_86;sm_89;sm_90;sm_120')"
        )
    specs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for part in parts:
        sm_tag, dotted = _parse_single_arch(part)
        if sm_tag not in seen:
            seen.add(sm_tag)
            specs.append((sm_tag, dotted))
    return specs


def _normalize_arch(arch: str | None) -> tuple[str, str]:
    """Return `(sm_tag, arch_list_str)`, e.g., `('sm_86', '8.6')` or multi-SM tag."""
    specs = parse_arch_specs(arch)
    if len(specs) == 1:
        return specs[0]
    nums = "_".join(tag.removeprefix("sm_") for tag, _ in specs)
    arch_list = ";".join(dotted for _, dotted in specs)
    return f"sm_{nums}", arch_list


def build_gencode_flags(arch: str | None) -> list[str]:
    """Build NVCC `-gencode` flags for single or multi-SM architecture specs."""
    specs = parse_arch_specs(arch)
    return [
        f"-gencode=arch=compute_{sm_tag.removeprefix('sm_')},code={sm_tag}" for sm_tag, _ in specs
    ]


def _torch_abi_major_minor(version: str | None) -> tuple[str, str] | None:
    if not version:
        return None
    m = re.match(r"^\s*(\d+)\.(\d+)", version)
    return (m.group(1), m.group(2)) if m else None


def _abi_compatible(
    *,
    entry_torch: str | None,
    entry_cuda: str | None,
    runtime_torch: str | None,
    runtime_cuda: str | None,
) -> bool:
    et = _torch_abi_major_minor(entry_torch)
    rt = _torch_abi_major_minor(runtime_torch)
    if et is not None and rt is not None and et != rt:
        return False
    ec = _parse_cuda_major(entry_cuda)
    rc = _parse_cuda_major(runtime_cuda)
    if ec is not None and rc is not None and ec != rc:
        return False
    return True


def _parse_prebuilt_filename(
    kernel_name: str,
    filename: str,
) -> tuple[set[str], str | None, str | None] | None:
    """Parse `(sm_tags, sm_tag_str, fingerprint)` from a BitLoom extension `.so` filename.

    Returns `None` if `filename` does not belong to `kernel_name`. An empty `sm_tags` set
    represents a generic wildcard filename (`bitloom_<kernel>.so`).
    """
    if filename == f"bitloom_{kernel_name}.so":
        return set(), None, None
    pattern = re.compile(
        rf"^bitloom_{re.escape(kernel_name)}_sm_(\d{{2,3}}(?:_\d{{2,3}})*)"
        r"(?:_([0-9a-f]{12}))?\.so$"
    )
    m = pattern.match(filename)
    if not m:
        return None
    nums_raw = m.group(1)
    fp = m.group(2)
    sm_tags = {f"sm_{n}" for n in nums_raw.split("_") if n}
    return sm_tags, f"sm_{nums_raw}", fp


def prebuilt_search_dirs(
    extra_dirs: Sequence[Path] | None = None,
) -> list[tuple[Path, str]]:
    """Return `(directory, source_kind)` search roots for prebuilt BitLoom `.so` libraries.

    Priority order:
      1. Explicit `extra_dirs` argument (`"explicit"`).
      2. `BITLOOM_PREBUILT_KERNELS_DIR` environment variable (`"prebuilt_env"`).
      3. `BITLOOM_JIT_CACHE_DIR` environment variable (`"jit_cache_env"`).
      4. Package-internal `_prebuilt` directory next to `bitloom_kernels` (`"package_prebuilt"`).
    """
    roots: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    def _add(p: Path, kind: str) -> None:
        try:
            rp = p.expanduser().resolve()
        except OSError:
            return
        if rp not in seen:
            seen.add(rp)
            roots.append((rp, kind))

    if extra_dirs is not None:
        for d in extra_dirs:
            _add(Path(d), "explicit")
        return roots

    prebuilt_env = os.environ.get(PREBUILT_KERNELS_ENV, "").strip()
    if prebuilt_env:
        for part in prebuilt_env.split(os.pathsep):
            if part.strip():
                _add(Path(part.strip()), "prebuilt_env")

    jit_cache_env = os.environ.get(JIT_CACHE_ENV, "").strip()
    if jit_cache_env:
        _add(Path(jit_cache_env), "jit_cache_env")

    pkg_prebuilt = Path(__file__).resolve().parent / "_prebuilt"
    if pkg_prebuilt.is_dir():
        _add(pkg_prebuilt, "package_prebuilt")

    return roots


def _resolve_required_sms(target_arch: str | None) -> set[str]:
    if target_arch is not None:
        return {tag for tag, _ in parse_arch_specs(target_arch)}
    env_arch = os.environ.get("BITLOOM_CUDA_ARCH_LIST", "").strip()
    if env_arch:
        return {tag for tag, _ in parse_arch_specs(env_arch)}
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                return {f"sm_{major}{minor}"}
        except Exception:
            pass
    return set()


def _sm_tag_to_int(sm_tag: str) -> int | None:
    m = re.match(r"^sm_(\d+)$", sm_tag.strip())
    return int(m.group(1)) if m else None


def get_last_prebuilt_rejection_reasons(kernel_name: str) -> tuple[str, ...]:
    """Return diagnostic reasons from the most recent failed prebuilt lookup for `kernel_name`."""
    return tuple(_LAST_PREBUILT_REJECTION_REASONS.get(kernel_name, ()))


def _match_manifest_entry(
    base_dir: Path,
    kind: str,
    kernel_name: str,
    *,
    required_sms: set[str],
    csrc_present: bool,
    current_source_sha256: str | None,
    torch_version: str | None,
    cuda_version: str | None,
    reasons: list[str] | None = None,
) -> tuple[bool, Path | None]:
    """Check `base_dir/manifest.json` for `kernel_name`.

    Returns `(handled, matched_path)`. When `handled` is True, the manifest had an
    authoritative entry for `kernel_name` (so a rejected ABI/SM/stale entry must not
    fall through to unvalidated filename globbing in the same directory).
    """
    manifest_path = base_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False, None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, None
    if not isinstance(data, dict):
        return False, None

    extensions = data.get("extensions")
    if not isinstance(extensions, dict):
        return False, None
    entry = extensions.get(kernel_name)
    if not isinstance(entry, dict):
        return False, None

    so_rel = entry.get("so_relpath") or entry.get("so_path")
    if not isinstance(so_rel, str) or not so_rel:
        if reasons is not None:
            reasons.append(f"{manifest_path}: entry for `{kernel_name}` missing so_relpath")
        return True, None
    so_path = (base_dir / so_rel).resolve()
    if not so_path.is_relative_to(base_dir.resolve()) or not so_path.is_file():
        if reasons is not None:
            reasons.append(f"{manifest_path}: prebuilt library not found ({so_rel!r})")
        return True, None

    # Validate SM coverage.
    raw_archs = entry.get("archs") or data.get("archs")
    if isinstance(raw_archs, list) and raw_archs:
        try:
            entry_sms = {tag for tag, _ in parse_arch_specs(";".join(str(a) for a in raw_archs))}
        except ValueError:
            if reasons is not None:
                reasons.append(f"{manifest_path}: invalid prebuilt manifest archs {raw_archs!r}")
            return True, None
        if required_sms and not required_sms.issubset(entry_sms):
            if reasons is not None:
                missing_sms = ", ".join(sorted(required_sms - entry_sms))
                reasons.append(
                    f"{manifest_path}: GPU {missing_sms} not in prebuilt manifest archs "
                    f"{sorted(entry_sms)}"
                )
            return True, None

    # Validate PyTorch / CUDA major ABI compatibility when both sides are known.
    entry_torch = entry.get("torch_version") or data.get("torch_version")
    entry_cuda = entry.get("cuda_version") or data.get("cuda_version")
    if not _abi_compatible(
        entry_torch=entry_torch,
        entry_cuda=entry_cuda,
        runtime_torch=torch_version,
        runtime_cuda=cuda_version,
    ):
        if reasons is not None:
            reasons.append(
                f"{manifest_path}: PyTorch/CUDA ABI mismatch "
                f"(prebuilt torch={entry_torch}, cuda={entry_cuda}; "
                f"runtime torch={torch_version}, cuda={cuda_version})"
            )
        return True, None

    # Whenever live `csrc/` sources exist on disk, enforce source freshness (fail-closed)
    # across BOTH `jit_cache_env` and `prebuilt_env` so developers editing `.cu`/`.cuh`
    # never silently load a stale `.so`. Stripped Open-Core runtimes (`csrc_present=False`)
    # bypass source hashing and validate ABI + SM coverage from `manifest.json`.
    if csrc_present:
        entry_src_sha = entry.get("source_sha256")
        if (
            not isinstance(entry_src_sha, str)
            or not entry_src_sha
            or current_source_sha256 is None
            or entry_src_sha != current_source_sha256
        ):
            if reasons is not None:
                reasons.append(
                    f"{manifest_path}: source_sha256 mismatch with local csrc/ (prebuilt stale)"
                )
            return True, None

    return True, so_path


def find_prebuilt_extension_so(
    kernel_name: str,
    *,
    target_arch: str | None = None,
    source_dir: Path | None = None,
    torch_version: str | None = None,
    cuda_version: str | None = None,
    search_dirs: Sequence[Path] | None = None,
) -> Path | None:
    """Locate a compatible precompiled `.so` for `kernel_name` without invoking `nvcc`.

    Supports both fatbin caches (`manifest.json` + multi-SM `.so`) and stripped Open-Core
    runtime containers where `csrc/` and `nvcc` are absent.
    """
    required_sms = _resolve_required_sms(target_arch)
    current_source_sha256 = _compute_source_content_sha256(source_dir)
    csrc_present = current_source_sha256 is not None
    reasons: list[str] = []

    spec = _SPEC_BY_NAME.get(kernel_name)
    if spec is not None and required_sms:
        for sm_tag in sorted(required_sms):
            sm_val = _sm_tag_to_int(sm_tag)
            if sm_val is not None and sm_val < spec.min_runtime_sm:
                reasons.append(f"GPU {sm_tag} < minimum sm_{spec.min_runtime_sm}")

    roots = prebuilt_search_dirs(search_dirs)
    for base_dir, kind in roots:
        if not base_dir.is_dir():
            continue

        manifest_handled, manifest_hit = _match_manifest_entry(
            base_dir,
            kind,
            kernel_name,
            required_sms=required_sms,
            csrc_present=csrc_present,
            current_source_sha256=current_source_sha256,
            torch_version=torch_version,
            cuda_version=cuda_version,
            reasons=reasons,
        )
        if manifest_hit is not None:
            _LAST_PREBUILT_REJECTION_REASONS.pop(kernel_name, None)
            return manifest_hit
        if manifest_handled:
            continue

        # Filename-based discovery (direct files and `<ext_name>/<ext_name>.so` cache layout).
        candidates: list[Path] = []
        direct_wildcard = base_dir / f"bitloom_{kernel_name}.so"
        if direct_wildcard.is_file():
            candidates.append(direct_wildcard)
        candidates.extend(
            p for p in sorted(base_dir.glob(f"bitloom_{kernel_name}_*.so")) if p.is_file()
        )
        candidates.extend(
            p
            for p in sorted(base_dir.glob(f"bitloom_{kernel_name}_*/bitloom_{kernel_name}_*.so"))
            if p.is_file()
        )

        matched: list[tuple[int, float, Path]] = []
        for cand in candidates:
            parsed = _parse_prebuilt_filename(kernel_name, cand.name)
            if parsed is None:
                continue
            sm_tags, sm_tag_str, fp = parsed
            if sm_tags and required_sms and not required_sms.issubset(sm_tags):
                missing_sms = ", ".join(sorted(required_sms - sm_tags))
                reasons.append(
                    f"{cand.name}: GPU {missing_sms} not in prebuilt archs {sorted(sm_tags)}"
                )
                continue

            if csrc_present:
                # Without a manifest, require an exact fingerprint match when live sources exist.
                if (
                    source_dir is None
                    or sm_tag_str is None
                    or fp is None
                    or torch_version is None
                    or cuda_version is None
                ):
                    continue
                expected_fp = _compute_source_fingerprint(
                    source_dir,
                    arch=sm_tag_str,
                    torch_version=torch_version,
                    cuda_version=cuda_version,
                )
                if fp != expected_fp:
                    continue

            # Prefer explicit SM-tagged matches over wildcard, then newer mtime.
            specificity = 1 if sm_tags else 0
            try:
                mtime = cand.stat().st_mtime
            except OSError:
                mtime = 0.0
            matched.append((specificity, mtime, cand.resolve()))

        if matched:
            matched.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _LAST_PREBUILT_REJECTION_REASONS.pop(kernel_name, None)
            return matched[0][2]

    if not reasons:
        if not roots:
            reasons.append(
                f"no prebuilt kernel search directories configured "
                f"({PREBUILT_KERNELS_ENV} / {JIT_CACHE_ENV} unset)"
            )
        else:
            reasons.append(f"no prebuilt `.so` for `{kernel_name}` found in search dirs")
    _LAST_PREBUILT_REJECTION_REASONS[kernel_name] = reasons
    return None


def load_prebuilt_extension_so(so_path: Path) -> Path:
    """Load a precompiled BitLoom `.so` extension via `torch.ops.load_library` (zero `nvcc`)."""
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to load precompiled BitLoom CUDA kernels.")
    import torch  # noqa: PLC0415

    resolved = Path(so_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Precompiled BitLoom kernel library not found: {resolved}")
    torch.ops.load_library(str(resolved))
    return resolved


def compile_kernel_extension(
    spec_or_name: KernelExtensionSpec | str,
    *,
    arch: str | None = None,
    cache_dir: Path | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
    require_gpu: bool = False,
) -> Path:
    """Compile (or reuse cached build) and load a BitLoom CUDA extension via `cpp_extension`.

    Supports headless multi-SM fatbin builds (`require_gpu=False`, e.g. Docker builder stage)
    as well as on-demand runtime JIT compilation (`require_gpu=True`).
    """
    spec = (
        spec_or_name
        if isinstance(spec_or_name, KernelExtensionSpec)
        else get_kernel_extension_spec(spec_or_name)
    )
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError(f"PyTorch is required to compile and load BitLoom {spec.name} kernels.")

    import torch  # noqa: PLC0415

    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA GPU is required to load BitLoom {spec.name} CUDA kernels.")
    if require_gpu and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if major * 10 + minor < spec.min_runtime_sm:
            raise RuntimeError(
                f"GPU sm_{major}{minor} < minimum sm_{spec.min_runtime_sm} required by "
                f"BitLoom `{spec.name}` CUDA kernels."
            )

    src_dir = csrc_dir_for(spec.csrc_subdir)
    missing_sources = [f for f in spec.required_files if not (src_dir / f).is_file()]
    if missing_sources:
        reasons = get_last_prebuilt_rejection_reasons(spec.name)
        reason_detail = f" Prebuilt rejection diagnostics: {'; '.join(reasons)}." if reasons else ""
        raise RuntimeError(
            f"BitLoom `{spec.name}` CUDA sources are not available under {src_dir} "
            f"(missing: {', '.join(missing_sources)}), and no compatible prebuilt `.so` was "
            f"found.{reason_detail} Pull the official precompiled runtime image via "
            f"`docker pull {OFFICIAL_RUNTIME_IMAGE}`, set `{PREBUILT_KERNELS_ENV}` or "
            f"`{JIT_CACHE_ENV}` to a directory containing precompiled BitLoom `.so` kernels, "
            "or install from a source checkout with `csrc/`."
        )

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    cuda_home = configure_cuda_env(torch_cuda)
    ensure_cuda_build_toolchain(cuda_home, torch_cuda_version=torch_cuda)

    sm_tag, arch_list = _normalize_arch(arch)
    gencode_flags = build_gencode_flags(arch)
    sources = [str(src_dir / fname) for fname in spec.source_files]

    fingerprint = _compute_source_fingerprint(
        src_dir,
        arch=sm_tag,
        torch_version=torch.__version__,
        cuda_version=torch_cuda,
    )
    cache_root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get(JIT_CACHE_ENV, str(Path.home() / ".cache" / "bitloom" / "jit")))
    )
    ext_name = f"bitloom_{spec.name}_{sm_tag}_{fingerprint}"
    build_dir = cache_root / ext_name
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"{ext_name}.so"
    if force_rebuild and so_path.exists():
        for artifact in build_dir.glob("*"):
            if artifact.is_file() or artifact.is_symlink():
                artifact.unlink()

    extra_include_paths = [str(src_dir), *collect_cuda_include_paths(cuda_home)]
    extra_ldflags = _prepare_cudart_ldflags(cuda_home, build_dir)
    extra_cflags = ["-O3", "-std=c++20"]
    nvcc_thread_flags: list[str] = []
    if len(gencode_flags) > 1:
        raw_threads = (
            os.environ.get("BITLOOM_NVCC_THREADS") or os.environ.get("MAX_JOBS") or ""
        ).strip()
        try:
            req_threads = int(raw_threads) if raw_threads else min(4, len(gencode_flags))
        except ValueError:
            req_threads = min(4, len(gencode_flags))
        eff_threads = max(1, min(req_threads, len(gencode_flags)))
        if eff_threads > 1:
            nvcc_thread_flags.append(f"--threads={eff_threads}")
    extra_cuda_cflags = [
        "-O3",
        "-std=c++20",
        *gencode_flags,
        *nvcc_thread_flags,
        "--expt-relaxed-constexpr",
        "-lineinfo",
        # Allow minor-version skew within the same CUDA major family (e.g. torch+cu130
        # runtime headers paired with pip nvidia-cuda-nvcc 13.2.x).
        "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
    ]

    from torch.utils import cpp_extension  # noqa: PLC0415

    if cuda_home is not None:
        cpp_extension.CUDA_HOME = str(cuda_home)

    prev_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list
    try:
        cpp_extension.load(
            name=ext_name,
            sources=sources,
            extra_cflags=extra_cflags,
            extra_cuda_cflags=extra_cuda_cflags,
            extra_ldflags=extra_ldflags,
            extra_include_paths=extra_include_paths,
            build_directory=str(build_dir),
            verbose=verbose,
            is_python_module=False,
        )
    finally:
        if prev_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch_list

    return so_path.resolve()


def is_kernel_extension_cuda_available(
    kernel_name: str,
    *,
    loaded_so_path: Path | None,
    min_sm: int = 80,
    device: object = None,
) -> bool:
    """Shared availability probe supporting both prebuilt `.so` and source+nvcc JIT."""
    if importlib.util.find_spec("torch") is None:
        return False

    try:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            return False
        dev = torch.cuda.current_device() if device is None else device
        major, minor = torch.cuda.get_device_capability(dev)
        if major * 10 + minor < min_sm:
            return False
    except Exception:
        return False

    if loaded_so_path is not None:
        return True

    spec = get_kernel_extension_spec(kernel_name)
    src_dir = csrc_dir_for(spec.csrc_subdir)
    torch_cuda = getattr(torch.version, "cuda", None)
    if (
        find_prebuilt_extension_so(
            spec.name,
            target_arch=f"sm_{major}{minor}",
            source_dir=src_dir,
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        is not None
    ):
        return True

    if not all((src_dir / fname).is_file() for fname in spec.required_files):
        return False

    if detect_nvidia_cuda_home(torch_cuda) is not None:
        return True
    return shutil.which("nvcc") is not None


def is_escape_int6_cuda_available(*, min_sm: int = 80) -> bool:
    """Return True iff PyTorch + SM>=80 CUDA GPU + prebuilt `.so` or sources & toolchain exist."""
    return is_kernel_extension_cuda_available(
        "escape_int6",
        loaded_so_path=_LOADED_SO_PATH,
        min_sm=min_sm,
    )


def load_escape_int6_extension(
    *,
    arch: str | None = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Path:
    """Load prebuilt or JIT-compiled `bitloom::escape_int6_gemm` CUDA library."""
    global _LOADED_SO_PATH
    if _LOADED_SO_PATH is not None and not force_rebuild:
        return _LOADED_SO_PATH

    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("PyTorch is required to compile and load BitLoom CUDA kernels.")

    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to load BitLoom escape_int6 CUDA kernels.")

    torch_cuda = getattr(torch.version, "cuda", None) or "unknown"
    if not force_rebuild:
        prebuilt = find_prebuilt_extension_so(
            "escape_int6",
            target_arch=arch,
            source_dir=csrc_escape_int6_dir(),
            torch_version=torch.__version__,
            cuda_version=torch_cuda,
        )
        if prebuilt is not None:
            load_prebuilt_extension_so(prebuilt)
            _LOADED_SO_PATH = prebuilt
            return prebuilt

    so_path = compile_kernel_extension(
        "escape_int6",
        arch=arch,
        verbose=verbose,
        force_rebuild=force_rebuild,
        require_gpu=True,
    )
    _LOADED_SO_PATH = so_path
    return so_path
