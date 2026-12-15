#!/usr/bin/env python3
"""W066 Format v2 Fused CUDA Kernel A/B Microbenchmark & 3-Arch 0-Spill Audit.

Evaluates all 3 Format v2 ("0.2") CUDA kernel matrices on RTX 3080 (SM86, CUDA_VISIBLE_DEVICES=0):
- Matrix 1: `escape_int7_v2` (E0 v1 baseline vs E1 64-blk/page fixed-6b vs E2 dynamic un-reordered
  LUT vs E3 dynamic LSB-sign 5-PTX golden vs E4 E3 + W068 nonlinear water-filling distribution)
- Matrix 2: `bitmap_bf16_v2` (B0 v1 baseline vs B1 dual-stream packed L2 + PRMT vs B2 L3<=1 fast
  path vs B3 compact + uniform-Raw8 vs B4 W068 merged stream `[packed L2][pos0, raw0]...`)
- Matrix 3: `qat_mxfp4_v2` (Q0 v1 UE8M0 vs Q1 Top-7 3-bit UE8M0 zero-escape fast path)
- 3-generation `nvcc --ptxas-options=-v` 0-spill audit (`sm_86`, `sm_89`, `sm_120`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _src = str(REPO_ROOT / "packages" / _pkg / "src")
    if _src not in sys.path and Path(_src).is_dir():
        sys.path.insert(0, _src)


def _time_cuda_op_us(
    fn: Any,
    *,
    warmup: int = 15,
    iters: int = 60,
    l2_flush_buf: Any | None = None,
) -> float:
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if l2_flush_buf is not None:
            l2_flush_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends, strict=True)]
    return float(statistics.median(times_us))


def _eff_bw_gbs(weight_bytes: int, m: int, n: int, k: int, us: float) -> float:
    io_bytes = weight_bytes + (m * k + m * n) * 2
    return (io_bytes / (us * 1e-6)) / 1e9


# ---------------------------------------------------------------------------
# 5-SM 4-TU `ptxas -v` 0-Spill / 0-Stack / SM120-MT1 Residency Audit
# ---------------------------------------------------------------------------

DEFAULT_5SM_ARCHS: tuple[str, ...] = ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120")

MOE_V2_AUDIT_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("escape_int7_v2_moe", "packages/kernels/csrc/escape_int6/escape_int7_v2_moe_cuda.cu", ""),
    ("escape_int7_v2_dense", "packages/kernels/csrc/escape_int6/escape_int7_v2_dense_cuda.cu", ""),
    ("escape_int6_moe_aux", "packages/kernels/csrc/escape_int6/escape_int6_moe_aux_cuda.cu", ""),
    ("afp8_v2_moe", "packages/kernels/csrc/afp8_prefill/afp8_v2_moe_cuda.cu", ""),
)

LEGACY_V2_AUDIT_TARGETS: tuple[tuple[str, str, str], ...] = (
    (
        "bitmap_bf16_v2",
        "packages/kernels/csrc/bitmap_bf16/bitmap_bf16_cuda.cu",
        "bitmap_bf16_v2",
    ),
    (
        "qat_mxfp4_v2",
        "packages/kernels/csrc/qat_mxfp4/qat_mxfp4_cuda.cu",
        "qat_mxfp4_v2",
    ),
)

# (max_warps_per_sm, max_ctas_per_sm)
_SM_OCCUPANCY_LIMITS: dict[str, tuple[int, int]] = {
    "sm_80": (64, 32),
    "sm_86": (48, 16),
    "sm_89": (48, 24),
    "sm_90": (64, 32),
    "sm_120": (48, 24),
}

_RE_COMPILING_FN = re.compile(r"Compiling\s+(entry\s+)?function\s+'([^']+)'\s+for\s+'(sm_\d+)'")
_RE_FUNC_PROPS = re.compile(r"Function properties for\s+(\S+)")
_RE_STACK_SPILL = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_REGS_SMEM = re.compile(
    r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barriers)?(?:,\s+(\d+)\s+bytes smem)?"
)
_RE_MT1_GROUPED = re.compile(r"(?:Li1EE|,\s*1>|MT1|MAX_M_TILES\s*=\s*1)")


def _parse_ptxas_output(stderr_text: str) -> list[dict[str, Any]]:
    """Parse `ptxas -v` stderr, separating `__global__` entries and `__noinline__` helpers."""
    records: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    last_entry_arch = ""
    last_entry_sym: str | None = None

    for line in stderr_text.splitlines():
        m_c = _RE_COMPILING_FN.search(line)
        if m_c:
            kind = "entry" if m_c.group(1) else "helper"
            sym, arch = m_c.group(2), m_c.group(3)
            cur = {
                "kind": kind,
                "symbol": sym,
                "arch": arch,
                "caller": None,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "registers": 0,
                "smem_bytes": 0,
            }
            if kind == "entry":
                last_entry_arch = arch
                last_entry_sym = sym
            records.append(cur)
            continue
        m_fp = _RE_FUNC_PROPS.search(line)
        if m_fp:
            sym = m_fp.group(1)
            if cur is None or cur["symbol"] != sym:
                cur = {
                    "kind": "helper",
                    "symbol": sym,
                    "arch": last_entry_arch,
                    "caller": last_entry_sym,
                    "stack_bytes": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "registers": 0,
                    "smem_bytes": 0,
                }
                records.append(cur)
            continue
        if cur is None:
            continue
        m_s = _RE_STACK_SPILL.search(line)
        if m_s:
            cur["stack_bytes"] = int(m_s.group(1))
            cur["spill_stores"] = int(m_s.group(2))
            cur["spill_loads"] = int(m_s.group(3))
        m_r = _RE_REGS_SMEM.search(line)
        if m_r:
            cur["registers"] = int(m_r.group(1))
            if m_r.group(3):
                cur["smem_bytes"] = int(m_r.group(3))
    return records


def _sm_max_warps(arch: str) -> int:
    return _SM_OCCUPANCY_LIMITS.get(arch, (48, 16))[0]


def _estimate_register_occupancy(
    regs: int,
    arch: str = "sm_86",
    threads_per_block: int = 128,
) -> tuple[int, float]:
    """Return register-limited `(ctas_per_sm, occupancy_pct)` for SM80/86/89/90/120."""
    max_warps, max_ctas = _SM_OCCUPANCY_LIMITS.get(arch, (48, 16))
    warps_per_cta = max(1, (threads_per_block + 31) // 32)
    if regs <= 0:
        ctas = min(max_ctas, max_warps // warps_per_cta)
        return ctas, round((min(max_warps, ctas * warps_per_cta) / float(max_warps)) * 100.0, 1)
    regs_per_warp = ((regs + 7) // 8) * 8 * 32
    max_warps_by_regs = min(max_warps, 65536 // regs_per_warp)
    ctas = min(max_ctas, max_warps_by_regs // warps_per_cta)
    active_warps = min(max_warps, ctas * warps_per_cta)
    return ctas, round((active_warps / float(max_warps)) * 100.0, 1)


def _estimate_occupancy_pct(regs: int, threads_per_block: int = 128, arch: str = "sm_86") -> float:
    return _estimate_register_occupancy(regs, arch=arch, threads_per_block=threads_per_block)[1]


def _is_sm120_grouped_mt1(symbol: str, arch: str) -> bool:
    return arch == "sm_120" and "moe_grouped" in symbol and bool(_RE_MT1_GROUPED.search(symbol))


def evaluate_ptxas_records(
    records: list[dict[str, Any]],
    *,
    arch: str,
    sym_filter: str = "",
    sm120_mt1_reg_limit: int = 128,
) -> dict[str, Any]:
    """Fail-closed evaluation of parsed `ptxas -v` entry & helper records for one TU/SM."""
    entries = [
        k
        for k in records
        if k.get("kind", "entry") == "entry" and (not sym_filter or sym_filter in k["symbol"])
    ]
    entry_syms = {k["symbol"] for k in entries}
    helpers = [
        k
        for k in records
        if k.get("kind") == "helper"
        and (not sym_filter or k.get("caller") is None or k.get("caller") in entry_syms)
    ]
    all_checked = [*entries, *helpers]
    max_regs = max((k["registers"] for k in entries), default=0)
    min_regs = min((k["registers"] for k in entries), default=0)
    max_helper_regs = max((k["registers"] for k in helpers), default=0)
    max_smem = max((k["smem_bytes"] for k in all_checked), default=0)
    tot_stack = sum(k["stack_bytes"] for k in all_checked)
    tot_spill_st = sum(k["spill_stores"] for k in all_checked)
    tot_spill_ld = sum(k["spill_loads"] for k in all_checked)

    mt1 = [k for k in entries if _is_sm120_grouped_mt1(k["symbol"], arch)]
    mt1_max_regs = max((k["registers"] for k in mt1), default=None)
    mt1_violations = [
        {"symbol": k["symbol"], "registers": k["registers"]}
        for k in mt1
        if k["registers"] > sm120_mt1_reg_limit
    ]

    failures: list[str] = []
    if len(entries) == 0:
        failures.append(f"matched_entries == 0 (filter={sym_filter!r})")
    for k in all_checked:
        if k["stack_bytes"] > 0 or k["spill_stores"] > 0 or k["spill_loads"] > 0:
            failures.append(
                f"{k['kind']} {k['symbol']} stack={k['stack_bytes']}B "
                f"spill={k['spill_stores']}B/{k['spill_loads']}B"
            )
    for v in mt1_violations:
        failures.append(
            f"sm_120 MT1 {v['symbol']} regs={v['registers']} > {sm120_mt1_reg_limit} (<4 CTA/SM)"
        )

    ctas_128, occ_128 = _estimate_register_occupancy(max_regs, arch=arch, threads_per_block=128)
    return {
        "num_entries": len(entries),
        "num_v2_kernels": len(entries),
        "num_helpers": len(helpers),
        "num_unique_helpers": len({k["symbol"] for k in helpers}),
        "min_regs": min_regs,
        "max_regs": max_regs,
        "max_helper_regs": max_helper_regs,
        "est_min_ctas_per_sm_128": ctas_128,
        "est_min_occupancy_pct": occ_128,
        "max_static_smem_bytes": max_smem,
        "stack_bytes": tot_stack,
        "spill_stores": tot_spill_st,
        "spill_loads": tot_spill_ld,
        "zero_spill": (tot_stack == 0 and tot_spill_st == 0 and tot_spill_ld == 0),
        "sm120_mt1_count": len(mt1),
        "sm120_mt1_max_regs": mt1_max_regs,
        "sm120_mt1_violations": mt1_violations,
        "passed": len(failures) == 0,
        "failures": failures,
    }


def run_ptxas_audit(
    archs: list[str] | None = None,
    *,
    moe_only: bool = False,
    include_legacy: bool = True,
    fail_on_error: bool = True,
) -> dict[str, Any]:
    import sysconfig  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from bitloom_kernels.jit import (  # noqa: PLC0415
        collect_cuda_include_paths,
        detect_nvidia_cuda_home,
    )
    from torch.utils.cpp_extension import include_paths  # noqa: PLC0415

    eff_archs = list(archs) if archs else list(DEFAULT_5SM_ARCHS)
    cuda_home = detect_nvidia_cuda_home(torch.version.cuda)
    if cuda_home is None or not (cuda_home / "bin" / "nvcc").is_file():
        raise RuntimeError("Could not locate CUDA 12.8+/13.x nvcc for ptxas audit")
    nvcc = str(cuda_home / "bin" / "nvcc")

    inc_flags = [f"-I{p}" for p in include_paths(device_type="cuda")]
    inc_flags.extend(f"-I{p}" for p in collect_cuda_include_paths(cuda_home))
    py_inc = sysconfig.get_path("include")
    if py_inc:
        inc_flags.append(f"-I{py_inc}")

    raw_targets = list(MOE_V2_AUDIT_TARGETS)
    if not moe_only and include_legacy:
        raw_targets.extend(LEGACY_V2_AUDIT_TARGETS)
    targets = [(name, REPO_ROOT / rel, flt) for name, rel, flt in raw_targets]

    nvcc_label = f"<CUDA_HOME>/bin/nvcc (CUDA {torch.version.cuda})"
    audit: dict[str, Any] = {
        "nvcc": nvcc_label,
        "archs": eff_archs,
        "results": {t[0]: {} for t in targets},
        "passed": True,
        "failures": [],
    }

    with tempfile.TemporaryDirectory() as tmpdir:

        def _compile_one(job: tuple[str, Path, str, str]) -> tuple[str, str, dict[str, Any]]:
            ext_name, cu_path, sym_filter, arch = job
            out_cubin = str(Path(tmpdir) / f"{ext_name}_{arch}.cubin")
            cmd = [
                nvcc,
                "--cubin",
                str(cu_path),
                "-o",
                out_cubin,
                "-O3",
                "-std=c++20",
                f"-arch={arch}",
                "--expt-relaxed-constexpr",
                "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                "--ptxas-options=-v",
                f"-I{cu_path.parent}",
                *inc_flags,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"nvcc failed for {ext_name} ({arch}):\n{proc.stderr[-2000:]}")
            records = _parse_ptxas_output(proc.stderr)
            return ext_name, arch, evaluate_ptxas_records(records, arch=arch, sym_filter=sym_filter)

        jobs = [
            (ext_name, cu_path, sym_filter, arch)
            for ext_name, cu_path, sym_filter in targets
            for arch in eff_archs
        ]
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ext_name, arch, st in pool.map(_compile_one, jobs):
                audit["results"][ext_name][arch] = st
                if not st["passed"]:
                    audit["passed"] = False
                    for msg in st["failures"]:
                        audit["failures"].append(f"{ext_name}@{arch}: {msg}")
    if fail_on_error and not audit["passed"]:
        raise RuntimeError(f"ptxas fail-closed audit FAILED: {'; '.join(audit['failures'])}")
    return audit


# ---------------------------------------------------------------------------
# Matrix 1: `escape_int7_v2` (E0..E4)
# ---------------------------------------------------------------------------


def _sample_escape_matrix_realistic(
    n_rows: int,
    k_cols: int,
    *,
    p4: float,
    p5: float,
    er: float,
    seed: int,
) -> np.ndarray:
    """Sample int32 weights on FP8-E4M3 LUT7 grid with target (p4, p5, p6) block mode shares."""
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    q = rng.integers(-7, 8, size=(n_rows, k_cols), dtype=np.int32)
    lut_all = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    lut4 = lut_all[np.abs(lut_all) <= 15]
    lut5_only = lut_all[(np.abs(lut_all) > 15) & (np.abs(lut_all) <= 30)]
    lut5 = lut_all[np.abs(lut_all) <= 30]
    lut6_only = lut_all[np.abs(lut_all) > 30]

    num_kb = (k_cols + 255) // 256
    num_blocks = n_rows * num_kb
    modes = rng.choice([0, 1, 2], size=num_blocks, p=[p4, p5, max(0.0, 1.0 - p4 - p5)])

    pad_cols = num_kb * 256
    q_pad = np.zeros((n_rows, pad_cols), dtype=np.int32)
    q_pad[:, :k_cols] = q
    q_blk = q_pad.reshape(num_blocks, 256)

    esc_mask = rng.random((num_blocks, 256)) < er
    if pad_cols != k_cols:
        # Zero mask on K-tail padding columns
        tail_blks = np.arange(num_kb - 1, num_blocks, num_kb)
        esc_mask[tail_blks, k_cols - (num_kb - 1) * 256 :] = False

    for mode_id, pool, force_hi in ((0, lut4, None), (1, lut5, lut5_only), (2, lut_all, lut6_only)):
        b_idx = np.flatnonzero(modes == mode_id)
        if b_idx.size == 0:
            continue
        sub_mask = esc_mask[b_idx]
        n_tot = int(sub_mask.sum())
        if n_tot == 0:
            continue
        vals = rng.choice(pool, size=n_tot)
        sub_q = q_blk[b_idx]
        sub_q[sub_mask] = vals
        # Ensure blocks assigned mode 1 or 2 actually have at least one value in that tier
        if force_hi is not None:
            has_any = sub_mask.any(axis=1)
            active_rows = np.flatnonzero(has_any)
            if active_rows.size > 0:
                first_col = sub_mask[active_rows].argmax(axis=1)
                sub_q[active_rows, first_col] = rng.choice(force_hi, size=active_rows.size)
        q_blk[b_idx] = sub_q

    return q_blk.reshape(n_rows, pad_cols)[:, :k_cols].copy()


def bench_matrix1_escape(
    device: Any, l2_flush: Any, *, warmup: int, iters: int
) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int6_for_gpu,
        pack_escape_int7_v2_for_gpu,
    )
    from bitloom_kernels.ops import escape_int6_gemm  # noqa: PLC0415

    shapes = [
        (2816, 2816, "Gemma4 QKV/O"),
        (1408, 2816, "Gemma4 MoE w13"),
        (2816, 704, "Gemma4 MoE w2"),
        (4096, 4096, "Qwen/8B Attn"),
        (14336, 4096, "8B MLP gate/up (steady BW)"),
    ]
    batches = [1, 3, 8, 24]
    results: list[dict[str, Any]] = []

    for s_idx, (n, k, label) in enumerate(shapes):
        # Standard W068 C-convex distribution: 4b=23.8%, 5b=73.3%, 6b=2.9%, ER=18%
        q_std = _sample_escape_matrix_realistic(n, k, p4=0.238, p5=0.733, er=0.18, seed=100 + s_idx)
        # W068 nonlinear block-byte water-filling distribution: 4b=35.0%, 5b=62.3%, 6b=2.7%, ER=18%
        q_nl = _sample_escape_matrix_realistic(n, k, p4=0.350, p5=0.623, er=0.18, seed=200 + s_idx)
        rs = (torch.rand(n, dtype=torch.float32) * 0.02 + 0.01).to(device)

        q_std_t = torch.from_numpy(q_std).to(device=device, dtype=torch.int8)
        w_e0 = pack_escape_int6_for_gpu(
            q_std_t, rs, logical_bits=7, k_group=256, escape_value_bits=6
        )
        w_e1 = pack_escape_int7_v2_for_gpu(q_std, rs, k_group=256, force_mode=2, device=device)
        w_e23 = pack_escape_int7_v2_for_gpu(q_std, rs, k_group=256, device=device)
        w_e4 = pack_escape_int7_v2_for_gpu(q_nl, rs, k_group=256, device=device)

        for m in batches:
            x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            # Parity check before timing
            y0 = escape_int6_gemm(x, w_e0)
            y1 = escape_int7_v2_gemm(x, w_e1, variant=1)
            y2 = escape_int7_v2_gemm(x, w_e23, variant=2)
            y3 = escape_int7_v2_gemm(x, w_e23, variant=3)
            assert torch.equal(y1, y3), f"E1 != E3 on {n}x{k} M={m}"
            assert torch.equal(y2, y3), f"E2 != E3 on {n}x{k} M={m}"
            cos = float(
                torch.nn.functional.cosine_similarity(
                    y0.float().reshape(-1), y3.float().reshape(-1), dim=0
                ).item()
            )
            assert cos >= 0.99999, f"E0 vs E3 cos={cos} on {n}x{k} M={m}"

            t_e0 = _time_cuda_op_us(
                lambda x=x, w=w_e0: escape_int6_gemm(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_e1 = _time_cuda_op_us(
                lambda x=x, w=w_e1: escape_int7_v2_gemm(x, w, variant=1),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_e2 = _time_cuda_op_us(
                lambda x=x, w=w_e23: escape_int7_v2_gemm(x, w, variant=2),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_e3 = _time_cuda_op_us(
                lambda x=x, w=w_e23: escape_int7_v2_gemm(x, w, variant=3),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_e4 = _time_cuda_op_us(
                lambda x=x, w=w_e4: escape_int7_v2_gemm(x, w, variant=3),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )

            bw_e0 = _eff_bw_gbs(w_e0.total_bytes, m, n, k, t_e0)
            bw_e1 = _eff_bw_gbs(w_e1.total_bytes, m, n, k, t_e1)
            bw_e2 = _eff_bw_gbs(w_e23.total_bytes, m, n, k, t_e2)
            bw_e3 = _eff_bw_gbs(w_e23.total_bytes, m, n, k, t_e3)
            bw_e4 = _eff_bw_gbs(w_e4.total_bytes, m, n, k, t_e4)

            results.append(
                {
                    "shape": f"{n}x{k}",
                    "label": label,
                    "m": m,
                    "e0_bpw": round(w_e0.effective_bpw(), 4),
                    "e1_bpw": round(w_e1.effective_bpw(), 4),
                    "e3_bpw": round(w_e23.effective_bpw(), 4),
                    "e4_bpw": round(w_e4.effective_bpw(), 4),
                    "delta_bpw_e3": round(w_e23.effective_bpw() - w_e0.effective_bpw(), 4),
                    "delta_bpw_e4": round(w_e4.effective_bpw() - w_e0.effective_bpw(), 4),
                    "e0_us": round(t_e0, 2),
                    "e1_us": round(t_e1, 2),
                    "e2_us": round(t_e2, 2),
                    "e3_us": round(t_e3, 2),
                    "e4_us": round(t_e4, 2),
                    "e0_bw_gbs": round(bw_e0, 2),
                    "e1_bw_gbs": round(bw_e1, 2),
                    "e2_bw_gbs": round(bw_e2, 2),
                    "e3_bw_gbs": round(bw_e3, 2),
                    "e4_bw_gbs": round(bw_e4, 2),
                    "speedup_e3_vs_e0": round(t_e0 / t_e3, 4),
                    "speedup_e4_vs_e0": round(t_e0 / t_e4, 4),
                    "speedup_e3_vs_e2": round(t_e2 / t_e3, 4),
                    "cos": round(cos, 6),
                }
            )
            print(
                f"[M1 Escape] {n}x{k} M={m:2d} | E0={t_e0:6.2f}us ({bw_e0:5.1f} GB/s) "
                f"E1={t_e1:6.2f}us E2={t_e2:6.2f}us "
                f"E3={t_e3:6.2f}us ({bw_e3:5.1f} GB/s, {t_e0 / t_e3:.3f}x) "
                f"E4={t_e4:6.2f}us ({bw_e4:5.1f} GB/s, {t_e0 / t_e4:.3f}x)"
            )
    return results


# ---------------------------------------------------------------------------
# Matrix 2: `bitmap_bf16_v2` (B0..B4)
# ---------------------------------------------------------------------------


def _sample_bf16_realistic(n_rows: int, k_cols: int, *, seed: int) -> Any:
    """Sample realistic LLM BF16 weights (Top-3 ~73%, Top-10 ~99.58%, L3<=1 ~72%)."""
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    # Normal distribution with std=0.04 matches real LLM embed_tokens / lm_head exponent entropy
    # (Top-3 ~73-75%, Top-10 ~99.55-99.65%, L3<=1 ~72-75%)
    w_f32 = (rng.standard_normal((n_rows, k_cols)) * 0.04).astype(np.float32)
    return torch.from_numpy(w_f32).to(torch.bfloat16)


def bench_matrix2_bitmap_bf16(
    device: Any, l2_flush: Any, *, warmup: int, iters: int
) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    from bitloom_kernels.bitmap_bf16_cuda import (  # noqa: PLC0415
        bitmap_bf16_v2_gemm,
        bitmap_bf16_v2_merged_gemm,
        pack_bitmap_bf16_for_gpu,
        pack_bitmap_bf16_v2_pair_for_gpu,
    )
    from bitloom_kernels.ops import bitmap_bf16_gemm  # noqa: PLC0415

    shapes = [
        (2816, 2816, "DFlash2 / Attn BF16"),
        (32768, 2816, "Embed/LMHead 32K"),
        (151936, 2560, "Qwen3.5/4 lm_head 152K"),
    ]
    batches = [1, 3, 8, 24]
    results: list[dict[str, Any]] = []

    for s_idx, (n, k, label) in enumerate(shapes):
        w_bf16 = _sample_bf16_realistic(n, k, seed=500 + s_idx)
        w_b0 = pack_bitmap_bf16_for_gpu(w_bf16.to(device), k_group=256, per_row_dict=True)
        w_dual, w_merged = pack_bitmap_bf16_v2_pair_for_gpu(
            w_bf16, k_group=256, per_row_dict=True, device=device
        )
        del w_bf16
        torch.cuda.empty_cache()

        # Measure L3<=1 single-block coverage on this weight
        l3_pb = w_dual.l3_page_bases.cpu().numpy()
        l3_loc = w_dual.l3_local_u16.cpu().numpy()
        n_blks = n * (k // 256)
        idx_arr = np.arange(n_blks + 1, dtype=np.int64)
        l3_abs = l3_pb[idx_arr // 256].astype(np.int64) + l3_loc.astype(np.int64)
        l3_cnts = np.diff(l3_abs)
        l3_le1_pct = float((l3_cnts <= 1).mean() * 100.0)

        for m in batches:
            x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            y0 = bitmap_bf16_gemm(x, w_b0)
            y1 = bitmap_bf16_v2_gemm(x, w_dual, variant=1)
            y2 = bitmap_bf16_v2_gemm(x, w_dual, variant=2)
            y3 = bitmap_bf16_v2_gemm(x, w_dual, variant=3)
            y4 = bitmap_bf16_v2_merged_gemm(x, w_merged)
            assert torch.equal(y0, y1), f"B0 != B1 on {n}x{k} M={m}"
            assert torch.equal(y0, y2), f"B0 != B2 on {n}x{k} M={m}"
            assert torch.equal(y0, y3), f"B0 != B3 on {n}x{k} M={m}"
            assert torch.equal(y0, y4), f"B0 != B4 on {n}x{k} M={m}"

            t_b0 = _time_cuda_op_us(
                lambda x=x, w=w_b0: bitmap_bf16_gemm(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_b1 = _time_cuda_op_us(
                lambda x=x, w=w_dual: bitmap_bf16_v2_gemm(x, w, variant=1),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_b2 = _time_cuda_op_us(
                lambda x=x, w=w_dual: bitmap_bf16_v2_gemm(x, w, variant=2),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_b3 = _time_cuda_op_us(
                lambda x=x, w=w_dual: bitmap_bf16_v2_gemm(x, w, variant=3),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_b4 = _time_cuda_op_us(
                lambda x=x, w=w_merged: bitmap_bf16_v2_merged_gemm(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )

            bw_b0 = _eff_bw_gbs(w_b0.total_bytes, m, n, k, t_b0)
            bw_b1 = _eff_bw_gbs(w_dual.total_bytes, m, n, k, t_b1)
            bw_b2 = _eff_bw_gbs(w_dual.total_bytes, m, n, k, t_b2)
            bw_b3 = _eff_bw_gbs(w_dual.total_bytes, m, n, k, t_b3)
            bw_b4 = _eff_bw_gbs(w_merged.total_bytes, m, n, k, t_b4)

            results.append(
                {
                    "shape": f"{n}x{k}",
                    "label": label,
                    "m": m,
                    "l3_le1_pct": round(l3_le1_pct, 2),
                    "b0_bpw": round(w_b0.effective_bpw(), 4),
                    "b2_bpw": round(w_dual.effective_bpw(), 4),
                    "b4_bpw": round(w_merged.effective_bpw(), 4),
                    "delta_bpw_b2": round(w_dual.effective_bpw() - w_b0.effective_bpw(), 4),
                    "delta_bpw_b4": round(w_merged.effective_bpw() - w_b0.effective_bpw(), 4),
                    "b0_us": round(t_b0, 2),
                    "b1_us": round(t_b1, 2),
                    "b2_us": round(t_b2, 2),
                    "b3_us": round(t_b3, 2),
                    "b4_us": round(t_b4, 2),
                    "b0_bw_gbs": round(bw_b0, 2),
                    "b1_bw_gbs": round(bw_b1, 2),
                    "b2_bw_gbs": round(bw_b2, 2),
                    "b3_bw_gbs": round(bw_b3, 2),
                    "b4_bw_gbs": round(bw_b4, 2),
                    "speedup_b2_vs_b0": round(t_b0 / t_b2, 4),
                    "speedup_b3_vs_b0": round(t_b0 / t_b3, 4),
                    "speedup_b4_vs_b0": round(t_b0 / t_b4, 4),
                    "speedup_b4_vs_b2": round(t_b2 / t_b4, 4),
                    "exact_0ulp": True,
                }
            )
            print(
                f"[M2 BF16  ] {n}x{k} M={m:2d} (L3<=1 {l3_le1_pct:.1f}%) | "
                f"B0={t_b0:7.2f}us ({bw_b0:5.1f}) B1={t_b1:7.2f}us "
                f"B2={t_b2:7.2f}us ({bw_b2:5.1f}, {t_b0 / t_b2:.3f}x) "
                f"B3={t_b3:7.2f}us ({bw_b3:5.1f}, {t_b0 / t_b3:.3f}x) "
                f"B4={t_b4:7.2f}us ({bw_b4:5.1f}, {t_b0 / t_b4:.3f}x)"
            )
        del w_b0, w_dual, w_merged
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Matrix 3: `qat_mxfp4_v2` (Q0..Q1)
# ---------------------------------------------------------------------------


def bench_matrix3_qat_mxfp4(
    device: Any, l2_flush: Any, *, warmup: int, iters: int
) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import qat_mxfp4_gemm  # noqa: PLC0415
    from bitloom_kernels.qat_mxfp4_cuda import (  # noqa: PLC0415
        pack_qat_mxfp4_for_gpu,
        pack_qat_mxfp4_v2_from_v1,
        qat_mxfp4_v2_gemm,
    )

    shapes = [
        (2816, 2816, "MoE / Dense 2.8K"),
        (4096, 4096, "8B Attn 4K"),
        (4096, 14336, "8B MLP 4Kx14K"),
        (8192, 8192, "70B Attn 8K"),
    ]
    batches = [1, 3, 8, 16]
    results: list[dict[str, Any]] = []
    rng = np.random.default_rng(777)
    top7_pool = np.array([121, 122, 123, 124, 125, 126, 127], dtype=np.uint8)

    for n, k, label in shapes:
        nibs = torch.from_numpy(rng.integers(0, 16, size=(n, k), dtype=np.uint8)).to(device)
        scales = torch.from_numpy(rng.choice(top7_pool, size=(n, k // 32))).to(device)
        w_q0 = pack_qat_mxfp4_for_gpu(nibs, scales)
        w_q1 = pack_qat_mxfp4_v2_from_v1(w_q0, device=device)
        del nibs, scales
        assert w_q1.num_scale_escapes == 0

        for m in batches:
            x = (torch.randn(m, k, dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            y0 = qat_mxfp4_gemm(x, w_q0)
            y1 = qat_mxfp4_v2_gemm(x, w_q1)
            assert torch.equal(y0, y1), f"Q0 != Q1 bitwise on {n}x{k} M={m}"

            t_q0 = _time_cuda_op_us(
                lambda x=x, w=w_q0: qat_mxfp4_gemm(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_q1 = _time_cuda_op_us(
                lambda x=x, w=w_q1: qat_mxfp4_v2_gemm(x, w),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            bw_q0 = _eff_bw_gbs(w_q0.total_bytes, m, n, k, t_q0)
            bw_q1 = _eff_bw_gbs(w_q1.total_bytes, m, n, k, t_q1)

            results.append(
                {
                    "shape": f"{n}x{k}",
                    "label": label,
                    "m": m,
                    "q0_bpw": round(w_q0.effective_bpw(), 4),
                    "q1_bpw": round(w_q1.effective_bpw(), 4),
                    "delta_bpw": round(w_q1.effective_bpw() - w_q0.effective_bpw(), 4),
                    "q0_us": round(t_q0, 2),
                    "q1_us": round(t_q1, 2),
                    "q0_bw_gbs": round(bw_q0, 2),
                    "q1_bw_gbs": round(bw_q1, 2),
                    "speedup_q1_vs_q0": round(t_q0 / t_q1, 4),
                    "exact_0ulp": True,
                }
            )
            print(
                f"[M3 MXFP4 ] {n}x{k} M={m:2d} | Q0={t_q0:6.2f}us ({bw_q0:5.1f} GB/s) "
                f"Q1={t_q1:6.2f}us ({bw_q1:5.1f} GB/s, {t_q0 / t_q1:.3f}x) 0-mismatch"
            )
        del w_q0, w_q1
        torch.cuda.empty_cache()
    return results


def _print_ptxas_audit(audit: dict[str, Any]) -> None:
    for ext, arch_map in audit["results"].items():
        for arch, st in arch_map.items():
            mt1_str = (
                f", sm120_mt1={st['sm120_mt1_max_regs']}"
                if st["sm120_mt1_max_regs"] is not None
                else ""
            )
            status = "PASS" if st["passed"] else "FAIL"
            print(
                f"  [ptxas {status}] {ext:20s} {arch:6s}: "
                f"entries={st['num_entries']:2d} helpers={st['num_helpers']:2d} "
                f"(uniq={st['num_unique_helpers']:d}), "
                f"regs={st['min_regs']:3d}..{st['max_regs']:3d} "
                f"({st['est_min_ctas_per_sm_128']} CTA/SM, {st['est_min_occupancy_pct']}%)"
                f"{mt1_str}, smem={st['max_static_smem_bytes']}B, "
                f"stack/spill={st['stack_bytes']}B/{st['spill_stores']}B/{st['spill_loads']}B"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Format v2 CUDA A/B Benchmark & 5-SM ptxas Audit")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument(
        "--moe-audit", action="store_true", help="CPU-only 5-SM 4-TU MoE ptxas gate"
    )
    parser.add_argument("--archs", type=str, default=",".join(DEFAULT_5SM_ARCHS))
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]

    if args.moe_audit:
        print(f"=== Running 5-SM 4-TU MoE/v2 ptxas Audit ({', '.join(archs)}) ===")
        audit = run_ptxas_audit(archs, moe_only=True, fail_on_error=False)
        _print_ptxas_audit(audit)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        if not audit["passed"]:
            raise SystemExit(f"ptxas audit FAILED: {'; '.join(audit['failures'])}")
        return

    import torch  # noqa: PLC0415

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(
        f"GPU 0: {gpu_name} (SM{cc[0]}{cc[1]}), "
        f"torch {torch.__version__}, CUDA {torch.version.cuda}"
    )

    # 64 MiB L2 flush buffer
    l2_flush = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=device)

    payload: dict[str, Any] = {
        "date": "2026-12-14",
        "gpu_name": gpu_name,
        "sm": f"sm_{cc[0]}{cc[1]}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }

    if not args.skip_audit:
        print(f"\n=== Running 5-SM ptxas Audit ({', '.join(archs)}) ===")
        payload["ptxas_audit"] = run_ptxas_audit(archs, moe_only=False, include_legacy=True)
        _print_ptxas_audit(payload["ptxas_audit"])

    print("\n=== Matrix 1: escape_int7_v2 (E0..E4) ===")
    payload["matrix1_escape_int7_v2"] = bench_matrix1_escape(
        device, l2_flush, warmup=args.warmup, iters=args.iters
    )

    print("\n=== Matrix 2: bitmap_bf16_v2 (B0..B4) ===")
    payload["matrix2_bitmap_bf16_v2"] = bench_matrix2_bitmap_bf16(
        device, l2_flush, warmup=args.warmup, iters=args.iters
    )

    print("\n=== Matrix 3: qat_mxfp4_v2 (Q0..Q1) ===")
    payload["matrix3_qat_mxfp4_v2"] = bench_matrix3_qat_mxfp4(
        device, l2_flush, warmup=args.warmup, iters=args.iters
    )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
