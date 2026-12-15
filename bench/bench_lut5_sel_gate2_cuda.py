#!/usr/bin/env python3
"""Gate 2 5-SM `ptxas` Audit & SM86 Head-to-Head Microbenchmark for Selectable E4M3 LUT5.

Evaluates standalone pre-swizzled `lut5_sel` CUDA microkernels (`packages/kernels/csrc/lut5_sel/`)
against post-Route-A `escape_int7_v2` and `cuBLAS BF16`:
  1. 5-SM `ptxas -v` register, stack-frame, and spill audit (`sm_80..sm_120`).
  2. Codebook acquisition A/B benchmark (SMEM `LDS.128` vs `__ldg` L1 cache).
  3. L2-flushed median-of-50 SM86 head-to-head Dense & Grouped MoE microbenchmarks
     (including `W13` / `linear_attn.out_proj` SINQ elimination and zero `K=704` pad waste).
  4. Automated Gate 2 GO / NO-GO verdict.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import statistics
import subprocess
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _src = str(REPO_ROOT / "packages" / _pkg / "src")
    if _src not in sys.path and Path(_src).is_dir():
        sys.path.insert(0, _src)

DEFAULT_5SM_ARCHS: tuple[str, ...] = ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120")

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


def parse_ptxas_stderr(stderr_text: str) -> list[dict[str, Any]]:
    """Parse `nvcc --ptxas-options=-v` stderr into entry and `__noinline__` helper records."""
    records: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    last_arch = ""
    last_entry: str | None = None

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
                last_arch = arch
                last_entry = sym
            records.append(cur)
            continue
        m_fp = _RE_FUNC_PROPS.search(line)
        if m_fp:
            sym = m_fp.group(1)
            if cur is None or cur["symbol"] != sym:
                cur = {
                    "kind": "helper",
                    "symbol": sym,
                    "arch": last_arch,
                    "caller": last_entry,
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


def estimate_register_occupancy(
    regs: int, *, arch: str = "sm_86", threads_per_block: int = 128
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


def _is_moe_mt12_symbol(sym: str) -> bool:
    return "lut5_sel_moe_grouped_tc_kernel" in sym and ("ELi1ELi5" in sym or "ELi2ELi5" in sym)


def evaluate_lut5_ptxas_records(
    records: list[dict[str, Any]],
    *,
    arch: str,
    sm120_moe_reg_limit: int = 104,
) -> dict[str, Any]:
    """Evaluate `ptxas -v` records for `lut5_sel_cuda.cu` on one SM target."""
    entries = [r for r in records if r["kind"] == "entry"]
    helpers = [r for r in records if r["kind"] == "helper"]
    all_checked = [*entries, *helpers]

    tot_stack = sum(r["stack_bytes"] for r in all_checked)
    tot_spill_st = sum(r["spill_stores"] for r in all_checked)
    tot_spill_ld = sum(r["spill_loads"] for r in all_checked)

    min_regs = min((r["registers"] for r in entries), default=0)
    max_regs = max((r["registers"] for r in entries), default=0)
    max_helper_regs = max((r["registers"] for r in helpers), default=0)
    max_smem = max((r["smem_bytes"] for r in all_checked), default=0)

    moe_mt12 = [r for r in entries if _is_moe_mt12_symbol(r["symbol"])]
    moe_mt12_smem = [r for r in moe_mt12 if "Lb1EE" in r["symbol"]]
    moe_mt12_max = max((r["registers"] for r in moe_mt12), default=0)
    moe_mt12_smem_max = max((r["registers"] for r in moe_mt12_smem), default=0)
    moe_ctas, moe_occ = estimate_register_occupancy(moe_mt12_max, arch=arch, threads_per_block=128)
    moe_smem_ctas, moe_smem_occ = estimate_register_occupancy(
        moe_mt12_smem_max, arch=arch, threads_per_block=128
    )

    failures: list[str] = []
    if not entries:
        failures.append("zero entry kernels compiled")
    for r in all_checked:
        if r["stack_bytes"] > 0 or r["spill_stores"] > 0 or r["spill_loads"] > 0:
            failures.append(
                f"{r['kind']} {r['symbol']} stack={r['stack_bytes']}B "
                f"spill={r['spill_stores']}B/{r['spill_loads']}B"
            )
    if arch == "sm_120" and moe_mt12_max > sm120_moe_reg_limit:
        failures.append(f"sm_120 MoE MT1/MT2 max regs={moe_mt12_max} > {sm120_moe_reg_limit}")

    return {
        "arch": arch,
        "num_entries": len(entries),
        "num_helpers": len(helpers),
        "min_regs": min_regs,
        "max_regs": max_regs,
        "max_helper_regs": max_helper_regs,
        "max_static_smem_bytes": max_smem,
        "moe_mt12_count": len(moe_mt12),
        "moe_mt12_max_regs": moe_mt12_max,
        "moe_mt12_smem_max_regs": moe_mt12_smem_max,
        "moe_mt12_ctas_per_sm": moe_ctas,
        "moe_mt12_occupancy_pct": moe_occ,
        "moe_mt12_smem_ctas_per_sm": moe_smem_ctas,
        "moe_mt12_smem_occupancy_pct": moe_smem_occ,
        "stack_bytes": tot_stack,
        "spill_stores": tot_spill_st,
        "spill_loads": tot_spill_ld,
        "zero_spill": (tot_stack == 0 and tot_spill_st == 0 and tot_spill_ld == 0),
        "passed": len(failures) == 0,
        "failures": failures,
    }


def run_5sm_ptxas_audit(
    archs: list[str] | None = None,
    *,
    fail_on_error: bool = True,
) -> dict[str, Any]:
    """Compile `lut5_sel_cuda.cu` across all 5 SMs with `ptxas -v` and verify 0B spill/stack."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.jit import (  # noqa: PLC0415
        collect_cuda_include_paths,
        detect_nvidia_cuda_home,
    )
    from torch.utils.cpp_extension import include_paths  # noqa: PLC0415

    eff_archs = list(archs) if archs else list(DEFAULT_5SM_ARCHS)
    cuda_home = detect_nvidia_cuda_home(torch.version.cuda)
    if cuda_home is None or not (cuda_home / "bin" / "nvcc").is_file():
        raise RuntimeError("Could not locate CUDA 12.8+/13.x nvcc for 5-SM ptxas audit")
    nvcc = str(cuda_home / "bin" / "nvcc")

    nvcc_ver_out = subprocess.check_output([nvcc, "--version"], text=True)
    m_ver = re.search(r"release\s+([\d.]+)", nvcc_ver_out)
    cuda_release = m_ver.group(1) if m_ver else str(torch.version.cuda)

    inc_flags = [f"-I{p}" for p in include_paths(device_type="cuda")]
    inc_flags.extend(f"-I{p}" for p in collect_cuda_include_paths(cuda_home))
    py_inc = sysconfig.get_path("include")
    if py_inc:
        inc_flags.append(f"-I{py_inc}")

    cu_path = (
        REPO_ROOT / "packages" / "kernels" / "csrc" / "lut5_sel" / "lut5_sel_cuda.cu"
    ).resolve()
    audit: dict[str, Any] = {
        "nvcc_release": cuda_release,
        "archs": eff_archs,
        "results": {},
        "passed": True,
        "failures": [],
    }

    with tempfile.TemporaryDirectory() as tmpdir:

        def _compile_one(arch: str) -> tuple[str, dict[str, Any]]:
            out_cubin = str(Path(tmpdir) / f"lut5_sel_{arch}.cubin")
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
                raise RuntimeError(f"nvcc failed for lut5_sel ({arch}):\n{proc.stderr[-2000:]}")
            recs = parse_ptxas_stderr(proc.stderr)
            return arch, evaluate_lut5_ptxas_records(recs, arch=arch)

        with ThreadPoolExecutor(max_workers=min(5, os.cpu_count() or 4)) as pool:
            for arch, res in pool.map(_compile_one, eff_archs):
                audit["results"][arch] = res
                if not res["passed"]:
                    audit["passed"] = False
                    for msg in res["failures"]:
                        audit["failures"].append(f"{arch}: {msg}")

    if fail_on_error and not audit["passed"]:
        raise RuntimeError(f"5-SM ptxas audit FAILED: {'; '.join(audit['failures'])}")
    return audit


# ---------------------------------------------------------------------------
# L2-Flushed SM86 Head-to-Head Microbenchmarks
# ---------------------------------------------------------------------------


def _time_cuda_op_us(
    fn: Any,
    *,
    warmup: int = 15,
    iters: int = 50,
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


def _query_gpu_telemetry(device_idx: int = 0) -> dict[str, Any]:
    """Query sanitized compute capability and live clocks without consumer branding."""
    import torch  # noqa: PLC0415

    major, minor = torch.cuda.get_device_capability(device_idx)
    props = torch.cuda.get_device_properties(device_idx)
    sm_label = f"SM{major}{minor}"
    info: dict[str, Any] = {
        "arch": sm_label,
        "sm_count": int(props.multi_processor_count),
        "total_vram_gib": round(props.total_memory / float(1024**3), 2),
        "peak_bw_gbs": 760.0 if sm_label == "SM86" else 0.0,
        "gr_clock_mhz": None,
        "mem_clock_mhz": None,
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_idx}",
                "--query-gpu=clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        if len(parts) == 2:
            info["gr_clock_mhz"] = int(parts[0])
            info["mem_clock_mhz"] = int(parts[1])
    except Exception:
        pass
    return info


def _sample_escape_matrix_realistic(
    n_rows: int,
    k_cols: int,
    *,
    p4: float = 0.25,
    p5: float = 0.45,
    er: float = 0.18,
    seed: int = 7,
) -> np.ndarray:
    """Sample realistic `escape_int7_v2` Gold integer distribution (p4=25%, p5=45%, er=18%)."""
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
        sub_q = q_blk[b_idx]
        sub_q[sub_mask] = rng.choice(pool, size=n_tot)
        if force_hi is not None:
            active_rows = np.flatnonzero(sub_mask.any(axis=1))
            if active_rows.size > 0:
                first_col = sub_mask[active_rows].argmax(axis=1)
                sub_q[active_rows, first_col] = rng.choice(force_hi, size=active_rows.size)
        q_blk[b_idx] = sub_q

    return q_blk.reshape(n_rows, pad_cols)[:, :k_cols].copy()


def _make_moe_route(
    p_pairs: int,
    num_experts: int,
    *,
    skewed: bool,
    seed: int,
    device: Any,
) -> tuple[Any, Any, int]:
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    m_in = max(1, p_pairs // 8)
    tok = (torch.arange(p_pairs, dtype=torch.int32, device=device) // 8).clamp_max(m_in - 1)
    if not skewed:
        slots = torch.from_numpy(rng.integers(0, num_experts, size=(p_pairs,), dtype=np.int32)).to(
            device
        )
    else:
        ranks = np.arange(1, num_experts + 1, dtype=np.float64)
        probs = 1.0 / (ranks**1.05)
        probs /= probs.sum()
        slots = torch.from_numpy(
            rng.choice(num_experts, size=(p_pairs,), p=probs).astype(np.int32)
        ).to(device)
    return slots, tok, m_in


def run_dense_benchmarks(
    device: Any,
    l2_flush: Any,
    *,
    warmup: int = 15,
    iters: int = 50,
    peak_bw_gbs: float = 760.0,
) -> list[dict[str, Any]]:
    """Run SM86 Dense head-to-head benchmarks (`lut5_sel` vs `escape_int7_v2` vs `cuBLAS BF16`)."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_gemm,
        pack_escape_int7_v2_for_gpu,
    )
    from bitloom_kernels.lut5_sel import lut5_sel_gemm, pack_lut5_sel_weight  # noqa: PLC0415

    specs = [
        ("mlp.down_proj", 2560, 9216, False, (1, 8, 24, 128, 256)),
        ("mlp.gate_proj", 9216, 2560, False, (1, 8, 24, 128, 256)),
        ("linear_attn.out_proj", 2560, 4096, True, (1, 8, 24, 128)),
        ("dense_8192x4096", 8192, 4096, False, (1, 8, 24, 128, 256)),
    ]

    rows: list[dict[str, Any]] = []
    for idx, (label, n_out, k_in, use_sinq_esc, batches) in enumerate(specs):
        rng = np.random.default_rng(100 + idx)
        mag = rng.integers(0, 16, size=(n_out, k_in), dtype=np.uint8)
        sgn = rng.integers(0, 2, size=(n_out, k_in), dtype=np.uint8)
        sel = rng.integers(0, 16, size=(n_out, k_in // 32), dtype=np.uint8)
        rs_np = rng.uniform(0.01, 0.2, size=(n_out,)).astype(np.float32)
        w_l5 = pack_lut5_sel_weight(mag, sgn, sel, rs_np, group_size=32, device=device)

        q_esc = _sample_escape_matrix_realistic(n_out, k_in, seed=100 + idx)
        is_t = torch.ones((k_in,), dtype=torch.bfloat16, device=device) if use_sinq_esc else None
        w_e7 = pack_escape_int7_v2_for_gpu(q_esc, rs_np, input_scale=is_t, device=device)
        w_bf16 = torch.randn((n_out, k_in), dtype=torch.bfloat16, device=device)

        for m_val in batches:
            x = torch.randn((m_val, k_in), dtype=torch.bfloat16, device=device)
            t_smem = _time_cuda_op_us(
                functools.partial(lut5_sel_gemm, x, w_l5, lut_mode=0),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_ldg = _time_cuda_op_us(
                functools.partial(lut5_sel_gemm, x, w_l5, lut_mode=1),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_e7 = _time_cuda_op_us(
                functools.partial(escape_int7_v2_gemm, x, w_e7),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            t_cub = _time_cuda_op_us(
                functools.partial(F.linear, x, w_bf16),
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush,
            )
            io_bytes = w_l5.nbytes + (m_val * k_in + m_val * n_out) * 2
            bw_gbs = (io_bytes / (t_smem * 1e-6)) / 1e9
            rows.append(
                {
                    "label": label,
                    "N": n_out,
                    "K": k_in,
                    "M": m_val,
                    "esc_has_sinq": use_sinq_esc,
                    "lut5_bytes": w_l5.nbytes,
                    "lut5_bpw": round(w_l5.bpw, 4),
                    "lut5_smem_us": round(t_smem, 2),
                    "lut5_ldg_us": round(t_ldg, 2),
                    "esc7_v2_us": round(t_e7, 2),
                    "cublas_bf16_us": round(t_cub, 2),
                    "speedup_vs_esc7": round(t_e7 / t_smem, 3),
                    "speedup_vs_cublas": round(t_cub / t_smem, 3),
                    "eff_bw_gbs": round(bw_gbs, 1),
                    "eff_bw_pct": round((bw_gbs / peak_bw_gbs) * 100.0, 1)
                    if peak_bw_gbs > 0
                    else 0.0,
                }
            )
        del w_l5, w_e7, w_bf16
        torch.cuda.empty_cache()
    return rows


def run_moe_benchmarks(
    device: Any,
    l2_flush: Any,
    *,
    warmup: int = 12,
    iters: int = 50,
    peak_bw_gbs: float = 760.0,
) -> list[dict[str, Any]]:
    """Run SM86 Grouped MoE head-to-head benchmarks (`lut5_sel` vs Route-A `escape_int7_v2`)."""
    import torch  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import (  # noqa: PLC0415
        escape_int7_v2_moe_gemm,
        pack_escape_int7_v2_moe_for_gpu,
    )
    from bitloom_kernels.lut5_sel import (  # noqa: PLC0415
        lut5_sel_moe_build_groups,
        lut5_sel_moe_gemm,
        pack_lut5_sel_moe_weights,
    )

    configs = [
        ("Gemma4-26B E=124", 124, 1408, 2816, 2816, 704),
        ("Gemma4-26B EP=2 E=62", 62, 1408, 2816, 2816, 704),
        ("Qwen4 E=128", 128, 1024, 2048, 2048, 512),
    ]
    p_values = (24, 96, 192, 384, 768)
    rows: list[dict[str, Any]] = []

    for c_idx, (cfg_name, num_e, n13, k13, n2, k2) in enumerate(configs):
        rng = np.random.default_rng(200 + c_idx)
        w13_l5 = pack_lut5_sel_moe_weights(
            rng.integers(0, 16, size=(num_e, n13, k13), dtype=np.uint8),
            rng.integers(0, 2, size=(num_e, n13, k13), dtype=np.uint8),
            rng.integers(0, 16, size=(num_e, n13, k13 // 64), dtype=np.uint8),
            rng.uniform(0.01, 0.2, size=(num_e, n13)).astype(np.float32),
            group_size=64,
            device=device,
        )
        w2_l5 = pack_lut5_sel_moe_weights(
            rng.integers(0, 16, size=(num_e, n2, k2), dtype=np.uint8),
            rng.integers(0, 2, size=(num_e, n2, k2), dtype=np.uint8),
            rng.integers(0, 16, size=(num_e, n2, k2 // 64), dtype=np.uint8),
            rng.uniform(0.01, 0.2, size=(num_e, n2)).astype(np.float32),
            group_size=64,
            device=device,
        )

        # Post-Route-A escape_int7_v2: W13 requires SINQ input_scale_2d, W2 unscaled.
        q13_one = _sample_escape_matrix_realistic(n13, k13, seed=200 + c_idx)
        q13 = np.broadcast_to(q13_one, (num_e, n13, k13)).copy()
        rs13 = rng.uniform(0.01, 0.2, size=(num_e, n13)).astype(np.float32)
        is13 = np.ones((num_e, k13), dtype=np.float32)
        mp13, esc13, pb13, loc13, rsc13, isc13 = pack_escape_int7_v2_moe_for_gpu(
            q13, rs13, input_scale_2d=is13, device=device
        )

        q2_one = _sample_escape_matrix_realistic(n2, k2, seed=300 + c_idx)
        q2 = np.broadcast_to(q2_one, (num_e, n2, k2)).copy()
        rs2 = rng.uniform(0.01, 0.2, size=(num_e, n2)).astype(np.float32)
        mp2, esc2, pb2, loc2, rsc2, _ = pack_escape_int7_v2_moe_for_gpu(
            q2, rs2, input_scale_2d=None, device=device
        )

        w13_bytes_per_e = w13_l5.nbytes / float(num_e)
        w2_bytes_per_e = w2_l5.nbytes / float(num_e)

        for skewed in (False, True):
            route_kind = "zipf" if skewed else "uniform"
            for p_val in p_values:
                slots, tok13, m_in = _make_moe_route(
                    p_val, num_e, skewed=skewed, seed=400 + p_val, device=device
                )
                uniq_e = int(torch.unique(slots).numel())
                x13 = torch.randn((m_in, k13), dtype=torch.bfloat16, device=device)
                x2 = torch.randn((p_val, k2), dtype=torch.bfloat16, device=device)
                tok2 = torch.arange(p_val, dtype=torch.int32, device=device)

                pg13 = lut5_sel_moe_build_groups(slots, num_e, m_in, token_indices=tok13)
                pg2 = lut5_sel_moe_build_groups(slots, num_e, p_val, token_indices=tok2)

                t13_l5 = _time_cuda_op_us(
                    functools.partial(
                        lut5_sel_moe_gemm,
                        x13,
                        slots,
                        w13_l5,
                        token_indices=tok13,
                        prebuilt_groups=pg13,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t2_l5 = _time_cuda_op_us(
                    functools.partial(
                        lut5_sel_moe_gemm,
                        x2,
                        slots,
                        w2_l5,
                        token_indices=tok2,
                        prebuilt_groups=pg2,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t13_e7 = _time_cuda_op_us(
                    functools.partial(
                        escape_int7_v2_moe_gemm,
                        x13,
                        slots,
                        mp13,
                        esc13,
                        pb13,
                        loc13,
                        rsc13,
                        input_scale=isc13,
                        token_indices=tok13,
                        prebuilt_groups=pg13,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )
                t2_e7 = _time_cuda_op_us(
                    functools.partial(
                        escape_int7_v2_moe_gemm,
                        x2,
                        slots,
                        mp2,
                        esc2,
                        pb2,
                        loc2,
                        rsc2,
                        input_scale=None,
                        token_indices=tok2,
                        prebuilt_groups=pg2,
                        skip_invalid_zero=True,
                    ),
                    warmup=warmup,
                    iters=iters,
                    l2_flush_buf=l2_flush,
                )

                tot_l5 = t13_l5 + t2_l5
                tot_e7 = t13_e7 + t2_e7
                # Minimum unique-expert DRAM traffic for W13 + W2 (weights + activations + outputs)
                io_tot = (
                    uniq_e * (w13_bytes_per_e + w2_bytes_per_e)
                    + (m_in * k13 + p_val * n13 + p_val * k2 + p_val * n2) * 2
                )
                bw_tot = (io_tot / (tot_l5 * 1e-6)) / 1e9
                rows.append(
                    {
                        "config": cfg_name,
                        "E": num_e,
                        "route": route_kind,
                        "P": p_val,
                        "uniq_experts": uniq_e,
                        "w13_lut5_us": round(t13_l5, 2),
                        "w13_esc7_us": round(t13_e7, 2),
                        "w13_speedup": round(t13_e7 / t13_l5, 3),
                        "w2_lut5_us": round(t2_l5, 2),
                        "w2_esc7_us": round(t2_e7, 2),
                        "w2_speedup": round(t2_e7 / t2_l5, 3),
                        "tot_lut5_us": round(tot_l5, 2),
                        "tot_esc7_us": round(tot_e7, 2),
                        "tot_speedup": round(tot_e7 / tot_l5, 3),
                        "eff_bw_gbs": round(bw_tot, 1),
                        "eff_bw_pct": round((bw_tot / peak_bw_gbs) * 100.0, 1)
                        if peak_bw_gbs > 0
                        else 0.0,
                    }
                )
        del w13_l5, w2_l5, mp13, esc13, pb13, loc13, rsc13, isc13, mp2, esc2, pb2, loc2, rsc2
        torch.cuda.empty_cache()
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate 2 5-SM ptxas Audit & SM86 Head-to-Head Benchmark for Selectable E4M3 LUT5"
    )
    parser.add_argument("--ptxas-audit", action="store_true", help="Run 5-SM ptxas -v audit.")
    parser.add_argument("--bench", action="store_true", help="Run SM86 Dense & MoE benchmarks.")
    parser.add_argument(
        "--iters", type=int, default=50, help="Timed iterations per op (default: 50)."
    )
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations (default: 15).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if not args.ptxas_audit and not args.bench:
        args.ptxas_audit = True
        args.bench = True

    report: dict[str, Any] = {}

    if args.ptxas_audit:
        audit = run_5sm_ptxas_audit(fail_on_error=True)
        report["ptxas_5sm"] = audit
        print(f"=== 5-SM ptxas -v Audit (CUDA {audit['nvcc_release']}) ===")
        for arch in audit["archs"]:
            r = audit["results"][arch]
            print(
                f"  {arch:6s}: entries={r['num_entries']:3d} helpers={r['num_helpers']:2d} "
                f"regs=[{r['min_regs']:2d}..{r['max_regs']:3d}] "
                f"MoE_MT12={r['moe_mt12_smem_max_regs']:2d}({r['moe_mt12_max_regs']:2d}) "
                f"({r['moe_mt12_ctas_per_sm']} CTA/SM, {r['moe_mt12_occupancy_pct']:4.1f}%) "
                f"stack={r['stack_bytes']}B spill={r['spill_stores']}/{r['spill_loads']}B "
                f"[{'PASS' if r['passed'] else 'FAIL'}]"
            )

    if args.bench:
        import torch  # noqa: PLC0415

        dev = torch.device("cuda:0")
        tel = _query_gpu_telemetry(0)
        report["gpu"] = tel
        l2_flush = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=dev)  # 64 MiB

        dense_rows = run_dense_benchmarks(
            dev,
            l2_flush,
            warmup=args.warmup,
            iters=args.iters,
            peak_bw_gbs=float(tel["peak_bw_gbs"] or 760.0),
        )
        moe_rows = run_moe_benchmarks(
            dev,
            l2_flush,
            warmup=max(10, args.warmup - 3),
            iters=args.iters,
            peak_bw_gbs=float(tel["peak_bw_gbs"] or 760.0),
        )
        report["dense"] = dense_rows
        report["moe"] = moe_rows

        print(f"\n=== Dense Head-to-Head ({tel['arch']}, L2-flushed median of {args.iters}) ===")
        for r in dense_rows:
            print(
                f"  {r['label']:22s} M={r['M']:3d}: "
                f"LUT5={r['lut5_smem_us']:6.1f}us (ldg={r['lut5_ldg_us']:6.1f}) "
                f"vs Esc7v2={r['esc7_v2_us']:6.1f}us ({r['speedup_vs_esc7']:4.2f}x) | "
                f"cuBLAS={r['cublas_bf16_us']:6.1f}us ({r['speedup_vs_cublas']:4.2f}x) | "
                f"BW={r['eff_bw_gbs']:5.1f} GB/s ({r['eff_bw_pct']:4.1f}%)"
            )

        print(
            f"\n=== Grouped MoE Head-to-Head ({tel['arch']}, L2-flushed median of {args.iters}) ==="
        )
        for r in moe_rows:
            print(
                f"  {r['config']:20s} {r['route']:7s} P={r['P']:3d} (U={r['uniq_experts']:3d}): "
                f"W13={r['w13_lut5_us']:5.1f}/{r['w13_esc7_us']:5.1f} ({r['w13_speedup']:4.2f}x) | "
                f"W2={r['w2_lut5_us']:5.1f}/{r['w2_esc7_us']:5.1f} ({r['w2_speedup']:4.2f}x) | "
                f"TOT={r['tot_lut5_us']:6.1f}/{r['tot_esc7_us']:6.1f} ({r['tot_speedup']:4.2f}x) | "
                f"BW={r['eff_bw_gbs']:5.1f} GB/s ({r['eff_bw_pct']:4.1f}%)"
            )

        dense_min_sp = min(r["speedup_vs_esc7"] for r in dense_rows)
        dense_geo_sp = float(np.exp(np.mean(np.log([r["speedup_vs_esc7"] for r in dense_rows]))))
        gemma_moe = [r for r in moe_rows if r["config"].startswith("Gemma4-26B")]
        gemma_min_sp = min(r["tot_speedup"] for r in gemma_moe)
        gemma_geo_sp = float(np.exp(np.mean(np.log([r["tot_speedup"] for r in gemma_moe]))))

        ptxas_ok = bool(report.get("ptxas_5sm", {}).get("passed", True))
        verdict_go = ptxas_ok and (dense_geo_sp >= 1.20) and (gemma_geo_sp >= 1.25)
        report["summary"] = {
            "dense_geomean_speedup_vs_esc7": round(dense_geo_sp, 3),
            "dense_min_speedup_vs_esc7": round(dense_min_sp, 3),
            "gemma4_moe_geomean_speedup_vs_esc7": round(gemma_geo_sp, 3),
            "gemma4_moe_min_speedup_vs_esc7": round(gemma_min_sp, 3),
            "ptxas_5sm_passed": ptxas_ok,
            "gate2_verdict": "GO" if verdict_go else "NO-GO",
        }
        print(
            f"\n=== Gate 2 Verdict: {report['summary']['gate2_verdict']} ===\n"
            f"  Dense vs Esc7v2:      geomean={dense_geo_sp:.3f}x, "
            f"min={dense_min_sp:.3f}x (target >= 1.20x)\n"
            f"  Gemma4 MoE vs Esc7v2: geomean={gemma_geo_sp:.3f}x, "
            f"min={gemma_min_sp:.3f}x (target >= 1.25x)"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON results to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
