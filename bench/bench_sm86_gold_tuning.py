#!/usr/bin/env python3
"""Microbenchmark suite for P4-1 (W040): BitLoom Gold SM86 (RTX 3080) kernel tuning.

Measures latency (us), effective HBM bandwidth (GB/s and % of 760 GB/s peak), and 30-layer
Gemma 4 26B-A4B MoE projected step latency (ms) across:
  1. Gemma 4 26B-A4B MoE `TP=2` (E_b=124, E_s=4, w13=[704,2816], w2=[2816,352]) and
     `EP=2` (E_b=62, E_s=2, w13=[1408,2816], w2=[2816,704]) at M = 1, 3, 12, 24 (top_k=8),
     strictly aligned with `benchmarks/data/gemma4-moe-microbench.json` `(uniq_b, uniq_s)`.
  2. Dense `esc6` (`logical_bits=7, escape_value_bits=6, t=0.18` + fused `input_scale`) vs
     `esc8` and `cuBLAS BF16` on `4096x4096`, `2816x2816`, and `2816x1056` across
     M = 1, 3, 8, 12, 24, 64.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: E402
from bitloom_kernels.escape_int6 import (  # noqa: E402
    _pack_codes_6bit_torch,
    _unpack_codes_6bit_torch,
    pack_escape_int6_for_gpu,
)
from bitloom_kernels.ops import (  # noqa: E402
    bf16_indexed_moe_gemm,
    ensure_escape_int6_ops_registered,
    escape_int6_esc6_moe_gemm,
    escape_int6_gemm,
)

PEAK_BW_GBS = 760.0
ESC6_GOLD_BPW = 5.09

MOE_CASES: dict[str, dict[str, Any]] = {
    "TP=2": {
        "e_b": 124,
        "e_s": 4,
        "n_w13": 704,
        "k_w13": 2816,
        "n_w2": 2816,
        "k_w2": 352,
        "top_k": 8,
        "local_fraction": 1.0,
        "batches": [
            {"M": 1, "P": 8, "uniq_b": 7, "uniq_s": 1, "hits_b": 7, "hits_s": 1},
            {"M": 3, "P": 24, "uniq_b": 21, "uniq_s": 0, "hits_b": 24, "hits_s": 0},
            {"M": 12, "P": 96, "uniq_b": 66, "uniq_s": 1, "hits_b": 94, "hits_s": 2},
            {"M": 24, "P": 192, "uniq_b": 92, "uniq_s": 3, "hits_b": 184, "hits_s": 8},
        ],
    },
    "EP=2": {
        "e_b": 62,
        "e_s": 2,
        "n_w13": 1408,
        "k_w13": 2816,
        "n_w2": 2816,
        "k_w2": 704,
        "top_k": 8,
        "local_fraction": 0.5,
        "batches": [
            {"M": 1, "P": 8, "uniq_b": 2, "uniq_s": 0, "hits_b": 4, "hits_s": 0},
            {"M": 3, "P": 24, "uniq_b": 9, "uniq_s": 0, "hits_b": 12, "hits_s": 0},
            {"M": 12, "P": 96, "uniq_b": 34, "uniq_s": 1, "hits_b": 47, "hits_s": 2},
            {"M": 24, "P": 192, "uniq_b": 39, "uniq_s": 2, "hits_b": 91, "hits_s": 6},
        ],
    },
}

DENSE_SHAPES: list[tuple[int, int, str]] = [
    (14336, 4096, "8B MLP gate/up (14336x4096)"),
    (4096, 4096, "8B attn proj (4096x4096)"),
    (2816, 2816, "Gemma4-26B attn o_proj (2816x2816)"),
    (2816, 1056, "Gemma4-26B shared MLP down_proj (2816x1056)"),
]
DENSE_BATCHES: list[int] = [1, 3, 8, 12, 24, 64]


def make_esc6_quantized_weight(
    n_rows: int,
    k_cols: int,
    *,
    escape_rate: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    normal = torch.randint(-7, 8, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8)
    lut = torch.tensor(ESCAPE_INT7_LUT6, device=device, dtype=torch.int8)
    esc_idx = torch.randint(0, int(lut.numel()), (n_rows, k_cols), generator=gen, device=device)
    esc_vals = lut[esc_idx]
    if escape_rate <= 0.0:
        q = normal
    elif escape_rate >= 1.0:
        q = esc_vals
    else:
        mask = torch.rand((n_rows, k_cols), generator=gen, device=device) < escape_rate
        q = torch.where(mask, esc_vals, normal)
    scales = (
        torch.rand((n_rows,), generator=gen, device=device, dtype=torch.float32) * 0.04 + 0.01
    ).contiguous()
    return q, scales


def make_esc8_quantized_weight(
    n_rows: int,
    k_cols: int,
    *,
    escape_rate: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    normal = torch.randint(-7, 8, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8)
    mag = torch.randint(8, 64, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8)
    sign = torch.where(
        torch.randint(0, 2, (n_rows, k_cols), generator=gen, device=device, dtype=torch.int8) == 0,
        torch.tensor(-1, device=device, dtype=torch.int8),
        torch.tensor(1, device=device, dtype=torch.int8),
    )
    esc_vals = (mag * sign).to(torch.int8)
    mask = torch.rand((n_rows, k_cols), generator=gen, device=device) < escape_rate
    q = torch.where(mask, esc_vals, normal)
    scales = (
        torch.rand((n_rows,), generator=gen, device=device, dtype=torch.float32) * 0.04 + 0.01
    ).contiguous()
    return q, scales


def pack_moe_esc6_bank(
    e_b: int,
    n_rows: int,
    k_cols: int,
    *,
    escape_rate: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mps: list[torch.Tensor] = []
    codes_all: list[torch.Tensor] = []
    bos: list[torch.Tensor] = []
    rss: list[torch.Tensor] = []
    cur = 0
    for eid in range(e_b):
        q, sc = make_esc6_quantized_weight(
            n_rows,
            k_cols,
            escape_rate=escape_rate,
            seed=seed + eid * 17,
            device=device,
        )
        pe = pack_escape_int6_for_gpu(q, sc, logical_bits=7, k_group=256, escape_value_bits=6)
        mps.append(pe.main_plane)
        ne = pe.num_escapes
        if ne > 0:
            codes_all.append(_unpack_codes_6bit_torch(pe.escape_values, ne))
        bos.append(pe.block_escape_offsets[:-1].to(torch.int64) + cur)
        cur += ne
        rss.append(pe.row_scale)

    mp = torch.stack(mps, dim=0).contiguous()
    if codes_all:
        ev = _pack_codes_6bit_torch(torch.cat(codes_all, dim=0).to(torch.int32)).contiguous()
    else:
        ev = torch.zeros((4,), dtype=torch.uint8, device=device)
    bo = (
        torch.cat([*bos, torch.tensor([cur], device=device, dtype=torch.int64)], dim=0)
        .to(torch.uint32)
        .contiguous()
    )
    rs = torch.stack(rss, dim=0).contiguous()
    gen_is = torch.Generator(device=device).manual_seed(seed + 9999)
    isc = (
        torch.rand((e_b, k_cols), generator=gen_is, device=device, dtype=torch.bfloat16) * 0.6 + 0.7
    ).contiguous()
    return mp, ev, bo, rs, isc


def build_exact_routing_slots(
    p_total: int,
    e_b: int,
    e_s: int,
    uniq_b: int,
    uniq_s: int,
    hits_b: int,
    hits_s: int,
    *,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct `(backbone_slots, super_slots)` with exact `(uniq_b, uniq_s)` active experts."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm_pos = torch.randperm(p_total, generator=gen).tolist()
    perm_b = torch.randperm(e_b, generator=gen)[:uniq_b].tolist()
    perm_s = torch.randperm(e_s, generator=gen)[:uniq_s].tolist() if uniq_s > 0 else []

    b_slots = [-1] * p_total
    s_slots = [-1] * p_total

    # Guarantee every selected unique expert appears at least once, then skew remaining hits
    b_assign: list[int] = list(perm_b)
    for i in range(hits_b - uniq_b):
        # Realistic skewed Zipf-like concentration on top experts
        idx = int((i * 7) % max(1, (uniq_b + 1) // 2))
        b_assign.append(perm_b[idx])

    s_assign: list[int] = list(perm_s)
    for i in range(hits_s - uniq_s):
        s_assign.append(perm_s[i % uniq_s])

    cursor = 0
    for b_id in b_assign:
        b_slots[perm_pos[cursor]] = b_id
        cursor += 1
    for s_id in s_assign:
        s_slots[perm_pos[cursor]] = s_id
        cursor += 1

    b_t = torch.tensor(b_slots, dtype=torch.int32, device=device)
    s_t = torch.tensor(s_slots, dtype=torch.int32, device=device)
    return b_t, s_t


def time_cudagraph_ring_us(
    fns: list[Any],
    *,
    warmup: int = 20,
    iters: int = 80,
    l2_flush_buf: torch.Tensor | None = None,
    use_cudagraph: bool = True,
) -> float:
    """Measure median per-op GPU latency (us) across a K-step CUDA Graph ring."""
    ring_k = len(fns)
    assert ring_k >= 1
    if use_cudagraph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                for fn in fns:
                    fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for fn in fns:
                fn()
        run_fn = graph.replay
        target_stream = stream
    else:

        def run_fn() -> None:
            for fn in fns:
                fn()

        target_stream = torch.cuda.current_stream()

    with torch.cuda.stream(target_stream):
        for _ in range(warmup):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            run_fn()
    torch.cuda.synchronize()

    reps = 1 if l2_flush_buf is not None else max(1, 16 // ring_k)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    with torch.cuda.stream(target_stream):
        for i in range(iters):
            if l2_flush_buf is not None:
                l2_flush_buf.zero_()
            starts[i].record(target_stream)
            for _ in range(reps):
                run_fn()
            ends[i].record(target_stream)
    torch.cuda.synchronize()

    denom = float(ring_k * reps)
    times_us = [(s.elapsed_time(e) * 1000.0) / denom for s, e in zip(starts, ends, strict=True)]
    return round(float(statistics.median(times_us)), 2)


def time_cudagraph_op_us(
    fn,
    *,
    warmup: int = 20,
    iters: int = 80,
    l2_flush_buf: torch.Tensor | None = None,
    use_cudagraph: bool = True,
) -> float:
    """Measure median GPU kernel latency (us) via CUDA Graph replay with optional L2 flush."""
    return time_cudagraph_ring_us(
        [fn],
        warmup=warmup,
        iters=iters,
        l2_flush_buf=l2_flush_buf,
        use_cudagraph=use_cudagraph,
    )


def run_moe_benchmarks(
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
    *,
    warmup: int,
    iters: int,
    use_cudagraph: bool,
    ring_mib: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    results: dict[str, list[dict[str, Any]]] = {}
    for mode, cfg in MOE_CASES.items():
        e_b = int(cfg["e_b"])
        e_s = int(cfg["e_s"])
        n_w13 = int(cfg["n_w13"])
        k_w13 = int(cfg["k_w13"])
        n_w2 = int(cfg["n_w2"])
        k_w2 = int(cfg["k_w2"])
        top_k = int(cfg["top_k"])

        w13_mp, w13_ev, w13_bo, w13_rs, w13_is = pack_moe_esc6_bank(
            e_b, n_w13, k_w13, escape_rate=0.18, seed=10000 + e_b, device=device
        )
        w2_mp, w2_ev, w2_bo, w2_rs, w2_is = pack_moe_esc6_bank(
            e_b, n_w2, k_w2, escape_rate=0.18, seed=20000 + e_b, device=device
        )
        sw13 = (
            torch.randn((e_s, n_w13, k_w13), device=device, dtype=torch.bfloat16) * 0.02
        ).contiguous()
        sw2 = (
            torch.randn((e_s, n_w2, k_w2), device=device, dtype=torch.bfloat16) * 0.02
        ).contiguous()
        hit_cnt = torch.zeros((1,), dtype=torch.int32, device=device)

        params_per_expert = n_w13 * k_w13 + n_w2 * k_w2
        esc6_bytes_per_expert = params_per_expert * (ESC6_GOLD_BPW / 8.0)
        super_bytes_per_expert = params_per_expert * 2.0

        ring_bytes_target = ring_mib * 1024 * 1024
        sw13_ring_k = (
            max(8, min(16, math.ceil(ring_bytes_target / max(sw13.numel() * 2, 1))))
            if ring_mib > 0
            else 1
        )
        sw2_ring_k = (
            max(8, min(16, math.ceil(ring_bytes_target / max(sw2.numel() * 2, 1))))
            if ring_mib > 0
            else 1
        )
        sw13_ring = [sw13.clone() for _ in range(sw13_ring_k)] if ring_mib > 0 else [sw13]
        sw2_ring = [sw2.clone() for _ in range(sw2_ring_k)] if ring_mib > 0 else [sw2]

        mode_rows: list[dict[str, Any]] = []
        for b_cfg in cfg["batches"]:
            m_tok = int(b_cfg["M"])
            p_tot = int(b_cfg["P"])
            uniq_b = int(b_cfg["uniq_b"])
            uniq_s = int(b_cfg["uniq_s"])
            hits_b = int(b_cfg["hits_b"])
            hits_s = int(b_cfg["hits_s"])

            b_slots, s_slots = build_exact_routing_slots(
                p_tot,
                e_b,
                e_s,
                uniq_b,
                uniq_s,
                hits_b,
                hits_s,
                seed=30000 + e_b * 100 + m_tok,
                device=device,
            )
            x13 = torch.randn((m_tok, k_w13), device=device, dtype=torch.bfloat16).contiguous()
            x2 = torch.randn((p_tot, k_w2), device=device, dtype=torch.bfloat16).contiguous()

            if ring_mib > 0:
                b_ring_k = max(
                    8,
                    min(
                        16,
                        math.ceil(ring_bytes_target / max(uniq_b * (n_w2 * k_w2) * 0.64, 1.0)),
                    ),
                )
                # Rotate active expert IDs across the 62/124-expert bank (>150 MiB >> 5 MiB L2)
                b_slots_ring = []
                for step in range(b_ring_k):
                    shifted = torch.where(
                        b_slots >= 0, (b_slots + step * uniq_b) % e_b, b_slots
                    ).to(torch.int32)
                    b_slots_ring.append(shifted.contiguous())
            else:
                b_slots_ring = [b_slots]

            t_bw13 = time_cudagraph_ring_us(
                [
                    functools.partial(
                        escape_int6_esc6_moe_gemm,
                        x13,
                        bs,
                        w13_mp,
                        w13_ev,
                        w13_bo,
                        w13_rs,
                        input_scale=w13_is,
                        top_k=top_k,
                        logical_bits=7,
                    )
                    for bs in b_slots_ring
                ],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )
            t_bw2 = time_cudagraph_ring_us(
                [
                    functools.partial(
                        escape_int6_esc6_moe_gemm,
                        x2,
                        bs,
                        w2_mp,
                        w2_ev,
                        w2_bo,
                        w2_rs,
                        input_scale=w2_is,
                        top_k=1,
                        logical_bits=7,
                    )
                    for bs in b_slots_ring
                ],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )
            t_sw13 = time_cudagraph_ring_us(
                [
                    functools.partial(
                        bf16_indexed_moe_gemm,
                        x13,
                        s_slots,
                        w_s,
                        top_k=top_k,
                        hit_counter=hit_cnt,
                    )
                    for w_s in sw13_ring
                ],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )
            t_sw2 = time_cudagraph_ring_us(
                [
                    functools.partial(bf16_indexed_moe_gemm, x2, s_slots, w_s, top_k=1)
                    for w_s in sw2_ring
                ],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )

            esc6_us = t_bw13 + t_bw2
            super_us = t_sw13 + t_sw2
            total_us = round(esc6_us + super_us, 2)
            esc6_bytes = uniq_b * esc6_bytes_per_expert
            super_bytes = uniq_s * super_bytes_per_expert
            bw_esc6 = round(esc6_bytes / (esc6_us * 1e3), 1)
            total_bw = round((esc6_bytes + super_bytes) / (total_us * 1e3), 1)
            layers30_ms = round(total_us * 30.0 / 1000.0, 2)

            print(
                f"[MoE {mode}] M={m_tok:2d} P={p_tot:3d} uniq_b={uniq_b:2d} uniq_s={uniq_s}: "
                f"bw13={t_bw13:6.2f}us bw2={t_bw2:6.2f}us "
                f"sw13={t_sw13:5.2f}us sw2={t_sw2:5.2f}us | "
                f"esc6_bw={bw_esc6:5.1f} GB/s ({100 * bw_esc6 / PEAK_BW_GBS:4.1f}%) | "
                f"total={total_us:6.2f}us (30L={layers30_ms:5.2f}ms)"
            )
            mode_rows.append(
                {
                    "M": m_tok,
                    "P": p_tot,
                    "uniq_b": uniq_b,
                    "uniq_s": uniq_s,
                    "times_us": {
                        "bw13": t_bw13,
                        "bw2": t_bw2,
                        "sw13": t_sw13,
                        "sw2": t_sw2,
                    },
                    "esc6_us": round(esc6_us, 2),
                    "super_us": round(super_us, 2),
                    "total_us": total_us,
                    "bw_esc6_gbps": bw_esc6,
                    "bw_esc6_pct": round(100.0 * bw_esc6 / PEAK_BW_GBS, 1),
                    "total_bw_gbps": total_bw,
                    "layers30_ms": layers30_ms,
                }
            )

        del (
            w13_mp,
            w13_ev,
            w13_bo,
            w13_rs,
            w13_is,
            w2_mp,
            w2_ev,
            w2_bo,
            w2_rs,
            w2_is,
            sw13,
            sw2,
            sw13_ring,
            sw2_ring,
        )
        torch.cuda.empty_cache()
        results[mode] = mode_rows

    return results


def _clone_packed_esc(p):
    from dataclasses import replace  # noqa: PLC0415

    return replace(
        p,
        main_plane=p.main_plane.clone(),
        escape_values=p.escape_values.clone(),
        block_escape_offsets=p.block_escape_offsets.clone(),
        row_scale=p.row_scale.clone(),
        input_scale=p.input_scale.clone() if p.input_scale is not None else None,
    )


def run_dense_benchmarks(
    device: torch.device,
    l2_flush_buf: torch.Tensor | None,
    *,
    warmup: int,
    iters: int,
    use_cudagraph: bool,
    ring_mib: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ring_bytes_target = ring_mib * 1024 * 1024
    for n_rows, k_cols, label in DENSE_SHAPES:
        q6, sc6 = make_esc6_quantized_weight(
            n_rows, k_cols, escape_rate=0.18, seed=40000 + n_rows + k_cols, device=device
        )
        q8, sc8 = make_esc8_quantized_weight(
            n_rows, k_cols, escape_rate=0.18, seed=50000 + n_rows + k_cols, device=device
        )
        gen_is = torch.Generator(device=device).manual_seed(60000 + k_cols)
        is_bf16 = (
            torch.rand((k_cols,), generator=gen_is, device=device, dtype=torch.bfloat16) * 0.6 + 0.7
        ).contiguous()

        p_esc6 = pack_escape_int6_for_gpu(
            q6, sc6, logical_bits=7, k_group=256, input_scale=is_bf16, escape_value_bits=6
        )
        p_esc6_nois = pack_escape_int6_for_gpu(
            q6, sc6, logical_bits=7, k_group=256, input_scale=None, escape_value_bits=6
        )
        p_esc8 = pack_escape_int6_for_gpu(
            q8, sc8, logical_bits=7, k_group=256, input_scale=is_bf16, escape_value_bits=8
        )
        w_bf16 = (q6.to(torch.float32) * sc6.unsqueeze(1)).to(torch.bfloat16).contiguous()

        if ring_mib > 0:
            k6 = max(6, min(20, math.ceil(ring_bytes_target / max(p_esc6.total_bytes, 1))))
            k8 = max(6, min(20, math.ceil(ring_bytes_target / max(p_esc8.total_bytes, 1))))
            kb = max(4, min(12, math.ceil(ring_bytes_target / max(w_bf16.numel() * 2, 1))))
            esc6_ring = [_clone_packed_esc(p_esc6) for _ in range(k6)]
            esc6_nois_ring = [_clone_packed_esc(p_esc6_nois) for _ in range(k6)]
            esc8_ring = [_clone_packed_esc(p_esc8) for _ in range(k8)]
            bf16_ring = [w_bf16.clone() for _ in range(kb)]
        else:
            esc6_ring = [p_esc6]
            esc6_nois_ring = [p_esc6_nois]
            esc8_ring = [p_esc8]
            bf16_ring = [w_bf16]

        for m_tok in DENSE_BATCHES:
            x = torch.randn((m_tok, k_cols), device=device, dtype=torch.bfloat16).contiguous()
            act_bytes = m_tok * (k_cols + n_rows) * 2

            esc6_us = time_cudagraph_ring_us(
                [functools.partial(escape_int6_gemm, x, p) for p in esc6_ring],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )
            esc6_nois_us = time_cudagraph_ring_us(
                [functools.partial(escape_int6_gemm, x, p) for p in esc6_nois_ring],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )
            esc8_us = time_cudagraph_ring_us(
                [functools.partial(escape_int6_gemm, x, p) for p in esc8_ring],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )
            cublas_us = time_cudagraph_ring_us(
                [functools.partial(F.linear, x, w) for w in bf16_ring],
                warmup=warmup,
                iters=iters,
                l2_flush_buf=l2_flush_buf,
                use_cudagraph=use_cudagraph,
            )

            esc6_bw = round((p_esc6.total_bytes + act_bytes) / (esc6_us * 1e3), 1)
            esc6_nois_bw = round((p_esc6_nois.total_bytes + act_bytes) / (esc6_nois_us * 1e3), 1)
            esc8_bw = round((p_esc8.total_bytes + act_bytes) / (esc8_us * 1e3), 1)
            cublas_bw = round((n_rows * k_cols * 2 + act_bytes) / (cublas_us * 1e3), 1)

            pct6 = 100.0 * esc6_bw / PEAK_BW_GBS
            print(
                f"[Dense {n_rows}x{k_cols}] M={m_tok:2d}: "
                f"esc6(+IS)={esc6_us:6.2f}us ({esc6_bw:5.1f} GB/s, {pct6:4.1f}%) | "
                f"esc6(noIS)={esc6_nois_us:6.2f}us ({esc6_nois_bw:5.1f} GB/s) | "
                f"esc8={esc8_us:6.2f}us ({esc8_bw:5.1f} GB/s) | "
                f"cuBLAS={cublas_us:6.2f}us ({cublas_bw:5.1f} GB/s, {cublas_us / esc6_us:.2f}x)"
            )
            rows.append(
                {
                    "shape": f"{n_rows}x{k_cols}",
                    "label": label,
                    "N": n_rows,
                    "K": k_cols,
                    "M": m_tok,
                    "esc6_bpw": round(p_esc6.effective_bpw(), 3),
                    "esc6_us": esc6_us,
                    "esc6_bw_gbps": esc6_bw,
                    "esc6_bw_pct": round(100.0 * esc6_bw / PEAK_BW_GBS, 1),
                    "esc6_nois_us": esc6_nois_us,
                    "esc6_nois_bw_gbps": esc6_nois_bw,
                    "esc6_nois_bw_pct": round(100.0 * esc6_nois_bw / PEAK_BW_GBS, 1),
                    "esc8_us": esc8_us,
                    "esc8_bw_gbps": esc8_bw,
                    "cublas_us": cublas_us,
                    "cublas_bw_gbps": cublas_bw,
                    "speedup_vs_cublas": round(cublas_us / esc6_us, 3),
                }
            )

        del (
            q6,
            sc6,
            q8,
            sc8,
            p_esc6,
            p_esc6_nois,
            p_esc8,
            w_bf16,
            esc6_ring,
            esc6_nois_ring,
            esc8_ring,
            bf16_ring,
        )
        torch.cuda.empty_cache()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SM86 BitLoom Gold kernel tuning microbenchmark.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--no-l2-flush", action="store_true")
    parser.add_argument(
        "--ring-mib",
        type=int,
        default=32,
        help="Multi-buffer CUDA Graph ring size in MiB (>5 MiB L2; 0 disables ring).",
    )
    parser.add_argument("--no-cudagraph", action="store_true")
    parser.add_argument("--so-path", type=str, default="", help="Optional prebuilt .so path.")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_sm86_gold_tuning.py")

    device = torch.device("cuda:0")
    import bitloom_kernels.jit as _jit  # noqa: PLC0415

    if args.so_path:
        import bitloom_kernels.ops as _ops  # noqa: PLC0415

        so_p = Path(args.so_path).resolve()
        torch.ops.load_library(str(so_p))
        _jit._LOADED_SO_PATH = so_p
        _ops._REGISTERED = True
    ensure_escape_int6_ops_registered()
    loaded_so_str = str(_jit._LOADED_SO_PATH) if _jit._LOADED_SO_PATH else ""

    # Ramp GPU clocks from idle P8 to active P2/P0 before timing (< 0.15s)
    _warm_a = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16)
    for _ in range(150):
        _ = _warm_a @ _warm_a
    del _warm_a
    torch.cuda.synchronize()

    # When ring_mib > 0, weight cycling inside the multi-step CUDA Graph exceeds 5 MiB L2
    # without external memset overhead; only use external l2_flush_buf when ring_mib == 0.
    l2_flush_buf = (
        None
        if (args.no_l2_flush or args.ring_mib > 0)
        else torch.zeros((8 * 1024 * 1024,), dtype=torch.int32, device=device)
    )

    so_name = Path(loaded_so_str).name
    print(
        f"GPU: {torch.cuda.get_device_name(device)} (peak {PEAK_BW_GBS} GB/s) | "
        f"ring_mib={args.ring_mib} l2_flush={l2_flush_buf is not None} | so={so_name}"
    )
    moe_res = run_moe_benchmarks(
        device,
        l2_flush_buf,
        warmup=args.warmup,
        iters=args.iters,
        use_cudagraph=not args.no_cudagraph,
        ring_mib=args.ring_mib,
    )
    dense_res = run_dense_benchmarks(
        device,
        l2_flush_buf,
        warmup=args.warmup,
        iters=args.iters,
        use_cudagraph=not args.no_cudagraph,
        ring_mib=args.ring_mib,
    )

    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "peak_bw_gbps": PEAK_BW_GBS,
        "loaded_so": Path(loaded_so_str).name,
        "ring_mib": args.ring_mib,
        "l2_flush": l2_flush_buf is not None,
        "cudagraph": not args.no_cudagraph,
        "moe": moe_res,
        "dense": dense_res,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON results to {out_p}")


if __name__ == "__main__":
    main()
