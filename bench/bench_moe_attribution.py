#!/usr/bin/env python3
"""Trace-driven MoE performance attribution & route-replay benchmark (W119)."""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    if (_src := str(REPO_ROOT / "packages" / _pkg / "src")) not in sys.path:
        sys.path.insert(0, _src)

MODEL_SHAPES: dict[str, dict[str, Any]] = {
    "gemma4": {"e_b": 124, "e_s": 4, "h": 2816, "inter": 704, "top_k": 8, "act": "gelu_tanh"},
    "qwen4": {"e_b": 252, "e_s": 4, "h": 2048, "inter": 512, "top_k": 8, "act": "silu"},
}
DEFAULT_P_LIST = (8, 24, 32, 48, 96, 192, 384, 512, 768, 1024)
SUPER_RATE_PRESETS = {"zero": 0.0, "normal": 0.03, "stress": 0.15}
_BINS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), ("9-16", 9, 16), ("17+", 17, 9**9))
_DTYPES = {"U8": "<u1", "U16": "<u2", "U32": "<u4", "F32": "<f4", "BF16": "<u2"}
_US_KEYS = ("build_groups", "w13", "w2", "super_w13_w2", "gated_act", "combine", "full_chain")


def compute_route_stats(slot_ids: np.ndarray, num_experts: int) -> dict[str, Any]:
    """Compute active experts, assignment histogram, and `R_reload` amplification."""
    arr = np.asarray(slot_ids, dtype=np.int64).reshape(-1)
    valid = arr[(arr >= 0) & (arr < num_experts)]
    if valid.size == 0 or num_experts <= 0:
        h0 = {k: 0 for k, _, _ in _BINS}
        return {"valid_pairs": 0, "active_experts": 0, "histogram": h0, "r_reload": 0.0}
    act = np.bincount(valid, minlength=num_experts)
    act = act[act > 0]
    hist = {k: int(((act >= lo) & (act <= hi)).sum()) for k, lo, hi in _BINS}
    r_rel = round(float(np.sum((act + 7) // 8) / act.size), 4)
    vals = (
        int(valid.size),
        int(act.size),
        hist,
        r_rel,
        int(act.max()),
        round(float(act.mean()), 3),
    )
    keys = ("valid_pairs", "active_experts", "histogram", "r_reload", "max_m_e", "mean_m_e")
    return dict(zip(keys, vals, strict=True))


def generate_routing(
    p_total: int,
    *,
    e_b: int,
    e_s: int,
    top_k: int,
    dist: str = "uniform",
    super_rate: float = 0.03,
    ep_size: int = 1,
    ep_rank: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(backbone_slots, super_slots, eff_weights)` for MoE route replay."""
    rng, m_tok = np.random.default_rng(seed), max(1, (p_total + top_k - 1) // top_k)
    b_slots, probs = np.empty((m_tok, top_k), dtype=np.int32), None
    if dist == "skewed":
        w = 1.0 / np.power(np.arange(1, e_b + 1, dtype=np.float64), 1.15)
        probs = w / w.sum()
    elif dist not in ("uniform", "correlated_mtp"):
        raise ValueError(f"Unsupported distribution: {dist!r}")
    base, keep = None, max(1, top_k - 2)
    for t in range(m_tok):
        if dist == "correlated_mtp":
            if t % 3 == 0 or base is None:
                base = rng.choice(e_b, top_k, False)
            pool = np.setdiff1d(np.arange(e_b), base, assume_unique=True)
            b_slots[t] = np.r_[rng.choice(base, keep, False), rng.choice(pool, top_k - keep, False)]
        else:
            b_slots[t] = rng.choice(e_b, top_k, False, p=probs)
    bf, sf = b_slots.reshape(-1)[:p_total].copy(), np.full(p_total, -1, dtype=np.int32)
    if e_s > 0 and super_rate > 0.0:
        sm = rng.random(p_total) < super_rate
        if (n_s := int(sm.sum())) > 0:
            sf[sm], bf[sm] = rng.integers(0, e_s, size=n_s, dtype=np.int32), -1
    if ep_size > 1:
        bf[(bf >= 0) & ((bf % ep_size) != ep_rank)] = -1
    rw = rng.random((m_tok, top_k), dtype=np.float32) + 0.1
    return bf, sf, (rw / rw.sum(axis=1, keepdims=True)).reshape(-1)[:p_total].copy()


def compute_mode_eligibility(
    loc: np.ndarray, e_b: int, n_out: int, num_kb: int
) -> dict[str, float]:
    """Compute per-block 4b/5b/6b shares and 8-row / 16-row `all4` eligibility."""
    raw = np.asarray(loc, dtype=np.uint16)[: e_b * n_out * num_kb]
    modes = (raw >> 14).reshape(e_b, n_out, num_kb)
    out = {f"mode{m + 4}_pct": round(float((modes == m).mean() * 100.0), 2) for m in (0, 1, 2)}
    for r in (8, 16):
        if n_out % r == 0:
            mr = modes.reshape(e_b, n_out // r, r, num_kb)
            out[f"row{r}_all4_pct"] = round(float(np.all(mr == 0, axis=2).mean() * 100.0), 2)
    return out


def _st_index(ckpt: Path) -> dict[str, tuple[Path, dict[str, Any], int]]:
    idx = ckpt / "model.safetensors.index.json"
    wm = json.loads(idx.read_text("utf-8"))["weight_map"].values() if idx.is_file() else []
    km: dict[str, tuple[Path, dict[str, Any], int]] = {}
    for sf in sorted({ckpt / f for f in wm}) if wm else [ckpt / "model.safetensors"]:
        with sf.open("rb") as fh:
            hl = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hl))
        km.update({k: (sf, m, 8 + hl) for k, m in hdr.items() if k != "__metadata__"})
    return km


def _st_read(ent: tuple[Path, dict[str, Any], int]) -> np.ndarray:
    sf, meta, start = ent
    lo, hi = meta["data_offsets"]
    with sf.open("rb") as fh:
        fh.seek(start + lo)
        buf = fh.read(hi - lo)
    return np.frombuffer(buf, dtype=np.dtype(_DTYPES[meta["dtype"]])).reshape(meta["shape"]).copy()


def inspect_ckpt_mode_stats(ckpt_dir: Path) -> dict[str, Any]:
    """Scan all MoE layers in a v2 checkpoint for 4b/5b/6b & 8-row `all4` stats."""
    km, out = _st_index(ckpt_dir), {"ckpt_dir": ckpt_dir.name, "num_layers": 0}
    for kind in ("w13", "w2"):
        sfx = f".experts.{kind}_offset_local_u16"
        ks = sorted(k for k in km if k.endswith(sfx))
        rows = [
            compute_mode_eligibility(_st_read(km[k]), *km[k[:-17] + "_main_plane"][1]["shape"][:3])
            for k in ks
        ]
        if rows:
            out["num_layers"] = max(out["num_layers"], len(rows))
            out[kind] = {m: round(float(np.mean([r[m] for r in rows])), 2) for m in rows[0]}
    return out


def _time_us(fn: Any, warmup: int, iters: int, l2: Any) -> float:
    import torch  # noqa: PLC0415

    for _ in range(warmup):
        l2.zero_()
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2.zero_()
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    us = [a.elapsed_time(b) * 1e3 for a, b in zip(st, en, strict=True)]
    return round(float(statistics.median(us)), 2)


def _tile_v2(n_out: int, k_in: int, e_b: int, dev: Any, seed: int) -> tuple[Any, ...]:
    import torch  # noqa: PLC0415
    from bitloom_core.bitpack import ESCAPE_INT7_LUT6  # noqa: PLC0415
    from bitloom_core.format_v2 import padded_varstream_byte_len  # noqa: PLC0415
    from bitloom_kernels.escape_int6 import pack_escape_int7_v2_for_gpu  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    q = rng.integers(-7, 8, size=(n_out, k_in), dtype=np.int32)
    lut = np.asarray(ESCAPE_INT7_LUT6, dtype=np.int32)
    esc = rng.random((n_out, k_in)) < 0.18
    q[esc] = rng.choice(lut[np.abs(lut) <= 30], size=int(esc.sum()))
    rs1 = (torch.rand(n_out, dtype=torch.float32) * 0.02 + 0.01).to(dev)
    w1 = pack_escape_int7_v2_for_gpu(q, rs1, k_group=256, device=dev)
    raw = int(w1.offset_page_bases[-1].item()) + int(w1.offset_local_u16[-1].item() & 0x3FFF)
    ev = torch.zeros((padded_varstream_byte_len(e_b * raw),), dtype=torch.uint8, device=dev)
    if e_b * raw > 0:
        ev[: e_b * raw].copy_(w1.escape_values[:raw].repeat(e_b))
    off = (torch.arange(e_b, device=dev, dtype=torch.int64) * raw).unsqueeze(1)
    pbb = (w1.offset_page_bases[:-1].to(torch.int64).unsqueeze(0) + off).reshape(-1)
    pb = torch.cat([pbb, torch.tensor([e_b * raw], device=dev)]).to(torch.uint32)
    loc = torch.cat([w1.offset_local_u16[:-1].repeat(e_b), w1.offset_local_u16[-1:]]).contiguous()
    mp = w1.main_plane.unsqueeze(0).expand(e_b, -1, -1, -1).contiguous()
    isc = (0.8 + 0.4 * torch.rand((e_b, k_in), dtype=torch.bfloat16, device=dev)).contiguous()
    return mp, ev, pb, loc, rs1.unsqueeze(0).expand(e_b, -1).contiguous(), isc


def _load_weights(cfg: dict[str, Any], ckpt: Path | None, dev: Any) -> dict[str, Any]:
    import torch  # noqa: PLC0415

    e_b, e_s, h, inter = cfg["e_b"], cfg["e_s"], cfg["h"], cfg["inter"]
    if ckpt is not None:
        km, p = _st_index(ckpt), "model.language_model.layers.0.experts."
        k0 = f"{p}w13_main_plane"
        if k0 in km and km[k0][1]["shape"][:2] == [e_b, 2 * inter]:

            def _t(nm: str, bf: bool = False) -> Any:
                t = torch.from_numpy(_st_read(km[f"{p}{nm}"]))
                return (t.view(torch.bfloat16) if bf else t).to(dev).contiguous()

            fs = ("main_plane", "escape_values", "offset_page_bases", "offset_local_u16")
            fs = (*fs, "row_scale", "input_scale")
            w13 = tuple(_t(f"w13_{s}", s == "input_scale") for s in fs)
            w2 = tuple(_t(f"w2_{s}", s == "input_scale") for s in fs)
            s1, s2 = _t("super_w13", True), _t("super_w2", True)
            return {"source": "ckpt_layer0", "w13": w13, "w2": w2, "sw13": s1, "sw2": s2}
    s1 = (torch.randn((e_s, 2 * inter, h), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
    s2 = (torch.randn((e_s, h, inter), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
    w13, w2 = _tile_v2(2 * inter, h, e_b, dev, 101), _tile_v2(h, inter, e_b, dev, 202)
    return {"source": "synthetic_tiled", "w13": w13, "w2": w2, "sw13": s1, "sw2": s2}


def _bench_case(
    cfg: dict[str, Any], wt: dict[str, Any], dev: Any, l2: Any, args: Any, sp: tuple
) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    from bitloom_kernels import ops  # noqa: PLC0415

    ep, dist, sr, p_tot = sp
    e_b, e_s, h, inter, tk, act = (cfg[k] for k in ("e_b", "e_s", "h", "inter", "top_k", "act"))
    w13, w2, sw13, sw2 = wt["w13"], wt["w2"], wt["sw13"], wt["sw2"]
    b_np, s_np, w_np = generate_routing(
        p_tot, e_b=e_b, e_s=e_s, top_k=tk, dist=dist, super_rate=sr, ep_size=ep, seed=1000 + p_tot
    )
    m_tok = max(1, (p_tot + tk - 1) // tk)
    x = (torch.randn((m_tok, h), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
    bs, ss, ew = (torch.from_numpy(a).to(dev) for a in (b_np, s_np, w_np))
    gu = torch.empty((p_tot, 2 * inter), dtype=torch.bfloat16, device=dev)
    out = torch.empty((p_tot, h), dtype=torch.bfloat16, device=dev)
    hits = torch.zeros((1,), dtype=torch.int32, device=dev)
    k13 = {"input_scale": w13[5], "top_k": tk, "out": gu, "skip_invalid_zero": True}
    k2 = {"top_k": 1, "out": out, "skip_invalid_zero": True, "use_pairs_as_tokens": True}
    sk1 = {"top_k": tk, "hit_counter": hits, "out": gu, "skip_invalid_zero": True}
    sk2 = {"top_k": 1, "out": out, "skip_invalid_zero": True}
    bg, m2, ga = ops.escape_int6_moe_build_groups, ops.escape_int7_v2_moe_gemm, ops.moe_gated_act
    cm, bf = ops.moe_weighted_combine, ops.bf16_indexed_moe_gemm
    grp = bg(bs, e_b, top_k=tk, num_tokens=m_tok) if p_tot > 32 else None
    tm = lambda fn: _time_us(fn, args.warmup, args.iters, l2)  # noqa: E731
    t_grp = tm(lambda: bg(bs, e_b, top_k=tk, num_tokens=m_tok))
    t_w13 = tm(lambda: m2(x, bs, *w13[:5], prebuilt_groups=grp, **k13))
    t_act = tm(lambda: ga(gu, act, w2_input_scale=w2[5], backbone_slots=bs))
    abuf = ga(gu, act, w2_input_scale=w2[5], backbone_slots=bs)
    t_w2 = tm(lambda: m2(abuf, bs, *w2[:5], prebuilt_groups=grp, **k2))
    hits.zero_()
    t_sup = tm(lambda: (bf(x, ss, sw13, **sk1), bf(abuf, ss, sw2, **sk2)))
    super_hits = int(hits.item())
    t_cmb = tm(lambda: cm(out, None, ew, tk, backbone_slots=bs, super_slots=ss))

    def _chain() -> Any:
        g = bg(bs, e_b, top_k=tk, num_tokens=m_tok) if p_tot > 32 else None
        m2(x, bs, *w13[:5], prebuilt_groups=g, **k13)
        bf(x, ss, sw13, **sk1)
        a = ga(gu, act, w2_input_scale=w2[5], backbone_slots=bs)
        m2(a, bs, *w2[:5], prebuilt_groups=g, **k2)
        bf(a, ss, sw2, **sk2)
        return cm(out, None, ew, tk, backbone_slots=bs, super_slots=ss)

    us = dict(zip(_US_KEYS, (t_grp, t_w13, t_w2, t_sup, t_act, t_cmb, tm(_chain)), strict=True))
    ks = ("ep", "dist", "super_rate", "p", "route", "super_hits_replay_total", "us")
    vals = (ep, dist, sr, p_tot, compute_route_stats(b_np, e_b), super_hits, us)
    return dict(zip(ks, vals, strict=True))


def _bench_dense(dev: Any, l2: Any, warmup: int, iters: int) -> list[dict[str, Any]]:
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from bitloom_kernels import escape_int6 as e6  # noqa: PLC0415

    rows, ks = [], ("label", "m", "bf16_cublas_us", "esc7_v2_us", "ratio_v2_vs_cublas")
    for n_out, k_in, label in ((1408, 2816, "W13 2816x1408"), (2816, 704, "W2 704x2816")):
        mp, ev, pb, loc, rs, isc = _tile_v2(n_out, k_in, 1, dev, 303 + n_out)
        wv2 = e6.EscapeInt7V2GpuWeight(mp[0], ev, pb, loc, rs[0], n_out, k_in, 256)
        wbf = (torch.randn((n_out, k_in), dtype=torch.bfloat16, device=dev) * 0.04).contiguous()
        for m in (1, 8, 24, 96):
            x = (torch.randn((m, k_in), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
            tc = _time_us(lambda x=x, w=wbf: F.linear(x, w), warmup, iters, l2)
            fn = lambda x=x, w=wv2, s=isc[0]: e6.escape_int7_v2_gemm(x, w, input_scale=s, variant=3)  # noqa: E731
            tv = _time_us(fn, warmup, iters, l2)
            rows.append(
                dict(zip(ks, (label, m, tc, tv, round(tv / max(tc, 1e-3), 3)), strict=True))
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="MoE Attribution & Route-Replay Benchmark")
    p.add_argument("--model", choices=sorted(MODEL_SHAPES), default="gemma4")
    p.add_argument("--p-list", default=",".join(map(str, DEFAULT_P_LIST)))
    p.add_argument("--dists", default="uniform,skewed,correlated_mtp")
    p.add_argument("--super-rates", default="zero,normal,stress")
    p.add_argument("--ep-sizes", default="1,2")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    import torch  # noqa: PLC0415
    from bitloom_kernels.ops import ensure_escape_int6_ops_registered  # noqa: PLC0415

    ensure_escape_int6_ops_registered()
    dev, cfg = torch.device("cuda:0"), MODEL_SHAPES[args.model]
    wt = _load_weights(cfg, args.ckpt_dir, dev)
    l2 = torch.empty((16 << 20,), dtype=torch.int32, device=dev)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]  # noqa: E731
    specs = [
        (int(ep), d, SUPER_RATE_PRESETS[sk] if sk in SUPER_RATE_PRESETS else float(sk), int(pt))
        for ep in split(args.ep_sizes)
        for d in split(args.dists)
        for sk in split(args.super_rates)
        for pt in split(args.p_list)
    ]
    cases = [_bench_case(cfg, wt, dev, l2, args, sp) for sp in specs]
    cc = torch.cuda.get_device_capability(0)
    ckpt_st = inspect_ckpt_mode_stats(args.ckpt_dir) if args.ckpt_dir else None
    dense = _bench_dense(dev, l2, args.warmup, args.iters)
    payload = {
        "sm": f"sm_{cc[0]}{cc[1]}",
        "model": args.model,
        "weight_source": wt["source"],
        "ckpt_mode_stats": ckpt_st,
        "dense_controls": dense,
        "cases": cases,
    }
    print("| EP | Dist | Sup% | P | ActE | R_rel | Grp | W13 | W2 | Sup | Act | Cmb | Full |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cases:
        u, r = c["us"], c["route"]
        c0 = [f"{c['ep']}", c["dist"], f"{c['super_rate'] * 100:.0f}%", f"{c['p']}"]
        c1 = [f"{r['active_experts']}", f"{r['r_reload']:.2f}"] + [f"{u[k]:.1f}" for k in _US_KEYS]
        print("| " + " | ".join(c0 + c1) + " |")
    if ckpt_st:
        print("\nCheckpoint mode stats:", json.dumps(ckpt_st))
    print("\nDense controls:", json.dumps(dense))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
