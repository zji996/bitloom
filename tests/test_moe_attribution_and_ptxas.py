"""Pure-CPU unit tests for W119 hardened ptxas audit & MoE attribution helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PTXAS_MOD = _load_module("bench_format_v2_cuda_w119", "scripts/bench_format_v2_cuda.py")
MOE_MOD = _load_module("bench_moe_attribution_w119", "bench/bench_moe_attribution.py")

_MT1_SYM = "_ZN7bitloom41escape_int7_v2_moe_grouped_tc_k256_kernelILi1ELi4ELi28ELi4ELb0ELb0ELi1EEEv"
_COLD_SYM = "_ZN59_INTERNAL_foo7bitloom33decode16_gmem_esc7_v2_bf16x4_coldEjj"
_HELPER_SYM = "_ZN7bitloom28noinline_cold_helper_kernelEjj"

_SYNTH_CLEAN = "\n".join(
    [
        f"ptxas info    : Compiling entry function '{_MT1_SYM}' for 'sm_120'",
        f"ptxas info    : Function properties for {_MT1_SYM}",
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
        "ptxas info    : Used 120 registers, used 1 barriers, 256 bytes smem",
        f"ptxas info    : Function properties for {_COLD_SYM}",
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
        f"ptxas info    : Compiling function '{_HELPER_SYM}' for 'sm_120'",
        f"ptxas info    : Function properties for {_HELPER_SYM}",
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
        "ptxas info    : Used 32 registers, used 0 barriers",
    ]
)


def test_ptxas_parser_separates_entries_and_noinline_helpers() -> None:
    stderr = "\n".join(
        [
            f"ptxas info    : Compiling entry function '{_MT1_SYM}' for 'sm_120'",
            f"ptxas info    : Function properties for {_MT1_SYM}",
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
            "ptxas info    : Used 112 registers, used 1 barriers, 256 bytes smem",
            f"ptxas info    : Function properties for {_COLD_SYM}",
            "    16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads",
            f"ptxas info    : Compiling function '{_HELPER_SYM}' for 'sm_120'",
            f"ptxas info    : Function properties for {_HELPER_SYM}",
            "    32 bytes stack frame, 24 bytes spill stores, 20 bytes spill loads",
            "ptxas info    : Used 40 registers, used 0 barriers",
        ]
    )
    recs = PTXAS_MOD._parse_ptxas_output(stderr)
    entries = [r for r in recs if r["kind"] == "entry"]
    helpers = [r for r in recs if r["kind"] == "helper"]
    assert len(entries) == 1 and len(helpers) == 2
    assert entries[0]["stack_bytes"] == 0 and entries[0]["spill_stores"] == 0
    assert entries[0]["spill_loads"] == 0 and entries[0]["registers"] == 112
    assert helpers[0]["stack_bytes"] == 16 and helpers[0]["spill_stores"] == 8
    assert helpers[1]["stack_bytes"] == 32 and helpers[1]["spill_loads"] == 20
    ev = PTXAS_MOD.evaluate_ptxas_records(recs, arch="sm_120")
    assert not ev["passed"] and ev["num_entries"] == 1 and ev["num_helpers"] == 2
    assert ev["stack_bytes"] == 48 and ev["spill_stores"] == 32 and ev["spill_loads"] == 32


def test_ptxas_fail_closed_gates_and_sm120_mt1_guard() -> None:
    clean_recs = PTXAS_MOD._parse_ptxas_output(_SYNTH_CLEAN)
    ok = PTXAS_MOD.evaluate_ptxas_records(clean_recs, arch="sm_120")
    assert ok["passed"] and ok["sm120_mt1_max_regs"] == 120 and ok["zero_spill"]

    empty_ev = PTXAS_MOD.evaluate_ptxas_records(clean_recs, arch="sm_120", sym_filter="none")
    assert not empty_ev["passed"] and any("matched_entries == 0" in f for f in empty_ev["failures"])

    stack_txt = _SYNTH_CLEAN.replace("0 bytes stack frame", "8 bytes stack frame", 1)
    stack_ev = PTXAS_MOD.evaluate_ptxas_records(
        PTXAS_MOD._parse_ptxas_output(stack_txt), arch="sm_120"
    )
    assert not stack_ev["passed"] and stack_ev["stack_bytes"] == 8

    hi_txt = _SYNTH_CLEAN.replace("Used 120 registers", "Used 136 registers")
    mt1_ev = PTXAS_MOD.evaluate_ptxas_records(PTXAS_MOD._parse_ptxas_output(hi_txt), arch="sm_120")
    assert not mt1_ev["passed"] and mt1_ev["sm120_mt1_max_regs"] == 136
    assert len(mt1_ev["sm120_mt1_violations"]) == 1

    sm89_ev = PTXAS_MOD.evaluate_ptxas_records(
        PTXAS_MOD._parse_ptxas_output(hi_txt.replace("sm_120", "sm_89")), arch="sm_89"
    )
    mt4_ev = PTXAS_MOD.evaluate_ptxas_records(
        PTXAS_MOD._parse_ptxas_output(hi_txt.replace("Li1EE", "Li4EE")), arch="sm_120"
    )
    assert sm89_ev["passed"] and mt4_ev["passed"] and mt4_ev["sm120_mt1_count"] == 0


@pytest.mark.parametrize(
    ("arch", "regs", "threads", "exp_ctas", "exp_occ"),
    [
        ("sm_80", 64, 128, 8, 50.0),
        ("sm_90", 64, 256, 4, 50.0),
        ("sm_80", 64, 96, 10, 46.9),
        ("sm_86", 64, 128, 8, 66.7),
        ("sm_120", 128, 128, 4, 33.3),
        ("sm_120", 129, 128, 3, 25.0),
        ("sm_120", 96, 96, 7, 43.8),
        ("sm_86", 96, 256, 2, 33.3),
    ],
)
def test_register_occupancy_math(
    arch: str, regs: int, threads: int, exp_ctas: int, exp_occ: float
) -> None:
    ctas, occ = PTXAS_MOD._estimate_register_occupancy(regs, arch=arch, threads_per_block=threads)
    assert ctas == exp_ctas and occ == exp_occ


def test_route_stats_histogram_and_r_reload() -> None:
    empty = MOE_MOD.compute_route_stats(np.array([-1, -1, -1], dtype=np.int32), num_experts=16)
    assert empty["active_experts"] == 0 and empty["r_reload"] == 0.0
    assert sum(empty["histogram"].values()) == 0

    unif = np.repeat(np.arange(8, dtype=np.int32), 8)
    st_u = MOE_MOD.compute_route_stats(unif, num_experts=16)
    assert st_u["active_experts"] == 8 and st_u["r_reload"] == 1.0
    assert st_u["histogram"]["5-8"] == 8

    # Expert counts: 17 (3 tiles), 9 (2), 3 (1), 1 (1) -> R_reload = 7 / 4
    skew = np.array([0] * 17 + [1] * 9 + [2] * 3 + [3] * 1 + [-1, -1], dtype=np.int32)
    st_s = MOE_MOD.compute_route_stats(skew, num_experts=16)
    assert st_s["active_experts"] == 4 and st_s["valid_pairs"] == 30
    assert st_s["histogram"] == {"1": 1, "2": 0, "3-4": 1, "5-8": 0, "9-16": 1, "17+": 1}
    assert st_s["r_reload"] == pytest.approx(7.0 / 4.0)

    b1, _, _ = MOE_MOD.generate_routing(
        192, e_b=124, e_s=4, top_k=8, dist="correlated_mtp", ep_size=1
    )
    b2, _, _ = MOE_MOD.generate_routing(
        192, e_b=124, e_s=4, top_k=8, dist="correlated_mtp", ep_size=2
    )
    assert (b2 >= 0).sum() < (b1 >= 0).sum()
    modes = np.zeros((2, 16, 4), dtype=np.uint16)
    modes[0, 8:, :] = 1 << 14
    elig = MOE_MOD.compute_mode_eligibility(modes.reshape(-1), e_b=2, n_out=16, num_kb=4)
    assert elig["mode4_pct"] == 75.0 and elig["row8_all4_pct"] == 75.0
    assert elig["row16_all4_pct"] == 50.0
