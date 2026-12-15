"""W083 unit & GPU microarchitecture regression tests for ``bitmap_fp8``.

Covers:
1. P0-1 exact 4-bit SWAR zero-exponent & E4M3 NaN (``e == 15 && mant == 7``) detector eliminating
   the ``em1_or >= 14u`` false positive on ``e=7 | e=9`` normal pairs and finite ``+-448``, with
   exhaustive 0-ULP verification across all 256 ``float8_e4m3fn`` raw byte patterns on both CPU
   reference and actual CUDA kernel execution across every dispatch tier.
2. P0-2 compact 36-word (9 KiB) nibble escape scratchpad + register funnel-shift decoder unlocking
   multi-CTA residency on Prefill/DiT tiles, ``ZERO_ESC=true`` (36 KiB) & ``gs_stride == 1``
   epilogue scale specializations, 100% unaligned block escapes, and cold ``CUDAGraph`` replay.
3. P1 ``M=17..24`` ``M_TILES=3`` Small-M Tensor Core dispatch (eliminating the ``32x64`` narrow-N
   cliff) and the 12 MiB Split-K FP32 workspace & SM-saturation guard (eliminating the 64 MiB
   ``SK=8`` workspace spike on ``M=8, N=262144, K>=12288``).
"""

from __future__ import annotations

import importlib.util
import random
import struct
import sys
from pathlib import Path

try:
    import pytest
except ModuleNotFoundError:  # pragma: no cover - direct execution without pytest
    pytest = None  # type: ignore[assignment]

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("core", "packer", "kernels", "vllm-plugin"):
    _pkg_src = str(_REPO_ROOT / "packages" / _pkg / "src")
    if _pkg_src not in sys.path:
        sys.path.insert(0, _pkg_src)

from bitloom_core.bitmap_fp8 import fp8_e4m3_u8_to_bf16_u16, split_fp8_e4m3_u8  # noqa: E402
from bitloom_kernels.bitmap_fp8 import csrc_bitmap_fp8_dir  # noqa: E402


def _detect_cuda_sm80() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor >= 80


_HAS_CUDA_SM80 = _detect_cuda_sm80()
_SKIP_GPU = (
    pytest.mark.skipif(not _HAS_CUDA_SM80, reason="Requires PyTorch + SM>=80 CUDA GPU")
    if pytest is not None
    else (lambda fn: fn)
)


# ---------------------------------------------------------------------------
# Pure-CPU bit-exact models & contracts (run in `.venv` and csrc-stripped export)
# ---------------------------------------------------------------------------


def _prmt_b32(a: int, b: int, sel: int) -> int:
    pool = [
        (a >> 0) & 0xFF,
        (a >> 8) & 0xFF,
        (a >> 16) & 0xFF,
        (a >> 24) & 0xFF,
        (b >> 0) & 0xFF,
        (b >> 8) & 0xFF,
        (b >> 16) & 0xFF,
        (b >> 24) & 0xFF,
    ]
    out = 0
    for lane in range(4):
        ctl = (sel >> (4 * lane)) & 0xF
        byte_val = pool[ctl & 0x7]
        if ctl & 0x8:
            byte_val = 0xFF if (byte_val & 0x80) else 0x00
        out |= byte_val << (8 * lane)
    return out


def _emulate_pair_full_int(sm_pair: int, e_pair: int) -> int:
    m32 = 0xFFFFFFFF
    signs = ((sm_pair & 0x00080008) << 12) & m32
    mants3 = sm_pair & 0x00070007
    norm = ((((e_pair << 7) & m32) + 0x3C003C00) & m32) | ((mants3 << 4) & m32)

    m_sel = (mants3 & 0x7) | ((mants3 >> 8) & 0x0700)
    sub01 = _prmt_b32(0x9E9C9800, 0xA3A2A1A0, m_sel)
    sub_bf16x2 = (((sub01 & 0x00800080) * 0x70) & m32) | (((sub01 & 0x003F003F) << 5) & m32)

    is_z = (~(((e_pair | 0x00100010) - 0x00010001) & m32)) & 0x00100010
    z_mask = ((is_z >> 4) * 0xFFFF) & m32
    res = signs | ((norm & (~z_mask & m32)) | (sub_bf16x2 & z_mask))
    nan_bit = (((norm & 0x7FFF7FFF) + 0x3C103C10) & m32) & 0x80008000
    res ^= ((nan_bit >> 15) * 0x3C30) & m32
    return res & m32


def _emulate_w083_fp8_pack8_to_bf16x4(raw8: list[int]) -> tuple[list[int], bool, bool]:
    """Bit-accurate Python model of W083 `fp8_pack8_to_bf16x4` -> `(u16[8], fast, nan_path)`."""
    assert len(raw8) == 8
    m32 = 0xFFFFFFFF
    sm8 = 0
    exps: list[int] = []
    for idx, u8 in enumerate(raw8):
        sm4, exp4 = split_fp8_e4m3_u8(u8)
        sm8 |= (sm4 & 0xF) << (4 * idx)
        exps.append(exp4 & 0xF)

    sm_even = sm8 & 0x0F0F0F0F
    sm_odd = (sm8 >> 4) & 0x0F0F0F0F
    sm01 = _prmt_b32(sm_even, sm_odd, 0x8480)
    sm23 = _prmt_b32(sm_even, sm_odd, 0x8581)
    sm45 = _prmt_b32(sm_even, sm_odd, 0x8682)
    sm67 = _prmt_b32(sm_even, sm_odd, 0x8783)

    e01 = exps[0] | (exps[1] << 16)
    e23 = exps[2] | (exps[3] << 16)
    e45 = exps[4] | (exps[5] << 16)
    e67 = exps[6] | (exps[7] << 16)

    e8 = 0
    for idx, e_val in enumerate(exps):
        e8 |= e_val << (4 * idx)

    has_zero = ((e8 - 0x11111111) & m32) & (~e8 & m32) & 0x88888888
    if has_zero == 0:
        pairs = [(sm01, e01), (sm23, e23), (sm45, e45), (sm67, e67)]
        words = [
            (
                ((sm_p & 0x00080008) << 12)
                | (((e_p << 7) + 0x3C003C00) & m32)
                | ((sm_p & 0x00070007) << 4)
            )
            & m32
            for sm_p, e_p in pairs
        ]
        nan_nib = e8 & (sm8 | 0x88888888)
        has_nan = (~((nan_nib + 0x11111111) & m32) & m32) & nan_nib & 0x88888888
        took_nan = has_nan != 0
        if took_nan:
            words = [
                w ^ ((((((w & 0x7FFF7FFF) + 0x3C103C10) & m32) & 0x80008000) >> 15) * 0x3C30)
                for w in words
            ]
        u16_out: list[int] = []
        for w in words:
            u16_out.append(w & 0xFFFF)
            u16_out.append((w >> 16) & 0xFFFF)
        return u16_out, True, took_nan

    words = [
        _emulate_pair_full_int(sm01, e01),
        _emulate_pair_full_int(sm23, e23),
        _emulate_pair_full_int(sm45, e45),
        _emulate_pair_full_int(sm67, e67),
    ]
    u16_out = []
    for w in words:
        u16_out.append(w & 0xFFFF)
        u16_out.append((w >> 16) & 0xFFFF)
    return u16_out, False, False


def test_cpu_swar_zero_and_nan_detector_exhaustive_0_false_positives() -> None:
    # 1. Exhaustive 16^4 = 65536 4-nibble carry/borrow proof for SWAR zero and 0xF detectors
    m16 = 0xFFFF
    for x in range(65536):
        nibs = [(x >> (4 * i)) & 0xF for i in range(4)]
        got_zero = (((x - 0x1111) & m16) & (~x & m16) & 0x8888) != 0
        got_0xf = ((~((x + 0x1111) & m16) & m16) & x & 0x8888) != 0
        assert got_zero == any(n == 0 for n in nibs)
        assert got_0xf == any(n == 0xF for n in nibs)

    # 2. Regression check: mixing e=7 (0x38) and e=9 (0x48), plus +-448 (0x7E, 0xFE), must NOT
    #    trigger the NaN slow path (`took_nan is False`)!
    normal_mixes = [
        [0x38, 0x48, 0x38, 0x48, 0x30, 0x40, 0x3F, 0x4F],  # e=6,7,8,9 (old em1_or = 15 >= 14!)
        [0x7E, 0xFE, 0x78, 0xF8, 0x38, 0x48, 0x08, 0x88],  # e=15 mant=6 (+-448) + e=1 + e=7/9
    ]
    for pack in normal_mixes:
        u16s, used_fast, took_nan = _emulate_w083_fp8_pack8_to_bf16x4(pack)
        assert used_fast is True
        assert took_nan is False
        assert u16s == [fp8_e4m3_u8_to_bf16_u16(b) for b in pack]

    # 3. Exhaustive check over all 256 E4M3 bytes at every lane 0..7 vs normal & subnormal neighbors
    for neighbor in (0x38, 0x48, 0x7E, 0x00, 0x07, 0x87):
        for lane in range(8):
            for b in range(256):
                pack = [neighbor] * 8
                pack[lane] = b
                u16s, used_fast, took_nan = _emulate_w083_fp8_pack8_to_bf16x4(pack)
                expect_zero = any(((x >> 3) & 0xF) == 0 for x in pack)
                expect_nan = any((x & 0x7F) == 0x7F for x in pack)
                assert used_fast == (not expect_zero)
                if used_fast:
                    assert took_nan == expect_nan
                for got, raw_b in zip(u16s, pack, strict=True):
                    ref = fp8_e4m3_u8_to_bf16_u16(raw_b)
                    if (raw_b & 0x7F) == 0x7F:
                        assert (got & 0x7FC0) == 0x7FC0
                    else:
                        assert got == ref


def test_cpu_compact_nibble_funnel_shift_window_and_csrc_contracts() -> None:
    # 1. Exhaustive compact 36-word (144B + 16B pad) funnel-shift window test across nib_off 0..286
    rng = random.Random(20261213)
    buf = bytes(rng.randint(0, 255) for _ in range(160))
    nibbles = []
    for byte_val in buf[:144]:
        nibbles.append(byte_val & 0xF)
        nibbles.append((byte_val >> 4) & 0xF)

    for nib_off in range(287):
        for bm16 in (0x0000, 0xFFFF, 0x0003, 0xC000, 0x3CF3, rng.randint(0, 0xFFFF)):
            esc_mask8 = bm16 & (bm16 >> 1) & 0x5555
            cnt = bin(esc_mask8).count("1")
            if nib_off + cnt > 287:
                continue
            ref = [1, 2, 3, 4, 5, 6, 7, 8]
            cur = nib_off
            for k in range(8):
                if ((bm16 >> (2 * k)) & 0x3) == 0x3:
                    ref[k] = nibbles[cur]
                    cur += 1

            got = [1, 2, 3, 4, 5, 6, 7, 8]
            if esc_mask8 != 0:
                w_idx = nib_off >> 3
                bit_sh = (nib_off & 7) << 2
                lo_w, hi_w = struct.unpack_from("<II", buf, w_idx * 4)
                esc_reg = ((lo_w | (hi_w << 32)) >> (bit_sh & 31)) & 0xFFFFFFFF
                for k in range(8):
                    if esc_mask8 & (1 << (2 * k)):
                        got[k] = esc_reg & 0xF
                        esc_reg >>= 4
            assert got == ref

    # 2. Split-K 12 MiB workspace ceiling contract
    max_ws_bytes = 12 * 1024 * 1024
    assert 8 * 8 * 262144 * 4 == 64 * 1024 * 1024 > max_ws_bytes
    assert 8 * 8 * 65536 * 4 == 16 * 1024 * 1024 > max_ws_bytes
    assert 8 * 8 * 4096 * 4 == 1 * 1024 * 1024 <= max_ws_bytes

    # 3. Source invariants when proprietary `csrc/` is present (gracefully skipped in public export)
    src_dir = csrc_bitmap_fp8_dir()
    if src_dir.is_dir():
        cuh_lines = [
            line
            for path in sorted(src_dir.glob("*.cuh"))
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("//")
        ]
        cuh_code = "\n".join(cuh_lines)
        cu = (src_dir / "bitmap_fp8_cuda.cu").read_text(encoding="utf-8")
        assert "em1_or >= 14u" not in cuh_code
        assert "BITMAP_FP8_PREFILL_ESC_W_STRIDE = 36" in cuh_code
        assert "kMaxSplitKWorkspaceBytes = 12ULL * 1024ULL * 1024ULL" in cu
        assert "launch_tc_smallm_bitmap_fp8<3, 4, 3" in cu


# ---------------------------------------------------------------------------
# GPU Execution Tests (SM >= 80)
# ---------------------------------------------------------------------------


def _assert_gemm_close(y_bf16, x_bf16, packed_weight, *, label: str) -> None:
    import torch
    import torch.nn.functional as F
    from bitloom_kernels.bitmap_fp8 import unpack_bitmap_fp8_from_gpu

    w_deq = unpack_bitmap_fp8_from_gpu(packed_weight, dequantize=True, out_dtype=torch.float32)
    ref_f32 = x_bf16.to(torch.float32) @ w_deq.T
    ref_bf16 = ref_f32.to(torch.bfloat16)

    y_bits = y_bf16.contiguous().view(torch.int16).to(torch.int32)
    r_bits = ref_bf16.contiguous().view(torch.int16).to(torch.int32)
    y_ord = torch.where(y_bits < 0, -0x8000 - y_bits, y_bits)
    r_ord = torch.where(r_bits < 0, -0x8000 - r_bits, r_bits)

    rms = float(ref_f32.square().mean().sqrt().item()) + 1e-8
    sig = ref_f32.abs() > (1e-3 * rms)
    max_ulp = int((y_ord - r_ord).abs()[sig].max().item()) if bool(sig.any().item()) else 0
    cos = float(
        F.cosine_similarity(
            y_bf16.reshape(-1, y_bf16.shape[-1]).float(),
            ref_f32.reshape(-1, ref_f32.shape[-1]),
            dim=-1,
        )
        .min()
        .item()
    )
    assert max_ulp <= 2, f"[{label}] max_ulp={max_ulp} > 2 (cos={cos:.8f})"
    assert cos > 0.99999, f"[{label}] cos={cos:.8f} <= 0.99999"


@_SKIP_GPU
def test_gpu_all_256_e4m3_codewords_0ulp_across_all_dispatch_tiers() -> None:
    import torch
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu
    from bitloom_kernels.ops import bitmap_fp8_gemm

    dev = torch.device("cuda:0")
    ref_u16 = [fp8_e4m3_u8_to_bf16_u16(b) for b in range(256)]
    eye = torch.eye(256, device=dev, dtype=torch.bfloat16)
    sc_ones = torch.ones((256, 2), device=dev, dtype=torch.bfloat16)

    for k_group in (256, 128):
        for force_escape in (False, True):
            raw = torch.full((256, 256), 0x38, device=dev, dtype=torch.uint8)  # e=7
            raw[:, 1::2] = 0x48  # e=9 (mixed e=7 & e=9 across every 8-weight group)
            if force_escape:
                raw[:, 0::3] = 0x30  # e=6
                raw[:, 1::3] = 0x38  # e=7
                raw[:, 2::3] = 0x40  # e=8 -> row dict is {6, 7, 8}
            for b in range(256):
                raw[b, b] = b

            pk = pack_bitmap_fp8_for_gpu(
                raw.view(torch.float8_e4m3fn),
                group_scales=sc_ones,
                k_group=k_group,
                per_row_dict=True,
            )
            m_tiers = (
                (1, 2, 3, 4, 8, 16, 17, 20, 24, 25, 32, 64, 96, 128, 256)
                if k_group == 256
                else (4, 128)
            )
            for m in m_tiers:
                for start in range(0, 256, m):
                    end = min(256, start + m)
                    x_slice = eye[start:end]
                    if x_slice.shape[0] < m:
                        pad = torch.zeros(
                            (m - x_slice.shape[0], 256), device=dev, dtype=torch.bfloat16
                        )
                        x_in = torch.cat([x_slice, pad], dim=0)
                    else:
                        x_in = x_slice
                    y = bitmap_fp8_gemm(x_in, pk)
                    y_u16 = (y.view(torch.int16).to(torch.int32) & 0xFFFF).cpu()
                    for b in range(start, end):
                        got = int(y_u16[b - start, b].item())
                        if (b & 0x7F) == 0x7F:
                            assert (got & 0x7FC0) == 0x7FC0, (
                                f"kg={k_group} esc={force_escape} M={m} NaN {b:#x} -> {got:#06x}"
                            )
                        elif b == 0x80:
                            assert (got & 0x7FFF) == 0, (
                                f"kg={k_group} esc={force_escape} M={m} -0.0 -> {got:#06x}"
                            )
                        else:
                            assert got == ref_u16[b], (
                                f"kg={k_group} esc={force_escape} M={m} {b:#04x}: "
                                f"{got:#06x} != {ref_u16[b]:#06x}"
                            )


@_SKIP_GPU
def test_gpu_dit_prefill_specializations_100pct_escape_and_cudagraph() -> None:
    import torch
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu
    from bitloom_kernels.ops import bitmap_fp8_gemm

    torch.manual_seed(20261213)
    dev = torch.device("cuda:0")
    n_rows, k_cols = 320, 1024

    # 1. Normal ~28% escape weight
    w_norm = torch.randn((n_rows, k_cols), device=dev, dtype=torch.bfloat16) * 0.03
    pk_norm = pack_bitmap_fp8_for_gpu(w_norm, k_group=256, per_row_dict=True)

    # 2. 0% escape weight (`ZERO_ESC=true` 36 KiB path)
    signs = torch.randint(0, 2, (n_rows, k_cols), device=dev, dtype=torch.int32) << 7
    mants = torch.randint(0, 8, (n_rows, k_cols), device=dev, dtype=torch.int32)
    exps_z = torch.randint(6, 9, (n_rows, k_cols), device=dev, dtype=torch.int32)
    sc_grp = torch.ones((n_rows, k_cols // 128), device=dev, dtype=torch.bfloat16) * 0.02
    sc_row1 = torch.full((n_rows, 1), 0.025, device=dev, dtype=torch.bfloat16)
    fp8_z = (signs | (exps_z << 3) | mants).to(torch.uint8).view(torch.float8_e4m3fn)
    pk_zero = pack_bitmap_fp8_for_gpu(fp8_z, group_scales=sc_grp, k_group=256, per_row_dict=True)
    pk_zero_gs1 = pack_bitmap_fp8_for_gpu(
        fp8_z, group_scales=sc_row1, k_group=256, per_row_dict=True
    )
    assert pk_zero.num_escapes == 0 and pk_zero_gs1.num_escapes == 0

    # 3. Per-row scale (`GS_STRIDE_ONE=true`) with non-zero escapes
    fp8_norm = w_norm.to(torch.float8_e4m3fn)
    pk_norm_gs1 = pack_bitmap_fp8_for_gpu(
        fp8_norm, group_scales=sc_row1, k_group=256, per_row_dict=True
    )
    assert pk_norm_gs1.num_escapes > 0

    # 4. Unaligned `s_off & 31` + 100% 256-escape blocks stressing word 35 of compact nibble scratch
    exps_unaligned = torch.randint(6, 9, (n_rows, k_cols), device=dev, dtype=torch.int32)
    # Give rows 0..31 odd escape counts (1..31) so subsequent rows start at every bb in 0..31!
    for r in range(32):
        exps_unaligned[r, : (r % 31) + 1] = 2
    exps_unaligned[256:, :] = 2  # 100% block escape under global dict {6, 7, 8}
    fp8_full = (signs | (exps_unaligned << 3) | mants).to(torch.uint8).view(torch.float8_e4m3fn)
    pk_full = pack_bitmap_fp8_for_gpu(
        fp8_full, group_scales=sc_grp, k_group=256, per_row_dict=False
    )

    for tag, pk in (
        ("norm", pk_norm),
        ("zero_esc", pk_zero),
        ("zero_esc_gs1", pk_zero_gs1),
        ("norm_gs1", pk_norm_gs1),
        ("unaligned_100pct_esc", pk_full),
    ):
        for m in (20, 32, 64, 128, 131, 512):
            x = torch.randn((m, k_cols), device=dev, dtype=torch.bfloat16) * 0.5
            y = bitmap_fp8_gemm(x, pk)
            _assert_gemm_close(y, x, pk, label=f"{tag}_M{m}")

    # 5. Cold CUDAGraph capture & replay on M=20 (Small-M MT=3) and M=256 (DiT 128x64 2-CTA)
    for m_cg in (20, 256):
        sx = torch.randn((m_cg, k_cols), device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize(dev)
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            sy = bitmap_fp8_gemm(sx, pk_norm)
        torch.cuda.current_stream(dev).wait_stream(side)

        nx = torch.randn((m_cg, k_cols), device=dev, dtype=torch.bfloat16) * 0.7
        sx.copy_(nx)
        graph.replay()
        torch.cuda.synchronize(dev)
        assert torch.equal(sy, bitmap_fp8_gemm(nx, pk_norm))


@_SKIP_GPU
def test_gpu_m17_to_24_smallm_tc_and_large_n_splitk_workspace_cap() -> None:
    import torch
    from bitloom_kernels.bitmap_fp8 import pack_bitmap_fp8_for_gpu
    from bitloom_kernels.ops import bitmap_fp8_gemm

    torch.manual_seed(20261214)
    dev = torch.device("cuda:0")

    # 1. MLA narrow / mid / deep-K numerical parity across M=17..24 (`M_TILES=3` Small-M TC)
    for n_rows, k_cols in ((512, 2048), (512, 4096), (2048, 2048), (512, 12288)):
        w = torch.randn((n_rows, k_cols), device=dev, dtype=torch.bfloat16) * (k_cols**-0.5)
        pk = pack_bitmap_fp8_for_gpu(w, k_group=256, per_row_dict=True)
        for m in (17, 19, 20, 23, 24):
            x = torch.randn((m, k_cols), device=dev, dtype=torch.bfloat16) * 0.5
            y = bitmap_fp8_gemm(x, pk)
            _assert_gemm_close(y, x, pk, label=f"mla_{n_rows}x{k_cols}_M{m}")

    # 2. Large-N + K>=12288 (`num_k_blocks=48`) M=8 Split-K workspace ceiling (<= 12 MiB, actual 0B)
    for n_big in (65536, 262144):
        k_big = 12288
        kb = k_big // 256
        sm_t = torch.zeros((n_big, kb, 128), device=dev, dtype=torch.uint8)
        bm_t = torch.zeros((n_big, kb, 16), device=dev, dtype=torch.uint32)
        bm_t[0, 0, 0] = 0x3  # 1 valid escape at (row=0, kb=0, col=0) so total_esc_bytes > 0
        dict_t = torch.tensor([6, 7, 8], device=dev, dtype=torch.uint8)
        esc_t = torch.full((16,), 0x77, device=dev, dtype=torch.uint8)  # escape exp=7 (1.0)
        bo_t = torch.ones((n_big * kb + 1,), device=dev, dtype=torch.uint32)
        bo_t[0] = 0
        gs_t = torch.ones((n_big, k_big // 128), device=dev, dtype=torch.bfloat16) * 0.5
        x_big = torch.ones((8, k_big), device=dev, dtype=torch.bfloat16)

        # Warmup once so allocator / kernel attributes settle
        _ = bitmap_fp8_gemm(x_big, sm_t, bm_t, dict_t, esc_t, bo_t, gs_t)
        torch.cuda.synchronize(dev)

        torch.cuda.reset_peak_memory_stats(dev)
        base_mem = torch.cuda.memory_allocated(dev)
        y_big = bitmap_fp8_gemm(x_big, sm_t, bm_t, dict_t, esc_t, bo_t, gs_t)
        torch.cuda.synchronize(dev)
        peak_mem = torch.cuda.max_memory_allocated(dev)
        y_bytes = y_big.numel() * y_big.element_size()
        ws_bytes = max(0, peak_mem - base_mem - y_bytes)
        assert ws_bytes <= 12 * 1024 * 1024, (
            f"N={n_big} K={k_big} M=8 allocated {ws_bytes / (1024**2):.2f} MiB > 12 MiB cap"
        )
        assert ws_bytes == 0, (
            f"Expected SK=1 (0 B workspace) on saturated N={n_big}, got {ws_bytes} B"
        )
        # Every weight has sign=0, mant=0, exp=6 (0.5) except col 0 exp=7 (1.0), scale=0.5:
        # row sum = 0.5 * (1.0 + 12287 * 0.5) = 3072.25 -> BF16 RN = 3072.0
        assert torch.all(y_big == 3072.0)

        del sm_t, bm_t, dict_t, esc_t, bo_t, gs_t, x_big, y_big
        torch.cuda.empty_cache()
