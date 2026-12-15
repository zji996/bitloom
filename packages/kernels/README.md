# bitloom-kernels

Cross-generation fused CUDA kernels (Format v1 & v2, 100% `0B/0B` register spill across `sm_86`/`sm_89`/`sm_120`), startup `<2 ms` capability probe, execution dispatcher, and zero-`csrc/` precompiled 5-SM fatbin loader for the [BitLoom v2](../../README.md) engine.

## Highlights

- **All 25 Registered `torch.ops.bitloom.*` Operators** across 5 extensions (verified 100% `0B` spill on `sm_86`, `sm_89`, and `sm_120`):
  - `escape_int6` (**15 ops**, incl. v2 Dense `escape_int7_v2_gemm` & 3D MoE `escape_int7_v2_moe_gemm` / `_out` with 56 kernel entries)
  - `bitmap_bf16` (**4 ops**, incl. `bitmap_bf16_v2_gemm`, `bitmap_bf16_v2_merged_gemm`, and 0-ULP `bitmap_bf16_embedding`)
  - `bitmap_fp8` (**1 op**, 2-CTA Video DiT kernel `44.0 TFLOPS`, `45 KiB` SMEM, `0 MiB` split-K spike)
  - `afp8_prefill` (**3 ops**, SM89+ FP8 Tensor Core prefill for Dense, `bitmap_fp8`, and Grouped MoE with L2 pre-quantization)
  - `qat_mxfp4` (**2 ops**, v1 + `qat_mxfp4_v2_gemm` Top-7 UE8M0 dual-register `PRMT`)
- **Zero-`csrc/` 5-SM Fatbin Runtime**: Loads precompiled `.so` bundles (`sm_80;sm_86;sm_89;sm_90;sm_120`) via `BITLOOM_PREBUILT_KERNELS_DIR` in `140.6 ms` with zero `nvcc` required. See [docs/reference/open-core-release.md](../../docs/reference/open-core-release.md).
