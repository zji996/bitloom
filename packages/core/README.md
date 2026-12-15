# bitloom-core

Zero-dependency pure-Python IR schema, Format v1 (`"0.1"`) & Format v2 (`"0.2"`) bit-exact reference codecs, and hardware capability registry for the [BitLoom v2](../../README.md) engine.

## Highlights

- **Format v1 & v2 IR (`bitloom_core.schema`)**: Unified `BitLoomConfig` (`format_version="0.1"|"0.2"`), tensor suffix constants (`TENSOR_SUFFIX_*`), and strict `"0.2"` validation (`logical_bits=7`, `escape_value_bits=6`).
- **Format v2 Bit-Exact Reference Codecs (`bitloom_core.format_v2`)**:
  - `escape_int7_v2`: Dynamic 4/5/6-bit block escape packing with 64-block paged fused `u14 + 2b mode` hierarchical offsets (eliminating `.block_tail_modes`), LSB-sign `FP8-E4M3` aligned 64-entry LUT (`±120`), and 4B zero guard padding (`pad4(L)`).
  - `qat_mxfp4_v2`: Bit-exact 0-ULP 4-bit E2M1 preservation with Top-7 UE8M0 dictionary compression (`4.25 → 4.0938 bpw`).
  - `bitmap_bf16_v2` & `bitmap_fp8_v2`: 0-ULP exponent-bitmap codecs with `256-block + u16` hierarchical offsets and zero-unpack TP N/K slicing.
- **Format Spec**: See [docs/reference/format-spec.md](../../docs/reference/format-spec.md).
