# bitloom-packer

Calibration-free weight distribution analyzers, offline **BitLoom Gold** (`lut5_sel`), **BitLoom Silver** (`lut4_silver`, MoE-only), and **BitLoom Diamond** (`bitmap_bf16` / `bitmap_fp8` / `qat_mxfp4`) checkpoint encoders, and the `bitloom` CLI for the [BitLoom](../../README.md) engine (`vLLM 0.35.0`).

## Highlights

- **Pure-PyTorch GPU Acceleration on Open-Core**: Install with `uv sync --package bitloom-packer --extra gpu` to accelerate offline packing on GPU without proprietary CUDA sources (`csrc/`); plain `uv sync` runs pure-CPU NumPy.
- **BitLoom Gold (`bitloom pack-gold`)**: Default flagship tier using fixed-width `Selectable E4M3 LUT5` (`lut5_sel`, `NO_SINQ`, `~5.09–5.14 bpw`, `27.0–27.5 dB`) for both Dense and MoE checkpoints, with 0-ULP `bitmap_bf16` throat/draft protection and lossless `qat_mxfp4` transcode for native ≤4-bit QAT weights.
- **BitLoom Silver (`bitloom pack-silver`)**: MoE-only compact tier using fixed-width `lut4_silver` (`4.34375 bpw`, zero variable-length escape stream, zero `K=704` padding) on routed experts while keeping Dense and Shared MLP at **Gold** (pure-dense models are refused and guided to `pack-gold`).
- **CLI Subcommands**: `pack-gold`, `pack-silver`, `inspect`, `simulate`, `moe-budget`, `pack` — with atomic `safetensors` publishing.
