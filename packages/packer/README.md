# bitloom-packer

Calibration-free weight distribution analyzers, SINQ variance equalization, offline BitLoom Gold v2 (`format_version="0.2"`) checkpoint encoders, and the `bitloom` CLI for the [BitLoom v2](../../README.md) engine.

## Highlights

- **One-Command Format v2 Packing**: `bitloom pack-gold <bf16-model> --format-version 0.2 --output-dir <out>` encodes Dense & 3D MoE checkpoints directly from native BF16 masters (with 0-ULP `bitmap_bf16` throat/draft protection and optional `qat_mxfp4_v2` lossless transcode for native ≤4-bit QAT weights).
- **Nonlinear Block-Byte RD Water-Filling (`gamma=1.5`)**: Jointly optimizes per-row/block scale allocation against true `escape_int7_v2` 4/5/6-bit physical byte cost with outlier guarding (`-5.05%` bpw vs v1 at higher SQNR and `-10.1%` lower KL).
- **Fast Cross-Layer SINQ**: Convergence early stopping (`tol=1e-2`, `1.5×` faster at `+0.0000 dB` delta), zero-centered RMSNorm absorption guards, and atomic `safetensors` publishing.
- **CLI Subcommands**: `simulate`, `inspect`, `moe-budget`, `pack`, `pack-gold` (with `--format-version 0.1|0.2`).
