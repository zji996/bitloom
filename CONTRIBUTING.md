# Contributing to BitLoom

Thank you for your interest in contributing to **BitLoom**! BitLoom is a single-path `WxA16` (BF16 primary) weight compression, QAT transcoding, and fused CUDA decode engine for vLLM.

## Repository Layout

BitLoom is organized as a `uv` multi-package workspace:

- `packages/core` (`bitloom-core`): Zero-dependency pure-Python IR schema, reference bit-packing, and capability registry.
- `packages/packer` (`bitloom-packer`): Calibration-free weight analysis, SINQ normalization, offline encoders, and the `bitloom` CLI.
- `packages/kernels` (`bitloom-kernels`): Cross-generation fused CUDA kernels (`lut5_sel`, `lut4_silver`, `escape_int6`/`escape_int7`, `bitmap_bf16`, `bitmap_fp8`, `qat_mxfp4`, `afp8_prefill`) and dispatcher.
- `packages/vllm-plugin` (`bitloom-vllm`): Out-of-Tree vLLM quantization plugin and compatibility layer.

## Development Setup

### Using `uv` (Recommended)

```bash
uv sync
./scripts/verify.sh
```

### Using `pip` (Editable Install, Python 3.10–3.12+)

```bash
python3 -m venv .venv
source .venv/bin/activate
# Online editable install:
pip install -e packages/core -e packages/packer -e packages/kernels -e packages/vllm-plugin
# Offline / --no-build-isolation (pre-install hatchling + editables + numpy):
pip install hatchling editables numpy
pip install --no-deps --no-build-isolation -e packages/core -e packages/packer -e packages/kernels -e packages/vllm-plugin
pip install pytest ruff
```

For GPU kernel JIT compilation, install PyTorch with CUDA 12.x or 13.x plus `ninja` (and `nvidia-cuda-nvcc-cu12` / `nvidia-cuda-nvcc-cu13` if a matching system `nvcc` is not on `CUDA_HOME`).

## Quality Gates

Before opening a pull request, make sure all checks pass:

```bash
# Static checks: context audit, ADR index, sanitization guard, ruff lint & format
./scripts/check.sh

# Full local verification gate (force full run without cache)
ITERATION_SPEED_FORCE=1 ./scripts/verify.sh
```

### Key Architectural Guidelines

1. **Zero heavy top-level imports**: Importing `bitloom_core`, `bitloom_packer`, `bitloom_kernels`, or `bitloom_vllm` at top level must never eagerly import `torch`, `vllm`, `safetensors`, or `transformers`.
2. **Sanitization guard**: Never commit private IP addresses, personal filesystem paths (`/home/<user>`, internal mounts), internal hostnames, or credentials. `scripts/check_sanitization.py` enforces this automatically in `./scripts/check.sh`.
3. **Single-path `WxA16` & BitLoom Gold principles**: Keep changes aligned with the architecture invariants in [`README.md`](README.md), [`docker/README.md`](docker/README.md), and [`docs/reference/format-spec.md`](docs/reference/format-spec.md).
4. **Python 3.10+ compatibility**: Keep library code compatible with Python 3.10–3.12+.

## Licensing

By submitting a pull request or contribution to BitLoom, you agree that your contribution will be licensed under the [Apache License, Version 2.0](LICENSE).
