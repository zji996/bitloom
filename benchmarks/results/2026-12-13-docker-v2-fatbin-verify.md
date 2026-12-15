# `bitloom/vllm-bitloom:v2` Phase 7 0-Spill Multi-SM Fatbin Build, Zero-`csrc/` Audit & Zero-`nvcc` GPU Verification

- **Date**: 2026-12-13 (`W088`)
- **Base Image**: `vllm/vllm-openai:v0.34.0` (`sha256:0372147e2b3d`, Python `3.12.3`, PyTorch `2.14.0+cu130`, CUDA `13.0`, `vllm==0.34.0`)
- **Built Runtime Image**: `bitloom/vllm-bitloom:v2` & `bitloom/vllm-bitloom:v0.34.0-v2` (`sha256:00481feabbac`)
- **Target Fatbin Architectures**: `sm_80;sm_86;sm_89;sm_90;sm_120` (Ampere A100/RTX 30xx, Ada RTX 40xx/L40S, Hopper H100/H200, Blackwell RTX 50xx)
- **Verification GPU**: 1× NVIDIA GeForce RTX 3080 20GB (`sm_86`, `--gpus '"device=1"'`, peak allocated VRAM `24.55 MiB`)
- **Scope**: Local build, security audit, and real-GPU verification only (**not pushed** to GHCR or any remote registry).

---

## 1. Build Summary & Image Size Delta

Exact build command executed without `--target` (verifying that the default final stage terminates at the zero-`csrc/` Open-Core `runtime` image while compiling all Phase 7 Format v2 0-Spill `.cuh` kernels across 5 SM architectures):

```bash
DOCKER_BUILDKIT=1 docker build \
  --progress=plain \
  -f docker/Dockerfile.vllm-bitloom \
  -t bitloom/vllm-bitloom:v2 \
  -t bitloom/vllm-bitloom:v0.34.0-v2 \
  --build-arg BITLOOM_CUDA_ARCHS="sm_80;sm_86;sm_89;sm_90;sm_120" \
  --build-arg BITLOOM_STRIP_CSRC=1 \
  --build-arg MAX_JOBS=8 \
  .
```

| Metric | Value | Notes |
|---|---:|---|
| **End-to-End Docker Build Time** | **`417 s` (`6m 57s`)** | Stage 1 5-SM fatbin compilation took `410.6 s` (`408.76 s` across 5 extensions) with `MAX_JOBS=8` + `nvcc --threads=5` |
| **Upstream Base Image (`vllm/vllm-openai:v0.34.0`)** | `25,732,956,339 B` (`25.73 GB`) | `sha256:0372147e2b3d` |
| **Built Image (`bitloom/vllm-bitloom:v2` / `:v0.34.0-v2`)** | `25,880,699,169 B` (`25.88 GB`) | `sha256:00481feabbac` (previous `:v0.34.0` preserved intact) |
| **Net BitLoom Overhead** | **`+147,742,830 B` (`+140.90 MiB`)** | `135.90 MiB` 5-SM fatbin `.so` bundle + `~5.0 MiB` pure-Python wheels & 14-file overlay |
| **14-File `vllm-bitloom` Surgical Overlay** | **`14/14 APPLIED & VERIFIED` (`0.4 s`)** | Strict `vLLM==0.34.0` version + SHA-256 match against upstream container |

### Per-Extension Multi-SM Fatbin Artifacts (`/opt/bitloom/prebuilt/manifest.json`)

[`scripts/build_fatbin_cache.py`](../../scripts/build_fatbin_cache.py) was minimally extended so `_verify_ops_registered()` verifies both schema-v1 ops and all 6 new Phase 7 Format v2 `torch.ops.bitloom.*` bindings (`escape_int7_v2_gemm`, `escape_int7_v2_moe_gemm`, `escape_int7_v2_moe_gemm_out`, `bitmap_bf16_v2_gemm`, `bitmap_bf16_v2_merged_gemm`, `qat_mxfp4_v2_gemm`) at build time without breaking schema-v1 dry-run compatibility.

All 5 extensions compiled cleanly, stripped build intermediates (`7` intermediate artifacts cleaned per extension), passed build-time symbol registration (`verified_ops=true`), and passed `cuobjdump --list-elf` verification confirming embedded `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120` cubins in every `.so`:

| Extension | Registered Ops (Total / v2) | Compile Time | `.so` Size | Embedded `cuobjdump` Cubins | `.so` SHA-256 (prefix) |
|---|---:|---:|---:|---|---|
| `escape_int6` | `15` (`+3` v2: `escape_int7_v2_*`) | `218.80 s` | `48,733,720 B` (`46.48 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `fb2ca83dacd0` |
| `bitmap_bf16` | `4` (`+2` v2: `bitmap_bf16_v2_*`) | `58.20 s` | `12,423,928 B` (`11.85 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `05714c1a4246` |
| `bitmap_fp8` | `1` (W083 0-Spill) | `45.18 s` | `12,137,688 B` (`11.58 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `de30fb166c4a` |
| `afp8_prefill` | `3` (W074 SM89+ FP8 MMA) | `45.99 s` | `27,409,248 B` (`26.14 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `06d43d5f7dde` |
| `qat_mxfp4` | `2` (`+1` v2: `qat_mxfp4_v2_gemm`) | `40.58 s` | `41,801,112 B` (`39.86 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `868b172e4828` |
| **Total** | **`25` ops (all v1 + v2)** | **`408.76 s`** | **`142,505,696 B` (`135.90 MiB`)** | **All 5 SMs in 5/5 `.so`** | `manifest.json` schema v1 |

---

## 2. Zero-`csrc/` Open-Core Security & `nvcc` Audit

| Audit Check | Command / Scope | Result |
|---|---|---|
| BitLoom package dirs + `/opt/bitloom` source scan | `find $BITLOOM_PATHS /opt/bitloom \( -name "*.cu" -o -name "*.cuh" -o -name "*.cpp" -o -name "*.cc" -o -name "*.cxx" -o -name "*.ptx" -o -name "*.cubin" -o -name "csrc" \)` | **0 matches (`PASS`)** |
| Full `/` BitLoom `csrc` & v1/v2 kernel source scan | All `escape_int6`/`escape_int7`/`bitmap_bf16`/`bitmap_fp8`/`afp8_prefill`/`qat_mxfp4` `.cu/.cuh` + `*/bitloom*/csrc*` across `/` | **0 matches (`PASS`)** |
| OCI layer history audit | `docker history --no-trunc bitloom/vllm-bitloom:v2 \| grep -iE 'csrc\|\.cu\b\|\.cuh\b'` | **0 matches (`PASS`)** |
| Pre-push GHCR audit (`scripts/publish_ghcr.sh`) | `audit_zero_csrc_image` on `:v2` and `:v0.34.0-v2` (no push) | **`AUDIT_OK extensions=5 archs=['sm_80', 'sm_86', 'sm_89', 'sm_90', 'sm_120']`** |
| Zero-`nvcc` runtime isolation | Upstream `vllm/vllm-openai:v0.34.0` ships `nvcc` under `/usr/local/cuda/bin` and `nvidia/cu13/bin`; masked with read-only empty `tmpfs` during GPU verification | **`shutil.which("nvcc") is None` & zero-compile boot (`PASS`)** |

---

## 3. Container Real-GPU Zero-`nvcc` Numerical & vLLM v2 Verification

Executed via the default container entrypoint (`/opt/bitloom/entrypoint.sh`, which verifies the 14-file overlay on startup before `exec`) with `--gpus '"device=1"'`, `NVIDIA_VISIBLE_DEVICES=1`, `BITLOOM_PREBUILT_KERNELS_DIR=/opt/bitloom/prebuilt`, and both `/usr/local/cuda/bin` and `/usr/local/lib/python3.12/dist-packages/nvidia/cu13/bin` masked with read-only empty `tmpfs` mounts:

- **Zero-Compile Guards**:
  - `shutil.which("nvcc") is None` (`PASS`)
  - `jit.detect_nvidia_cuda_home("13.0") is None` (`PASS`)
  - `not jit.csrc_root_dir().exists()` (`PASS`)
  - `jit.compile_kernel_extension` monkeypatched to fail-fast `AssertionError` (`PASS` — never called)
- **Cold Import & Load Latency**:
  - `import bitloom_kernels`: **`19.08 ms`**
  - Load all **5 prebuilt `.so` extensions (25 `torch.ops.bitloom.*` ops)** from `/opt/bitloom/prebuilt`: **`121.50 ms`**
  - Combined `import + 5-extension load`: **`140.58 ms`** (zero compilation, peak VRAM `24.55 MiB`)

### Real RTX 3080 (`sm_86`) Numerical Verification vs FP32→BF16 Reference

| Kernel / Mode | Shape (`M × N × K` / MoE) | Finite | Cosine Similarity | Rel-L2 Error | Max Abs Error | Status |
|---|---|---|---:|---:|---:|---|
| `escape_int7_v2_gemm` (LUT7 + SINQ) | `1 × 256 × 512` | `True` | `0.999996` | `0.002789` | `0.125000` | **PASS** |
| `escape_int7_v2_gemm` (LUT7 + SINQ) | `16 × 256 × 512` | `True` | `0.999996` | `0.002666` | `0.250000` | **PASS** |
| `escape_int7_v2_moe_gemm` (3D MoE + SINQ) | `E=4, pairs=16, 256 × 512` | `True` | `0.999997` | `0.002530` | `0.125000` | **PASS** |
| `escape_int7_v2_moe_gemm_out` (`out=`) | `E=4, pairs=16, 256 × 512` | `True` | `0.999997` | `0.002530` | `0.125000` | **PASS** |
| `qat_mxfp4_v2_gemm` (Top-7 UE8M0) | `1 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `qat_mxfp4_v2_gemm` (Top-7 UE8M0) | `16 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_bf16_gemm` (v1, 0-ULP) | `1 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_bf16_gemm` (v1, 0-ULP) | `16 × 256 × 512` | `True` | `1.000000` | `0.000013` | `0.001953` | **PASS** |
| `bitmap_bf16_v2_gemm` (v2 dual-stream) | `1 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_bf16_v2_gemm` (v2 dual-stream) | `16 × 256 × 512` | `True` | `1.000000` | `0.000013` | `0.001953` | **PASS** |
| `bitmap_bf16_v2_merged_gemm` (v2 merged) | `1 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_bf16_v2_merged_gemm` (v2 merged) | `16 × 256 × 512` | `True` | `1.000000` | `0.000013` | `0.001953` | **PASS** |
| `bitmap_bf16_embedding` | `4 × 512` lookup | `True` | `1.000000` | `0.000000` | `0 ULP` | **PASS** |
| `bitmap_fp8_gemm` (W083 0-Spill) | `1 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_fp8_gemm` (W083 0-Spill) | `16 × 256 × 512` | `True` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `afp8_prefill` (3 ops: `escape_int6_esc6_afp8_prefill_gemm`, `bitmap_fp8_afp8_prefill_gemm`, `escape_int6_esc6_afp8_moe_gemm`) | SM89+ FP8 MMA | — | Loaded & registered | — | — | **LOAD/OP PASS** (`sm_86 < sm_89`, `cuobjdump` confirmed 5-SM cubins) |

### `vllm==0.34.0` + `bitloom_vllm` Plugin & Format v2 Config Verification

- `vllm.__version__ == "0.34.0"` (`PASS`)
- `"bitloom" in QUANTIZATION_METHODS` & `get_quantization_config("bitloom") is BitLoomQuantConfig` (`PASS`)
- `BitLoomQuantConfig.from_config({"format_version": "0.2"})`:
  - `bitloom_config.format_version == "0.2"` (`PASS`)
  - `bitloom_config.default_layer_spec.escape_value_bits == 6`, `logical_bits == 7`, `k_group == 256` (`PASS`)
- `ParallelLMHead.get_weight_or_dequantize`, `vllm.model_executor.models.gemma4`, `gemma4_mtp.Gemma4MTP`, `vllm.v1.worker.extensible_kv_cache`, and `vllm.v1.worker.gpu_worker.Worker._acquire_auto_kv_lock` present (`PASS`)
- `apply_vllm_bitloom_overlay.verify_overlay(...)` confirmed `verified=True`, `file_count=14` (`PASS`)

---

## 4. Static Gates & Non-Executed Items

- Pure-CPU Docker/fatbin unit tests: `uv run --no-sync pytest tests/test_docker_and_fatbin.py` (`PASS`)
- Repository static & sanitization gate: `./scripts/check.sh` (`PASS`)
- Open-Core public export manifest check: `python3 scripts/export_public_repo.py --dry-run` (`0 unlisted`, `PASS`)
- **Not executed**:
  - `docker push` to GHCR or any remote registry (prohibited pending explicit user confirmation);
  - Runtime execution of `afp8_prefill` kernels on SM89/SM90/SM120 hardware (local verification GPU is Ampere `sm_86`; load, 3-op registration, and embedded 5-SM `cuobjdump` cubins were all verified).
