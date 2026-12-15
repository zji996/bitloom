# `bitloom/vllm-bitloom:v0.34.0` Multi-SM Fatbin Build, Zero-`csrc/` Audit & Zero-`nvcc` GPU Verification

- **Date**: 2026-12-12 (`W056`)
- **Base Image**: `vllm/vllm-openai:v0.34.0` (`sha256:0372147e2b3d`, Python `3.12.3`, PyTorch `2.14.0+cu130`, CUDA `13.0`, `nvcc V13.0.88`, `vllm==0.34.0`)
- **Built Runtime Image**: `bitloom/vllm-bitloom:v0.34.0` (`sha256:3928de398098`)
- **Target Fatbin Architectures**: `sm_80;sm_86;sm_89;sm_90;sm_120` (Ampere A100/RTX 30xx, Ada RTX 40xx/L40S, Hopper H100/H200, Blackwell RTX 50xx)
- **Verification GPU**: 1× NVIDIA GeForce RTX 3080 20GB (`sm_86`, `--gpus '"device=0"'`, peak allocated VRAM `19.10 MiB`)

---

## 1. Build Summary & Image Size Delta

Exact build command executed without `--target` (verifying that the default final stage terminates at the zero-`csrc/` Open-Core `runtime` image):

```bash
DOCKER_BUILDKIT=1 docker build \
  --progress=plain \
  -f docker/Dockerfile.vllm-bitloom \
  -t bitloom/vllm-bitloom:v0.34.0 \
  --build-arg BITLOOM_CUDA_ARCHS="sm_80;sm_86;sm_89;sm_90;sm_120" \
  --build-arg BITLOOM_STRIP_CSRC=1 \
  --build-arg MAX_JOBS=8 \
  .
```

| Metric | Value | Notes |
|---|---:|---|
| **End-to-End Docker Build Time** | **`294 s` (`4m 54s`)** | Stage 1 5-SM fatbin compilation took `288.6 s` with `MAX_JOBS=8` + `nvcc --threads=5` |
| **Upstream Base Image (`vllm/vllm-openai:v0.34.0`)** | `25,732,956,339 B` (`25.73 GB`) | `sha256:0372147e2b3d` |
| **Built Image (`bitloom/vllm-bitloom:v0.34.0`)** | `25,879,266,338 B` (`25.88 GB`) | `sha256:3928de398098` |
| **Net BitLoom Overhead** | **`+146,309,999 B` (`+139.53 MiB`)** | `136.80 MiB` 5-SM fatbin `.so` bundle + `~2.7 MiB` pure-Python wheels & 11-file overlay |
| **11-File `vllm-bitloom` Surgical Overlay** | **`11/11 APPLIED & VERIFIED` (`0.3 s`)** | Strict `vLLM==0.34.0` version + SHA-256 match against upstream container |

### Per-Extension Multi-SM Fatbin Artifacts (`/opt/bitloom/prebuilt/manifest.json`)

All 5 extensions compiled cleanly, stripped build intermediates (`7` intermediate artifacts cleaned per extension), registered all 15 `torch.ops.bitloom.*` bindings (`verified_ops=true`), and passed `cuobjdump --list-elf` verification confirming embedded `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120` cubins in every `.so`:

| Extension | Ops Registered | Compile Time | `.so` Size | Embedded `cuobjdump` Cubins | `.so` SHA-256 (prefix) |
|---|---:|---:|---:|---|---|
| `escape_int6` | `8` | `104.91 s` | `26,910,432 B` (`25.66 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `192b6a21da94` |
| `bitmap_bf16` | `2` | `39.33 s` | `41,355,000 B` (`39.44 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `b0aafd2bcd36` |
| `bitmap_fp8` | `1` | `39.91 s` | `34,597,584 B` (`33.00 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `cf1b2f0a05f1` |
| `afp8_prefill` | `3` | `70.92 s` | `18,973,728 B` (`18.09 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `72376203f2e5` |
| `qat_mxfp4` | `1` | `31.81 s` | `21,609,160 B` (`20.61 MiB`) | `sm_80 sm_86 sm_89 sm_90 sm_120` | `d798ac054fc0` |
| **Total** | **`15` ops** | **`286.88 s`** | **`143,445,904 B` (`136.80 MiB`)** | **All 5 SMs in 5/5 `.so`** | `manifest.json` schema v1 |

### Real Build Defects Found & Fixed During Live Build

1. **Default Final Stage `csrc/` Leak Fixed ([`docker/Dockerfile.vllm-bitloom`](../../docker/Dockerfile.vllm-bitloom))**: Previously, `FROM runtime AS dev` appeared last in the Dockerfile, causing default `docker build` (without `--target runtime`) to build `dev` and copy `packages/kernels/csrc` into `/opt/bitloom/csrc`. Refactored to `runtime-base` → optional `runtime-csrc-0` (`dev`) / `runtime-csrc-1` → final default stage `FROM runtime-csrc-${BITLOOM_STRIP_CSRC} AS runtime`, so default builds (`BITLOOM_STRIP_CSRC=1`) skip `dev` completely with zero `csrc/` in any OCI layer. Added regression guard in [`tests/test_docker_and_fatbin.py`](../../tests/test_docker_and_fatbin.py).
2. **Wheel-First `builder` Install (Zero `editables` Dependency)**: Editable `pip install --no-build-isolation -e ./packages/core` failed inside `vllm/vllm-openai:v0.34.0` because `hatchling` requires `editables` for PEP 660 editable hooks. Switched `builder` to build the 4 pure-Python wheels first, install those exact wheels, and pass `BITLOOM_CSRC_DIR="/build/bitloom/packages/kernels/csrc"` to `scripts/build_fatbin_cache.py`.
3. **Offline-Friendly Frontend**: Removed the unused `# syntax=docker/dockerfile:1.7` directive (zero 1.7-only features used) so BuildKit does not block on external Docker Hub frontend metadata resolution.
4. **Multi-SM `nvcc --threads` Acceleration ([`packages/kernels/src/bitloom_kernels/jit.py`](../../packages/kernels/src/bitloom_kernels/jit.py))**: Automatically passes `--threads=min(MAX_JOBS, len(archs))` when compiling multi-SM fatbins, reducing 5-SM compilation to under 5 minutes.

---

## 2. Zero-`csrc/` Open-Core Security Audit

| Audit Check | Command / Scope | Result |
|---|---|---|
| Exact `csrc` & `escape_int6*.cu` filesystem scan | `find / -path "*/bitloom_kernels/csrc*" -o -name "*escape_int6*.cu"` | **0 matches (`PASS`)** |
| Extended all-5-extension source scan across `/` | All `escape_int6`/`bitmap_bf16`/`bitmap_fp8`/`afp8_prefill`/`qat_mxfp4` `.cu/.cuh` + `*/csrc*` | **0 matches (`PASS`)** |
| `/opt/bitloom` & `site-packages/bitloom_*` source scan | `*.cu`, `*.cuh`, `*.cpp`, `*.cc`, `*.cxx`, `*.ptx`, `*.cubin`, `csrc` | **0 matches (`PASS`)** |
| OCI layer history audit | `docker history --no-trunc bitloom/vllm-bitloom:v0.34.0 \| grep -i csrc` | **0 matches (`PASS`)** |
| Pre-push GHCR script live audit | `scripts/publish_ghcr.sh` `audit_zero_csrc_image` against built image | **`AUDIT_OK extensions=5 archs=['sm_80', 'sm_86', 'sm_89', 'sm_90', 'sm_120']`** |

---

## 3. Container Real-GPU Zero-`nvcc` Numerical & vLLM Overlay Verification

Executed via the default container entrypoint (`/opt/bitloom/entrypoint.sh`, which runs startup overlay verification before `exec`) with `--gpus '"device=0"'`, `NVIDIA_VISIBLE_DEVICES=0`, `BITLOOM_PREBUILT_KERNELS_DIR=/opt/bitloom/prebuilt`, and **both `/usr/local/cuda/bin` and `nvidia/cu13/bin` masked with read-only empty `tmpfs` mounts**:

- **Zero-Compile Guards**:
  - `shutil.which("nvcc") is None` (`PASS`)
  - `jit.detect_nvidia_cuda_home("13.0") is None` (`PASS`)
  - `not jit.csrc_root_dir().exists()` (`PASS`)
  - `jit.compile_kernel_extension` monkeypatched to fail-fast `AssertionError` (`PASS` — never called)
- **Cold Load Latency**: All **5 precompiled extensions (15 `torch.ops.bitloom.*` ops)** loaded directly from `/opt/bitloom/prebuilt` in **`5.8 ms`** (peak VRAM `19.10 MiB`).

### Real RTX 3080 (`sm_86`) Numerical Verification vs PyTorch FP32→BF16 Reference (`N=256, K=512`)

| Kernel / Mode | Shape (`M × N × K`) | Cosine Similarity | Rel-L2 Error | Max Abs Error | Status |
|---|---|---:|---:|---:|---|
| `escape_int7` (`esc6` LUT7 + SINQ) | `1 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `escape_int7` (`esc6` LUT7 + SINQ) | `16 × 256 × 512` | `1.000000` | `0.000000` | `0.000031` | **PASS** |
| `escape_int6` (`esc8` + SINQ) | `1 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `escape_int6` (`esc8` + SINQ) | `16 × 256 × 512` | `1.000000` | `0.000000` | `0.000002` | **PASS** |
| `bitmap_bf16_gemm` | `1 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_bf16_gemm` | `16 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_bf16_embedding` | `4 × 512` lookup | Bit-exact (`uint16`) | `0.000000` | `0 ULP` | **PASS** |
| `bitmap_fp8_gemm` | `1 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `bitmap_fp8_gemm` | `16 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `qat_mxfp4_gemm` | `1 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `qat_mxfp4_gemm` | `16 × 256 × 512` | `1.000000` | `0.000000` | `0.000000` | **PASS** |
| `afp8_prefill` (3 ops) | SM89+ FP8 MMA | Loaded & registered | — | — | **LOAD/OP PASS** (requires `sm_89+` to execute) |

### `vllm==0.34.0` + `bitloom_vllm` Overlay Integrity Inside Container

- `vllm.__version__ == "0.34.0"` (`PASS`)
- `"bitloom" in QUANTIZATION_METHODS` & `get_quantization_config("bitloom") is BitLoomQuantConfig` (`PASS`)
- `ParallelLMHead.get_weight_or_dequantize` present (`PASS`)
- `vllm.model_executor.models.gemma4` & `gemma4_mtp.Gemma4MTP` import cleanly (`PASS`)
- `vllm.v1.worker.extensible_kv_cache` & `gpu_worker` (`_acquire_auto_kv_lock` + `bitloom_vllm.auto_kv`) present (`PASS`)
- `apply_vllm_bitloom_overlay.verify_overlay()` confirmed `verified=True`, `file_count=11` (`PASS`)

---

## 4. GHCR Publishing Readiness (`scripts/publish_ghcr.sh`)

- Delivered [`scripts/publish_ghcr.sh`](../../scripts/publish_ghcr.sh) with `--owner` / `GHCR_OWNER` / dynamic `gh api user -q .login` resolution, `--tag`, `--source-image`, `--also-latest`, `--dry-run`, pre-push zero-`csrc/` & 5-extension manifest audit, and `ghcr.io` / `gh` `write:packages` scope detection.
- Documented in [`docker/README.md`](../../docker/README.md), whitelisted in [`release/public-manifest.json`](../../release/public-manifest.json), and covered by pure-CPU unit tests in [`tests/test_docker_and_fatbin.py`](../../tests/test_docker_and_fatbin.py).
- **Not executed in this verification**: actual `docker push` to `ghcr.io` (requires granting `write:packages` scope via `gh auth refresh -h github.com -s write:packages` and logging into `ghcr.io` under the chosen release owner).
