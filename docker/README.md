# `vllm-bitloom` Docker Deployment Guide

Deploy **BitLoom** on top of upstream `vllm/vllm-openai:v0.35.0` with **zero local CUDA compilation** and **zero `nvcc` required at boot**.

The official precompiled runtime image (`ghcr.io/zji996/vllm-bitloom:v0.35.0`) ships:
- All **7 precompiled multi-SM CUDA extensions / 30 ops** (`lut5_sel`, `lut4_silver`, `escape_int6`, `bitmap_bf16`, `bitmap_fp8`, `afp8_prefill`, `qat_mxfp4`) targeting `sm_80;sm_86;sm_89;sm_90;sm_120`;
- The **27-file pure-Python `vllm-bitloom` surgical overlay** on `vLLM 0.35.0` with SHA-256 startup verification;
- Automatic ModelScope / Hugging Face hub routing (`BITLOOM_HUB=auto`) and automatic KV sizing (`VLLM_BITLOOM_AUTO_KV=fill`).

> **Note for Public Repository Users**: The public Apache-2.0 repository intentionally omits proprietary CUDA/PTX sources (`packages/kernels/csrc/`). Pull the official precompiled runtime image below instead of building `Dockerfile.vllm-bitloom` from scratch. See [Section 7](#7-maintainer-guide-source-build-fatbin-cache--ghcr-publishing) and [`docs/reference/open-core-release.md`](../docs/reference/open-core-release.md) for maintainer build instructions.

---

## 1. Pull the Precompiled Runtime Image

```bash
docker pull ghcr.io/zji996/vllm-bitloom:v0.35.0
```

---

## 2. First Run in One Command (`SenseNova-Loop-9B Gold`)

Start **`kuohao/SenseNova-Loop-9B-BitLoom-Gold`** (`7.86 GiB` disk / `7.07 GiB` resident GPU weights, cached into `bitloom-cache`; boots cleanly on `1× SM86 (20 GB)` where BF16 OOMs):

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e HF_HOME=/cache/huggingface \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold \
  --served-model-name bitloom \
  --quantization bitloom \
  --trust-remote-code \
  --max-model-len 32768 \
  --max-num-seqs 8
```

Verify in a second terminal:

```bash
curl -fsS http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitloom","messages":[{"role":"user","content":"你好，请用两句话介绍一下自己。"}],"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

> **Note:** Upstream vLLM PR `#64832` currently runs `SenseNova-Loop-9B` in **text-only mode** (`model.visual.*` weights are preserved in the checkpoint awaiting upstream vision wiring). For high-concurrency `B ≥ 4`, bare `BitLoom Gold` delivers peak throughput (`643.3 tok/s B8` on `1× SM120`).

### 2.1 `SenseNova-Loop-9B Gold + DFlash2 Diamond` (`B=1` Interactive Acceleration)

Pair **`kuohao/SenseNova-Loop-9B-BitLoom-Gold`** with **`kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`** (`1.42 GiB`, 0-ULP, `8.62 GiB` combined resident) for **`257.8 tok/s` B1 Code** on `1× SM120 (32 GB)` (`128K`) or **`119.9 tok/s` B1 Code** on `1× SM86 (20 GB)` (`64K`):

```bash
docker run --rm -d --name sensenova-loop-dflash2 \
  --gpus '"device=0"' --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e HF_HOME=/cache/huggingface \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold \
    --served-model-name bitloom \
    --quantization bitloom \
    --trust-remote-code \
    --max-model-len 65536 \
    --max-num-seqs 16 \
    --speculative-config '{"method":"dflash","model":"kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond","num_speculative_tokens":7}'
```

### 2.2 `Qwen4-35B-A3B Gold + RAM PLE` (`1× SM120 32 GB`, `128K`)

Serve **`kuohao/Qwen4-35B-A3B-BitLoom-Gold`** (`23.79 GiB` GPU resident + `0-ULP bitmap_bf16` RAM PLE, `191.7K` KV tokens, `8/8 PASS` at `128K`) on a single `32 GB` GPU with `64 GB+` host RAM:

```bash
docker run --rm -d --name qwen4-35b-gold \
  --gpus '"device=0"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/Qwen4-35B-A3B-BitLoom-Gold:/models/active:ro \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  -e VLLM_BITLOOM_ENGRAM_TIER=ram \
  -e VLLM_BITLOOM_ENGRAM_BITMAP_BF16=1 \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve /models/active \
    --served-model-name qwen4-35b-a3b-bitloom \
    --quantization bitloom \
    --trust-remote-code \
    --max-model-len 131072 \
    --max-num-seqs 16 \
    --compilation-config '{"cudagraph_mode":"PIECEWISE"}'
```

> **Honest runtime notes for `Qwen4-35B-A3B`:**
> - On `62–64 GiB` RAM hosts, `VLLM_BITLOOM_ENGRAM_TIER=ram` + `VLLM_BITLOOM_ENGRAM_BITMAP_BF16=1` keeps the `0-ULP` PLE table within `~29 GiB` RAM, but requires `--compilation-config '{"cudagraph_mode":"PIECEWISE"}'` (decode `22.3 B1 / 160.2 B8` vs `FP8` pinned PLE + `FULL` CUDA Graph).
> - Upstream vLLM `0.35.0` `Qwen4Exp` currently raises `NotImplementedError` for external `DFlash2` proposers; `Qwen4-35B-A3B-Dflash2-BitLoom-Diamond` (`0.62 GiB`) is ready and awaiting upstream wiring.

---

## 3. Model Hub Auto-Selection & Offline Recipes (`BITLOOM_HUB`)

When launching `vllm` (`serve`, `bench`, `complete`, `chat`, `collect-env`), `docker/entrypoint.sh` resolves the model hub automatically via `BITLOOM_HUB`:

| Setting | Behavior |
| :--- | :--- |
| `BITLOOM_HUB=auto` *(default)* | Probes ModelScope (`1.5s` timeout) when given a remote repo ID; exports `VLLM_USE_MODELSCOPE=1` if reachable, else falls back silently to Hugging Face. **Automatically skips probing if the model argument is an existing local file or directory.** |
| `BITLOOM_HUB=modelscope` | Forces ModelScope immediately (`VLLM_USE_MODELSCOPE=1`) without probing. |
| `BITLOOM_HUB=huggingface` | Skips probing and uses Hugging Face directly. |
| `VLLM_USE_MODELSCOPE=0` | Always respected (overrides `BITLOOM_HUB`). |
| `HF_HUB_OFFLINE=1` / `MODELSCOPE_OFFLINE=1` | Disables all hub probing and network downloads. |

### Four Ready-to-Use Hub & Offline Recipes

```bash
# (A) Auto-select hub (recommended: prefers ModelScope in mainland China, else HF)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache -e HF_HOME=/cache/huggingface -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold --quantization bitloom --trust-remote-code --max-model-len 32768

# (B) Force ModelScope explicitly (no probe delay)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=modelscope -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold --quantization bitloom --trust-remote-code --max-model-len 32768

# (C) Force Hugging Face explicitly (skip ModelScope even when reachable; e.g. compact Qwen3.5-4B)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache -e HF_HOME=/cache/huggingface \
  -e BITLOOM_HUB=huggingface -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/Qwen3.5-4B-BitLoom-Gold --quantization bitloom --max-model-len 8192

# (D) Strictly air-gapped offline serving (local directory; zero network probes)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -e HF_HUB_OFFLINE=1 -e MODELSCOPE_OFFLINE=1 -e VLLM_BITLOOM_AUTO_KV=fill \
  -v /path/to/local-bitloom-checkpoint:/models/active:ro \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve /models/active --quantization bitloom --trust-remote-code --max-model-len 32768
```

---

## 4. Gemma 4 26B Recipes: Minimal (No MTP) vs Leaderboard (`MTP=2`) & Dual-GPU

### 4.1 Minimal Single-GPU Recipe (Easiest Start, No MTP Draft Needed)

Recommended for first-time `Gemma 4 26B` verification on a single `32 GB+` GPU (`SM89 / SM90 / SM120`):

```bash
docker run --rm -d --name gemma4-minimal \
  --gpus '"device=0"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/gemma-4-26B-A4B-it-BitLoom-Gold:/models/active:ro \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve /models/active \
    --served-model-name gemma-4-26b-a4b-bitloom \
    --quantization bitloom \
    --max-model-len 32768 \
    --max-num-seqs 8 \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4
```

### 4.2 Leaderboard Single-GPU Recipe (`TP=1 + MTP=2 + 128K + Auto-KV=fill`)

Requires both the main checkpoint (`kuohao/gemma-4-26B-A4B-it-BitLoom-Gold`) and the `0-ULP` Assistant draft model (`kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond`, `0.59 GiB`):

```bash
docker run --rm -d --name gemma4-gold-mtp2 \
  --gpus '"device=0"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/gemma-4-26B-A4B-it-BitLoom-Gold:/models/active:ro \
  -v /path/to/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond:/models/assistant:ro \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve /models/active \
    --served-model-name gemma-4-26b-a4b-bitloom-gold \
    --quantization bitloom \
    --tensor-parallel-size 1 \
    --max-model-len 131072 \
    --max-num-seqs 64 \
    --mm-processor-kwargs '{"max_soft_tokens": 280}' \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4 \
    --speculative-config '{"method":"mtp","model":"/models/assistant","num_speculative_tokens":2}'
```

### 4.3 Dual-GPU Expert Parallel Recipe (`2× 20 GB+ SM86/SM89 · EP=2 + MTP=2 + Auto-KV=fill`)

Works identically with **BitLoom Gold** (`17.54 GiB`) or fixed-width **MoE Silver** (`15.69 GiB`, `845.8 tok/s` B8 & `463.8K` 128K KV on `2× SM86`). If your checkpoint directory contains an offline load-balance plan `ep_balance_plan.json`, pass `-e BITLOOM_EP_BALANCE_PLAN=/models/active/ep_balance_plan.json` for balanced dual-GPU routing:

```bash
docker run --rm -d --name gemma4-ep2 \
  --gpus '"device=0,1"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/gemma-4-26B-A4B-it-BitLoom-Silver:/models/active:ro \
  -v /path/to/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond:/models/assistant:ro \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_GEMMA4_MOE_EP=1 \
  -e BITLOOM_EP_BALANCE_PLAN=/models/active/ep_balance_plan.json \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve /models/active \
    --served-model-name gemma-4-26b-a4b-bitloom-silver \
    --quantization bitloom \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --max-model-len 131072 \
    --max-num-seqs 64 \
    --mm-processor-kwargs '{"max_soft_tokens": 280}' \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4 \
    --speculative-config '{"method":"mtp","model":"/models/assistant","num_speculative_tokens":2}'
```

---

## 5. One-Command `docker compose` Templates (All 4 Profiles)

[`docker/compose.gemma4-gold.yml`](compose.gemma4-gold.yml) uses `ghcr.io/zji996/vllm-bitloom:v0.35.0`, forwards `BITLOOM_HUB` and `bitloom-cache`, mounts `ASSISTANT_DIR` for MTP profiles, and provides four profiles:

| Profile | Topology | Auto-KV Mode | Typical Target Hardware |
| :--- | :--- | :--- | :--- |
| `single-gpu` | `TP=1 + MTP=2` | `fill` | Single `32 GB+` GPU (`SM89 / SM90 / SM120`) |
| `dual-gpu-tp2` | `TP=2 + MTP=2` | `fill` | Dual `20 GB+` GPUs (`SM86 / SM89`), tensor parallel |
| `dual-gpu-ep2` | `TP=2 + EP=2 + MTP=2` | `fill` | Dual `20 GB+` PCIe GPUs (`SM86 / SM89`), max KV tokens + MoE bandwidth |
| `cohosted-speech` | Same GPU (`TTS` + `ASR`) | `TTS=fit`, `ASR=fill` | Co-host fixed-budget TTS with remainder-filling ASR (serialized via lock volume) |

```bash
# 1. Single GPU (TP=1 + MTP=2 + Auto-KV=fill)
MODEL_DIR=/models/gemma-4-26B-A4B-it-BitLoom-Gold \
ASSISTANT_DIR=/models/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond \
  docker compose -f docker/compose.gemma4-gold.yml --profile single-gpu up -d

# 2. Dual GPU Tensor Parallel (TP=2 + MTP=2 + Auto-KV=fill)
MODEL_DIR=/models/gemma-4-26B-A4B-it-BitLoom-Gold \
ASSISTANT_DIR=/models/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond \
  docker compose -f docker/compose.gemma4-gold.yml --profile dual-gpu-tp2 up -d

# 3. Dual GPU Expert Parallel (TP=2 + EP=2 + MTP=2 + Auto-KV=fill)
MODEL_DIR=/models/gemma-4-26B-A4B-it-BitLoom-Silver \
ASSISTANT_DIR=/models/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond \
  docker compose -f docker/compose.gemma4-gold.yml --profile dual-gpu-ep2 up -d

# 4. Same-GPU Speech Co-hosting (TTS fit + ASR fill, serialized by shared lock volume)
TTS_MODEL_DIR=/models/tts-bitloom ASR_MODEL_DIR=/models/asr-bitloom \
  docker compose -f docker/compose.gemma4-gold.yml --profile cohosted-speech up -d
```

For dual-LLM sharing on a single GPU, set `VLLM_BITLOOM_AUTO_KV=share:1/2` on the first container and `VLLM_BITLOOM_AUTO_KV=fill` on the second (mounting the same `VLLM_BITLOOM_AUTO_KV_LOCK_DIR`). See [`docs/reference/auto-kv-sizing.md`](../docs/reference/auto-kv-sizing.md) for full formulas.

---

## 6. Troubleshooting

- **Model download fails on `BITLOOM_HUB=auto`**: `auto` checks whether `modelscope.cn` is reachable, not whether a specific third-party repo exists on ModelScope. If you are pulling a Hugging Face–only model, pass `-e BITLOOM_HUB=huggingface`.
- **OOM with `VLLM_BITLOOM_AUTO_KV=fill`**: `fill` allocates remaining VRAM on startup. Ensure no other GPU process starts concurrently after the container, or reduce `--max-num-seqs` / `--max-model-len` (or increase `VLLM_BITLOOM_AUTO_KV_MARGIN_MIB`, e.g. `1024`).
- **MTP startup error on Gemma 4 26B**: Verify both `/models/active` and `/models/assistant` are mounted and contain valid `config.json` + `.safetensors`, or start with [Section 4.1](#41-minimal-single-gpu-recipe-easiest-start-no-mtp-draft-needed) (no MTP) first.
- **Fast overlay check**: Startup verifies the 27-file `vLLM 0.35.0` overlay in `<30 ms`. To inspect manually inside a running container: `python3 /opt/bitloom/overlay/apply_vllm_bitloom_overlay.py --verify`.

---

## 7. Maintainer Guide: Source Build, Fatbin Cache & GHCR Publishing

> **Authorized Source Checkout Required**: Building `docker/Dockerfile.vllm-bitloom` or running `scripts/build_fatbin_cache.py` requires a private source checkout containing `packages/kernels/csrc/`. End users on the public Apache-2.0 repository should pull `ghcr.io/zji996/vllm-bitloom:v0.35.0`.

### 7.1 Build the Multi-SM Open-Core Image (7 Extensions / 30 Ops, Zero `csrc/`)

```bash
docker build \
  -f docker/Dockerfile.vllm-bitloom \
  -t bitloom/vllm-bitloom:v0.35.0 \
  -t bitloom/vllm-bitloom:latest \
  --build-arg BASE_IMAGE=vllm/vllm-openai:v0.35.0 \
  --build-arg BITLOOM_CUDA_ARCHS="sm_80;sm_86;sm_89;sm_90;sm_120" \
  --build-arg BITLOOM_STRIP_CSRC=1 \
  .
```

Single-SM fast local build (e.g. `sm_86` or `sm_120`):

```bash
docker build \
  -f docker/Dockerfile.vllm-bitloom \
  -t bitloom/vllm-bitloom:v0.35.0-sm86 \
  --build-arg BITLOOM_CUDA_ARCHS="sm_86" \
  --build-arg MAX_JOBS=8 \
  .
```

| Build Arg | Default | Purpose |
| :--- | :--- | :--- |
| `BASE_IMAGE` | `vllm/vllm-openai:v0.35.0` | Upstream vLLM container image (no C++ rebuild) |
| `BITLOOM_CUDA_ARCHS` | `sm_80;sm_86;sm_89;sm_90;sm_120` | Semicolon-separated SM fatbin targets |
| `BITLOOM_PREBUILT_DIR` | `/opt/bitloom/prebuilt` | Relocatable precompiled `.so` + `manifest.json` directory |
| `BITLOOM_STRIP_CSRC` | `1` | `1` strips `csrc/` (Open-Core thin runtime); `0` retains `csrc/` under `/opt/bitloom/csrc` |
| `EXPECTED_VLLM_VERSION` | `0.35.0` | Strict vLLM base version asserted before applying the 27-file overlay |
| `INSTALL_PIP_NVCC` | `0` | Set `1` if `BASE_IMAGE` omits `nvcc` and pip `nvidia-cuda-nvcc` is needed in `builder` |
| `MAX_JOBS` | `4` | Parallel ninja compilation workers in `builder` |

### 7.2 Offline Fatbin Cache & 27-File Overlay Maintenance

```bash
# Inspect 7-extension (30-op) build plan without PyTorch/nvcc (requires uv env + csrc/)
uv run --no-sync python scripts/build_fatbin_cache.py --dry-run

# Build all 7 extensions for target SMs and emit manifest.json
uv run --no-sync python scripts/build_fatbin_cache.py \
  --archs "sm_80;sm_86;sm_89;sm_90;sm_120" \
  --cache-dir /opt/bitloom/prebuilt \
  --clean-intermediates

# Point any runtime (even with csrc/ stripped and no nvcc) at the prebuilt cache
export BITLOOM_PREBUILT_KERNELS_DIR=/opt/bitloom/prebuilt

# Verify an already-patched vLLM 0.35.0 environment (27-file surgical overlay)
python3 docker/apply_vllm_bitloom_overlay.py --verify

# Regenerate docker/patches/vllm-bitloom-v0.35.0.patch + manifest from a local vllm-bitloom checkout
python3 docker/apply_vllm_bitloom_overlay.py --sync-from /path/to/vllm-bitloom
```

### 7.3 One-Command GHCR Publishing (`scripts/publish_ghcr.sh`)

[`scripts/publish_ghcr.sh`](../scripts/publish_ghcr.sh) runs a fail-closed audit before pushing: zero `csrc/` in OCI history & filesystem, all **7 precompiled extensions / 30 ops** present in `/opt/bitloom/prebuilt/manifest.json`, `modelscope` Python SDK importable, and `BITLOOM_HUB` entrypoint verified.

```bash
export GHCR_OWNER="your-github-owner"

# Preview audit + tag + push plan (no push)
scripts/publish_ghcr.sh --owner "$GHCR_OWNER" --tag v0.35.0 --also-latest --dry-run

# First-time GHCR login via GitHub CLI (if write:packages is not yet granted)
gh auth refresh -h github.com -s write:packages
gh auth token | docker login ghcr.io -u "$GHCR_OWNER" --password-stdin

# Audit locally built image and push to ghcr.io/$GHCR_OWNER/vllm-bitloom:v0.35.0 (+ :latest)
scripts/publish_ghcr.sh --owner "$GHCR_OWNER" --tag v0.35.0 --also-latest
```
