# `vllm-bitloom` Docker Deployment Guide

Deploy **BitLoom** on top of upstream `vllm/vllm-openai:v0.35.0` with **zero local CUDA compilation** and **zero `nvcc` required at boot**.

The official precompiled runtime image (`ghcr.io/zji996/vllm-bitloom:v0.35.0`) ships:
- All **7 precompiled multi-SM CUDA extensions / 30 ops** (`lut5_sel`, `lut4_silver`, `escape_int6`, `bitmap_bf16`, `bitmap_fp8`, `afp8_prefill`, `qat_mxfp4`) targeting `sm_80;sm_86;sm_89;sm_90;sm_120`;
- The **27-file pure-Python `vllm-bitloom` surgical overlay** on `vLLM 0.35.0` with SHA-256 startup verification;
- Automatic ModelScope / Hugging Face hub routing (`BITLOOM_HUB=auto`) and automatic KV sizing (`VLLM_BITLOOM_AUTO_KV=fill`).

> **Note for Public Repository Users**: The public Apache-2.0 repository intentionally omits proprietary CUDA/PTX sources (`packages/kernels/csrc/`). Pull the official precompiled runtime image below instead of building `Dockerfile.vllm-bitloom` from scratch. See [Section 7](#7-maintainer-guide-source-build-fatbin-cache--ghcr-publishing) and [`docs/reference/open-core-release.md`](../docs/reference/open-core-release.md) for maintainer build instructions.

---

## Prerequisites

- **GPU Architecture (`SM80+`)**: `SM80 / SM86 / SM89 / SM90 / SM120` (precompiled fatbin covers all 5 architectures; `SM < 80` is unsupported).
- **Host NVIDIA Driver supporting CUDA 13.0**: Linux driver **`>= 580`** (matches `NVIDIA_REQUIRE_CUDA="cuda>=13.0"` in `ghcr.io/zji996/vllm-bitloom:v0.35.0`).
- **NVIDIA Container Toolkit**: installed and verified with `docker run --gpus ...`.
- **Disk Space**: sufficient free space for the precompiled image plus the `bitloom-cache` model volume. On first run, wait for model download and `GET /health` to return `200` before sending inference requests.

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

> **Notes:**
> - **Users outside mainland China**: All 11 official `kuohao/*-BitLoom-*` repositories are hosted on ModelScope. Pass `-e BITLOOM_HUB=modelscope` explicitly if `BITLOOM_HUB=auto` times out or falls back to Hugging Face (`404`).
> - **Thinking mode**: `SenseNova-Loop-9B` enables thinking mode by default (short `max_tokens` can truncate inside `<think>`). Keep `"chat_template_kwargs":{"enable_thinking":false}` for quick smoke checks, or remove it and raise `max_tokens` for deep reasoning.
> - **Text-only & concurrency**: Upstream vLLM PR `#64832` currently runs `SenseNova-Loop-9B` in **text-only mode** (`model.visual.*` weights are preserved in the checkpoint awaiting upstream vision wiring). For high-concurrency `B ≥ 4`, bare `BitLoom Gold` delivers peak throughput (`643.3 tok/s B8` on `1× SM120`).

### 2.1 `SenseNova-Loop-9B Gold + DFlash2 Diamond` (`B=1` Interactive Acceleration)

Pair **`kuohao/SenseNova-Loop-9B-BitLoom-Gold`** with **`kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`** (`1.42 GiB`, 0-ULP, `8.62 GiB` combined resident) for **`257.8 tok/s` B1 Code** on `1× SM120 (32 GB)` (`128K`) or **`119.9 tok/s` B1 Code** on `1× SM86 (20 GB)` (`64K`). `DFlash2 Diamond` targets low-concurrency **`B=1`** interactive acceleration (`--max-num-seqs 4`); for high-concurrency `B ≥ 4`, run bare `BitLoom Gold` above:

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
    --max-num-seqs 4 \
    --speculative-config '{"method":"dflash","model":"kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond","num_speculative_tokens":7}'
```

### 2.2 `Qwen4-35B-A3B Gold + RAM PLE` (`1× SM120 32 GB`, `128K`)

Serve **`kuohao/Qwen4-35B-A3B-BitLoom-Gold`** (`23.79 GiB` GPU resident + `0-ULP bitmap_bf16` RAM PLE, `191.7K` KV tokens, `8/8 PASS` at `128K`) on a single `32 GB` GPU with `64 GB+` host RAM.

> **Temporary `transformers 5.25.1` config workaround (removed in upcoming `W165` image patch):** `transformers 5.25.1` inside `:v0.35.0` does not yet register `"qwen4_moe"` natively (it expects `"qwen4_exp"`). Create a zero-copy symlink directory mapping `"qwen4_moe"` / `"qwen4_moe_text"` / `"qwen4_moe_vision"` to `"qwen4_exp*"` in `config.json` before starting the container:
>
> ```bash
> mkdir -p /path/to/qwen4-compat && ln -s /path/to/Qwen4-35B-A3B-BitLoom-Gold/* /path/to/qwen4-compat/ && rm /path/to/qwen4-compat/config.json
> python3 -c 'import pathlib; s=pathlib.Path("/path/to/Qwen4-35B-A3B-BitLoom-Gold/config.json").read_text(); pathlib.Path("/path/to/qwen4-compat/config.json").write_text(s.replace("\"qwen4_moe_text\"","\"qwen4_exp_text\"").replace("\"qwen4_moe_vision\"","\"qwen4_exp_vision\"").replace("\"qwen4_moe\"","\"qwen4_exp\""))'
> # Mount /path/to/qwen4-compat:/models/active:ro below (this workaround will be eliminated once W165 lands)
> ```

```bash
docker run --rm -d --name qwen4-35b-gold \
  --gpus '"device=0"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/qwen4-compat:/models/active:ro \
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

> **Important (ModelScope-Only Official Weights):** All **11 official `kuohao/*-BitLoom-*` checkpoints** are currently hosted on **ModelScope** only (not mirrored on Hugging Face). In mainland China, `BITLOOM_HUB=auto` selects ModelScope automatically; **users outside mainland China (or seeing `1.5s` probe timeouts / `404`) must pass `-e BITLOOM_HUB=modelscope` explicitly**.

When launching `vllm` (`serve`, `bench`, `complete`, `chat`, `collect-env`), `docker/entrypoint.sh` resolves the model hub automatically via `BITLOOM_HUB`:

| Setting | Behavior |
| :--- | :--- |
| `BITLOOM_HUB=auto` *(default)* | Probes ModelScope (`1.5s` timeout) when given a remote repo ID; exports `VLLM_USE_MODELSCOPE=1` if reachable, else falls back silently to Hugging Face. **Automatically skips probing if the model argument is an existing local file or directory.** |
| `BITLOOM_HUB=modelscope` | Forces ModelScope immediately (`VLLM_USE_MODELSCOPE=1`) without probing. **Required outside mainland China for `kuohao/*-BitLoom-*` repos.** |
| `BITLOOM_HUB=huggingface` | Skips probing and uses Hugging Face directly (only for checkpoints actually hosted on Hugging Face). |
| `VLLM_USE_MODELSCOPE=0` | Always respected (overrides `BITLOOM_HUB`). |
| `HF_HUB_OFFLINE=1` / `MODELSCOPE_OFFLINE=1` | Disables all hub probing and network downloads. |

### Four Ready-to-Use Hub & Offline Recipes

```bash
# (A) Auto-select hub (mainland China: automatically picks ModelScope)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache -e HF_HOME=/cache/huggingface -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold --quantization bitloom --trust-remote-code --max-model-len 32768

# (B) Force ModelScope explicitly (required outside mainland China for kuohao/* official weights; zero probe delay)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=modelscope -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/SenseNova-Loop-9B-BitLoom-Gold --quantization bitloom --trust-remote-code --max-model-len 32768

# (C) Force Hugging Face explicitly (ONLY for third-party or self-hosted BitLoom repos that exist on Hugging Face)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache -e HF_HOME=/cache/huggingface \
  -e BITLOOM_HUB=huggingface -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve <hf-org>/<hf-bitloom-repo> --quantization bitloom --max-model-len 8192

# (D) Strictly air-gapped offline serving (local directory; zero network probes)
docker run --rm --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -e HF_HUB_OFFLINE=1 -e MODELSCOPE_OFFLINE=1 -e VLLM_BITLOOM_AUTO_KV=fill \
  -v /path/to/local-bitloom-checkpoint:/models/active:ro \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve /models/active --quantization bitloom --trust-remote-code --max-model-len 32768
```

---

## 4. Gemma 4 31B-it & Gemma 4 26B Recipes

### 4.1 `Gemma 4 31B-it Gold` (`2× 20 GB · TP=2 + MTP=2`, Direct ModelScope Pull)

**`Gemma 4 31B-it`** is a **60-layer pure-dense multimodal model** (`20.55 GiB` Gold, `-1.15 GiB` smaller than 4-bit NVFP4 `21.70 GiB`; `0.67 GiB` `0-ULP` Assistant Diamond). On `2× 20 GB SM86`, it boots in `5.18 s` with `40.9K` KV tokens, `8/8 VQA PASS`, `90–127 tok/s`, and `83.71%` MTP=2 acceptance.

> **Pure-Dense Guardrail:** Always use **BitLoom Gold** + **`TP=2`** for `Gemma 4 31B-it`. Do **not** pass `--enable-expert-parallel` (`EP=2`) or `BitLoom Silver` (both are MoE-only).

```bash
docker run --rm -d --name gemma4-31b-tp2 \
  --gpus '"device=0,1"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=modelscope \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/gemma-4-31B-it-BitLoom-Gold \
    --served-model-name gemma-4-31b-bitloom-gold \
    --quantization bitloom \
    --tensor-parallel-size 2 \
    --max-model-len 32768 \
    --max-num-seqs 32 \
    --limit-mm-per-prompt '{"image":16}' \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4 \
    --speculative-config '{"method":"mtp","model":"kuohao/gemma-4-31B-it-assistant-BitLoom-Diamond","num_speculative_tokens":2}'
```

### 4.2 `Gemma 4 26B` Minimal Single-GPU Recipe (No MTP Draft, Direct ModelScope Pull)

Recommended for first-time `Gemma 4 26B` verification on a single `32 GB+` GPU (`SM89 / SM90 / SM120`), pulling directly from ModelScope without manual pre-download:

```bash
docker run --rm -d --name gemma4-26b-minimal \
  --gpus '"device=0"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=modelscope \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/gemma-4-26B-A4B-it-BitLoom-Gold \
    --served-model-name gemma-4-26b-a4b-bitloom \
    --quantization bitloom \
    --max-model-len 32768 \
    --max-num-seqs 8 \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4
```

**Single-GPU `20 GB SM86` short-context option (`Gemma 4 26B Silver`, `15.69 GiB`):** fits on a single `20 GB` card with short context and no MTP draft:

```bash
docker run --rm -d --name gemma4-26b-silver-20g \
  --gpus '"device=0"' \
  --ipc=host --shm-size=8g \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=modelscope \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/gemma-4-26B-A4B-it-BitLoom-Silver \
    --served-model-name gemma-4-26b-a4b-silver \
    --quantization bitloom \
    --max-model-len 8192 \
    --max-num-seqs 4
```

### 4.3 `Gemma 4 26B` Leaderboard Single-GPU Recipe (`TP=1 + MTP=2 + 128K + Auto-KV=fill`)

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

### 4.4 `Gemma 4 26B` Dual-GPU Expert Parallel Recipe (`2× 20 GB+ SM86/SM89 · EP=2 + MTP=2 + Auto-KV=fill`)

Works identically with **BitLoom Gold** (`17.54 GiB`) or fixed-width **MoE Silver** (`15.69 GiB`, `845.8 tok/s` B8 & `463.8K` 128K KV on `2× SM86`). Pull directly from ModelScope (or replace with local `/models/active` & `/models/assistant` mounts):

```bash
docker run --rm -d --name gemma4-ep2 \
  --gpus '"device=0,1"' \
  --ipc=host --shm-size=16g \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=modelscope \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_BITLOOM_GEMMA4_MOE_EP=1 \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.35.0 \
  serve kuohao/gemma-4-26B-A4B-it-BitLoom-Silver \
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
    --speculative-config '{"method":"mtp","model":"kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond","num_speculative_tokens":2}'
```

> **Optional offline `EP=2` balance plan:** Only if you generated an offline `ep_balance_plan.json` (via `bench/export_nvfp4_reference.py ep-plan`) inside a local mounted checkpoint directory, also pass `-e BITLOOM_EP_BALANCE_PLAN=/models/active/ep_balance_plan.json`. Do not set this variable if the file does not exist (it fails fast with `FileNotFoundError`).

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

- **`docker run` fails with CUDA constraint error**: `ghcr.io/zji996/vllm-bitloom:v0.35.0` requires `NVIDIA_REQUIRE_CUDA="cuda>=13.0"` (Linux NVIDIA driver `>= 580`) and an `SM80+` GPU.
- **Model download fails with `404` on `BITLOOM_HUB=auto`**: All 11 official `kuohao/*-BitLoom-*` repos are hosted on ModelScope only. If the `1.5s` probe times out outside mainland China, `auto` falls back to Hugging Face (`404`). Pass `-e BITLOOM_HUB=modelscope` explicitly (or `-e BITLOOM_HUB=huggingface` only for repos hosted on Hugging Face).
- **OOM with `VLLM_BITLOOM_AUTO_KV=fill`**: `fill` allocates remaining VRAM on startup. Ensure no other GPU process starts concurrently after the container, or reduce `--max-num-seqs` / `--max-model-len` (or increase `VLLM_BITLOOM_AUTO_KV_MARGIN_MIB`, e.g. `1024`).
- **MTP startup error on Gemma 4 26B / 31B**: Verify both target and assistant paths/repos are reachable and contain valid `config.json` + `.safetensors`, or start with [Section 4.2](#42-gemma-4-26b-minimal-single-gpu-recipe-no-mtp-draft-direct-modelscope-pull) (no MTP) first.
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
