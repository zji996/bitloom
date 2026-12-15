# BitLoom Gold Launch Video Script (80s Hardcore Split-Screen Showdown)

- **Target Duration**: **80 seconds** (strictly within 60–90 s, 1080p60 / 1440p60)
- **Visual Style**: Dark terminal + clean HUD metric counters (`nvidia-smi`, real streaming tokens/sec, MTP acceptance rate, KV cache gauge). Zero CGI fluff — 100% reproducible live runs on **1× RTX 5090 32GB** and **2× RTX 3080 20GB**.
- **Core Thesis**: Stop sacrificing reasoning, coding, and multimodal accuracy for 4-bit quantization. **BitLoom Gold (`5.86 bpw`)** delivers `1,511×` lower ΔPPL than NVFP4, **beats NVFP4 W4A4 head-to-head on RTX 5090 VQA**, doubles usable KV cache to **`315k–439k` tokens**, and runs `Gemma 4 26B-A4B + MTP=2 + 128K` effortlessly on dual consumer 20GB GPUs.

---

## Shot-by-Shot Storyboard & Voiceover (0:00 – 1:20)

### Beat 0 · Hook (0:00 – 0:08 · 8 s)
- **Screen**: Full-bleed dark title card → instant split-screen flash (`Gemma 4 26B-A4B-it`, `50.44 GB BF16 → 18.46 GB BitLoom Gold`).
- **HUD**: `1 Standard · 3 Orthogonal Primitives · Zero Calibration · SM86 / SM89 / SM90 / SM120`.
- **Voiceover (CN)**:
  > 「还在在几十个量化档位里盲猜，或者忍受 4-bit 写代码崩语法、中文乱码？这是 **BitLoom Gold**：唯一标准、免校准打包、单份权重横跨四代 GPU。」

### Beat 1 · RTX 5090 Split-Screen: Multimodal VQA 反超 NVFP4 W4A4 (0:08 – 0:26 · 18 s)
- **Left Screen (`BitLoom Gold · RTX 5090 TP=1`)**: Streaming live `1024×1024` 4-quadrant VQA + 8-task VQA suite with live token counter.
  - HUD Badge: **`346.93 tok/s`** (8-task VQA mean) | TTFT **`171.8 ms`** (`-19.4%`) | `1024px`: **`301.79 tok/s`** | `MTP=2 α = 98.0%`
- **Right Screen (`RedHatAI NVFP4 W4A4 · RTX 5090 TP=1`)**: Identical prompt & image, noticeably longer TTFT pause and lower draft acceptance.
  - HUD Badge: `341.59 tok/s` | TTFT `213.2 ms` | `1024px`: `299.98 tok/s` | `MTP=2 α = 86.2%`
- **Overlay Callout (0:20)**:
  - `ΔPPL (262k vocab): +0.0044 vs +6.6465 (1,511× lower)`
  - `Startup <2 ms probe (0.738 ms): auto A-FP8 Prefill (M≥48) + lossless WxA16 Decode`
- **Voiceover (CN)**:
  > 「先看 RTX 5090 硬碰硬：多模态 VQA 双屏实测，左屏 BitLoom Gold 凭 `0-ULP` 无损词表与草稿头，把 `MTP=2` 接受率顶到 **98.0%**——比硬件 FP4 高出近 **12 个百分点**，8 项 VQA 均值 **346.9 tok/s**、首字延迟快 **19.4%**，1024 高分图解码 **301.8 tok/s** 全面反超 NVFP4，同时 262k 全词表 ΔPPL 只有 **+0.0044**，低出 **1,511 倍**。」

### Beat 2 · Accuracy Reality Check: `code_lru` 29/29 PASS vs NVFP4 崩塌 (0:26 – 0:42 · 16 s)
- **Left Screen (`BitLoom Gold`)**: Live `code_lru` Python generation → `pytest` / `ast.parse` green checkmark **`29/29 (100% PASS)`**; Chinese technical prompt crisp & coherent (`tech_zh PPL = 458.9`, BF16 = `458.0`).
- **Right Screen (`NVFP4 W4A16`)**: Same `code_lru` prompt hits 1024 tokens and trips red **`SyntaxError` (`28/29 FAIL`)**; side bar chart shows Chinese tech PPL spiking to **`1,154.8` (`2.52×` collapse)**.
- **Voiceover (CN)**:
  > 「速度接近时，真正决定生产可用的是精度。同一道 LRU 并发缓存代码题，左屏 BitLoom Gold 29 项全量回归 **29/29 一次全绿**，中文技术语料零退化；右屏 NVFP4 在 1024 token 后直接报 `SyntaxError`，中文困惑度崩涨 2.5 倍。」

### Beat 3 · `Auto-KV=fill` 显存翻倍与极端风暴 0 OOM (0:42 – 0:58 · 16 s)
- **Screen**: Animated VRAM bar comparison + live `nvidia-smi` 200 ms telemetry during mixed storm stress.
  - **RTX 5090 (32GB)**: Native `0.90` `157,741` tok → **`VLLM_BITLOOM_AUTO_KV=fill` `315,482` tok (`2.00×`, `2.41× @ 128K`)** · 12-way storm + 107K NIAH → **0 OOM** (`550 MiB` min margin).
  - **2× RTX 3080 (20GB `EP=2`)**: Native `0.90` `179,775` tok → **`Auto-KV=fill` `439,296` tok (`3.35× @ 128K`)** — **+15.0% MORE KV than 4-bit NVFP4 (`381,936` tok)**! 10-way storm + 58K NIAH → **0 OOM** (`516 MiB` min margin vs `512 MiB` target).
- **Voiceover (CN)**:
  > 「再看显存效率：开启 `VLLM_BITLOOM_AUTO_KV=fill`，单卡 5090 物理 KV 容量直接翻倍到 **31.5 万 tokens**，12 路混合风暴零 OOM；双 3080 `EP=2` 更是冲到 **43.9 万 tokens**——用 5.86-bit 准无损权重，反而比 4-bit NVFP4 多塞进 **15%** 的上下文！」

### Beat 4 · Dual RTX 3080 20GB Live Run + One-Command Docker (0:58 – 1:12 · 14 s)
- **Top Half**: Live terminal on **2× RTX 3080 20GB (SM86)**: `Gemma 4 26B-A4B + MTP=2 + 128K` streaming Python code at **`225.95 tok/s` (`4.43 ms/tok`, `EP=2`)** and batch-16 at **`935.7 tok/s` (`TP=2`)**.
- **Bottom Half**: Single clean `docker run` snippet typing onto screen:
  ```bash
  docker run --gpus '"device=0,1"' -e VLLM_BITLOOM_AUTO_KV=fill \
    -v /models/gemma4-gold:/models/active:ro bitloom/vllm-bitloom:v0.34.0 \
    serve /models/active --quantization bitloom --tensor-parallel-size 2 \
    --enable-expert-parallel --max-model-len 131072 \
    --speculative-config '{"method":"gemma4_mtp","num_speculative_tokens":2}'
  ```
- **Voiceover (CN)**:
  > 「哪怕手头只有两张消费级 RTX 3080 20GB，也能把 26B MoE + `MTP=2` + 128K 上下文跑到 **226 tok/s**、16 并发 **935 tok/s**。无需本地编译 `nvcc`，一条 `docker run` 直接起飞。」

### Beat 5 · Outro & Call to Action (1:12 – 1:20 · 8 s)
- **Screen**: BitLoom logo + clean QR / URL cards:
  - Open-Core Repo (Apache-2.0 format, packer, vLLM plugin, benchmarks): `github.com/bitloom/bitloom`
  - Ready-to-Run Docker Image: `bitloom/vllm-bitloom:v0.34.0`
  - Pre-packed Weights (`18.46 GB`): `Gemma-4-26B-A4B-it-BitLoom-Gold` (HuggingFace & ModelScope)
- **Voiceover (CN)**:
  > 「开放格式、免校准打包器与完整复现脚本现已以 Open-Core 模式发布，预编译 Docker 与 Gemma 4 Gold 成品权重同步上线。链接在简介区，欢迎实测对拍！」

---

## Recording & Reproducibility Checklist

| Capture Segment | Hardware | Reproducible Command (Zero Private Paths) |
| :--- | :--- | :--- |
| Beat 1 (5090 VQA Showdown) | 1× RTX 5090 32GB | `python3 bench/bench_gemma4_vqa_regression.py serve-vqa --label gold-5090 --model-dir /models/gemma-4-26B-A4B-it-bitloom-gold --assistant-dir /models/gemma-4-26B-A4B-it-assistant --tp-size 1 --log-file /tmp/vqa.log --out-json /tmp/vqa.json` |
| Beat 2 (`code_lru` & 29-Task Regression) | 1× RTX 5090 / 2× RTX 3080 | `python3 bench/bench_gemma4_mtp2_showdown.py serve-eval --label gold-ep2 --model-dir /models/gemma-4-26B-A4B-it-bitloom-gold --assistant-dir /models/gemma-4-26B-A4B-it-assistant --tp-size 2 --moe-ep 1 --log-file /tmp/eval.log --out-json /tmp/eval.json` |
| Beat 3 (Auto-KV Telemetry) | Both platforms | `watch -n 0.2 nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv` |
| Beat 4 (Dual 3080 Live Docker) | 2× RTX 3080 20GB | `MODEL_DIR=/models/gemma-4-26B-A4B-it-bitloom-gold docker compose -f docker/compose.gemma4-gold.yml --profile dual-gpu-ep2 up -d` |
