<p align="center">
  <img src="docs/assets/bitloom-logo.jpg" alt="BitLoom Logo" width="120" style="border-radius: 22px;" />
</p>

<h1 align="center">BitLoom</h1>

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

<p align="center">
  <strong>让你的显卡装下更大的模型。</strong><br/>
  BitLoom 是面向 <strong>vLLM 0.35.0</strong> 的权重压缩与融合推理引擎，免校准集、免本地编译 CUDA。<br/>
  让 <strong>Qwen4-35B-A3B Gold</strong>（256 专家 MoE，<code>23.77 GiB</code> 显存 + <code>19.07 GiB</code> Diamond FP8 内存 PLE）在单张 <strong>32 GB SM120</strong> 上以原生 <strong>FULL CUDA Graph</strong> 完整跑通 <strong>128K</strong>（<strong>228.4 tok/s B1</strong>，<strong>反超 NVFP4 +36.4%</strong> · <strong>657.7 B8</strong> · <strong>8/8 全通过</strong>）；将 <strong>SenseNova-Loop-9B Gold</strong> 压至 <strong>7.07 GiB</strong> 常驻（比 4-bit NVFP4 更小，<strong>KL 误差低 2.48×–3.43×</strong>），在 <code>1× SM120</code> 上全面压制 NVFP4（<strong>643.3 tok/s B8</strong> · <strong>62.6 ms 首字</strong> · <strong>257.8 tok/s B1+DFlash2</strong>），并在 BF16 直接 OOM 的 <code>1× SM86 (20 GB)</code> 上解锁 <strong>128K 裸跑 / 64K+DFlash2</strong>；同时在 <strong>Gemma 4 31B-it Gold</strong>（<code>20.55 GiB</code>，比 NVFP4 更小，<code>2× SM86 TP=2</code> <strong>8/8 VQA 全通过</strong>）与 <strong>Gemma 4 26B</strong>（Gold/Silver，三架构 <strong>111/111 全通过</strong>、<code>2× SM86</code> <strong>845.8 tok/s B8</strong>）稳定验证。
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Open--Core)-blue.svg" alt="License"/></a>
  <a href="benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md"><img src="https://img.shields.io/badge/SenseNova--Loop--9B-643.3%20B8%20%7C%20257.8%20B1%2BDF2-brightgreen.svg" alt="SenseNova-Loop-9B E2E"/></a>
  <a href="benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md"><img src="https://img.shields.io/badge/Qwen4--35B--A3B%20128K-228.4%20B1%20%7C%20FULL%20Graph-38BDF8.svg" alt="Qwen4-35B-A3B 128K"/></a>
  <a href="docker/README.md"><img src="https://img.shields.io/badge/vLLM%200.35.0-7%20扩展%20%7C%2030%20Ops%20%7C%20SM80--120-76B900.svg" alt="Multi-SM"/></a>
</p>

<p align="center">
  <a href="https://aiatechco.com/bitloom.html">官网介绍</a> ·
  <a href="#按显存选模型">按显存选模型</a> ·
  <a href="#一条命令启动免本地编译自动选源">一键 Docker 启动</a> ·
  <a href="#modelscope-公开权重下载">ModelScope 权重</a> ·
  <a href="#2-三方实测对决bitloom-vs-nvfp4-vs-bf16">完整实测</a> ·
  <a href="docker/README.md">Docker 部署指南</a>
</p>

![BitLoom 发布主视觉](docs/assets/hero-bitloom-zh.jpg)

---

## 按显存选模型

| 手头显存 | 首选上手模型 | 进阶选择 | 验证状态 |
| :--- | :--- | :--- | :--- |
| **16 GB** | **SenseNova-Loop-9B Gold**（磁盘 `7.86 GiB` / 常驻 `7.07 GiB`） | **Qwen3.5-4B Gold**（`3.84 GiB` 紧凑稠密） | 容量建议（暂缺 16 GB 实卡在线实测） |
| **20 GB · `SM86`** | **SenseNova-Loop-9B Gold**（`7.07 GiB`，`128K` 裸跑 / `64K + DFlash2 Diamond`） | **Gemma 4 26B Silver**（`15.69 GiB`，短上下文） | `SenseNova-Loop-9B Gold` 单卡已实测（裸跑 `147.1K KV`；+DF2 `119.9 B1` / `77.7K KV`；BF16 OOM） |
| **24 GB · `SM89`** | **SenseNova-Loop-9B Gold**（常驻 `7.07 GiB`） | **Gemma 4 26B Gold**（`17.54 GiB`）· **Hy-MT3-30B Gold**（`19.36 GiB`） | 仅完成编译零溢出审计与 Roofline 预测，尚缺实卡端到端实测 |
| **32 GB · `SM120`** | **Qwen4-35B-A3B Gold**（`228.4 B1` / `657.7 B8`，`128K` 原生 `FULL` 图）· **SenseNova-Loop-9B Gold**（`643.3 B8` / `257.8 B1+DF2`）· **Gemma 4 26B Gold**（`17.54 GiB`，`MTP=2`、`128K` 多模态） | **Gemma 4 31B-it Gold**（`20.55 GiB`，容量适配单卡 `32 GB`，暂缺单卡 SM120 在线实测） | 前三者均已单卡实测（`Qwen4-35B` `228.4 B1` 反超 NVFP4 `+36.4%` 且 `8/8 全通过`；`SenseNova-Loop-9B` 全面压制 NVFP4）；`Gemma 4 31B-it Gold` 已在 `2× SM86` 实测（单卡 32 GB 为容量适配推荐） |
| **2× 20 GB · `SM86`** | **Gemma 4 26B Silver / Gold**（`15.69 / 17.54 GiB`，`EP=2 + MTP=2`） | **Gemma 4 31B-it Gold**（`20.55 GiB`，`TP=2 + MTP=2`，*纯稠密架构：仅用 Gold + `TP=2`，不可用 `Silver`/`EP=2`*） | 均已双卡实测：`31B Gold`（`5.18 s` 载入、`40.9K KV`、`8/8 VQA PASS`、`90–127 tok/s`、`83.71%` MTP=2 接受率）；`26B Silver` `845.8 B8` / `463.8K KV`、`Gold` `832.3 B8` / `398.7K KV`、`29/29 全通过` |

> **显存与适用边界说明：**
> - **权重体积不等于运行时总显存**：KV Cache、CUDA Graph、多模态视觉编码器与投机草稿头都会额外占用显存。
> - **`Gemma 4 31B-it` 为纯稠密架构**：请直接使用 **BitLoom Gold**（`20.55 GiB`，比 4-bit NVFP4 `21.70 GiB` 小 `1.15 GiB`）+ **`TP=2`**，不可使用 `Silver` 或 `EP=2`（二者仅面向 MoE 架构）。
> - **`SenseNova-Loop-9B` 上游多模态与并发边界**：当前基于上游 vLLM PR `#64832` 为**纯文本推理模式**（实测发图返回 `HTTP 400: is not a multimodal model`，`model.visual.*` 权重已保留在权重包中待上游接入）；`DFlash2 Diamond` 主打 `B=1` 交互提速（`+15.3%..+17.4%`），高并发 `B ≥ 4` 推荐裸跑 `BitLoom Gold`（`643.3 tok/s B8`）。
> - **`Qwen4-35B-A3B` Diamond FP8 PLE 与上游 `DFlash2` 边界**：已升级 **`19.07 GiB` Diamond FP8 Host PLE**（`31.57 dB` SQNR，较 BF16 净省 `20.5 GB`），在 `1× SM120 (32 GB VRAM + 62 GiB RAM)` 零绕过激活原生 `Qwen4ExpPLEFp8EmbeddingMethod` + **`FULL` CUDA Graph**，实测 **`228.4 B1 Code`（反超 RadixArk NVFP4 `+36.4%`）/ `657.7 B8` / `8/8 (100%) PASS` @ `128K`**；vLLM `0.35.0` 上游 `Qwen4Exp` 暂未开放外部 `DFlash2` proposer（`NotImplementedError`）。
> - **`VLLM_BITLOOM_AUTO_KV=fill` 适用边界**：适合独占显卡或最后启动的服务，自动按剩余显存分配最大 KV 容量，不能承诺在任意多服务混布场景下永不 OOM。
> - **`SM89` 说明**：已完成全部内核的 `sm_89` 零溢出编译审计与性能建模，尚缺真实 `SM89` 显卡的端到端在线实测成绩。

---

## 运行前提

运行预编译容器前，请先确认宿主机满足以下 4 条硬前提：

- **GPU 计算能力 `SM80+`**：支持 `SM80 / SM86 / SM89 / SM90 / SM120`（内置五架构预编译 fatbin；暂不支持 `SM < 80`）。
- **宿主机 NVIDIA 驱动支持 CUDA 13.0**：Linux 驱动需 **`>= 580`**（与运行时镜像内 `NVIDIA_REQUIRE_CUDA="cuda>=13.0"` 严格对齐）。
- **已安装 NVIDIA Container Toolkit**：确保 `docker run --gpus ...` 可正常透传显卡。
- **充足磁盘余量**：需预留基础预编译镜像与模型缓存卷（`bitloom-cache`）空间；首次启动拉取权重时请耐心等待 `GET /health` 返回 `200` 后再发推理请求，后续启动直接复用缓存卷秒启。

## 一条命令启动（免本地编译、自动选源）

直接拉取预编译多架构扩展运行时镜像（`ghcr.io/zji996/vllm-bitloom:v0.35.0`，`vLLM 0.35.0`，零 `nvcc`，内置 7 扩展 / 30 ops 覆盖 `SM80–SM120`），用 **`SenseNova-Loop-9B Gold`** 完成首次推理闭环（磁盘 `7.86 GiB` / 常驻 `7.07 GiB`，首次启动自动缓存至数据卷，后续秒启）：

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

另开终端检查健康状态并发送第一条中文对话：

```bash
curl -fsS http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitloom","messages":[{"role":"user","content":"你好，请用两句话介绍一下自己。"}],"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

可选挂载 **`+ DFlash2 Diamond`**（`0-ULP`，`1.42 GiB` 草稿头）开启 `B=1` 交互提速（`1× SM120` 达 `257.8 tok/s`，`1× SM86` 达 `119.9 tok/s`）：在命令末尾追加 `--speculative-config '{"method":"dflash","model":"kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond","num_speculative_tokens":7}'`（完整参数与本地挂载配方见 [Docker 部署指南](docker/README.md)）。

- **海内外选源说明（重要）**：当前全部 **11 个 `kuohao/*-BitLoom-*` 官方权重仓库均托管在 ModelScope**。中国大陆使用 `BITLOOM_HUB=auto` 自动选 ModelScope；**海外网络或探活超时（默认 `3.0s`）用户请直接显式传入 `-e BITLOOM_HUB=modelscope`**，避免回退 Hugging Face 返回 404。传入本地已存在目录（如 `serve /models/active`）且未在 `--speculative-config` 中引用远程仓库时自动跳过公网探活。
- **`SenseNova-Loop-9B` 思考模式提示**：该模型默认开启思考模式，较短的 `max_tokens` 容易在思考阶段截断；快速连通性测试请保留示例中的 `"chat_template_kwargs":{"enable_thinking":false}`，需要深度推理时删去该项并调大 `max_tokens`。
- **进阶部署**：`SenseNova-Loop-9B + DFlash2 Diamond`、`Qwen4-35B-A3B Gold + RAM PLE`、`Gemma 4 31B-it Gold`（`TP=2 + MTP=2`）、`Gemma 4 26B`（`MTP=2` / 双卡 `EP=2`）、纯离线与 `docker compose` 模板见 [Docker 部署指南](docker/README.md)。

### 离线打包自己的 BF16 模型（免校准集 CLI）

> **公开仓同样支持 GPU 加速打包：** 公开 Open-Core 仓库虽不含私有 CUDA 源码（`csrc/`），但离线打包器支持**纯 PyTorch GPU 加速**。推荐使用 `uv sync --extra gpu` 安装依赖（仅执行 `uv sync` 默认走纯 CPU NumPy，小模型可跑但 `9B`–`31B` 耗时较长）。

```bash
# 推荐：安装纯 PyTorch GPU 加速依赖（公开仓直接可用）
uv sync --extra gpu
# 或仅安装纯 CPU 最小环境（小模型 / CI）：
# uv sync

# 1. BitLoom Gold — 全模型主力旗舰（稠密模型与 MoE 均适用，小稠密模型仅用 Gold）
uv run --no-sync bitloom pack-gold /path/to/bf16-model \
  --output-dir /path/to/model-BitLoom-Gold

# 2. BitLoom Silver — MoE 路由专家专用省显存档（路由专家走定长 lut4_silver，稠密与共享 MLP 保持 Gold）
uv run --no-sync bitloom pack-silver /path/to/bf16-moe-model \
  --output-dir /path/to/model-BitLoom-Silver

# 3. 原始权重体检或已打包成品查验（默认输出 JSON，可选 --output-md / --output-json）
uv run --no-sync bitloom inspect /path/to/model-BitLoom-Gold
```

> **清晰三档体系（拒绝多档菜单膨胀）：**
> - **BitLoom Gold** *（默认推荐主力档）*：采用定长 `Selectable E4M3 LUT5`（主干 `~5.1 bpw`，`27.0–27.5 dB`），稠密模型与 MoE 均适用；小稠密模型直接使用 Gold。
> - **BitLoom Silver** *（MoE 路由专家专用省显存档）*：路由专家采用定长 `lut4_silver`（物理载荷 `4.34375 bpw`，零变长逃逸流、零 `K=704` 补零），稠密层与常驻共享 MLP 保持 **Gold**，关键专家保持 BF16；纯稠密模型会自动拒绝并引导使用 `bitloom pack-gold`。
> - **BitLoom Diamond** *（无损 / FP8 上限档）*：相对原始对应数据类型逐位无损（`0-ULP`），覆盖词表/草稿头/关键专家（`bitmap_bf16`）、原厂 ≤4-bit QAT 权重（`qat_mxfp4`）以及原厂 FP8 权重（`bitmap_fp8`；从 BF16 转 FP8 时为 `31.8 dB` 高保真上限）。

---

## ModelScope 公开权重下载

当前全部 **11 个 `kuohao/*-BitLoom-*` 官方权重仓库**均托管在 ModelScope；海外网络或探活超时用户请在 Docker 启动时显式传入 `-e BITLOOM_HUB=modelscope`。

| 状态 | ModelScope 公开仓库 | 档位 | 体积 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **已上线** | [`kuohao/Qwen4-35B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-BitLoom-Gold) | Gold | `44.27 GiB`（`25.19` GPU + `19.07` PLE） | **头牌主力 #1**：256 专家 MoE + Diamond FP8 内存 PLE（实驻 `23.77 GiB`，单卡 `SM120` **`228.4 B1` / `657.7 B8`** `128K` `FULL` 图；详见 [Docker 部署指南](docker/README.md#22-qwen4-35b-a3b-gold--diamond-fp8-host-ple-1-sm120-32-gb-128k-full-cuda-graphs)） |
| **权重已上线（待 vLLM 接入）** | [`kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond) | Diamond | `0.62 GiB` | Qwen4-35B DFlash2 0-ULP 草稿头 *（权重已发布，待上游 vLLM `Qwen4Exp` 开放 proposer 接入）* |
| **已上线** | [`kuohao/SenseNova-Loop-9B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/SenseNova-Loop-9B-BitLoom-Gold) | Gold | `7.86 GiB`（`7.07` 显存） | **首选上手模型**：56 步循环混合架构（比 NVFP4 小 `5.1%`，当前 vLLM PR `#64832` 纯文本模式） |
| **已上线** | [`kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/SenseNova-Loop-9B-DFlash2-BitLoom-Diamond) | Diamond | `1.42 GiB` | 0-ULP DFlash2 草稿头（`1× SM120` `257.8 tok/s` B1，`1× SM86` `119.9 tok/s`） |
| **已上线** | [`kuohao/gemma-4-31B-it-BitLoom-Gold`](https://modelscope.cn/models/kuohao/gemma-4-31B-it-BitLoom-Gold) | Gold | `20.55 GiB` | 60 层纯稠密多模态（比 NVFP4 小 `1.15 GiB`，`2× SM86 TP=2` `8/8 VQA PASS`） |
| **已上线** | [`kuohao/gemma-4-31B-it-assistant-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/gemma-4-31B-it-assistant-BitLoom-Diamond) | Diamond | `0.67 GiB` | Gemma 4 31B `MTP=2` 100% 0-ULP 草稿头（图文综合接受率 `83.71%`） |
| **已上线** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Gold`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Gold) | Gold | `17.54 GiB` | 128 专家多模态 MoE（三架构 `111/111 全通过`） |
| **已上线** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Silver`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Silver) | Silver | `15.69 GiB` | 定长 MoE Silver（`lut4_silver`，`2× SM86` `845.8 B8` / `463.8K KV`） |
| **已上线** | [`kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond) | Diamond | `0.59 GiB` | Gemma 4 26B `MTP=2` 0-ULP 草稿头 |
| **已上线** | [`kuohao/Hy-MT3-30B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Hy-MT3-30B-A3B-BitLoom-Gold) | Gold | `19.36 GiB` | 30B 稀疏 MoE |
| **已上线** | [`kuohao/Qwen3.5-4B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen3.5-4B-BitLoom-Gold) | Gold | `3.84 GiB` | 紧凑稠密参考（`1× SM120` `1,855 B8`） |

---

## 1. 旗舰实测权重：BitLoom vs BF16 与原厂 QAT4

![BitLoom 旗舰实测权重体积账本](docs/assets/weights-bf16-vs-bitloom-zh.jpg)

| 旗舰模型 | **BitLoom（实测）** | **原生基准** | **实测压缩比与精度表现** |
| :--- | :---: | :---: | :--- |
| **Qwen4-35B-A3B** *（256 专家 + 内存 PLE）* | **Gold `25.19 GiB` 显存**（实驻 `23.77 GiB`）+ **`19.07 GiB` FP8 PLE**（合计 `44.27 GiB`） | `63.92 GiB` 显存 + `38.15 GiB` PLE | **显存压缩 `2.54×` · PLE 压缩 `2.00×`** · MoE W2 `27.18 dB` / FP8 PLE `31.57 dB` · **单张 `32 GB SM120` `128K` 原生 `FULL` 图 `228.4 B1`（`+36.4%` vs NVFP4）`8/8 PASS`** |
| **SenseNova-Loop-9B** *（56 步循环混合架构）* | **Gold 磁盘 `7.86 GiB`**（纯文本 `7.01` / 常驻 `7.07 GiB`）<br/>**+ DFlash2 Diamond `1.42 GiB`**（合计 `8.62 GiB`） | `17.54 GiB` BF16（纯文本 `16.69`）<br/>*（NVFP4：磁盘 `8.28` / 常驻 `9.91 GiB`）* | **比 4-bit NVFP4 更小（磁盘 `-5.1%` / 显存 `-2.84 GiB`）** · `27.49 dB` · `KL 0.0720`（**比 NVFP4 低 `2.48×–3.43×`**），`tech_zh` Top-1 **`+12.54 pp`** |
| **Gemma 4 31B-it** *（60 层纯稠密多模态）* | **Gold `20.55 GiB`**（主干 `5.13 bpw`）<br/>**+ Assistant Diamond `0.67 GiB`**（`0-ULP`） | `58.25 GiB` BF16<br/>*（NVFP4：`21.70 GiB`）* | **压缩 `2.83×` · 比 4-bit NVFP4 小 `1.15 GiB`（`-5.3%`）** · 主干 `27.43 dB` + 绑定词表 `0-ULP` · *纯稠密直接使用 Gold* |
| **Gemma 4 26B-A4B-it** *（128 专家多模态 MoE）* | **Gold `17.54 GiB`**（主干 `5.09 bpw`）<br/>**Silver `15.69 GiB`**（MoE `4.34 bpw` / 有损 `4.42 bpw`） | `48.07 GiB` BF16<br/>*（NVFP4：`15.29 GiB`）* | **压缩 `2.74×–3.06×`** · Gold `KL 0.0326`（比 W4A4 低 `4.52×`）；定长 Silver `KL 0.0364`（比 W4A16 低 `2.27×`）· **`29/29 全通过`** |
| **Hy-MT3-30B-A3B** *（30B 稀疏 MoE）* | **Gold `19.36 GiB`**（主干 `5.09 bpw`） | `55.66 GiB` BF16 | **压缩 `2.89×`** · Dense `27.54 dB` / MoE W2 `27.21 dB` · **单张 `24 GB` 卡可装** |
| **Qwen3.5-4B** *（紧凑稠密参考）* | **Gold `3.84 GiB`**（主干 `5.14 bpw`） | `8.68 GiB` BF16<br/>*（NVFP4：`4.86 GiB`）* | **比 NVFP4 小 `21.1%`** · `27.52 dB` · KL 比 W4A4 低 `6.68×`（`96.37%` Top-1）· *稠密模型直接使用 Gold* |
| **DeepSeek-V4.1-Flash-1214** *（763B 原厂 QAT4 · 容量）* | **Diamond `447.76 GiB`**（`274.55` 显存 + `173.22` Engram） | `475.24 GiB` 原厂 MXFP4 QAT（`286.41` 显存 + `188.83` Engram） | **纯无损再省 `27.48 GiB`（`-5.78%`）**（`0` 有损层、`481/481` SHA-256 校验通过，见 [容量清册](benchmarks/results/2026-12-17-deepseek-v41-flash-1214-diamond-inventory.md)） |
| **MTP / DFlash2 投机草稿头** | **Diamond `1.42`** / **`0.67`** / **`0.62`** / **`0.59 GiB`** | `1.80` / `0.87` / `0.81` / `0.78 GiB` BF16 | **压缩 `1.27×–1.31×` · 100% 0-ULP 逐位无损**（`bitmap_bf16`，无接受率损失） |

---

## 2. 三方实测对决：BitLoom vs NVFP4 vs BF16

![BitLoom vs NVFP4 vs BF16 三架构实测对决](docs/assets/bench-bf16-nvfp4-bitloom-zh.jpg)

| 模型 · 实测维度 | **BitLoom Gold & MoE Silver（实测）** | **NVFP4（`4-bit`）** | **BF16 原版** | **实测结论（[Qwen4 FP8 PLE 端到端](benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md) · [SenseNova 精度](benchmarks/results/2026-12-16-sensenova-loop-9b-pack-accuracy.md) / [端到端](benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md) · [Gemma 4 31B](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md) · [Gold 三架构](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [Silver 端到端](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md)）** |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B · 单卡 `SM120 (32 GB)` (`128K`)** | **Gold（`Diamond FP8` PLE + `FULL`）**：**`23.77 GiB` 显存** · **`181.9K KV`** · **`8/8 PASS`**<br/>**`228.4 B1`** · **`350.6 B4`** · **`657.7 B8`** · **`39.8 s`** 载入 *（较旧版 `22.3 B1` `PIECEWISE` 提速 `10.23×`）* | `RadixArk NVFP4`：`23.13 GiB` · `209.3K KV` · `8/8`<br/>`167.4 B1` · `382.5 B4` · `680.6 B8` *（`FP8` PLE + `FULL`）* | OOM（`63.9 > 32 GB`） | **`228.4 B1 Code`（反超 NVFP4 `+36.4%`、较旧版提速 `10.23×`）· `657.7 B8` · 载入快 `15.0×` · `8/8 全通过` @ `128K`**，零手工绕过 |
| **SenseNova-Loop-9B · 全词表真实 CUDA 核精度** | **Gold**：**`KL 0.0720` · `Top-1 93.03%` · `27.49 dB`**（`7.86 GiB`） | W4A16 `0.1788 / 88.9%`<br/>W4A4 `0.2474 / 86.4%` *（`8.28 GiB`）* | `0.0000 / 100%`<br/>*（`PPL 5.01`，`17.54 GiB`）* | **KL 比 W4A16 低 `2.48×`（比 W4A4 低 `3.43×`），中文技术 `tech_zh` Top-1 领先 `+12.54 pp`，且体积小于 NVFP4** |
| **SenseNova-Loop-9B · 单卡 `SM120 (32 GB)` (`128K`)** | **Gold**：**`338.7 B4` · `643.3 B8` · `62.6 ms 首字` · `357.8K KV` · `7/8`**<br/>**+DFlash2 Diamond**：**`257.8 B1 Code`** · `65.5 ms` · `267.0K KV` | 裸跑：`322.3 B4` · `612.0 B8` · `89.8 ms` · `340.1K` · `6/8`<br/>+DF2：`219.5 B1 Code` · `90.6 ms` · `236.4K` | 裸跑：`50.2 B1` · `343.6 B8` · `223.4K`<br/>+DF2：`143.8 B1 Code` | **裸跑全面压制 NVFP4 W4A4（B4/B8 `+5.1%`、首字快 `1.44×`、KV `+17.7K`、`7/8` vs `6/8`）；`+DFlash2 Diamond` 达 `257.8 B1`（超 NVFP4+DF2 `+17.4%`、`1.79×` BF16+DF2）** *（当前 PR `#64832` 纯文本；`B ≥ 4` 推荐裸跑 Gold）* |
| **SenseNova-Loop-9B · 单卡 `SM86 (20 GB)`** | **Gold**：**`128K`（`147.1K KV`）** · `98.6 ms 首字` · `7/8`<br/>**+DFlash2 Diamond**：**`64K`（`77.7K KV`）** · **`119.9 B1 Code`** | 裸跑：`128K`（`136.6K KV`）· `119.3 ms` · `7/8`<br/>+DF2：**`32K`（`42.4K KV`）** · `103.9 B1 Code` | **OOM**（`~26.5 > 20 GB`） | **BF16 直接 OOM；Gold 解锁完整 `128K`，`Gold + DFlash2 Diamond` 解锁 `64K`（KV 多 `+83.4%`）且 B1 Code 快 `+15.3%`** |
| **Gemma 4 31B-it · 双卡 `2× SM86 (TP=2, MTP=2)`** *（60 层纯稠密）* | **Gold + Diamond**：**`20.55 GiB`** · **`5.18 s`** 载入 · **`40.9K KV`** · **`90–127 tok/s`**（`1024px` 持续 `112.8`）· **`83.71%`** MTP α · **`4/4 + 8/8 VQA PASS`** | `21.70 GiB` *（暂缺双卡 SM86 在线实测）* | OOM（`58.3 > 40 GB`） | **比 4-bit NVFP4 小 `1.15 GiB`，主干 `27.43 dB` 且词表/草稿头 `0-ULP`；双卡 `SM86 (TP=2)` `5.18 s` 载入且 `8/8` 多模态 VQA 全过**（[报告](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md)） |
| **Gemma 4 26B · 双卡 `2× SM86 (EP=2, MTP=2)` & 精度** | **Silver**：**`845.8 B8` · `463.8K KV` · `KL 0.0364` · `29/29`**（`15.69 GiB`）<br/>**Gold**：**`832.3 B8` · `398.7K KV` · `KL 0.0326` · `29/29`**（`17.54 GiB`） | `818.1 B8` · `380.5K KV` · `28/29`<br/>W4A16 `KL 0.0828` / W4A4 `0.1473` | OOM（`48.1 > 40 GB`） | **Gold 与定长 Silver 在吞吐、KV（`+21.9%`）、精度（KL 低 `2.27×–4.52×`）与 `29/29` 全通过（三架构 `111/111`）三线超越 NVFP4** |
| **Qwen3.5-4B · 单卡 `SM120` & 全词表精度** *（紧凑稠密参考）* | **Gold**：**`1,855 B8` · `18.6 ms 首字` · `724K KV` · `KL 0.0166`**（`3.84 GiB`） | `1,717 B8` · `38.9 ms` · `639K`<br/>W4A4 `KL 0.1111`（`4.86 GiB`） | `915 B8` · `38.4 ms` · `501K`（`8.68 GiB`） | **紧凑稠密全指标超越 NVFP4：B8 `+8.0%`、首字快 `2.09×`、KV `+13.4%`、KL 低 `6.68×`、体积小 `21.1%`** |

---

## 3. 工作原理：边解压边计算，省去中间显存回写

![BitLoom 融合推理架构](docs/assets/arch-bitloom-zh.jpg)

| BitLoom 档位 / 模块 | 实现机制 | 精度与位宽 | 工程保障 |
| :--- | :--- | :---: | :--- |
| **BitLoom Diamond** *（无损 / FP8 上限）* | `bitmap_bf16` · `bitmap_fp8` · `qat_mxfp4` | `12.1` / `7.2` / `4.09 bpw` · **0-ULP / `31.8 dB`** | **绝不对原厂 ≤4-bit QAT 二次压缩**；保护对精度敏感的词表、MTP/DFlash2 草稿头、关键 MoE 专家、原厂 FP8 与视频 DiT |
| **BitLoom Gold** *（主力默认档）* | `Selectable E4M3 LUT5`（定长块 + `256 B` 共享内存码本） | **`5.09–5.14 bpw`** · **`27.0–27.5 dB`** | 无变长逃逸流、零 `K` 维补零浪费；**在寄存器内边解压边喂入 BF16 / FP8 张量核心，省去中间显存回写** |
| **BitLoom Silver** *（MoE 省显存档）* | `lut4_silver`（`64×8` E4M3 码本、定长 `N16×K64`）+ 稠密与共享 MLP 保持 Gold | **MoE `4.34375 bpw`** · **`KL 0.0364`** | Gemma 4 26B 显存压至 `15.69 GiB`（比 Gold 省 `1.85 GiB`）、零 `K=704` 补零，**释放 `+16.3%`–`+21.9%` 额外 KV 空间** |
| **预编译多架构扩展运行时** | 7 扩展 / 30 ops · `<2 ms` 硬件探测 · `Auto-KV=fill` | 五架构 Fatbin（`SM80–120`） | 全部核零溢出零栈帧（Gold `105/105` + Silver `69/69`），自动探测 BF16/A-FP8 预填充、自动分配剩余显存、支持内存→傲腾分级卸载 |

---

## 4. 生产部署场景与技术文档导航

![BitLoom 全栈生产部署场景](docs/assets/scenarios-bitloom-zh.jpg)

| 生产场景 | BitLoom 亮点 | 规范文档与实测归档 |
| :--- | :--- | :--- |
| **稠密、循环与 MoE 服务** | `Qwen4-35B-A3B` 单卡 `SM120` `FULL` 图 `228.4 B1`（`+36.4%` vs NVFP4、`8/8 PASS`）；`SenseNova-Loop-9B` 全面压制 NVFP4（`643.3 B8` · `257.8 B1+DF2`）；`Gemma 4 31B-it`（`20.55 GiB`）与 `Gemma 4 26B`（`845.8 B8` / `463.8K KV`）在 `2× SM86` 稳定实测 | [Qwen4-35B FP8 PLE 端到端](benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md) · [SenseNova 精度](benchmarks/results/2026-12-16-sensenova-loop-9b-pack-accuracy.md) · [SenseNova 端到端](benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md) · [Gemma 4 31B](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md) · [Gold 三架构](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [Silver 端到端](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md) |
| **格式数学与零溢出内核** | `lut5_sel` + `lut4_silver` + `bitmap_bf16` + `bitmap_fp8` + `qat_mxfp4`（跨 `SM80–SM120` 零栈帧零溢出，SM86 带宽利用率达 `89.1%`） | [精度矩阵](docs/reference/quant-precision-matrix.md) · [格式规范](docs/reference/format-spec.md) · [数学审计](docs/reference/quant-math-audit-2026-12.md) · [交互式图解](docs/explainers/quant-format.html) |
| **Diamond 无损 QAT4 与视频 DiT** | `DeepSeek-V4.1-Flash-1214` `475.2 → 447.8 GiB`（100% 0-ULP 无损）；`MiniMax-H3` DiT `40.1 → 0.72 GB`（`44.0 TFLOPS`） | [DeepSeek-V4.1-1214 清册](benchmarks/results/2026-12-17-deepseek-v41-flash-1214-diamond-inventory.md) · [QAT4 实测](benchmarks/results/2026-12-13-w080-qat-mxfp4-bench.md) · [视频 DiT 扩展](docs/reference/dit-extension.md) · [语音 ASR/TTS 扩展](docs/reference/speech-extension.md) · [全量基准索引](benchmarks/README.md) |
| **自动 KV、分级卸载与镜像** | 自动 `Auto-KV=fill`、内存→傲腾 PLE 分级卸载、预编译 7 扩展 / 30 ops 多架构运行时镜像（`ghcr.io/zji996/vllm-bitloom:v0.35.0`） | [Docker 部署指南](docker/README.md) · [自动 KV 容量说明](docs/reference/auto-kv-sizing.md) · [内存→傲腾分级卸载](docs/reference/engram-and-cache-architecture.md) · [视觉设计规范](docs/DESIGN.md) |
