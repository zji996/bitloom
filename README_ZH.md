<p align="center">
  <img src="docs/assets/bitloom-logo.jpg" alt="BitLoom Logo" width="120" style="border-radius: 22px;" />
</p>

<h1 align="center">BitLoom</h1>

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

<p align="center">
  <strong>打破「精度 × 容量 × 速度」量化不可能三角。</strong><br/>
  5-bit 级近 BF16 保真度、比 4-bit NVFP4 更小的整机显存、追平甚至反超 NVFP4 的推理速度——免校准集、免本地编译、一行 Docker 直跑 <strong>vLLM 0.35.0</strong>。
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Open--Core)-blue.svg" alt="License"/></a>
  <a href="benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md"><img src="https://img.shields.io/badge/SenseNova--Loop--9B-643.3%20B8%20%7C%20257.8%20B1%2BDF2-brightgreen.svg" alt="SenseNova-Loop-9B E2E"/></a>
  <a href="benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md"><img src="https://img.shields.io/badge/Qwen4--35B--A3B%20128K-228.4%20B1%20%7C%20FULL%20Graph-38BDF8.svg" alt="Qwen4-35B-A3B 128K"/></a>
  <a href="docker/README.md"><img src="https://img.shields.io/badge/vLLM%200.35.0-7%20扩展%20%7C%2030%20Ops%20%7C%20SM80--120-76B900.svg" alt="Multi-SM"/></a>
</p>

<p align="center">
  <a href="https://aiatechco.com/bitloom.html">官网介绍</a> ·
  <a href="#破局量化不可能三角">破局不可能三角</a> ·
  <a href="#三档正交体系主推-bitloom-gold">三档体系</a> ·
  <a href="#按显存选模型">按显存选模型</a> ·
  <a href="#一条命令启动免本地编译自动选源">一键 Docker</a> ·
  <a href="#modelscope-公开权重下载">ModelScope 权重</a> ·
  <a href="#完整实测对决bitloom-vs-nvfp4-vs-bf16">完整实测</a> ·
  <a href="docker/README.md">Docker 部署指南</a>
</p>

![BitLoom 发布主视觉](docs/assets/hero-bitloom-zh.jpg)

- **`SenseNova-Loop-9B`（56 步循环）**：常驻 **`7.07 GiB`**（**比 4-bit NVFP4 `9.91 GiB` 还省 `2.84 GiB`**），全词表 KL 误差低 **`2.48×–3.43×`**、中文 `tech_zh` Top-1 领先 **`+12.54 pp`**；`1× SM120` 裸跑 B8 反超 **`+5.1%`（`643.3 tok/s`）**、挂 `DFlash2 Diamond` 单流 **`257.8 tok/s`（`+17.4%`）**；`1× SM86 (20 GB)` BF16 直接 OOM，Gold + DFlash2 解锁 `64K`（KV 多 `+83.4%`）。
- **`Qwen4-35B-A3B`（256E MoE + Host PLE）**：GPU `63.92 → 23.77 GiB` + `19.07 GiB` Diamond FP8 PLE（`31.57 dB`，总盘 `44.27 GiB` 净瘦身 `-20.48 GB`）；单卡 `SM120` 解锁原生 `FULL` CUDA Graph，**`B1 228.4 tok/s` 反超 `RadixArk NVFP4` `+36.4%`**、`B8 657.7 tok/s`（`96.6%`）、**`8/8 (100%) PASS`**。
- **`Gemma 4 31B & 26B` + `Qwen3.5-4B`**：31B **`20.55 GiB`**（比 4-bit NVFP4 还小 **`1.15 GiB`**，`2× SM86` `8/8 VQA` / `83.71%` MTP=2）；26B 双卡 `SM86` 定长 Silver **`845.8 tok/s B8` / `463.8K KV` / `29/29 PASS`** 三线反杀 NVFP4；`Qwen3.5-4B` 单卡 `SM120` **`1,855 B8 (+8.0%)` / `18.6 ms TTFT (2.09× 快)` / KL 低 `6.68×`**。

---

## 破局量化不可能三角

为什么现有量化路线全卡在「精度 × 容量 × 速度」的不可能三角？

| 路线 | 精度 | 容量 | 速度 | 核心死穴 |
| :--- | :---: | :---: | :---: | :--- |
| **BF16** | 100% 原版精度 | **太大**（9B 单卡 20 GB OOM，35B 需 64 GB） | 慢（受限 HBM 带宽） | 显存门槛过高 |
| **FP8** | 高（`~31.8 dB`） | **依然太大**（8-bit 仅省一半，26B–35B 仍难塞单卡） | 快（需 `SM89+`） | 压缩比不够，老架构缺原生 FP8 |
| **NVFP4 / 4-bit 硬件量化** | **低（`~20 dB` 物理天花板）** | 中等（大词表不敢压，整机未必更小） | 快（16 死格子算子好写） | 56 步循环 / 中文长尾误差滚雪球（KL 差 `2.5×–6.7×`、回归掉题） |
| **常规非标 5-bit / 熵量化** | 中高 | 较小 | **慢**（先解压回写 HBM 或核爆寄存器） | 算子难写，线上并发吞吐崩盘 |
| **BitLoom（帕累托前沿）** | **近 BF16（`27.0–27.5 dB` + 咽喉层 `0-ULP`）** | **反杀 4-bit**（大词表 0-ULP 抠回显存） | **追平 / 反超 NVFP4** | **主动把复杂度吞进底层 0B Spill 融合 CUDA 核** |

之所以存在“不可能三角”，是因为传统方案在**压低算子复杂度去迁就硬件**（16 刻度固定死格子 FP4）。**BitLoom 选择把复杂度拉到极限，换取帕累托前沿**：离线走 8 套非线性 E4M3 浮点密码本自适应查表（`Selectable LUT5`）+ BF16/FP8 指数分布 `0-ULP` 位图熵编码；在线手写纯寄存器融合 CUDA 核，边解压边直喂 Tensor Core、**零 HBM 中间回写**。借助 **6.3 Astra** 等前沿模型做底层数学推导与 PTX / 寄存器级协同调优，我们将 `SM80–SM120` 五代架构全部 7 组扩展（30 个算子、数百核入口）压至 **`0B` 栈帧 / `0B` 寄存器溢出（0B Spill）**，并预编译进零 `nvcc` 镜像，用户无需碰一行 CUDA。

---

## 三档正交体系（主推 `BitLoom Gold`）

BitLoom 拒绝 GGUF 式多档菜单膨胀，仅提供 **3 档正交配方**——95% 场景直接选 **`BitLoom Gold`**：

| 档位与定位 | 核心机制与位宽 | 适用范围与核心优势 |
| :--- | :--- | :--- |
| **主推默认主力 · `BitLoom Gold`** | `~5.1 bpw`（`5.09–5.14 bpw`）定长 `Selectable E4M3 LUT5`（`256 B` SMEM 码本，零变长逃逸流）+ 咽喉层 `0-ULP bitmap_bf16` | **稠密与 MoE 通用（95% 场景默认选它）**：BF16 母版免校准直压，8 套非线性密码本按每 32/64 权重自适应择优（`27.0–27.5 dB`，较 FP4 误差能量降 80%）；大词表 / LM Head 走 `0-ULP` 抠回显存，经常达成**「5-bit 精度 + 比 4-bit 更省显存 + 反超速度」**。 |
| **无损 / 高保真天花板 · `BitLoom Diamond`** | `bitmap_bf16`（`12.1 bpw`）· `qat_mxfp4`（`4.09 bpw`）· `Diamond FP8` / `bitmap_fp8`（`~7.2 bpw`，`31.6–31.8 dB`） | **严守零二压红线与咽喉无损**：`0-ULP` 逐位无损保护大词表、MTP / DFlash2 草稿头与超级专家；绝不对原厂 ≤4-bit QAT 二次压缩（`DeepSeek-V4.1-Flash-1214` 763B 纯无损再省 `27.48 GiB`）；`Diamond FP8` 压榨高敏层、视频 DiT 与 `Qwen4-35B` Host PLE，内存砍半并解锁 `FULL` CUDA Graph。 |
| **MoE 极限省显存档 · `BitLoom Silver`** | 路由专家定长 `lut4_silver`（`4.34375 bpw`，`64×8` 共享 E4M3 码本、零逃逸流、零 `K=704` 补零），稠密与共享 MLP 守 Gold | **显存吃紧的大 MoE 专用**：关键专家仍守 BF16，比 Gold 再省 `~1.85 GiB`（`Gemma 4 26B` 压至 `15.69 GiB`，释放 `+16.3%`–`+21.9%` KV），双卡 `SM86` 反而创下全场最高 `845.8 tok/s` 与 `463.8K KV`。纯稠密模型会自动拒绝强压 Silver 并引导使用 `bitloom pack-gold`。 |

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
# 推荐：安装纯 PyTorch GPU 加速依赖（公开仓直接可用）；纯 CPU 最小环境用 uv sync
uv sync --extra gpu

# 1. BitLoom Gold — 主推默认主力档（稠密模型与 MoE 均适用，小稠密模型仅用 Gold）
uv run --no-sync bitloom pack-gold /path/to/bf16-model --output-dir /path/to/model-BitLoom-Gold

# 2. BitLoom Silver — MoE 路由专家专用省显存档（路由专家走定长 lut4_silver，稠密与共享 MLP 保持 Gold）
uv run --no-sync bitloom pack-silver /path/to/bf16-moe-model --output-dir /path/to/model-BitLoom-Silver

# 3. 原始权重体检或已打包成品查验（默认输出 JSON，可选 --output-md / --output-json）
uv run --no-sync bitloom inspect /path/to/model-BitLoom-Gold
```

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

## 旗舰实测权重：BitLoom vs BF16 与原厂 QAT4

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

## 完整实测对决：BitLoom vs NVFP4 vs BF16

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

## 融合推理架构与文档导航

![BitLoom 融合推理架构](docs/assets/arch-bitloom-zh.jpg)

> **预编译多架构运行时保障**：内置 **7 组扩展 / 30 ops** 覆盖 `SM80–SM120` 五代 Fatbin，全部核达成零栈帧零溢出（Gold `105/105` + Silver `69/69`，`SM86` 带宽利用率达 `89.1%`）；启动期 `<2 ms` 自动探测 BF16 / A-FP8 预填充路径，并原生支持 `Auto-KV=fill` 与内存→傲腾 PLE/Engram 分级卸载。

![BitLoom 全栈生产部署场景](docs/assets/scenarios-bitloom-zh.jpg)

| 主题 | BitLoom 核心亮点 | 官网、规范文档与实测归档 |
| :--- | :--- | :--- |
| **产品官网与端到端实测** | `Qwen4-35B-A3B` 单卡 `SM120` `FULL` 图 `228.4 B1`（`+36.4%` vs NVFP4、`8/8 PASS`）；`SenseNova-Loop-9B` 全面压制 NVFP4；`Gemma 4 31B & 26B` 双卡 `SM86` 稳定实测 | [官网介绍](https://aiatechco.com/bitloom.html) · [全量基准索引](benchmarks/README.md) · [Qwen4 FP8 PLE](benchmarks/results/2026-12-17-qwen4-35b-a3b-fp8-ple-e2e-showdown.md) · [SenseNova 精度](benchmarks/results/2026-12-16-sensenova-loop-9b-pack-accuracy.md) / [端到端](benchmarks/results/2026-12-16-sensenova-loop-9b-e2e-showdown.md) · [Gemma 4 31B](benchmarks/results/2026-12-16-gemma4-31b-gold-pack-verify.md) · [Gold 三架构](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [Silver 端到端](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md) |
| **格式规范与数学审计** | `lut5_sel` + `lut4_silver` + `bitmap_bf16` + `bitmap_fp8` + `qat_mxfp4`（全栈 0B Spill 融合核） | [格式规范](docs/reference/format-spec.md) · [精度矩阵](docs/reference/quant-precision-matrix.md) · [数学审计](docs/reference/quant-math-audit-2026-12.md) · [交互式图解](docs/explainers/quant-format.html) |
| **Diamond QAT4 与多模态扩展** | `DeepSeek-V4.1-Flash-1214` `475.2 → 447.8 GiB`（100% 0-ULP 无损）；`MiniMax-H3` DiT `40.1 → 0.72 GB`（`44.0 TFLOPS`） | [DeepSeek-V4.1-1214 清册](benchmarks/results/2026-12-17-deepseek-v41-flash-1214-diamond-inventory.md) · [QAT4 实测](benchmarks/results/2026-12-13-w080-qat-mxfp4-bench.md) · [视频 DiT 扩展](docs/reference/dit-extension.md) · [语音 ASR/TTS 扩展](docs/reference/speech-extension.md) |
| **部署镜像与 Open-Core 规范** | 预编译镜像 `ghcr.io/zji996/vllm-bitloom:v0.35.0`、`Auto-KV=fill`、内存→傲腾分级卸载与 Apache-2.0 Open-Core 发布规范 | [Docker 部署指南](docker/README.md) · [自动 KV 容量说明](docs/reference/auto-kv-sizing.md) · [内存→傲腾分级卸载](docs/reference/engram-and-cache-architecture.md) · [视觉与 Open-Core 规范](docs/DESIGN.md) |
