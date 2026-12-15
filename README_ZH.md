<p align="center">
  <img src="docs/assets/bitloom-logo.jpg" alt="BitLoom Logo" width="120" style="border-radius: 22px;" />
</p>

<h1 align="center">BitLoom</h1>

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

<p align="center">
  <strong>让你的显卡装下更大的模型。</strong><br/>
  BitLoom 是面向 <strong>vLLM</strong> 的权重压缩与融合推理引擎，免校准集、免本地编译 CUDA。<br/>
  将 <strong>Gemma 4 26B</strong> 权重从 <strong>48.07 GiB</strong> 压到 <strong>17.54 GiB（Gold）</strong> 或 <strong>15.69 GiB（MoE Silver）</strong>；稠密模型 <strong>Qwen3.5-4B Gold</strong> 在单卡 SM120 上每项实测指标均超越 NVFP4（<strong>1,855 tok/s 八并发</strong> · <strong>18.6 ms 首字</strong> · <strong>KL 误差低 6.68×</strong>）；在双卡 <strong>2× SM86</strong> 上，Gemma 4 26B <strong>Gold 与定长 Silver 在吞吐、KV 容量与精度三线全部超越 NVFP4</strong>（Silver 达 <strong>845.8 tok/s B8</strong> · <strong>463.8K KV</strong> · <strong>29/29 全通过</strong>）。
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Open--Core)-blue.svg" alt="License"/></a>
  <a href="benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md"><img src="https://img.shields.io/badge/三架构端到端-111%2F111%20全过-brightgreen.svg" alt="111/111 PASS"/></a>
  <a href="benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md"><img src="https://img.shields.io/badge/MoE%20Silver%20双SM86-845.8%20tok%2Fs%20%7C%2029%2F29-38BDF8.svg" alt="MoE Silver E2E"/></a>
  <a href="docker/README.md"><img src="https://img.shields.io/badge/vLLM%200.34.0-SM80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120-76B900.svg" alt="Multi-SM"/></a>
</p>

<p align="center">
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
| **16 GB** | **Qwen3.5-4B Gold**（权重 `3.84 GiB`） | 从 `8K–32K` 上下文起步 | 容量建议（暂缺 16 GB 实卡在线实测） |
| **20 GB · `SM86`** | **Qwen3.5-4B Gold**（权重 `3.84 GiB`） | **Gemma 4 26B Silver**（`15.69 GiB`，短上下文） | `Qwen3.5-4B Gold` 单卡已实测（`154 B1` / `916 B8` / `371K KV`） |
| **24 GB · `SM89`** | **Qwen3.5-4B Gold**（权重 `3.84 GiB`） | **Gemma 4 26B Gold**（`17.54 GiB`）· **Hy-MT3-30B Gold**（`19.36 GiB`） | 仅完成编译零溢出审计与 Roofline 预测，尚缺实卡端到端实测 |
| **32 GB · `SM120`** | **Gemma 4 26B Gold**（`17.54 GiB`，`MTP=2`、`128K`） | **Qwen4-35B-A3B Gold**（`25.19 GiB` 显存 + 内存 PLE） | `Qwen3.5-4B Gold` 与 `Gemma 4 26B Gold` 均已实测 |
| **2× 20 GB · `SM86`** | **Gemma 4 26B Silver**（`15.69 GiB`，`EP=2 + MTP=2`） | **Gemma 4 26B Gold**（`17.54 GiB`，`EP=2 + MTP=2`） | 两者均已双卡实测（Silver `845.8 B8` / `463.8K KV`；Gold `832.3 B8` / `398.7K KV`） |

> **显存与适用边界说明：**
> - **权重体积不等于运行时总显存**：KV Cache、CUDA Graph、多模态视觉编码器与 MTP 草稿头都会额外占用显存。
> - **`VLLM_BITLOOM_AUTO_KV=fill` 适用边界**：适合独占显卡或最后启动的服务，自动按剩余显存分配最大 KV 容量，不能承诺在任意多服务混布场景下永不 OOM。
> - **`SM89` 说明**：已完成全部内核的 `sm_89` 零溢出编译审计与性能建模，尚缺真实 `SM89` 显卡的端到端在线实测成绩。

---

## 一条命令启动（免本地编译、自动选源）

直接拉取预编译多架构扩展运行时镜像（`ghcr.io/zji996/vllm-bitloom:v0.34.0`，零 `nvcc`，内置 7 扩展 / 30 ops 覆盖 `SM80–SM120`），先用 **`Qwen3.5-4B Gold`** 完成首次推理闭环（首次启动需下载约 `4.12 GB` 权重，之后直接复用缓存卷秒启）：

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v bitloom-cache:/cache \
  -e HF_HOME=/cache/huggingface \
  -e MODELSCOPE_CACHE=/cache/modelscope \
  -e BITLOOM_HUB=auto \
  -e VLLM_BITLOOM_AUTO_KV=fill \
  ghcr.io/zji996/vllm-bitloom:v0.34.0 \
  serve kuohao/Qwen3.5-4B-BitLoom-Gold \
  --served-model-name bitloom \
  --quantization bitloom \
  --max-model-len 8192 \
  --max-num-seqs 4
```

另开终端检查健康状态并发送第一条中文对话：

```bash
curl -fsS http://127.0.0.1:8000/health

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"bitloom","messages":[{"role":"user","content":"你好，请用两句话介绍一下自己。"}],"max_tokens":128}'
```

- **国内自动选源**：`BITLOOM_HUB=auto` 默认探测 ModelScope 可达性并自动切换国内源，海外网络静默回退 Hugging Face；传入本地已存在目录（如 `serve /models/active`）时自动跳过公网探活。
- **进阶部署**：Gemma 4 26B 最简无 MTP / 排行榜 `MTP=2`、双卡 `EP=2`/`TP=2`、纯离线与 `docker compose` 模板见 [Docker 部署指南](docker/README.md)。

### 离线打包自己的 BF16 模型（免校准集 CLI）

```bash
uv sync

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

| 状态 | ModelScope 公开仓库 | 档位 | 体积 | 说明 |
| :--- | :--- | :---: | :---: | :--- |
| **已上线** | [`kuohao/Qwen3.5-4B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen3.5-4B-BitLoom-Gold) | Gold | `3.84 GiB` | 首选上手模型（稠密架构） |
| **已上线** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Gold`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Gold) | Gold | `17.54 GiB` | 128 专家多模态 MoE 主模型 |
| **已上线** | [`kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-assistant-BitLoom-Diamond) | Diamond | `0.59 GiB` | Gemma 4 26B `MTP=2` 0-ULP 草稿头 |
| **已上线** | [`kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-Dflash2-BitLoom-Diamond) | Diamond | `0.62 GiB` | Qwen4-35B DFlash2 0-ULP 草稿头 |
| **已上线** | [`kuohao/gemma-4-26B-A4B-it-BitLoom-Silver`](https://modelscope.cn/models/kuohao/gemma-4-26B-A4B-it-BitLoom-Silver) | Silver | `15.69 GiB` | 定长 MoE Silver（`lut4_silver`） |
| **已上线** | [`kuohao/Hy-MT3-30B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Hy-MT3-30B-A3B-BitLoom-Gold) | Gold | `19.36 GiB` | 30B 稀疏 MoE |
| **已上线** | [`kuohao/Qwen4-35B-A3B-BitLoom-Gold`](https://modelscope.cn/models/kuohao/Qwen4-35B-A3B-BitLoom-Gold) | Gold | `25.19 GiB` + PLE | 256 专家 MoE + 内存/傲腾 PLE |

---

## 1. 旗舰实测权重：BitLoom vs BF16 与原厂 QAT4

![BitLoom 旗舰实测权重体积账本](docs/assets/weights-bf16-vs-bitloom-zh.jpg)

| 旗舰模型 | **BitLoom（实测）** | **原生基准** | **实测压缩比与精度表现** |
| :--- | :---: | :---: | :--- |
| **Gemma 4 26B-A4B-it** *（128 专家多模态 MoE）* | **Gold `17.54 GiB`**（主干 `5.09 bpw`）<br/>**Silver `15.69 GiB`**（MoE `4.34 bpw` / 有损 `4.42 bpw`） | `48.07 GiB` BF16<br/>*（NVFP4：`15.29 GiB`）* | **压缩 `2.74×–3.06×`** · Gold `KL 0.0326`（比 W4A4 低 `4.52×`）；定长 Silver `KL 0.0364`（比 W4A16 低 `2.27×`）· **`29/29 全通过`** |
| **Qwen4-35B-A3B** *（256 专家 + 内存 PLE）* | **Gold `25.19 GiB` 显存** + `38.15 GiB` 内存 PLE | `63.92 GiB` 显存 + `38.15 GiB` PLE | **显存压缩 `2.54×`** · MoE W2 `27.18 dB` / Dense `26.69 dB` · **单张 `32 GB` 卡可装**（内存→傲腾 PLE） |
| **Hy-MT3-30B-A3B** *（30B 稀疏 MoE）* | **Gold `19.36 GiB`**（主干 `5.09 bpw`） | `55.66 GiB` BF16 | **压缩 `2.89×`** · Dense `27.54 dB` / MoE W2 `27.21 dB` · **单张 `24 GB` 卡可装** |
| **Qwen3.5-4B** *（248 层稠密混合架构）* | **Gold `3.84 GiB`**（主干 `5.14 bpw`） | `8.68 GiB` BF16<br/>*（NVFP4：`4.86 GiB`）* | **比 NVFP4 小 `21.1%`** · `27.52 dB` · KL 比 W4A4 低 `6.68×`（`96.37%` Top-1）· *稠密模型直接使用 Gold* |
| **DeepSeek-V4.1-Flash-1017** *（763B 原厂 QAT4 · 容量）* | **Diamond `447.76 GiB`**（`274.55` 显存 + `173.22` Engram） | `475.24 GiB` 原厂 MXFP4 QAT（`286.41` 显存 + `188.83` Engram） | **纯无损再省 `27.48 GiB`（`-5.78%`）**（`0` 有损层、`481/481` SHA-256 校验通过，见 [全量基准索引](benchmarks/README.md)） |
| **MTP / DFlash2 投机草稿头** | **Diamond `0.59 GiB`** / **`0.62 GiB`** | `0.78 GiB` / `0.81 GiB` BF16 | **压缩 `1.31×` · 100% 0-ULP 逐位无损**（`bitmap_bf16`，无接受率损失） |

---

## 2. 三方实测对决：BitLoom vs NVFP4 vs BF16

![BitLoom vs NVFP4 vs BF16 三架构实测对决](docs/assets/bench-bf16-nvfp4-bitloom-zh.jpg)

| 模型 · 实测维度 | **BitLoom Gold & MoE Silver（实测）** | **NVFP4（`4-bit`）** | **BF16 原版** | **实测结论（[Gold 三架构](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [Silver 端到端](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md)）** |
| :--- | :---: | :---: | :---: | :--- |
| **Qwen3.5-4B · 全词表精度** | **Gold**：**`PPL 4.39` · `KL 0.0166` · `Top-1 96.37%`**（`3.84 GiB`） | W4A16 `0.0567 / 92.3%`<br/>W4A4 `0.1111 / 89.1%` *（`4.86 GiB`）* | `4.37 / 0.000 / 100%`<br/>*（`8.68 GiB`）* | **Gold KL 比 W4A4 低 `6.68×`（比 W4A16 低 `3.41×`），同时体积比 NVFP4 小 `21.1%`** |
| **Qwen3.5-4B · 单卡 `SM120 (32 GB)`** | **Gold**：**`289 B1` · `1,009 B4` · `1,855 B8` · `18.6 ms 首字` · `724K KV` · `8/8`** | `278 B1` · `916 B4` · `1,717 B8` · `38.9 ms` · `639K KV` | `166 B1` · `547 B4` · `915 B8` · `38.4 ms` · `501K KV` | **稠密全指标超越 NVFP4：B1 `+4.0%`、B4 `+10.1%`、B8 `+8.0%`、首字快 `2.09×`、KV 多 `+13.4%`** |
| **Qwen3.5-4B · `SM86` & `SM80`** | **SM86 Gold**：**`154 B1` · `916 B8` · `28.1 ms 首字` · `371K KV`**<br/>**SM80 Gold**：**`145 B1` · `967 B8` · `52.4 ms 首字` · `956K KV`** | SM86 `151 B1` · `922 B8` · `60.5 ms` · `358K`<br/>SM80 `182 B1` · `1,060 B8` · `73.2 ms` · `890K` | SM86 `72 B1` · `501 B8` · `215K`<br/>SM80 `112 B1` · `769 B8` · `702K` | **SM86 上 B1/首字（快 `2.15×`）/KV 超越 NVFP4；SM80 首字最快、KV 容量最大** |
| **Gemma 4 26B · 回复区精度** | **Gold**：**`KL 0.0326` · `Top-1 95.79%`**（`17.54 GiB`）<br/>**Silver**：**`KL 0.0364` · `Top-1 95.29%`**（`15.69 GiB`） | W4A16 `0.0828 / 93.3%`<br/>W4A4 `0.1473 / 90.8%` *（`15.29 GiB`）* | `0.0000 / 100%`<br/>*（`PPL 6.94`，`48.07 GiB`）* | **Gold KL 比 W4A4 低 `4.52×`（比 W4A16 低 `2.54×`）；定长 Silver KL 比 W4A16 低 `2.27×`（比 W4A4 低 `4.04×`）** |
| **Gemma 4 26B · 双卡 `2× SM86 (EP=2, MTP=2)`** | **Silver**：**`295 B1` · `605 B4` · `845.8 B8` · `319 VQA` · `463.8K KV` · `29/29`**<br/>**Gold**：**`299 B1` · `583 B4` · `832.3 B8` · `318 VQA` · `398.7K KV` · `29/29`** | `292 B1` · `606 B4` · `818.1 B8` · `319 VQA` · `380.5K KV` · `28/29` *（1 项失败）* | OOM（`48.1 > 40 GB`） | **Gold 与定长 Silver 在吞吐、KV 与精度三线全部超越 NVFP4：Silver B8 `845.8` 全格式第一，KV 达 `463.8K`（超 NVFP4 `+21.9%`）** |
| **Gemma 4 26B · 单卡 `SM120` & `SM80`（`MTP=2`）** | **SM120 Gold**：**`303 B1` · `748 B4` · `1,340 B8` · `35.4 ms` · `336K KV` · `29/29`**<br/>**SM80 Gold**：**`219 B1` · `499 B4` · `771 B8` · `40.6 ms` · `632K KV` · `29/29`** | SM120 `379 B1` · `1,664 B8` · `331K` · `28/29`<br/>SM80 `301 B1` · `1,134 B8` · `602K` · `28/29` | OOM（`48.1 > 32/40 GB`） | **诚实边界：SM120/SM80 MoE 上 NVFP4 吞吐更高；BitLoom Gold 赢在精度（KL 降 `2.54×–4.52×`）、更高 MTP 接受率（`67.3%` / `68.7%`）、更大 KV 以及 `29/29` 全通过（NVFP4 为 28 项通过、1 项失败）** |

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
| **稠密与多模态 MoE 服务** | `Qwen3.5-4B` 单卡 SM120 每项指标超越 NVFP4（`1,855 B8` · `18.6 ms`）；`Gemma 4 26B` Gold 与定长 Silver 在双卡 SM86 三线超越 NVFP4（`845.8 B8` / `463.8K KV` / `29/29 全通过`） | [Gold 三架构实测](benchmarks/results/2026-12-15-lut5-sel-gold-e2e-3arch-showdown.md) · [MoE Silver 端到端实测](benchmarks/results/2026-12-15-lut4-silver-gate3-e2e.md) · [Gold CUDA 微基准](benchmarks/results/2026-12-14-lut5-sel-gate2-cuda-bench.md) · [Silver CUDA 微基准](benchmarks/results/2026-12-15-lut4-silver-gate2-cuda-bench.md) |
| **格式数学与零溢出内核** | `lut5_sel` + `lut4_silver` + `bitmap_bf16` + `bitmap_fp8` + `qat_mxfp4`（跨 `SM80–SM120` 零栈帧零溢出，SM86 带宽利用率达 `89.1%`） | [精度矩阵](docs/reference/quant-precision-matrix.md) · [格式规范](docs/reference/format-spec.md) · [数学审计](docs/reference/quant-math-audit-2026-12.md) · [交互式图解](docs/explainers/quant-format.html) |
| **Diamond 无损 QAT4 与视频 DiT** | `DeepSeek-V4.1-Flash-1017` `475.2 → 447.8 GiB`（100% 0-ULP 无损）；`MiniMax-H3` DiT `40.1 → 0.72 GB`（`44.0 TFLOPS`） | [QAT4 实测](benchmarks/results/2026-12-13-w080-qat-mxfp4-bench.md) · [视频 DiT 扩展](docs/reference/dit-extension.md) · [语音 ASR/TTS 扩展](docs/reference/speech-extension.md) · [全量基准索引](benchmarks/README.md) |
| **自动 KV、分级卸载与镜像** | 自动 `Auto-KV=fill`、内存→傲腾 PLE 分级卸载、预编译 7 扩展 / 30 ops 多架构运行时镜像（`ghcr.io/zji996/vllm-bitloom:v0.34.0`） | [Docker 部署指南](docker/README.md) · [自动 KV 容量说明](docs/reference/auto-kv-sizing.md) · [内存→傲腾分级卸载](docs/reference/engram-and-cache-architecture.md) · [视觉设计规范](docs/DESIGN.md) |
