# BitLoom 语音模型扩展设计（ASR & TTS：Encoder-Decoder / 多阶段声码器）

面向实时语音识别（ASR，如 `Cohere Transcribe 2.0`、`Qwen3-ASR-1.7B`）与多阶段语音合成（TTS，如 `Qwen3-TTS-12Hz-1.7B-Base`），本设计沿用 BitLoom 唯一的 **3 正交原语 + 四条硬原则**（见 [README.md](../../README.md) 与 [quant-precision-matrix.md](quant-precision-matrix.md)），并与 [dit-extension.md](dit-extension.md) 的连续信号高敏保护思想保持一致。

---

## 1. 为什么语音模型不能套用纯文本 LLM 的粗暴低比特量化？

语音模型与视频 DiT 一样属于**混合模态管线（离散语义自回归 + 连续声学/波形信号）**，其量化敏感度呈强烈阶梯分布：

1. **连续声学前端与波形后端极敏且体积小（遵守原则 4 ROI 门控）**：
   - ASR 的 **Audio Encoder**（FastConformer / AuT / Whisper Conv+Attn）负责提取梅尔频谱声学特征，参数量往往仅占全模型 `10%–35%`（或 `< 0.8 GB`），一旦有损压缩会直接抬高底噪、口音与混响场景的 WER；
   - TTS 的 **Stage 1 声码器（Code2Wav / BigVGAN / Flow-Matching 波形解码）** 与 DiT 的 VAE/AdaLN 完全同理：连续波形上采样对微弱量化噪声极度敏感，极易引入金属音、电音与呼吸声伪影，且单模块常驻通常仅 `~0.5–1.0 GiB`，**严禁有损量化**。
2. **自回归解码主干是真正的显存与带宽瓶颈（高 ROI 量化主力）**：
   - ASR 的 **Transformer Decoder / LLM 主干** 与 TTS 的 **Stage 0 Talker AR 主干** 在 `B=1..8` 推理时完全受 HBM 权重读取带宽限制；
   - 压缩这 `~65%–80%` 的主力线性层权重（`escape_int7` `5.09 bpw` 或 `bitmap_fp8` `7.39 bpw`），可同时换回 **显存释放（转给 KV Cache / 多模型同卡共存）** 与 **`1.25×–1.8×` 解码提速**。
3. **声学码本与说话人条件头属于咽喉层（遵守原则 2 零损约束）**：
   - TTS 的 **Subtalker 多码本预测头、Codec Embedding、Speaker Encoder / 音色条件投影** 直接决定声音克隆相似度与韵律/时长稳定性（避免短句跑飞），体积占比 `< 10%`，必须锁定 **0-ULP `bitmap_bf16` 或原生 BF16**。

---

## 2. BitLoom Gold 语音模型统一分层配方

| 模型形态 | 模块分层 | 推荐 BitLoom 原语 | 显存压缩 / 预期提速 | 保护目标与验证红线 |
| :--- | :--- | :--- | :--- | :--- |
| **ASR (Encoder-Decoder / LLM-ASR)**<br>如 `Cohere Transcribe 2.0 (2B)`、`Qwen3-ASR-1.7B` | Audio Encoder（FastConformer / AuT） | **原生 BF16**（超大 Encoder 可选 `bitmap_fp8` `7.39 bpw`） | `1.0×` / `2.17×` | 保护远场、口音、BGM 与零静音幻觉 |
| | Transformer / LLM Decoder 主干 | **`escape_int7` (`5.09 bpw`)**（保守零风险档 `bitmap_fp8`） | 权重 `-54% ~ -68%`<br>解码提速 **`1.3×–1.8×`** | 真实多语种/中英混说集 `ΔWER < 0.2 pp`，静音幻觉 `0%` |
| | `embed_tokens` / `lm_head` / Alignment & Timestamp Heads | **`bitmap_bf16` (`12.1 bpw`, 0-ULP)** 或 BF16 | `-25%`（0 精度损） | 保护词级时间戳与自动语种检测（LID） |
| **TTS (Talker + Subtalker + Code2Wav)**<br>如 `Qwen3-TTS-12Hz-1.7B-Base` | Stage 0 Talker 主干 Transformer | **首选 `bitmap_fp8` (`7.39 bpw`, 0-ULP FP8)**，再 A/B `escape_int7` | 权重 `-54% ~ -68%`<br>12Hz 单步提速 **`1.25×–1.6×`** | 克隆音色余弦相似度零退化、短句时长稳定不跑飞 |
| | Stage 0 Subtalker / Codec Head / Speaker Embed | **`bitmap_bf16` (0-ULP)** 或 **原生 BF16** | 0 误差 | 咽喉层，防止声纹漂移与多码本失真 |
| | Stage 1 Code2Wav 声码器（Conv / BigVGAN / Flow） | **严禁有损量化！锁原生 BF16** | — | 杜绝金属音/电音，优化改走静态图与算子融合 |

---

## 3. 类 DiT 非量化性能调优清单（常比量化本身更先出大收益）

在动手量化语音模型前，优先完成与 [dit-extension.md](dit-extension.md) 同源的 4 项系统级调优：

1. **消除跨阶段 IPC 轮询空等（直降 TTFA）**：
   - 多阶段 TTS（如 Stage 0 Talker → Stage 1 Code2Wav 经共享内存队列传帧）应将轮询休眠（如 `connector_get_sleep_s: 0.01` 的 10 ms 死睡）降至 `<= 1 ms` 或改为事件通知，单次流式 chunk 即可立省 `5–10 ms` 首包音频延迟。
2. **静态形状 CUDA Graph + `torch.compile` 消除 Launch 气泡**：
   - **Code2Wav** 的首包帧（如 `initial_codec_chunk_frames=1`）与稳态滑窗（如 `chunk=25 + left_context=72`）属于固定输入形状，应确保吃满静态 **CUDA Graph**，消除密集小 `Conv1d`/Attention kernel 的 CPU launch 间隙；
   - **Subtalker** 每帧需串行迭代多组声学码本小矩阵（极度 launch-bound），对其编译捕获静态图可带来 **`1.5×–2.5×`** 的帧级提速。
3. **非流式整句 VAD 切分 + vLLM 高吞吐批处理**：
   - 自然对话按句停顿，前端 VAD 切句后以整句喂给非流式 Encoder-Decoder（如 `Cohere Transcribe 2.0`），可同时吃到整句双向声学上下文、Clean 去口癖格式化、`0%` 静音幻觉与高批量 `RTFx` 吞吐（在单卡 Ampere 20GB 上实测 10–26s 音频端到端仅 `124–286 ms`，约 `100×` 实时）。
4. **单卡多服务精确满占共存（`fit` + `fill` / `share`）**：
   - `ASR + TTS` 等小模型同卡共存时，传统手工猜 `--gpu-memory-utilization 0.40 + 0.30 + 0.10` 常白白浪费 `4–6 GiB` 显存；结合 `vllm-bitloom` 的同卡启动文件锁与精确 KV 模式（详见 [kvcache-memory-optimization.md](kvcache-memory-optimization.md)）：
     - 定额并发服务（如 TTS Stage 0/1）使用 **`fit`** 按 `max_num_seqs × max_model_len` 精确分配所需最小 KV；
     - 弹性高并发服务（如 ASR）使用 **`fill`** 吃满剩余物理显存（仅留 `512 MiB` 硬安全垫），把整张卡稳压至 `~96%–97%` 利用率且零 OOM。

---

## 4. 验收门禁（与 LLM / DiT 对齐）

语音模型接入 BitLoom Gold 后，必须通过以下实测门禁方可归档发布：
- **ASR**：多语种 + 中英混说测试集 `ΔWER <= 0.2 pp`、纯静音段幻觉率 `0%`、长音频与主流封装（`wav`/`opus`/`ogg`）`HTTP 200` 端到端通过；
- **TTS**：固定克隆测试集（含短句/长句）音色余弦相似度无显著回退、无时长跑飞、人工抽听零金属音伪影，且 TTFA / RTF 有实测正向提升。
