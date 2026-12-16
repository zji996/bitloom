# BitLoom Open-Core 分层规范与白名单单向发布流水线

本文档定义 BitLoom 的 **Open-Core 双层切分边界**、零 `csrc/` 预编译运行路径与确定性白名单单向导出流水线。权威白名单与黑名单清单以 [`release/public-manifest.json`](../../release/public-manifest.json) 为唯一真源。

---

## 1. Open-Core 双层架构与授权边界

BitLoom 采用「**开放标准与全栈工具链开源（Apache-2.0）+ 手调多代 CUDA/PTX 融合核闭源/商业授权**」的双层模型：

| 层级 | 包含资产 | 协议与分发方式 |
| :--- | :--- | :--- |
| **公开层（Apache-2.0，单向白名单导出）** | `packages/core/`（统一格式 IR 与位级参考编解码）、`packages/packer/`（免校准体检、`pack-gold` / `pack-silver` / `inspect` 与纯 PyTorch GPU 加速打包）、`packages/vllm-plugin/`（Out-of-Tree `vLLM 0.35.0` 插件、`EP=2` 均衡、`Auto-KV`、Optane/RAM PLE 与 `compat/`）、`packages/kernels/src/`（Python API、`<2 ms` 能力探针、CPU 参考与预编译 `.so` 加载器）、`docker/`（含 27 文件纯 Python `vllm-bitloom` 补丁与 Compose）、默认英文 [`README.md`](../../README.md) + 中文 [`README_ZH.md`](../../README_ZH.md)、[`docs/DESIGN.md`](../DESIGN.md)、`bench/`、`benchmarks/`、`eval/`、公开参考文档、交互说明页与 `release/` 首发素材 | 公开 Git 仓库（[`https://github.com/zji996/bitloom`](https://github.com/zji996/bitloom)，零私有历史单 commit 导出），任何人可自由压缩新模型、复现评测或集成标准格式 |
| **闭源护城河层（仅留私有主仓，严禁导出）** | `packages/kernels/csrc/**`（`SM80 / SM86 / SM89 / SM90 / SM120` 融合 CUDA/PTX 内核源码）以及内部治理资产（`AGENTS.md`、`docs/current.md`、`docs/roadmap.md`、`docs/decision/**`、`docs/reference/open-source-readiness.md`、`.local/**`、`.repo-governance.json`、完整私有 Git 历史） | 面向个人与社区用户通过官方 `ghcr.io/zji996/vllm-bitloom:v0.35.0` Docker 运行时镜像或预编译多架构 `.so` fatbin 免费使用；商业集成、二次分发或内核源码接入需商业授权 |

---

## 2. 零 `csrc/` 公开运行时与 Docker 定位

公开仓库不含 `packages/kernels/csrc/`，运行时完全通过 `packages/kernels/src/bitloom_kernels/jit.py` 内置的预编译二进制加载器工作（启动期零 `nvcc` 依赖）：

1. **`.so` 发现优先级**（`prebuilt_search_dirs()`）：
   - 环境变量 `BITLOOM_PREBUILT_KERNELS_DIR`（多目录以 `:` 分隔）；
   - 环境变量 `BITLOOM_JIT_CACHE_DIR`；
   - 包内目录 `bitloom_kernels/_prebuilt/`。
2. **ABI 与架构核验**：存在 `manifest.json` 时严格校验目标 GPU SM 覆盖、PyTorch `major.minor` 与 CUDA `major` 版本；在无 `csrc/` 的公开树中跳过源码哈希校验并直接经 `torch.ops.load_library` 加载；既无预编译 `.so` 也无 `csrc/` 时抛出清晰指引错误（提示设置 `BITLOOM_PREBUILT_KERNELS_DIR` 或拉取官方镜像）。
3. **Docker 构建边界与 `ghcr.io/zji996/vllm-bitloom:v0.35.0` 运行时**：[`docker/Dockerfile.vllm-bitloom`](../../docker/Dockerfile.vllm-bitloom) 在公开仓中面向**拉取官方预编译 `ghcr.io/zji996/vllm-bitloom:v0.35.0` 运行时镜像**或结合预编译 fatbin 部署；从零执行 `builder` / `dev` 阶段编译 fatbin 需使用包含 `packages/kernels/csrc/` 的授权源码树（缺少 `csrc/` 时 `builder` 阶段自动 fail-fast 报错提示）。当前 `:v0.35.0` 镜像基于 `vllm/vllm-openai:v0.35.0`，内置：
   - **5-SM 全量预编译零 `csrc/`**：全部 **7 套预编译扩展 / 30 ops**（`lut5_sel`、`lut4_silver`、`escape_int6`、`bitmap_bf16`、`bitmap_fp8`、`afp8_prefill`、`qat_mxfp4`）内嵌 `sm_80;sm_86;sm_89;sm_90;sm_120` cubin，镜像层与文件系统 **0 个 `.cu/.cuh/.cpp/csrc`** 文件；
   - **27 文件纯 Python overlay 与自动选源**：启动期 `<30 ms` 完成 SHA-256 overlay 校验，支持 `BITLOOM_HUB=auto|modelscope|huggingface` 与 `VLLM_BITLOOM_AUTO_KV=fill`（早期 `:v2` 预编译基线验收见 [`2026-12-13-docker-v2-fatbin-verify.md`](../../benchmarks/results/2026-12-13-docker-v2-fatbin-verify.md)）。

---

## 3. 确定性白名单单向干净导出（`scripts/export_public_repo.py`）

单向导出器严格读取 [`release/public-manifest.json`](../../release/public-manifest.json) 执行「**显式 `deny_list` 优先拦截 + `whitelist` 默认拒绝 + `required_files` 必选核对**」，输出干净目录（默认 `.local/public-release-staging/`）并支持初始化零历史 orphan 单 commit Git 树：

```bash
# 1. 纯只读预演，输出确定性 JSON 清单（不写磁盘）
python3 scripts/export_public_repo.py --dry-run --json

# 2. 导出干净公开树、初始化零历史单 commit Git 树，并执行 4 道强制发布门禁
python3 scripts/export_public_repo.py \
  --output .local/public-release-staging \
  --init-orphan-git \
  --verify
```

### 4 道强制 Fail-Fast 发布门禁（任一失败即非零退出）

1. **零内核源码泄露门禁**：递归扫描导出树（跳过 `.git/`），断言 **0 个 `.cu` / `.cuh` / `.cpp` 文件**且 `packages/kernels/csrc/` 不存在。
2. **零内部治理文件门禁**：断言导出树中 **0 个内部治理与本地文件**（`AGENTS.md`、`docs/current.md`、`docs/roadmap.md`、`docs/decision/`、`docs/reference/open-source-readiness.md`、`.local/`、`.repo-governance.json` 及全部 `deny_list` 规则匹配项）。
3. **全量脱敏守门**：独立子进程调用 [`scripts/check_sanitization.py`](../../scripts/check_sanitization.py) 扫描导出树，并自动叠加本机私有扩展规则（`.local/sanitization-extra.txt`，若存在），断言 **0 违规**。
4. **无 `csrc/` 公开测试全绿门禁**：在剥离 `csrc/` 的导出树内以隔离 `PYTHONPATH`（屏蔽私有仓源码与 `BITLOOM_CSRC_DIR`，且 `PYTHONDONTWRITEBYTECODE=1` + `-p no:cacheprovider` 保持工作区零污染）执行完整公开 `pytest` 测试集，验证 `core` / `packer` / `kernels`（预编译加载器 + 能力探针 + Ada 仿真）/ `vllm-plugin` / `auto_kv` / `docker` / `sanitization` 脱离 `csrc/` 100% 绿灯自洽。

---

## 4. 首发分发包与双语门面索引

- **双语门面与视觉规范**：英文默认 [`README.md`](../../README.md) · 中文 [`README_ZH.md`](../../README_ZH.md)（独立中英 10 张大片）· [`docs/DESIGN.md`](../DESIGN.md)
- **成品权重 Model Card（HuggingFace / ModelScope）**：[`release/MODEL_CARD_GEMMA4_26B_GOLD.md`](../../release/MODEL_CARD_GEMMA4_26B_GOLD.md)
- **60–90 秒双屏硬核对比首发视频脚本**：[`release/LAUNCH_VIDEO_SCRIPT.md`](../../release/LAUNCH_VIDEO_SCRIPT.md)
- **白名单与 4/4 发布门禁真源清单**：[`release/public-manifest.json`](../../release/public-manifest.json)（经 `python3 scripts/export_public_repo.py --verify` 4/4 门控全绿）
