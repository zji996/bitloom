# BitLoom — Visual & Homepage Design System (`DESIGN.md`)

This document defines the unified visual identity, layout grammar, bilingual parity rules, and Nano Banana 3 (`image-generator`) art-direction standards for **BitLoom** public documentation and launch visuals.

---

## 1. Core Positioning: `BF16` vs `NVFP4` vs `BitLoom` (`Diamond / Gold / Silver`)

- **Headline Promise**:
  - EN: **Run larger models on the GPU you already own.**
  - ZH: **让你的显卡装下更大的模型。**
- **Unified Clean Tier Branding (Zero Version Suffixes Externally)**:
  - **BitLoom Gold** *(Flagship Default)* — Fixed-width `Selectable E4M3 LUT5` (`~5.1 bpw`, `27.0–27.5 dB`, `2.54×–2.89×` shrink vs BF16). Use for all Dense models and as the accuracy-first default for MoE. Beats NVFP4 across **every dense metric** on SM120 (`1,855 B8`, `18.6 ms TTFT`, `6.68×` lower KL vs W4A4) and beats NVFP4 on `2× SM86` MoE (`299 B1 / 832 B8`, `4.52×` lower KL vs W4A4, `29/29 PASS`).
  - **BitLoom Silver** *(MoE Routed-Expert Compact Tier)* — Fixed-width `lut4_silver` on routed MoE experts (`4.34375 bpw` payload+selector, zero variable-length escape stream, zero `K=704` pad) while keeping Dense & Shared MLP at **Gold** and critical experts at BF16. Shrinks `Gemma 4 26B` to **`15.69 GiB`** (`-1.85 GiB` vs Gold), achieves **`KL 0.0364`** (`2.27×` lower than NVFP4 W4A16) and **`95.29%` Top-1**, and sets `2× SM86` records of **`845.8 tok/s` B8**, **`604.5 tok/s` B4**, **`463.8K` 128K KV** (`+21.9%` vs NVFP4), and **`29/29 PASS`**. Pure-dense models are not compressed to Silver and use `bitloom pack-gold`.
  - **BitLoom Diamond** *(Lossless / FP8 Ceiling)* — `bitmap_bf16` / `bitmap_fp8` (`0-ULP` native FP8 or `31.8 dB` BF16→FP8 ceiling) / native QAT4 `qat_mxfp4` (`100%` 0-ULP lossless shrink, zero double-quantization).
- **Honest Win-Boundary Framing**: Public pages and posters compare **three industry-relevant anchors only** (`BF16`, `NVFP4`, and `BitLoom Gold & MoE Silver`) with **zero internal format version numbers (`v1`/`v2`/`v3`, `0.2`/`0.3`)** and explicit win/loss boundaries: SM120 total sweep applies to dense `Qwen3.5-4B`; on SM120 MoE (`Gemma 4 26B`), BitLoom wins fidelity (`2.54×–4.52×` lower KL) and `29/29 PASS` (NVFP4: 28/29, 1 fail); on `2× SM86`, both Gold and fixed-width Silver beat NVFP4 across throughput, KV capacity, and accuracy.
- **5-Second Rule**: First-time visitors immediately know what BitLoom is, which model fits their VRAM, and how to run `Qwen3.5-4B Gold` in one `docker run` command.

---

## 2. Layout Grammar: Strict 1-Poster ↔ 1-Table Rhythm

Both **`README.md` (English default)** and **`README_ZH.md` (Chinese)** follow a clean cadence pairing each Nano Banana 3 poster with scannable Markdown tables:

| Block | Companion Poster (`EN` / `ZH`) | Companion Content | Focus |
| :--- | :--- | :--- | :--- |
| **0. Hero + VRAM Selector + Quick Start** | `hero-bitloom[-zh].jpg` | Plain-language value prop + VRAM selection table + one-command `Qwen3.5-4B Gold` Docker run (`ghcr.io/zji996/vllm-bitloom:v0.34.0`) + `curl` check + 3-command CLI (`pack-gold` / `pack-silver` / `inspect`) + ModelScope links | Immediate understanding + zero-friction first run |
| **1. Packed Weight Footprint** | `weights-bf16-vs-bitloom[-zh].jpg` | **1 Table** — `BitLoom` vs `BF16` & `QAT4` size, bpw & fidelity | Real packed flagship models |
| **2. Head-to-Head Benchmarks** | `bench-bf16-nvfp4-bitloom[-zh].jpg` | **1 Table** — `BitLoom Gold & MoE Silver` vs `NVFP4` vs `BF16` accuracy, speed & KV | Quantitative proof with honest win boundaries |
| **3. Architecture** | `arch-bitloom[-zh].jpg` | **1 Table** — `Diamond / Gold / Silver` & precompiled 7-ext / 30-op multi-SM runtime | Register-fused decompression blueprint |
| **4. Production Workloads** | `scenarios-bitloom[-zh].jpg` | **1 Table** — 4 production workloads linked to deep-dive specs | Breadth + doc navigation |

---

## 3. Color Palette & Rich Visual Language

Every visual shares a cohesive Apple Silicon / NVIDIA GTC keynote aesthetic with rich 3D depth, volumetric ambient lighting, luminous fiber-optic bit-loom motifs, and frosted obsidian glass surfaces:

| Role | Hex | Usage |
| :--- | :---: | :--- |
| **Canvas Background** | `#060A13` | Deep obsidian space-navy with subtle radial volumetric glow (`>12:1` text contrast) |
| **Glass Card Surface** | `#0F172A` | Frosted translucent dark-glass panels with glowing `1px` specular borders |
| **BitLoom Gold Primary** | `#8B5CF6 → #06B6D4` | Electric Purple to Neon Cyan gradient — exclusively highlights **BitLoom Gold** |
| **BitLoom Silver** | `#38BDF8` | Cool Sky Cyan — fixed-width MoE Silver (`4.34375 bpw`) |
| **0-ULP / Pass / Win Accent** | `#10B981` | Emerald Green — Diamond `0-ULP`, `111/111 PASS`, `29/29 PASS`, `Beats NVFP4` |
| **BF16 Reference** | `#94A3B8` / `#475569` | Cool Titanium Silver-Slate — native full-precision `BF16` baseline |
| **NVFP4 Warning / Collapse** | `#EF4444` / `#F97316` | Coral Red / Orange — 4-bit quantization distortion & regression failures |

---

## 4. Bilingual Asset & Anti-Clutter Rules

- **Aspect Ratio & Format**: `16:9` widescreen high-resolution `.jpg` stored in `docs/assets/`.
- **Default Language & Parity**:
  - `README.md` = **English (default)** → uses `docs/assets/<name>.jpg`.
  - `README_ZH.md` = **Simplified Chinese** → uses localized `docs/assets/<name>-zh.jpg` (native Chinese typography throughout).
- **Rich Yet Razor-Sharp**:
  - Embrace rich 3D visual elements (luminous GPU dies, optical bit streams, glowing gauges, micro-icons, depth shading), while keeping text containers ultra-clean and high-contrast.
  - Zero axis tick grids, zero mathematical formulas, zero low-level PTX names, and zero internal version labels (`v1`/`v2`/`v3`) inside posters.
  - Use clear, plain Chinese without internal jargon (e.g., use `通过 28 项、失败 1 项` rather than ambiguous shorthand) and visually inspect every generated image pixel-by-pixel before publishing.

---

## 5. Factual Honesty, Public Image Standard & Sanitization Redlines

1. **100% Measured Truth**: Every metric must come directly from verified benchmark artifacts (`Gemma 4 26B`, `Qwen4-35B-A3B`, `Qwen3.5-4B`, `Hy-MT3-30B-A3B`, `DeepSeek-V4.1-Flash-1017`). Never hand-copy guesses, extrapolate cross-batch ratios, or reuse legacy variable-length Silver numbers for fixed-width MoE Silver.
2. **Official Public Distribution Anchors**: All public Quick Start, Docker, Compose, and Model Card commands standardize on the verified public GHCR image **`ghcr.io/zji996/vllm-bitloom:v0.34.0`** and public repository **`github.com/zji996/bitloom`** (explicitly allowlisted by local sanitization policy), plus public ModelScope repositories under `https://modelscope.cn/models/kuohao/...`.
3. **From-Scratch Generation Mandate (Zero Incremental Data Edits)**: Whenever benchmark data changes or any single digit, bar length, unit, or label is wrong, **ALWAYS discard the image and regenerate cleanly from scratch** via Nano Banana 3 (`image-generator`) — never patch numbers onto an old image.
4. **Zero Internal Leaks**: No internal work-item IDs, local hostnames, IPs, personal filesystem paths, or consumer GPU brand model names (`SM80 / SM86 / SM89 / SM90 / SM120` + VRAM capacity only).
5. **Release Gate**: All updates must pass `scripts/check_sanitization.py` (0 violations), link verification, pixel-by-pixel numeric audit, and `scripts/export_public_repo.py --verify` (4/4 Open-Core gates).
