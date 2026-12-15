# BitLoom Gold v2 & Silver Kernel Speedup Report (Zero-Format-Change)

> **Date**: 2026-12-14 · **Format**: BitLoom Format v2 (`format_version="0.2"`, strictly frozen) · **Spill Gate**: `0B / 0B` across all 5 targets (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`)  
> **Hardware Anchors Measured (All 3 Architectures Live)**: `1× SM120 (32 GB)` (`TP=1`), `2× SM86 (2×20 GB)` (`TP=1` Dense / `EP=2` MoE), and `1× SM80 (40 GB HBM2e)` (`TP=1`), running the precompiled 5-SM `bitloom/vllm-bitloom:v2` runtime (`128.3–138.4 ms` cold load, `0` `csrc/` files, `19/19` pure-Python vLLM `0.34.0` overlay verified).

---

## 1. Engineering Optimizations Landed (Zero Checkpoint Break)

All optimizations preserve exact Format v2 (`"0.2"`) binary layout and 0-ULP bit-exact decode parity (`torch.equal(E3, E2)`):

1. **Direct-Register BF16 Prefill TC (`BM=32/64/128, BN=64`)**: Eliminates `6×–11×` weight re-decode at `M >= 25` (`+44%` to `+107%` dense prefill speedup on `SM86`).
2. **15-PTX Packed BF16x2 Main-Plane Decoder (`4.93×` fewer core ops)**: `lop3.b32(..., 0x6a)` + `fma.rn.bf16x2` replaces scalar main-plane unpacking across Decode, Small-M TC, Prefill, and MoE.
3. **Warp-Uniform `mode == 0` (`all4`) Fast Path + Branchless Direct `__ldg` Tail Decode**: Exploits Silver's `91.3%` 4-bit tail block share (`73.2%` M1 warp-uniform rate) and eliminates `2.44×` 16B `cp.async` alignment overfetch on sparse escape streams, with 4-PTX zero-bank-conflict `mode-4` LUT32 patching in hot kernels and 2-PTX ALU escape mapping in LUT-free cold paths.
4. **Width-Aware 62-Bit Escape Window Capacity (`15 / 12 / 10`)**: Replaces the hard-coded `> 10` reload limit with `(count * bw) > 62u`, cutting unnecessary Gold warp reloads.
5. **5-SM Zero-Spill & SM120 4-CTA/SM MoE Residency**: Eliminates `SM80`/`SM90` small-M TC spills (`510` entries + `725` device helpers `0B/0B` spill across all 5 SMs), restores `4 CTAs/SM` (`<= 128` regs) for SM120 MoE `Grouped W13/W2` & `P32 W13/W2`, restores `3-warp M1 DB` (`kb % 12 == 0`) and wordwise `M=2..3` `cp16`.
6. **Fused `w2_input_scale` in `moe_gated_act` + Routed A-FP8 Policy Decoupling + Shared `prebuilt_groups`**:
   - Fuses per-expert `w2_input_scale` into gated activation (with Super Expert `-1` row protection) so `W2` runs the faster unscaled `4-CTA/SM` path.
   - Separates dense A-FP8 (`afp8_min_m=48`) from routed MoE A-FP8 (`afp8_routed_min_pairs=256`, `afp8_routed_min_pairs_per_expert=4.0`, zero `.item()` sync) so sparse `B=4/B=8` decode stays on BF16 WxA16 while large prefill activates routed A-FP8.
   - Shares `escape_int6_moe_build_groups` across `W13` and `W2` in `afp8_escape_int7_v2_moe_gemm_out`.
7. **Route A MoE High-Concurrency Acceleration Suite (Zero Checkpoint Break, `20/20` 5-SM `0B` Spill & Stack)**:
   - **32-Weight 62-Bit Shared Escape Window + Pair-2 30-Bit 4-PTX Fast Path**: Cuts `SM86` Gemma 4 `P=192` `W13` latency by `-11.0%` and `W2` by `-6.2%`.
   - **BF16 Tensor Core (`m16n8k16`) Super Experts**: Accelerates active Super Expert subchains by **`1.57×–4.06×`** (`92–95%` DRAM ceiling) and eliminates the legacy `32B` stack frame in `moe_weighted_combine_bf16_kernel`.
   - **Pair-Local W13 SINQ Prep + Unscaled `4×1` `MIN_BLOCKS=5` + 0-Reg L2 Prefetch**: Pushes `SM86` Gemma 4 `W13` `P=192` down `-15.9%` cumulative (`611.3 → 514.0 µs`).
   - **5-CTA/SM Grouped MoE `MT2` (`16` tokens/pass) + `afp8_v2_moe` Zero-Stack Fix**: Cuts reload-heavy `P=768 skewed` latency by **`-17.3%` to `-23.5%`** (`EP=2 P=768`: **`-31.1%` to `-32.6%`**) with `0.0%` cold `P=24/96` regression, achieving **`20/20` TU×SM `0B` spill / `0B` stack frame** across `sm_80 / sm_86 / sm_89 / sm_90 / sm_120` (`SM120 MT1/MT2 ≤ 126 regs`).

---

## 2. Gate 2 Single-Operator Microbenchmark (`SM86`, Real `Qwen3.5-4B` Checkpoints)

Measured on local `SM86` against the pre-optimization Format v2 baseline and cuBLAS BF16 (`median µs`):

| Real `Qwen3.5-4B` Layer / MoE Shape | `M / P` | Gold v2 Before | **Gold v2 After** | Gold Speedup | **Silver `4.40` After** | vs cuBLAS BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp.down_proj` (`2560×9216`) | `M=1` | `42.4 µs` | `41.0 µs` | `+3.5%` | **`39.9 µs`** | **`2.08×` faster** |
| `mlp.down_proj` (`2560×9216`) | `M=24` | `91.1 µs` | **`80.3 µs`** | **`+13.5%`** | **`77.8 µs`** | **`1.07×` faster** (`82.9 µs`) |
| `mlp.down_proj` (`2560×9216`) | `M=128` | `361.5 µs` | **`195.6 µs`** | **`+84.8%`** | **`177.2 µs`** | — |
| `mlp.gate_proj` (`9216×2560`) | `M=24` | `82.9 µs` | **`56.3 µs`** | **`+47.3%`** | **`51.2 µs`** | **`1.70×` faster** (`87.0 µs`) |
| `mlp.gate_proj` (`9216×2560`) | `M=256` | `593.9 µs` | **`317.4 µs`** | **`+87.1%`** | **`290.8 µs`** | — |
| `linear_attn.out_proj` (`2560×4096`, +SINQ) | `M=3 / 8 / 24` | `44.0 / 43.0 / 73.7 µs` | **`26.6 / 26.6 / 43.8 µs`** | **`+61.6%..+68.3%`** | **`24.6 / 24.6 / 39.9 µs`** | **`1.03×–1.67×` faster** |
| Dense `8192×4096` (Prefill TC) | `M=128 / 256` | `426.0 / 788.5 µs` | **`216.1 / 380.9 µs`** | **`+97.2% / +107.0%`** | — | — |
| MoE `W13` `[124,1408,2816]` (+SINQ) | `P=24 / 32 / 192` | `158.7 / 203.8 / 644.1 µs` | `156.7 / 200.9 / 627.7 µs` | `+1.3%..+2.6%` | **`145.4 / 186.4 / 556.0 µs`** | Silver **`+7.7%..+9.8%`** |
| MoE `W2` `[124,2816,704]` | `P=24 / 32 / 192` | `92.2 / 106.5 / 322.6 µs` | `92.2 / 107.5 / 314.4 µs` | `+0.0%..+2.6%` | **`80.9 / 105.5 / 298.0 µs`** | Silver **`+6.3%..+10.0%`** |

---

## 3. End-to-End Online Serving Results (`vLLM 0.34.0` + `bitloom/vllm-bitloom:v2`)

### 3.1 `2× SM86 (2×20 GB)` / `1× SM86 (20 GB)` — Ampere Local Anchor

| Model · Format | VRAM / GPU | **KV Capacity** | **B=1 Code** | **TTFT p50** | **B=4 Agg** | **B=8 Agg** | **VQA Mean** | **Regression** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-4B · Gold v2 *(Before)* | `5.05 GiB` | `352,125` | `104.5 tok/s` | `62.98 ms` | `308.2 tok/s` | `563.5 tok/s` | — | — |
| **Qwen3.5-4B · Gold v2 *(After)*** | `5.05 GiB` | **`373,051`** (`+4.1%` vs NVFP4) | **`112.01 tok/s`** (`+7.2%`) | **`45.70 ms`** (`-27.4%`) | **`344.61 tok/s`** (`+11.8%`) | **`634.93 tok/s`** (`+12.7%`) | — | — |
| **Qwen3.5-4B · Silver `4.40` *(After)*** | **`4.66 GiB`** | **`387,054`** (**`+8.0%` vs NVFP4**) | **`117.59 tok/s`** (`+12.5%`, `1.63×` BF16) | **`42.44 ms`** (**`1.43×` faster than NVFP4**) | **`374.14 tok/s`** (`+21.4%`) | **`665.51 tok/s`** (`+18.1%`) | — | — |
| Qwen3.5-4B · NVFP4 *(Marlin ref)* | `3.71 GiB` | `358,367` | `150.6 tok/s` | `60.52 ms` | `509.9 tok/s` | `922.2 tok/s` | — | — |
| Qwen3.5-4B · BF16 *(ref)* | `8.49 GiB` | `214,812` | `72.2 tok/s` | `64.73 ms` | `265.6 tok/s` | `501.1 tok/s` | — | — |
| Gemma 4 26B · Gold *(Before, EP=2 MTP=2)* | `10.31 GiB` | `458,883` | `213.4 tok/s` | `58.34 ms` | `391.9 tok/s` | `568.8 tok/s` | `224.3 tok/s` | `29/29 PASS` |
| **Gemma 4 26B · Gold *(Route A, EP=2 MTP=2)*** | `10.31 GiB` | `374,241` | **`241.17 tok/s`** (**`+13.0%`**) | **`48.70 ms`** (**`-16.5%`**) | **`448.15 tok/s`** (**`+14.4%`**) | **`669.74 tok/s`** (**`+17.7%`**) | **`253.76 tok/s`** (**`+13.1%`**) | **`29/29 PASS`** |
| **Gemma 4 26B · Silver `4.40` *(Route A, EP=2 MTP=2)*** | **`9.34 GiB`** | **`449,089`** (**`+18.0%` vs NVFP4**) | **`242.78 tok/s`** (**`+13.8%`**) | **`46.53 ms`** (**`-20.2%`**) | **`475.04 tok/s`** (**`+21.2%`**) | **`674.88 tok/s`** (**`+18.7%`**) | **`259.53 tok/s`** (**`+15.7%`**) | **`29/29 PASS`** |
| Gemma 4 26B · NVFP4 *(TP=2 MTP=2 ref)* | `9.50 GiB` | `380,537` | `292.3 tok/s` | `34.11 ms` | `606.3 tok/s` | `818.1 tok/s` | `318.8 tok/s` | `28/29` (1 fail) |

### 3.2 `1× SM80 (40 GB HBM2e)` — Ampere Datacenter Single-GPU Anchor

| Model · Format | VRAM / GPU | **KV Capacity** | **B=1 Code** | **TTFT p50** | **B=4 Agg** | **B=8 Agg** | **VQA Mean** | **Regression** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-4B · Gold v2 *(Before)* | `5.05 GiB` | `894,618` | `90.8 tok/s` | `61.57 ms` | `259.2 tok/s` | `490.6 tok/s` | — | — |
| **Qwen3.5-4B · Gold v2 *(After)*** | `5.05 GiB` | **`958,393`** (`+7.7%` vs NVFP4) | **`93.09 tok/s`** (`+2.5%`) | **`52.37 ms`** (`-14.9%`) | **`276.86 tok/s`** (`+6.8%`) | **`559.36 tok/s`** (`+14.0%`) | — | — |
| **Qwen3.5-4B · Silver `4.40` *(After)*** | **`4.66 GiB`** | **`1,020,009`** (**>1M KV, `+14.6%` vs NVFP4**) | **`98.74 tok/s`** (`+8.7%`) | **`43.76 ms`** (**`1.67×` faster than NVFP4**) | **`317.02 tok/s`** (**`+22.3%`**) | **`587.86 tok/s`** (**`+19.8%`**) | — | — |
| Qwen3.5-4B · NVFP4 *(Marlin ref)* | `3.71 GiB` | `889,937` | `182.0 tok/s` | `73.25 ms` | `565.8 tok/s` | `1,059.6 tok/s` | — | — |
| Qwen3.5-4B · BF16 *(ref)* | `8.49 GiB` | `702,171` | `112.0 tok/s` | `62.70 ms` | `382.9 tok/s` | `768.8 tok/s` | — | — |
| Gemma 4 26B · Gold *(Before, TP=1 MTP=2)* | `19.14 GiB` | `655,097` | `132.1 tok/s` | `99.54 ms` | `250.3 tok/s` | `368.6 tok/s` | `142.5 tok/s` | `29/29 PASS` |
| **Gemma 4 26B · Gold *(Route A, TP=1 MTP=2)*** | `19.14 GiB` | **`630,264`** (`+4.7%` vs NVFP4) | **`149.56 tok/s`** (**`+13.2%`**) | **`77.91 ms`** (**`-21.7%`**) | **`289.63 tok/s`** (**`+15.7%`**) | **`460.24 tok/s`** (**`+24.9%`**) | **`160.71 tok/s`** (**`+12.8%`**) | **`29/29 PASS`** |
| **Gemma 4 26B · Silver `4.40` *(Route A, TP=1 MTP=2)*** | **`17.26 GiB`** | **`700,566`** (**`+16.4%` vs NVFP4**) | **`154.54 tok/s`** (**`+17.0%`**) | **`72.27 ms`** (**`-27.4%`**) | **`311.15 tok/s`** (**`+24.3%`**) | **`500.61 tok/s`** (**`+35.8%`**) | **`165.19 tok/s`** (**`+15.9%`**) | **`29/29 PASS`** |
| Gemma 4 26B · NVFP4 *(TP=1 MTP=2 ref)* | `16.45 GiB` | `601,934` | `301.1 tok/s` | `30.29 ms` | `680.0 tok/s` | `1,134.0 tok/s` | `337.5 tok/s` | `28/29` (1 fail) |

### 3.3 `1× SM120 (32 GB)` — Blackwell Single-GPU Live Anchor

Upgraded on the live `SM120` node with the precompiled 5-SM fatbin (`138.4 ms` cold load, zero JIT compilation, `4 CTAs/SM` MoE residency, decoupled routed A-FP8, shared `prebuilt_groups`, and `15-PTX` + `mode-4` Silver decoding):

| Model · Format | VRAM / GPU | **KV Capacity** | **B=1 Code** | **TTFT p50** | **B=4 Agg** | **B=8 Agg** | **VQA Mean** | **Regression** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-4B · Gold v2 *(Before)* | `5.05 GiB` | `656,849` | `225.3 tok/s` | `29.67 ms` | `670.4 tok/s` | `1,227.5 tok/s` | — | — |
| **Qwen3.5-4B · Gold v2 *(After)*** | `5.05 GiB` | **`726,702`** (**`+13.7%` vs NVFP4**) | **`252.67 tok/s`** (**`+12.1%`**, `1.52×` BF16) | **`26.70 ms`** (**`1.46×` faster than NVFP4**) | **`786.74 tok/s`** (**`+17.4%`**) | **`1,443.11 tok/s`** (**`+17.6%`**) | — | — |
| **Qwen3.5-4B · Silver `4.40` *(After)*** | **`4.66 GiB`** | **`739,423`** (**`+15.7%` vs NVFP4**) | **`263.49 tok/s`** (**`+17.0%`**, `95.0%` of NVFP4) | **`21.86 ms`** (**`1.78×` faster than NVFP4**) | **`841.24 tok/s`** (**`+25.5%`**, `91.8%` of NVFP4) | **`1,566.17 tok/s`** (**`+27.6%`**, `1.71×` BF16) | — | — |
| Qwen3.5-4B · NVFP4 *(ref)* | `3.71 GiB` | `638,976` | `277.5 tok/s` | `38.85 ms` | `916.1 tok/s` | `1,716.8 tok/s` | — | — |
| Qwen3.5-4B · BF16 *(ref)* | `8.49 GiB` | `500,953` | `165.8 tok/s` | `38.41 ms` | `546.7 tok/s` | `915.3 tok/s` | — | — |
| Gemma 4 26B · Gold *(Before, TP=1 MTP=2)* | `19.14 GiB` | `357,103` | `279.6 tok/s` | `53.65 ms` | `554.0 tok/s` | `893.4 tok/s` | `304.3 tok/s` | `29/29 PASS` |
| **Gemma 4 26B · Gold *(Route A, TP=1 MTP=2)*** | `19.14 GiB` | **`334,019`** (`+1.0%` vs NVFP4) | **`298.11 tok/s`** (**`+6.6%`**) | **`50.76 ms`** (`-5.4%`) | **`666.35 tok/s`** (**`+20.3%`**) | **`1,100.69 tok/s`** (**`+23.2%`**, >1.1K tok/s) | **`321.40 tok/s`** (**`+5.6%`**, `α=66.6%`) | **`29/29 PASS`** |
| **Gemma 4 26B · Silver `4.40` *(Route A, TP=1 MTP=2)*** | **`17.26 GiB`** | **`403,271`** (**`+21.9%` vs NVFP4**) | **`314.08 tok/s`** (**`+12.3%`**) | **`47.15 ms`** (**`-12.1%`**) | **`720.18 tok/s`** (**`+30.0%`**) | **`1,197.68 tok/s`** (**`+34.1%`**) | **`354.53 tok/s`** (**`+16.5%`**) | **`29/29 PASS`** |
| Gemma 4 26B · NVFP4 *(TP=1 MTP=2 ref)* | `16.45 GiB` | `330,871` | `379.4 tok/s` | `32.95 ms` | `935.4 tok/s` | `1,663.6 tok/s` | `435.3 tok/s` | `28/29` (1 fail) |
