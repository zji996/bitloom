# BitLoom SM86 `bitmap_fp8` Fused Kernel & Qwen3.5-4B / DiT Benchmark Report

## 1. Environment & Format Configuration

- **GPU**: `NVIDIA GeForce RTX 3080` (SM `86`, `68` SMs, peak HBM `760.0 GB/s`)
- **PyTorch / CUDA**: `2.15.0+cu132` / CUDA `13.2`
- **Physical Format**: `BitmapFp8BlockPack` (`FormatPrimitive.BITMAP_BF16_FP8`, `logical_bits=8`, `group_size=128`, `k_group=256`, 0-ULP `float8_e4m3fn` Top-3 4-bit exponent bitmap + 4-bit packed `sign_mant` & `escape_exps` + BF16 `group_scales`)
- **Timing Protocol**: CUDA events median (`warmup=20`, `iters=80`, `flush_l2=False`), verified `max_ulp <= 2` vs exact FP32 oracle
- **Timestamp**: `2026-12-11 14:23:29`

## 2. Synthetic LLM & Video DiT Shapes (`bitmap_fp8_gemm` vs `cuBLAS BF16`)

| Shape | Role | B | Phys bpw | Top-3 Cov | SQNR (dB) | Packed / BF16 (MB) | BitLoom (µs) | cuBLAS (µs) | Speedup | BitLoom BW (GB/s) | Peak % | Max ULP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096x4096` | LLM / DiT 4K linear | 1 | 7.380 | 71.90% | 31.79 | 15.48 / 33.55 | 53.8 | 58.4 | **1.09x** | 288.0 | 37.9% | 1 |
| `4096x4096` | LLM / DiT 4K linear | 4 | 7.380 | 71.90% | 31.79 | 15.48 / 33.55 | 61.4 | 54.3 | **0.88x** | 253.0 | 33.3% | 1 |
| `4096x4096` | LLM / DiT 4K linear | 8 | 7.380 | 71.90% | 31.79 | 15.48 / 33.55 | 61.4 | 55.3 | **0.90x** | 254.0 | 33.4% | 1 |
| `4096x4096` | LLM / DiT 4K linear | 64 | 7.380 | 71.90% | 31.79 | 15.48 / 33.55 | 105.5 | 56.3 | **0.53x** | 156.7 | 20.6% | 1 |
| `4096x4096` | LLM / DiT 4K linear | 256 | 7.380 | 71.90% | 31.79 | 15.48 / 33.55 | 369.7 | 121.9 | **0.33x** | 53.2 | 7.0% | 1 |
| `2816x2816` | Gemma 4 / DiT 2.8K linear | 1 | 7.381 | 71.93% | 31.80 | 7.32 / 15.86 | 31.7 | 39.9 | **1.26x** | 230.8 | 30.4% | 0 |
| `2816x2816` | Gemma 4 / DiT 2.8K linear | 4 | 7.381 | 71.93% | 31.80 | 7.32 / 15.86 | 42.0 | 31.7 | **0.76x** | 175.3 | 23.1% | 1 |
| `2816x2816` | Gemma 4 / DiT 2.8K linear | 8 | 7.381 | 71.93% | 31.80 | 7.32 / 15.86 | 42.0 | 31.7 | **0.76x** | 176.4 | 23.2% | 1 |
| `2816x2816` | Gemma 4 / DiT 2.8K linear | 64 | 7.381 | 71.93% | 31.80 | 7.32 / 15.86 | 63.5 | 37.9 | **0.60x** | 126.6 | 16.7% | 1 |
| `2816x2816` | Gemma 4 / DiT 2.8K linear | 256 | 7.381 | 71.93% | 31.80 | 7.32 / 15.86 | 215.0 | 50.2 | **0.23x** | 47.4 | 6.2% | 1 |
| `5120x5120` | Video DiT 14B 5.1K linear | 1 | 7.378 | 71.92% | 31.80 | 24.18 / 52.43 | 70.7 | 82.9 | **1.17x** | 342.4 | 45.1% | 0 |
| `5120x5120` | Video DiT 14B 5.1K linear | 4 | 7.378 | 71.92% | 31.80 | 24.18 / 52.43 | 84.0 | 79.9 | **0.95x** | 288.9 | 38.0% | 1 |
| `5120x5120` | Video DiT 14B 5.1K linear | 8 | 7.378 | 71.92% | 31.80 | 24.18 / 52.43 | 86.0 | 79.9 | **0.93x** | 283.0 | 37.2% | 1 |
| `5120x5120` | Video DiT 14B 5.1K linear | 64 | 7.378 | 71.92% | 31.80 | 24.18 / 52.43 | 212.0 | 90.1 | **0.43x** | 120.2 | 15.8% | 1 |
| `5120x5120` | Video DiT 14B 5.1K linear | 256 | 7.378 | 71.92% | 31.80 | 24.18 / 52.43 | 584.7 | 142.3 | **0.24x** | 50.3 | 6.6% | 1 |

## 3. Real `Qwen3.5-4B` `full_attention` Physical Compression & SQNR (32 Modules)

| Projection | Modules | Shape | Params | Avg SQNR (dB) | Min–Max SQNR | Top-3 Cov | Phys bpw | vs BF16 | vs FP8 g=128 (8.125 bpw) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_attention.q_proj` | 8 | `8192x2560` | 167,772,160 | **31.82** | 31.80–31.83 | 71.86% | **7.385** | 2.17x | -9.11% |
| `full_attention.k_proj` | 8 | `1024x2560` | 20,971,520 | **31.84** | 31.81–31.87 | 71.76% | **7.389** | 2.17x | -9.06% |
| `full_attention.v_proj` | 8 | `1024x2560` | 20,971,520 | **31.85** | 31.81–31.91 | 71.15% | **7.413** | 2.16x | -8.76% |
| `full_attention.o_proj` | 8 | `2560x4096` | 83,886,080 | **31.86** | 31.83–31.96 | 71.78% | **7.385** | 2.17x | -9.11% |
| `full_attention (ALL 32 modules)` | 32 | `mixed` | 293,601,280 | **31.84** | 31.80–31.96 | 71.78% | **7.387** | 2.17x | -9.08% |

## 4. Real `Qwen3.5-4B` `layers.3.self_attn` Kernel Latency (`bitmap_fp8_gemm` vs `cuBLAS BF16`)

| Projection | Shape | B | Phys bpw | SQNR (dB) | BitLoom (µs) | cuBLAS (µs) | Speedup | BitLoom BW (GB/s) | cuBLAS BW (GB/s) | Max ULP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B layer3.q_proj | `8192x2560` | 1 | 7.384 | 31.80 | 58.4 | 67.6 | **1.16x** | 332.0 | 620.9 | 1 |
| Qwen3.5-4B layer3.q_proj | `8192x2560` | 4 | 7.384 | 31.80 | 68.6 | 65.5 | **0.96x** | 283.4 | 641.3 | 1 |
| Qwen3.5-4B layer3.q_proj | `8192x2560` | 8 | 7.384 | 31.80 | 70.7 | 65.5 | **0.93x** | 276.4 | 642.6 | 1 |
| Qwen3.5-4B layer3.q_proj | `8192x2560` | 64 | 7.384 | 31.80 | 109.6 | 67.6 | **0.62x** | 189.2 | 641.0 | 1 |
| Qwen3.5-4B layer3.q_proj | `8192x2560` | 256 | 7.384 | 31.80 | 415.7 | 98.3 | **0.24x** | 59.8 | 482.7 | 1 |
| Qwen3.5-4B layer3.k_proj | `1024x2560` | 1 | 7.383 | 31.81 | 25.4 | 30.7 | **1.21x** | 95.4 | 170.9 | 0 |
| Qwen3.5-4B layer3.k_proj | `1024x2560` | 4 | 7.383 | 31.81 | 32.7 | 34.9 | **1.07x** | 74.9 | 150.9 | 0 |
| Qwen3.5-4B layer3.k_proj | `1024x2560` | 8 | 7.383 | 31.81 | 32.6 | 34.8 | **1.07x** | 75.9 | 152.2 | 1 |
| Qwen3.5-4B layer3.k_proj | `1024x2560` | 64 | 7.383 | 31.81 | 48.1 | 35.8 | **0.74x** | 59.8 | 159.1 | 1 |
| Qwen3.5-4B layer3.k_proj | `1024x2560` | 256 | 7.383 | 31.81 | 103.4 | 33.8 | **0.33x** | 41.1 | 209.5 | 1 |
| Qwen3.5-4B layer3.v_proj | `1024x2560` | 1 | 7.399 | 31.81 | 25.5 | 29.7 | **1.16x** | 95.2 | 176.8 | 1 |
| Qwen3.5-4B layer3.v_proj | `1024x2560` | 4 | 7.399 | 31.81 | 31.7 | 34.8 | **1.10x** | 77.3 | 151.4 | 0 |
| Qwen3.5-4B layer3.v_proj | `1024x2560` | 8 | 7.399 | 31.81 | 30.7 | 31.7 | **1.03x** | 80.8 | 167.0 | 1 |
| Qwen3.5-4B layer3.v_proj | `1024x2560` | 64 | 7.399 | 31.81 | 48.1 | 34.8 | **0.72x** | 59.9 | 163.8 | 1 |
| Qwen3.5-4B layer3.v_proj | `1024x2560` | 256 | 7.399 | 31.81 | 104.4 | 32.8 | **0.31x** | 40.8 | 216.0 | 1 |
| Qwen3.5-4B layer3.o_proj | `2560x4096` | 1 | 7.377 | 31.84 | 31.7 | 39.9 | **1.26x** | 305.0 | 525.5 | 0 |
| Qwen3.5-4B layer3.o_proj | `2560x4096` | 4 | 7.377 | 31.84 | 37.9 | 35.8 | **0.95x** | 256.6 | 586.6 | 1 |
| Qwen3.5-4B layer3.o_proj | `2560x4096` | 8 | 7.377 | 31.84 | 37.9 | 35.8 | **0.95x** | 258.0 | 588.1 | 1 |
| Qwen3.5-4B layer3.o_proj | `2560x4096` | 64 | 7.377 | 31.84 | 82.9 | 45.1 | **0.54x** | 126.8 | 484.4 | 1 |
| Qwen3.5-4B layer3.o_proj | `2560x4096` | 256 | 7.377 | 31.84 | 297.0 | 66.6 | **0.22x** | 44.0 | 366.3 | 1 |

## 5. Single-Tensor Flat-Arena Async PCIe Offload (`video-shard-studio` Interop)

- **DiT Layer `5120x5120`**: Flat 128B-aligned arena `24.18 MB` vs dense BF16 `52.43 MB` -> async `to(device, non_blocking=True)` `1.801 ms` vs `3.902 ms` (**2.17x** faster PCIe offload, `13.42 GB/s`).
