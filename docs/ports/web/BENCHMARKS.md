# Shale web benchmark — suite

- when: 2026-12-11T14:05:27.941Z
- agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36
- gpu: apple metal-3 (timestamp-query: yes)
- cpu threads: 14
- prompt 16, decode 32/run × 1 runs, warmup 8

## Multi-Model Suite Summary

| model | quant & shape | streamed/tok | wasm tok/s | webgpu tok/s | hybrid (auto) tok/s | vs wasm | peak GB/s | verify |
|:--|:--|--:|--:|--:|--:|--:|--:|:--:|
| **shale_2m_8k_muon_best_t158** | T158 (L=4, d=160, V=4096) | 0.37 MiB | **5019.6** | 1679.8 | 4312.7 | 0.86× | 1.97 | ✅ 8.6e-6 |
| **shale_13m_15k_best_t158** | T158 (L=10, d=320, V=4096) | 2.57 MiB | **980.5** | 933.9 | 962.4 | 0.98× | 2.64 | ✅ 9.5e-6 |
| **shale_25m_organic_v3_sft_t158** | T158 (L=12, d=448, V=4096) | 5.77 MiB | 473.1 | **704.5** | 510.9 | 1.49× | 4.26 | ✅ 1.0e-5 |
| **smollm2_135m_q4** | Q4_0 (L=30, d=576, V=49152) | 72.28 MiB | 23.1 | **226.4** | 188.8 | 9.82× | 17.16 | ✅ 7.1e-5 |
| **smollm2_360m_q4** | Q4_0 (L=32, d=960, V=49152) | 194.30 MiB | 8.6 | 168.7 | **171.7** | 20.03× | 34.99 | ✅ 6.4e-5 |
| **tinyllama_1b_q4** | Q4_0 (L=22, d=2048, V=32000) | 555.27 MiB | 3.0 | **106.4** | 34.3 | 35.70× | 61.96 | ✅ 3.3e-5 |

## shale_2m_8k_muon_best_t158

T158, 4 layers, d=160, vocab=4096, 2.87 MiB file / 0.37 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **5019.6** | 0.0 | 0.20 | 0.23 | 0.32 | 8152.2 | 1.97 | – | ✅ 8.6e-6 | – |
| webgpu | **1679.8** | 0.0 | 0.56 | 0.90 | 0.99 | 3401.4 | 0.66 | 0.33× | ✅ 5.7e-6 | – |
| hybrid (auto) | **4312.7** | 0.0 | 0.20 | 0.79 | 0.89 | 6802.7 | 1.69 | 0.86× | ✅ 8.6e-6 | – |

**Load balancer — hybrid (auto)**: ended at split 0/4, 10 switches, steps per split {0:56 2:4 4:3}; gpu 0.00+0.193·n ms, cpu 0.031 ms/layer

**Profile — wasm** (cpu-wallclock(33x), 0.159 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.038 | 23.8% | 1 |
| FFN | 0.037 | 23.5% | 4 |
| W2 | 0.034 | 21.2% | 4 |
| Attn | 0.015 | 9.3% | 4 |
| Wqkv | 0.013 | 8.4% | 12 |
| Wo | 0.011 | 6.7% | 4 |
| Arg | 0.009 | 5.9% | 1 |
| RMS | 0.002 | 1.0% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.03 0.03
slowest layer: 0 (0.030 ms)

**Profile — webgpu** (gpu-timestamp(32x), 0.485 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| Arg | 0.172 | 35.5% | 1 |
| FFN | 0.061 | 12.7% | 12 |
| Wqkv | 0.054 | 11.1% | 12 |
| Attn | 0.043 | 8.8% | 4 |
| RoPE | 0.039 | 8.0% | 8 |
| RMS | 0.038 | 7.8% | 9 |
| W2 | 0.030 | 6.2% | 8 |
| Wo | 0.028 | 5.7% | 8 |
| LMH | 0.020 | 4.2% | 1 |
| Emb | 0.000 | 0.1% | 1 |

per-layer ms: 0.07 0.07 0.07 0.07
slowest layer: 0 (0.072 ms)

**Profile — hybrid (auto)** (cpu-wallclock(33x), 0.159 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.039 | 24.6% | 1 |
| FFN | 0.038 | 23.8% | 4 |
| W2 | 0.035 | 21.8% | 4 |
| Wqkv | 0.014 | 8.7% | 12 |
| Attn | 0.011 | 7.0% | 4 |
| Wo | 0.011 | 6.7% | 4 |
| Arg | 0.010 | 6.2% | 1 |
| RMS | 0.002 | 1.0% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.03 0.03
slowest layer: 0 (0.029 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 0.551 ms · cpu_layers 0.140 ms · migrate 0.339 ms · cpu_head 0.059 ms

## shale_13m_15k_best_t158

T158, 10 layers, d=320, vocab=4096, 7.57 MiB file / 2.57 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **980.5** | 0.0 | 1.00 | 1.21 | 1.45 | 1163.7 | 2.64 | – | ✅ 7.6e-6 | – |
| webgpu | **933.9** | 0.0 | 1.05 | 1.24 | 1.28 | 1552.8 | 2.52 | 0.95× | ✅ 9.5e-6 | – |
| hybrid (auto) | **962.4** | 0.0 | 0.96 | 1.78 | 2.31 | 1154.3 | 2.59 | 0.98× | ✅ 7.6e-6 | – |

**Load balancer — hybrid (auto)**: ended at split 0/10, 10 switches, steps per split {0:56 5:4 10:3}; gpu 0.57+0.043·n ms, cpu 0.091 ms/layer

**Profile — wasm** (cpu-wallclock(5x), 0.925 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.323 | 34.9% | 10 |
| FFN | 0.293 | 31.7% | 10 |
| Wqkv | 0.107 | 11.6% | 30 |
| Wo | 0.081 | 8.8% | 10 |
| LMH | 0.075 | 8.1% | 1 |
| Attn | 0.037 | 3.9% | 10 |
| RMS | 0.005 | 0.6% | 21 |
| Arg | 0.002 | 0.2% | 1 |
| RoPE | 0.002 | 0.2% | 10 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.09 0.09 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08
slowest layer: 0 (0.094 ms)

**Profile — webgpu** (gpu-timestamp(5x), 1.000 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.228 | 22.8% | 30 |
| Arg | 0.167 | 16.7% | 1 |
| Wqkv | 0.132 | 13.3% | 30 |
| Attn | 0.113 | 11.3% | 10 |
| RoPE | 0.090 | 9.0% | 20 |
| RMS | 0.090 | 9.0% | 21 |
| W2 | 0.088 | 8.8% | 20 |
| Wo | 0.070 | 7.0% | 20 |
| LMH | 0.022 | 2.2% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.09 0.08
slowest layer: 8 (0.085 ms)

**Profile — hybrid (auto)** (cpu-wallclock(5x), 0.926 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.328 | 35.5% | 10 |
| FFN | 0.289 | 31.2% | 10 |
| Wqkv | 0.107 | 11.6% | 30 |
| Wo | 0.080 | 8.7% | 10 |
| LMH | 0.076 | 8.2% | 1 |
| Attn | 0.035 | 3.7% | 10 |
| RMS | 0.006 | 0.6% | 21 |
| Arg | 0.002 | 0.3% | 1 |
| RoPE | 0.002 | 0.2% | 10 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.09 0.08 0.09 0.09 0.08 0.08 0.08 0.08 0.08 0.08
slowest layer: 0 (0.092 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 0.879 ms · cpu_layers 0.830 ms · migrate 0.634 ms · cpu_head 0.083 ms

## shale_25m_organic_v3_sft_t158

T158, 12 layers, d=448, vocab=4096, 12.77 MiB file / 5.77 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **473.1** | 0.0 | 2.09 | 2.29 | 2.38 | 540.2 | 2.86 | – | ✅ 4.8e-6 | – |
| webgpu | **704.5** | 0.0 | 1.40 | 1.60 | 1.61 | 1123.6 | 4.26 | 1.49× | ✅ 1.0e-5 | – |
| hybrid (auto) | **510.9** | 0.0 | 2.00 | 2.38 | 2.53 | 525.7 | 3.09 | 1.08× | ✅ 1.0e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 12/12, 10 switches, steps per split {0:42 6:12 12:9}; gpu 1.16+0.005·n ms, cpu 0.162 ms/layer

**Profile — wasm** (cpu-wallclock(2x), 2.031 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.706 | 34.7% | 12 |
| FFN | 0.669 | 32.9% | 12 |
| Wqkv | 0.246 | 12.1% | 36 |
| Wo | 0.214 | 10.5% | 12 |
| LMH | 0.123 | 6.0% | 1 |
| Attn | 0.061 | 3.0% | 12 |
| RMS | 0.008 | 0.4% | 25 |
| Arg | 0.003 | 0.2% | 1 |
| RoPE | 0.002 | 0.1% | 12 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.18 0.17 0.16 0.16 0.15 0.15 0.16 0.16 0.16 0.16 0.15 0.16
slowest layer: 0 (0.179 ms)

**Profile — webgpu** (gpu-timestamp(2x), 1.353 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.455 | 33.6% | 36 |
| Wqkv | 0.193 | 14.3% | 36 |
| Attn | 0.137 | 10.1% | 12 |
| W2 | 0.135 | 10.0% | 24 |
| RMS | 0.109 | 8.0% | 25 |
| RoPE | 0.108 | 8.0% | 24 |
| Wo | 0.102 | 7.5% | 24 |
| Arg | 0.087 | 6.4% | 1 |
| LMH | 0.026 | 2.0% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.11 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10
slowest layer: 0 (0.106 ms)

**Profile — hybrid (auto)** (gpu-timestamp(2x), 1.364 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.449 | 32.9% | 36 |
| Wqkv | 0.198 | 14.5% | 36 |
| Attn | 0.143 | 10.5% | 12 |
| W2 | 0.139 | 10.2% | 24 |
| RMS | 0.113 | 8.3% | 25 |
| RoPE | 0.110 | 8.0% | 24 |
| Wo | 0.105 | 7.7% | 24 |
| Arg | 0.080 | 5.9% | 1 |
| LMH | 0.026 | 1.9% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.11 0.10 0.10 0.10 0.10 0.10 0.10 0.11 0.10 0.11 0.10 0.10
slowest layer: 7 (0.113 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 1.288 ms · cpu_layers 1.688 ms · migrate 0.592 ms · cpu_head 0.129 ms

## smollm2_135m_q4

Q4_0, 30 layers, d=576, vocab=49152, 180.27 MiB file / 72.28 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **23.1** | 0.0 | 43.38 | 43.86 | 43.86 | 28.8 | 1.75 | – | ✅ 3.4e-5 | – |
| webgpu | **226.4** | 0.0 | 4.18 | 5.09 | 10.02 | 351.1 | 17.16 | 9.82× | ✅ 7.1e-5 | – |
| hybrid (auto) | **188.8** | 0.0 | 4.31 | 4.77 | 32.10 | 44.0 | 14.31 | 8.19× | ✅ 7.1e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 15/30, 10 switches, steps per split {0:10 15:4 30:35}; gpu 0.00+0.201·n ms, cpu 1.171 ms/layer

**Profile — wasm** (cpu-wallclock, 43.867 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 17.499 | 39.9% | 30 |
| LMH | 9.014 | 20.5% | 1 |
| W2 | 8.580 | 19.6% | 30 |
| Wqkv | 5.315 | 12.1% | 90 |
| Wo | 3.204 | 7.3% | 30 |
| Attn | 0.128 | 0.3% | 30 |
| RoPE | 0.065 | 0.1% | 30 |
| RMS | 0.040 | 0.1% | 61 |
| Arg | 0.024 | 0.1% | 1 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 1.14 1.23 1.14 1.11 1.13 1.16 1.14 1.18 1.16 1.19 1.15 1.15 1.21 1.14 1.18 1.15 1.20 1.13 1.15 1.17 1.20 1.10 1.12 1.17 1.19 1.15 1.18 1.18 1.15 1.17
slowest layer: 1 (1.232 ms)

**Profile — webgpu** (gpu-timestamp, 4.335 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.407 | 32.4% | 90 |
| Wqkv | 0.651 | 15.0% | 90 |
| Attn | 0.444 | 10.3% | 30 |
| W2 | 0.393 | 9.1% | 60 |
| RoPE | 0.383 | 8.8% | 60 |
| LMH | 0.314 | 7.2% | 1 |
| Wo | 0.309 | 7.1% | 60 |
| RMS | 0.304 | 7.0% | 61 |
| Arg | 0.129 | 3.0% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.13 0.13 0.13 0.13 0.13 0.13 0.12 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.15 0.13 0.13 0.13
slowest layer: 26 (0.150 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 4.413 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.448 | 32.8% | 90 |
| Wqkv | 0.665 | 15.1% | 90 |
| Attn | 0.446 | 10.1% | 30 |
| RoPE | 0.407 | 9.2% | 60 |
| W2 | 0.392 | 8.9% | 60 |
| LMH | 0.320 | 7.3% | 1 |
| Wo | 0.317 | 7.2% | 60 |
| RMS | 0.306 | 6.9% | 61 |
| Arg | 0.111 | 2.5% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.14 0.13 0.15 0.14 0.13 0.13 0.11 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.14 0.13 0.13 0.13 0.13 0.13 0.13 0.16 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13
slowest layer: 21 (0.158 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 4.234 ms · cpu_layers 30.159 ms · migrate 3.059 ms · cpu_head 9.418 ms

## smollm2_360m_q4

Q4_0, 32 layers, d=960, vocab=49152, 374.30 MiB file / 194.30 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **8.6** | 0.0 | 116.54 | 118.50 | 118.50 | 9.8 | 1.75 | – | ✅ 2.8e-5 | – |
| webgpu | **168.7** | 0.0 | 5.94 | 6.09 | 6.46 | 229.8 | 34.36 | 19.67× | ✅ 6.4e-5 | – |
| hybrid (auto) | **171.7** | 0.0 | 5.84 | 6.04 | 6.31 | 13.8 | 34.99 | 20.03× | ✅ 6.4e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 32/32, 9 switches, steps per split {0:10 16:3 32:32}; gpu 0.00+0.292·n ms, cpu 3.184 ms/layer

**Profile — wasm** (cpu-wallclock, 116.199 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 50.981 | 43.9% | 32 |
| W2 | 24.872 | 21.4% | 32 |
| Wqkv | 15.664 | 13.5% | 96 |
| LMH | 14.887 | 12.8% | 1 |
| Wo | 9.374 | 8.1% | 32 |
| Attn | 0.253 | 0.2% | 32 |
| RMS | 0.073 | 0.1% | 65 |
| Arg | 0.070 | 0.1% | 1 |
| RoPE | 0.025 | 0.0% | 32 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 3.09 3.14 3.21 3.16 3.16 3.31 3.13 3.23 3.11 3.15 3.13 3.07 3.15 3.20 3.09 3.24 3.15 3.14 3.17 3.10 3.16 3.18 3.13 3.17 3.16 3.17 3.23 3.11 3.17 3.22 3.13 3.27
slowest layer: 5 (3.306 ms)

**Profile — webgpu** (gpu-timestamp, 6.489 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.502 | 38.6% | 96 |
| Wqkv | 0.981 | 15.1% | 96 |
| W2 | 0.809 | 12.5% | 64 |
| Attn | 0.485 | 7.5% | 32 |
| RoPE | 0.441 | 6.8% | 64 |
| Wo | 0.433 | 6.7% | 64 |
| RMS | 0.370 | 5.7% | 65 |
| LMH | 0.344 | 5.3% | 1 |
| Arg | 0.123 | 1.9% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.21 0.18 0.19 0.20 0.19 0.19 0.17 0.19 0.19 0.19 0.19 0.19 0.18 0.18 0.19 0.19 0.19 0.17 0.19 0.19 0.20 0.19 0.17 0.18 0.20 0.20 0.20 0.19 0.19 0.19 0.19 0.20
slowest layer: 0 (0.208 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 6.425 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.417 | 37.6% | 96 |
| Wqkv | 0.978 | 15.2% | 96 |
| W2 | 0.796 | 12.4% | 64 |
| Attn | 0.481 | 7.5% | 32 |
| RoPE | 0.445 | 6.9% | 64 |
| Wo | 0.437 | 6.8% | 64 |
| LMH | 0.366 | 5.7% | 1 |
| RMS | 0.361 | 5.6% | 65 |
| Arg | 0.142 | 2.2% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.19 0.18 0.18 0.18 0.18 0.19 0.17 0.20 0.19 0.19 0.19 0.19 0.19 0.17 0.18 0.19 0.18 0.18 0.19 0.19 0.17 0.19 0.19 0.19 0.19 0.18 0.18 0.19 0.19 0.18 0.19 0.19
slowest layer: 7 (0.204 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 6.226 ms · cpu_layers 90.197 ms · migrate 4.073 ms · cpu_head 15.898 ms

## tinyllama_1b_q4

Q4_0, 22 layers, d=2048, vocab=32000, 805.26 MiB file / 555.27 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **3.0** | 0.0 | 335.56 | 343.37 | 343.37 | 3.2 | 1.74 | – | ✅ 1.0e-5 | – |
| webgpu | **106.4** | 0.0 | 9.40 | 9.76 | 9.76 | 124.1 | 61.96 | 35.70× | ✅ 3.3e-5 | – |
| hybrid (auto) | **34.3** | 0.0 | 9.32 | 348.86 | 348.86 | 3.6 | 19.95 | 11.50× | ✅ 2.8e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 22/22, 9 switches, steps per split {0:10 11:3 22:20}; gpu 4.58+0.569·n ms, cpu 14.200 ms/layer

**Profile — wasm** (cpu-wallclock, 331.810 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 163.419 | 49.3% | 22 |
| W2 | 80.861 | 24.4% | 22 |
| Wqkv | 36.984 | 11.1% | 66 |
| Wo | 29.337 | 8.8% | 22 |
| LMH | 20.899 | 6.3% | 1 |
| Attn | 0.201 | 0.1% | 22 |
| RMS | 0.065 | 0.0% | 45 |
| RoPE | 0.029 | 0.0% | 22 |
| Arg | 0.015 | 0.0% | 1 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 14.27 14.06 14.08 13.96 14.08 14.11 14.21 14.21 14.27 14.14 14.01 14.21 14.01 13.98 14.10 14.16 14.14 14.18 14.33 14.21 14.05 14.10
slowest layer: 18 (14.329 ms)

**Profile — webgpu** (gpu-timestamp, 12.477 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.558 | 52.6% | 66 |
| W2 | 1.916 | 15.4% | 44 |
| Wqkv | 1.683 | 13.5% | 66 |
| Wo | 0.826 | 6.6% | 44 |
| LMH | 0.448 | 3.6% | 1 |
| RMS | 0.338 | 2.7% | 45 |
| Attn | 0.305 | 2.4% | 22 |
| RoPE | 0.274 | 2.2% | 44 |
| Arg | 0.127 | 1.0% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.54 0.55 0.53 0.54 0.53 0.54 0.53 0.57 0.56 0.54 0.53 0.55 0.55 0.54 0.54 0.54 0.54 0.54 0.53 0.54 0.56 0.53
slowest layer: 7 (0.568 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 12.883 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 7.055 | 54.8% | 66 |
| W2 | 1.907 | 14.8% | 44 |
| Wqkv | 1.660 | 12.9% | 66 |
| Wo | 0.791 | 6.1% | 44 |
| LMH | 0.452 | 3.5% | 1 |
| RMS | 0.334 | 2.6% | 45 |
| Attn | 0.302 | 2.3% | 22 |
| RoPE | 0.244 | 1.9% | 44 |
| Arg | 0.135 | 1.0% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.55 0.55 0.54 0.56 0.55 0.56 0.55 0.55 0.58 0.57 0.56 0.53 0.55 0.57 0.55 0.56 0.56 0.63 0.55 0.54 0.58 0.54
slowest layer: 17 (0.626 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 11.278 ms · cpu_layers 277.005 ms · migrate 1.513 ms · cpu_head 21.197 ms

