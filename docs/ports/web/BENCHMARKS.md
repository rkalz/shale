# Shale web benchmark — suite

- when: 2026-12-11T14:50:06.245Z
- agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36
- gpu: apple metal-3 (timestamp-query: yes)
- cpu threads: 14
- prompt 16, decode 32/run × 1 runs, warmup 8

## Multi-Model Suite Summary

| model | quant & shape | streamed/tok | wasm tok/s | webgpu tok/s | hybrid (auto) tok/s | vs wasm | peak GB/s | verify |
|:--|:--|--:|--:|--:|--:|--:|--:|:--:|
| **shale_2m_8k_muon_best_t158** | T158 (L=4, d=160, V=4096) | 0.37 MiB | 5067.3 | 1699.0 | **6544.0** | 1.29× | 2.57 | ✅ 8.6e-6 |
| **shale_13m_15k_best_t158** | T158 (L=10, d=320, V=4096) | 2.57 MiB | 1119.7 | 893.9 | **1126.6** | 1.01× | 3.03 | ✅ 9.5e-6 |
| **shale_25m_organic_v3_sft_t158** | T158 (L=12, d=448, V=4096) | 5.77 MiB | 521.6 | 645.9 | **683.1** | 1.31× | 4.13 | ✅ 1.0e-5 |
| **smollm2_135m_q4** | Q4_0 (L=30, d=576, V=49152) | 72.28 MiB | 24.6 | **236.8** | 234.3 | 9.61× | 17.95 | ✅ 7.1e-5 |
| **smollm2_360m_q4** | Q4_0 (L=32, d=960, V=49152) | 194.30 MiB | 9.1 | **171.2** | 169.8 | 18.78× | 34.88 | ✅ 6.4e-5 |
| **tinyllama_1b_q4** | Q4_0 (L=22, d=2048, V=32000) | 555.27 MiB | 3.2 | 106.5 | **106.6** | 33.52× | 62.05 | ✅ 3.3e-5 |

## shale_2m_8k_muon_best_t158

T158, 4 layers, d=160, vocab=4096, 2.87 MiB file / 0.37 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **5067.3** | 0.0 | 0.19 | 0.27 | 0.32 | 7500.0 | 1.99 | – | ✅ 8.6e-6 | – |
| webgpu | **1699.0** | 0.0 | 0.55 | 0.75 | 0.78 | 3405.2 | 0.67 | 0.34× | ✅ 5.7e-6 | – |
| hybrid (auto) | **6544.0** | 0.0 | 0.14 | 0.20 | 0.25 | 10416.7 | 2.57 | 1.29× | ✅ 8.6e-6 | – |

**Load balancer — hybrid (auto)**: ended at split 0/4, 0 switches, steps per split {0:63}; dec(gpu=0.51ms, cpu=0.16ms) pre(gpu=0.23, cpu=0.11ms/tok, pipe@1 0.21ms/tok)

**Profile — wasm** (cpu-wallclock(33x), 0.147 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.036 | 24.5% | 1 |
| FFN | 0.034 | 23.1% | 4 |
| W2 | 0.031 | 20.9% | 4 |
| Wqkv | 0.013 | 8.6% | 12 |
| Attn | 0.011 | 7.8% | 4 |
| Wo | 0.010 | 6.9% | 4 |
| Arg | 0.010 | 6.8% | 1 |
| RMS | 0.002 | 1.2% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.02 0.02
slowest layer: 0 (0.028 ms)

**Profile — webgpu** (gpu-timestamp(32x), 0.468 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| Arg | 0.125 | 26.8% | 1 |
| FFN | 0.071 | 15.2% | 12 |
| Wqkv | 0.058 | 12.4% | 12 |
| Attn | 0.047 | 10.2% | 4 |
| RoPE | 0.043 | 9.2% | 8 |
| RMS | 0.040 | 8.5% | 9 |
| W2 | 0.031 | 6.7% | 8 |
| Wo | 0.030 | 6.4% | 8 |
| LMH | 0.021 | 4.6% | 1 |
| Emb | 0.000 | 0.1% | 1 |

per-layer ms: 0.08 0.08 0.08 0.08
slowest layer: 2 (0.080 ms)

**Profile — hybrid (auto)** (cpu-wallclock(33x), 0.147 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.037 | 24.9% | 1 |
| FFN | 0.034 | 23.3% | 4 |
| W2 | 0.031 | 21.4% | 4 |
| Wqkv | 0.013 | 8.5% | 12 |
| Attn | 0.011 | 7.2% | 4 |
| Wo | 0.010 | 7.0% | 4 |
| Arg | 0.009 | 6.3% | 1 |
| RMS | 0.002 | 1.1% | 9 |
| RoPE | 0.000 | 0.3% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.02 0.03 0.02
slowest layer: 0 (0.026 ms)

**Hybrid phase breakdown (hybrid (auto))**: cpu_layers 0.198 ms

## shale_13m_15k_best_t158

T158, 10 layers, d=320, vocab=4096, 7.57 MiB file / 2.57 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **1119.7** | 0.0 | 0.88 | 0.99 | 1.00 | 1317.5 | 3.02 | – | ✅ 7.6e-6 | – |
| webgpu | **893.9** | 0.0 | 1.11 | 1.33 | 1.41 | 1299.8 | 2.41 | 0.80× | ✅ 9.5e-6 | – |
| hybrid (auto) | **1126.6** | 0.0 | 0.88 | 1.02 | 1.17 | 1721.2 | 3.03 | 1.01× | ✅ 7.6e-6 | – |

**Load balancer — hybrid (auto)**: ended at split 0/10, 0 switches, steps per split {0:40 5:23}; dec(gpu=1.08ms, cpu=0.79ms) pre(gpu=0.65, cpu=0.77ms/tok, pipe@5 0.54ms/tok)

**Profile — wasm** (cpu-wallclock(5x), 0.846 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.302 | 35.6% | 10 |
| FFN | 0.260 | 30.7% | 10 |
| Wqkv | 0.098 | 11.5% | 30 |
| Wo | 0.077 | 9.1% | 10 |
| LMH | 0.070 | 8.2% | 1 |
| Attn | 0.033 | 3.9% | 10 |
| RMS | 0.005 | 0.6% | 21 |
| Arg | 0.002 | 0.2% | 1 |
| RoPE | 0.001 | 0.1% | 10 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.08 0.08 0.07 0.08 0.08 0.07 0.08 0.08 0.08 0.08
slowest layer: 0 (0.083 ms)

**Profile — webgpu** (gpu-timestamp(5x), 1.039 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.248 | 23.9% | 30 |
| Arg | 0.158 | 15.2% | 1 |
| Wqkv | 0.142 | 13.6% | 30 |
| Attn | 0.115 | 11.1% | 10 |
| RoPE | 0.097 | 9.3% | 20 |
| W2 | 0.093 | 8.9% | 20 |
| RMS | 0.092 | 8.9% | 21 |
| Wo | 0.072 | 6.9% | 20 |
| LMH | 0.022 | 2.1% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.09 0.08 0.09 0.09 0.08 0.08 0.08 0.08 0.08 0.08
slowest layer: 0 (0.092 ms)

**Profile — hybrid (auto)** (cpu-wallclock(5x), 0.846 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.296 | 35.0% | 10 |
| FFN | 0.262 | 30.9% | 10 |
| Wqkv | 0.097 | 11.5% | 30 |
| Wo | 0.077 | 9.1% | 10 |
| LMH | 0.074 | 8.8% | 1 |
| Attn | 0.031 | 3.7% | 10 |
| RMS | 0.004 | 0.5% | 21 |
| Arg | 0.002 | 0.3% | 1 |
| RoPE | 0.002 | 0.3% | 10 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.09 0.08 0.07 0.08 0.07 0.07 0.08 0.08 0.08 0.08
slowest layer: 0 (0.087 ms)

**Hybrid phase breakdown (hybrid (auto))**: migrate 0.337 ms · gpu 1.787 ms · cpu_layers 1.049 ms

## shale_25m_organic_v3_sft_t158

T158, 12 layers, d=448, vocab=4096, 12.77 MiB file / 5.77 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **521.6** | 0.0 | 1.90 | 2.12 | 2.13 | 573.4 | 3.16 | – | ✅ 4.8e-6 | – |
| webgpu | **645.9** | 0.0 | 1.47 | 2.05 | 3.38 | 1096.5 | 3.91 | 1.24× | ✅ 1.0e-5 | – |
| hybrid (auto) | **683.1** | 0.0 | 1.45 | 1.60 | 1.62 | 1100.1 | 4.13 | 1.31× | ✅ 1.0e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 12/12, 0 switches, steps per split {12:63}; dec(gpu=1.34ms, cpu=1.91ms) pre(gpu=0.92, cpu=1.73ms/tok, pipe@8 0.96ms/tok)

**Profile — wasm** (cpu-wallclock(2x), 1.898 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.673 | 35.5% | 12 |
| FFN | 0.633 | 33.3% | 12 |
| Wqkv | 0.232 | 12.2% | 36 |
| Wo | 0.184 | 9.7% | 12 |
| LMH | 0.112 | 5.9% | 1 |
| Attn | 0.050 | 2.6% | 12 |
| RMS | 0.009 | 0.5% | 25 |
| RoPE | 0.004 | 0.2% | 12 |
| Arg | 0.002 | 0.1% | 1 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.16 0.14 0.14 0.16 0.15 0.15 0.15 0.15 0.14 0.14 0.15 0.14
slowest layer: 0 (0.160 ms)

**Profile — webgpu** (gpu-timestamp(2x), 1.368 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.454 | 33.2% | 36 |
| Wqkv | 0.196 | 14.3% | 36 |
| W2 | 0.141 | 10.3% | 24 |
| Attn | 0.138 | 10.1% | 12 |
| RoPE | 0.113 | 8.3% | 24 |
| RMS | 0.111 | 8.1% | 25 |
| Wo | 0.107 | 7.8% | 24 |
| Arg | 0.082 | 6.0% | 1 |
| LMH | 0.027 | 1.9% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.11 0.10 0.10 0.11 0.10 0.11 0.10 0.11 0.11 0.11 0.10 0.10
slowest layer: 8 (0.112 ms)

**Profile — hybrid (auto)** (gpu-timestamp(2x), 1.367 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.451 | 33.0% | 36 |
| Wqkv | 0.207 | 15.1% | 36 |
| W2 | 0.137 | 10.0% | 24 |
| Attn | 0.136 | 9.9% | 12 |
| RMS | 0.113 | 8.3% | 25 |
| RoPE | 0.113 | 8.3% | 24 |
| Wo | 0.103 | 7.5% | 24 |
| Arg | 0.080 | 5.9% | 1 |
| LMH | 0.026 | 1.9% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.11 0.10 0.10 0.10 0.10 0.10 0.11 0.11 0.10 0.12 0.10 0.10
slowest layer: 9 (0.116 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 1.874 ms

## smollm2_135m_q4

Q4_0, 30 layers, d=576, vocab=49152, 180.27 MiB file / 72.28 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **24.6** | 0.0 | 40.53 | 41.37 | 41.37 | 30.7 | 1.87 | – | ✅ 3.4e-5 | – |
| webgpu | **236.8** | 0.0 | 4.22 | 4.44 | 4.46 | 345.0 | 17.95 | 9.61× | ✅ 7.1e-5 | – |
| hybrid (auto) | **234.3** | 0.0 | 4.27 | 4.43 | 4.50 | 348.3 | 17.76 | 9.51× | ✅ 7.1e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 30/30, 0 switches, steps per split {30:49}; dec(gpu=3.97ms, cpu=39.69ms) pre(gpu=2.98, cpu=30.90ms/tok)

**Profile — wasm** (cpu-wallclock, 41.024 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 16.236 | 39.6% | 30 |
| LMH | 8.436 | 20.6% | 1 |
| W2 | 8.001 | 19.5% | 30 |
| Wqkv | 5.017 | 12.2% | 90 |
| Wo | 2.983 | 7.3% | 30 |
| Attn | 0.189 | 0.5% | 30 |
| Arg | 0.064 | 0.2% | 1 |
| RoPE | 0.059 | 0.1% | 30 |
| RMS | 0.038 | 0.1% | 61 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 1.05 1.09 1.16 1.11 1.05 1.04 1.06 1.09 1.07 1.11 1.26 1.11 1.06 1.04 1.06 1.06 1.07 1.14 1.12 1.06 1.06 1.05 1.07 1.05 1.06 1.18 1.09 1.06 1.04 1.06
slowest layer: 10 (1.256 ms)

**Profile — webgpu** (gpu-timestamp, 4.441 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.470 | 33.1% | 90 |
| Wqkv | 0.657 | 14.8% | 90 |
| Attn | 0.447 | 10.1% | 30 |
| W2 | 0.403 | 9.1% | 60 |
| RoPE | 0.394 | 8.9% | 60 |
| LMH | 0.314 | 7.1% | 1 |
| Wo | 0.312 | 7.0% | 60 |
| RMS | 0.304 | 6.8% | 61 |
| Arg | 0.140 | 3.2% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.13 0.13 0.13 0.13 0.13 0.13 0.11 0.13 0.13 0.13 0.14 0.15 0.13 0.13 0.16 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.14 0.16 0.13 0.13 0.13 0.13 0.13
slowest layer: 24 (0.159 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 4.422 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.452 | 32.8% | 90 |
| Wqkv | 0.651 | 14.7% | 90 |
| Attn | 0.446 | 10.1% | 30 |
| W2 | 0.415 | 9.4% | 60 |
| RoPE | 0.383 | 8.7% | 60 |
| LMH | 0.345 | 7.8% | 1 |
| Wo | 0.313 | 7.1% | 60 |
| RMS | 0.305 | 6.9% | 61 |
| Arg | 0.112 | 2.5% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.13 0.13 0.13 0.13 0.13 0.13 0.11 0.13 0.13 0.13 0.14 0.13 0.13 0.13 0.13 0.13 0.13 0.16 0.14 0.13 0.16 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.14
slowest layer: 20 (0.164 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 5.559 ms

## smollm2_360m_q4

Q4_0, 32 layers, d=960, vocab=49152, 374.30 MiB file / 194.30 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **9.1** | 0.0 | 109.97 | 110.64 | 110.64 | 10.5 | 1.86 | – | ✅ 2.8e-5 | – |
| webgpu | **171.2** | 0.0 | 5.86 | 6.00 | 6.02 | 227.5 | 34.88 | 18.78× | ✅ 6.4e-5 | – |
| hybrid (auto) | **169.8** | 0.0 | 5.84 | 6.19 | 6.46 | 229.8 | 34.59 | 18.63× | ✅ 6.4e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 32/32, 0 switches, steps per split {32:45}; dec(gpu=5.68ms, cpu=118.48ms) pre(gpu=4.47, cpu=103.04ms/tok)

**Profile — wasm** (cpu-wallclock, 109.740 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 48.089 | 43.8% | 32 |
| W2 | 23.516 | 21.4% | 32 |
| Wqkv | 14.760 | 13.4% | 96 |
| LMH | 14.138 | 12.9% | 1 |
| Wo | 8.851 | 8.1% | 32 |
| Attn | 0.226 | 0.2% | 32 |
| RMS | 0.066 | 0.1% | 65 |
| Arg | 0.064 | 0.1% | 1 |
| RoPE | 0.029 | 0.0% | 32 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 2.94 3.03 3.01 2.93 3.00 2.94 2.98 2.99 2.94 2.96 3.00 2.96 2.96 3.03 2.91 3.02 3.00 3.06 3.14 2.92 2.95 2.99 2.92 2.97 3.01 2.92 2.97 3.11 2.95 3.06 3.02 2.99
slowest layer: 18 (3.141 ms)

**Profile — webgpu** (gpu-timestamp, 6.551 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.483 | 37.9% | 96 |
| Wqkv | 1.010 | 15.4% | 96 |
| W2 | 0.808 | 12.3% | 64 |
| Attn | 0.481 | 7.3% | 32 |
| RoPE | 0.464 | 7.1% | 64 |
| Wo | 0.450 | 6.9% | 64 |
| RMS | 0.375 | 5.7% | 65 |
| LMH | 0.343 | 5.2% | 1 |
| Arg | 0.136 | 2.1% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.19 0.18 0.19 0.18 0.18 0.19 0.19 0.18 0.18 0.18 0.18 0.18 0.19 0.22 0.19 0.21 0.18 0.18 0.18 0.18 0.18 0.18 0.18 0.18 0.19 0.20 0.19 0.18 0.19 0.20 0.21 0.19
slowest layer: 13 (0.223 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 6.607 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.537 | 38.4% | 96 |
| Wqkv | 0.984 | 14.9% | 96 |
| W2 | 0.807 | 12.2% | 64 |
| Attn | 0.496 | 7.5% | 32 |
| RoPE | 0.464 | 7.0% | 64 |
| Wo | 0.453 | 6.9% | 64 |
| RMS | 0.387 | 5.9% | 65 |
| LMH | 0.346 | 5.2% | 1 |
| Arg | 0.132 | 2.0% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.25 0.19 0.18 0.22 0.19 0.19 0.16 0.22 0.19 0.19 0.19 0.19 0.19 0.17 0.19 0.19 0.19 0.19 0.19 0.19 0.20 0.19 0.19 0.19 0.19 0.19 0.19 0.19 0.19 0.18 0.21 0.20
slowest layer: 0 (0.246 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 8.186 ms

## tinyllama_1b_q4

Q4_0, 22 layers, d=2048, vocab=32000, 805.26 MiB file / 555.27 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **3.2** | 0.0 | 315.01 | 316.48 | 316.48 | 3.4 | 1.85 | – | ✅ 1.0e-5 | – |
| webgpu | **106.5** | 0.0 | 9.40 | 9.70 | 9.70 | 124.9 | 62.00 | 33.50× | ✅ 3.3e-5 | – |
| hybrid (auto) | **106.6** | 0.0 | 9.38 | 9.65 | 9.65 | 124.9 | 62.05 | 33.52× | ✅ 3.3e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 22/22, 0 switches, steps per split {22:33}; dec(gpu=9.55ms, cpu=466.23ms) pre(gpu=8.52, cpu=436.70ms/tok)

**Profile — wasm** (cpu-wallclock, 317.503 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 156.494 | 49.3% | 22 |
| W2 | 77.525 | 24.4% | 22 |
| Wqkv | 35.210 | 11.1% | 66 |
| Wo | 28.130 | 8.9% | 22 |
| LMH | 19.833 | 6.2% | 1 |
| Attn | 0.210 | 0.1% | 22 |
| RMS | 0.066 | 0.0% | 45 |
| RoPE | 0.020 | 0.0% | 22 |
| Arg | 0.014 | 0.0% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 13.63 13.71 13.79 13.53 13.35 13.50 13.49 13.43 13.50 13.64 13.61 13.89 13.47 13.46 13.44 13.54 13.45 13.33 13.46 13.56 13.49 13.40
slowest layer: 11 (13.889 ms)

**Profile — webgpu** (gpu-timestamp, 12.564 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.664 | 53.0% | 66 |
| W2 | 1.907 | 15.2% | 44 |
| Wqkv | 1.714 | 13.6% | 66 |
| Wo | 0.803 | 6.4% | 44 |
| LMH | 0.443 | 3.5% | 1 |
| RMS | 0.356 | 2.8% | 45 |
| Attn | 0.311 | 2.5% | 22 |
| RoPE | 0.253 | 2.0% | 44 |
| Arg | 0.110 | 0.9% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.56 0.54 0.54 0.55 0.54 0.55 0.53 0.53 0.52 0.54 0.52 0.55 0.58 0.53 0.55 0.54 0.52 0.53 0.61 0.53 0.54 0.57
slowest layer: 18 (0.608 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 12.376 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.609 | 53.4% | 66 |
| W2 | 1.889 | 15.3% | 44 |
| Wqkv | 1.598 | 12.9% | 66 |
| Wo | 0.804 | 6.5% | 44 |
| LMH | 0.444 | 3.6% | 1 |
| RMS | 0.334 | 2.7% | 45 |
| Attn | 0.300 | 2.4% | 22 |
| RoPE | 0.259 | 2.1% | 44 |
| Arg | 0.135 | 1.1% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.56 0.56 0.53 0.55 0.54 0.54 0.53 0.54 0.53 0.55 0.54 0.52 0.53 0.53 0.52 0.53 0.53 0.53 0.53 0.53 0.53 0.54
slowest layer: 0 (0.557 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 13.294 ms

