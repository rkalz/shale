# Shale web benchmark — suite

- when: 2026-12-11T15:39:07.192Z
- agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36
- gpu: apple metal-3 (timestamp-query: yes)
- cpu threads: 14
- prompt 16, decode 32/run × 1 runs, warmup 8

## Multi-Model Suite Summary

| model | quant & shape | streamed/tok | wasm tok/s | webgpu tok/s | hybrid (auto) tok/s | vs wasm | peak GB/s | verify |
|:--|:--|--:|--:|--:|--:|--:|--:|:--:|
| **shale_2m_8k_muon_best_t158** | T158 (L=4, d=160, V=4096) | 0.37 MiB | 5023.5 | 1629.7 | **6317.9** | 1.26× | 2.48 | ✅ 8.6e-6 |
| **shale_13m_15k_best_t158** | T158 (L=10, d=320, V=4096) | 2.57 MiB | 1051.4 | 906.8 | **1074.4** | 1.02× | 2.89 | ✅ 9.5e-6 |
| **shale_25m_organic_v3_sft_t158** | T158 (L=12, d=448, V=4096) | 5.77 MiB | 487.9 | 677.6 | **690.7** | 1.42× | 4.18 | ✅ 1.0e-5 |
| **smollm2_135m_q4** | Q4_0 (L=30, d=576, V=49152) | 72.28 MiB | 22.5 | **222.9** | 221.2 | 9.92× | 16.89 | ✅ 7.1e-5 |
| **smollm2_360m_q4** | Q4_0 (L=32, d=960, V=49152) | 194.30 MiB | 8.4 | **167.3** | 164.8 | 19.97× | 34.09 | ✅ 6.4e-5 |
| **tinyllama_1b_q4** | Q4_0 (L=22, d=2048, V=32000) | 555.27 MiB | 3.0 | **104.7** | 103.9 | 35.04× | 60.98 | ✅ 3.3e-5 |

## shale_2m_8k_muon_best_t158

T158, 4 layers, d=160, vocab=4096, 2.87 MiB file / 0.37 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **5023.5** | 0.0 | 0.19 | 0.27 | 0.33 | 8152.2 | 1.97 | – | ✅ 8.6e-6 | – |
| webgpu | **1629.7** | 0.0 | 0.55 | 0.83 | 0.89 | 2671.4 | 0.64 | 0.32× | ✅ 5.7e-6 | – |
| hybrid (auto) | **6317.9** | 0.0 | 0.15 | 0.19 | 0.19 | 9868.4 | 2.48 | 1.26× | ✅ 8.6e-6 | – |

**Load balancer — hybrid (auto)**: ended at split 0/4, 0 switches, steps per split {0:63}; dec(gpu=0.69ms, cpu=0.17ms) pre(gpu=0.29, cpu=0.12ms/tok, pipe@1 0.17ms/tok) res=wasm-only

**Device memory** — wasm: 3.4 MiB (wasm 3.4 + gpu 0.0) · webgpu: 0.7 MiB (wasm 0.0 + gpu 0.7) · hybrid (auto): 3.4 MiB (wasm 3.4 + gpu 0.0)

**Profile — wasm** (cpu-wallclock(33x), 0.160 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.041 | 25.3% | 1 |
| FFN | 0.037 | 23.0% | 4 |
| W2 | 0.034 | 21.3% | 4 |
| Wqkv | 0.014 | 8.5% | 12 |
| Attn | 0.012 | 7.3% | 4 |
| Wo | 0.011 | 7.0% | 4 |
| Arg | 0.010 | 6.3% | 1 |
| RMS | 0.002 | 0.9% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.03 0.03
slowest layer: 0 (0.029 ms)

**Profile — webgpu** (gpu-timestamp(32x), 0.547 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| Arg | 0.139 | 25.5% | 1 |
| FFN | 0.087 | 15.8% | 12 |
| Wqkv | 0.068 | 12.5% | 12 |
| Attn | 0.055 | 10.1% | 4 |
| RoPE | 0.050 | 9.1% | 8 |
| RMS | 0.047 | 8.7% | 9 |
| W2 | 0.038 | 7.0% | 8 |
| Wo | 0.036 | 6.6% | 8 |
| LMH | 0.026 | 4.8% | 1 |
| Emb | 0.000 | 0.1% | 1 |

per-layer ms: 0.09 0.10 0.09 0.09
slowest layer: 1 (0.096 ms)

**Profile — hybrid (auto)** (cpu-wallclock(33x), 0.158 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.040 | 25.6% | 1 |
| FFN | 0.037 | 23.6% | 4 |
| W2 | 0.033 | 21.2% | 4 |
| Wqkv | 0.013 | 8.4% | 12 |
| Attn | 0.011 | 7.1% | 4 |
| Wo | 0.011 | 7.0% | 4 |
| Arg | 0.010 | 6.1% | 1 |
| RMS | 0.001 | 0.9% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.03 0.03
slowest layer: 0 (0.028 ms)

**Hybrid phase breakdown (hybrid (auto))**: cpu_layers 0.208 ms

## shale_13m_15k_best_t158

T158, 10 layers, d=320, vocab=4096, 7.57 MiB file / 2.57 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **1051.4** | 0.0 | 0.95 | 1.02 | 1.12 | 1219.0 | 2.83 | – | ✅ 7.6e-6 | – |
| webgpu | **906.8** | 0.0 | 1.10 | 1.24 | 1.24 | 1589.8 | 2.44 | 0.86× | ✅ 9.5e-6 | – |
| hybrid (auto) | **1074.4** | 0.0 | 0.93 | 1.00 | 1.12 | 1694.9 | 2.89 | 1.02× | ✅ 7.6e-6 | – |

**Load balancer — hybrid (auto)**: ended at split 0/10, 0 switches, steps per split {0:40 6:23}; dec(gpu=1.03ms, cpu=0.88ms) pre(gpu=0.64, cpu=0.82ms/tok, pipe@6 0.59ms/tok) res=dual

**Device memory** — wasm: 9.2 MiB (wasm 9.2 + gpu 0.0) · webgpu: 3.9 MiB (wasm 0.0 + gpu 3.9) · hybrid (auto): 13.1 MiB (wasm 9.2 + gpu 4.0)

**Profile — wasm** (cpu-wallclock(5x), 0.902 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.319 | 35.4% | 10 |
| FFN | 0.280 | 31.0% | 10 |
| Wqkv | 0.103 | 11.4% | 30 |
| Wo | 0.081 | 9.0% | 10 |
| LMH | 0.075 | 8.4% | 1 |
| Attn | 0.035 | 3.9% | 10 |
| RMS | 0.005 | 0.6% | 21 |
| Arg | 0.003 | 0.3% | 1 |
| RoPE | 0.001 | 0.1% | 10 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.09 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08
slowest layer: 0 (0.094 ms)

**Profile — webgpu** (gpu-timestamp(5x), 1.019 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.260 | 25.5% | 30 |
| Wqkv | 0.137 | 13.4% | 30 |
| Arg | 0.127 | 12.4% | 1 |
| Attn | 0.112 | 11.0% | 10 |
| RMS | 0.094 | 9.2% | 21 |
| W2 | 0.092 | 9.0% | 20 |
| RoPE | 0.091 | 8.9% | 20 |
| Wo | 0.075 | 7.4% | 20 |
| LMH | 0.031 | 3.0% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.10 0.08 0.08 0.08 0.08 0.08 0.08 0.09 0.08 0.09
slowest layer: 0 (0.096 ms)

**Profile — hybrid (auto)** (cpu-wallclock(5x), 0.913 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.321 | 35.1% | 10 |
| FFN | 0.281 | 30.8% | 10 |
| Wqkv | 0.104 | 11.4% | 30 |
| Wo | 0.085 | 9.3% | 10 |
| LMH | 0.080 | 8.7% | 1 |
| Attn | 0.034 | 3.7% | 10 |
| RMS | 0.005 | 0.5% | 21 |
| RoPE | 0.002 | 0.2% | 10 |
| Arg | 0.001 | 0.2% | 1 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.09 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.09 0.09
slowest layer: 0 (0.094 ms)

**Hybrid phase breakdown (hybrid (auto))**: migrate 0.315 ms · gpu 2.820 ms · cpu_layers 1.047 ms

## shale_25m_organic_v3_sft_t158

T158, 12 layers, d=448, vocab=4096, 12.77 MiB file / 5.77 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **487.9** | 0.0 | 2.06 | 2.21 | 2.31 | 539.7 | 2.95 | – | ✅ 4.8e-6 | – |
| webgpu | **677.6** | 0.0 | 1.45 | 1.67 | 1.75 | 1095.3 | 4.10 | 1.39× | ✅ 1.0e-5 | – |
| hybrid (auto) | **690.7** | 0.0 | 1.46 | 1.56 | 1.57 | 1093.3 | 4.18 | 1.42× | ✅ 1.0e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 12/12, 0 switches, steps per split {12:63}; dec(gpu=1.34ms, cpu=2.05ms) pre(gpu=0.94, cpu=1.84ms/tok, pipe@8 1.01ms/tok) res=gpu-only

**Device memory** — wasm: 16.3 MiB (wasm 16.3 + gpu 0.0) · webgpu: 8.9 MiB (wasm 0.0 + gpu 8.9) · hybrid (auto): 9.0 MiB (wasm 0.0 + gpu 9.0)

**Profile — wasm** (cpu-wallclock(2x), 1.960 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.684 | 34.9% | 12 |
| FFN | 0.652 | 33.3% | 12 |
| Wqkv | 0.244 | 12.5% | 36 |
| Wo | 0.198 | 10.1% | 12 |
| LMH | 0.117 | 6.0% | 1 |
| Attn | 0.054 | 2.7% | 12 |
| RMS | 0.006 | 0.3% | 25 |
| RoPE | 0.002 | 0.1% | 12 |
| Arg | 0.002 | 0.1% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.17 0.15 0.15 0.15 0.15 0.15 0.15 0.15 0.15 0.15 0.15 0.15
slowest layer: 0 (0.169 ms)

**Profile — webgpu** (gpu-timestamp(2x), 1.383 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.422 | 30.5% | 36 |
| Wqkv | 0.213 | 15.4% | 36 |
| W2 | 0.148 | 10.7% | 24 |
| Attn | 0.147 | 10.6% | 12 |
| RoPE | 0.127 | 9.2% | 24 |
| RMS | 0.114 | 8.3% | 25 |
| Wo | 0.103 | 7.5% | 24 |
| Arg | 0.082 | 5.9% | 1 |
| LMH | 0.027 | 1.9% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.10 0.10 0.10 0.10 0.12 0.11 0.12 0.12 0.10 0.10 0.10 0.10
slowest layer: 4 (0.120 ms)

**Profile — hybrid (auto)** (gpu-timestamp(2x), 1.365 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.452 | 33.1% | 36 |
| Wqkv | 0.198 | 14.5% | 36 |
| W2 | 0.138 | 10.1% | 24 |
| Attn | 0.138 | 10.1% | 12 |
| RoPE | 0.119 | 8.7% | 24 |
| RMS | 0.114 | 8.4% | 25 |
| Wo | 0.103 | 7.5% | 24 |
| Arg | 0.076 | 5.6% | 1 |
| LMH | 0.027 | 1.9% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.11 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.12 0.10 0.10
slowest layer: 9 (0.119 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 1.865 ms

## smollm2_135m_q4

Q4_0, 30 layers, d=576, vocab=49152, 180.27 MiB file / 72.28 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **22.5** | 0.0 | 44.63 | 46.28 | 46.28 | 28.7 | 1.70 | – | ✅ 3.4e-5 | – |
| webgpu | **222.9** | 0.0 | 4.46 | 4.71 | 4.92 | 352.3 | 16.89 | 9.92× | ✅ 7.1e-5 | – |
| hybrid (auto) | **221.2** | 0.0 | 4.50 | 4.84 | 5.08 | 338.9 | 16.76 | 9.84× | ✅ 7.1e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 30/30, 0 switches, steps per split {30:49}; dec(gpu=4.15ms, cpu=46.37ms) pre(gpu=2.92, cpu=36.60ms/tok) res=gpu-only

**Device memory** — wasm: 203.6 MiB (wasm 203.6 + gpu 0.0) · webgpu: 95.1 MiB (wasm 0.0 + gpu 95.1) · hybrid (auto): 95.1 MiB (wasm 0.0 + gpu 95.1)

**Profile — wasm** (cpu-wallclock, 44.693 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 17.741 | 39.7% | 30 |
| LMH | 9.244 | 20.7% | 1 |
| W2 | 8.638 | 19.3% | 30 |
| Wqkv | 5.440 | 12.2% | 90 |
| Wo | 3.266 | 7.3% | 30 |
| Attn | 0.176 | 0.4% | 30 |
| Arg | 0.067 | 0.2% | 1 |
| RMS | 0.061 | 0.1% | 61 |
| RoPE | 0.059 | 0.1% | 30 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 1.16 1.16 1.15 1.18 1.22 1.19 1.22 1.22 1.14 1.21 1.15 1.20 1.25 1.19 1.16 1.12 1.18 1.22 1.20 1.18 1.12 1.16 1.15 1.13 1.16 1.18 1.21 1.18 1.20 1.18
slowest layer: 12 (1.248 ms)

**Profile — webgpu** (gpu-timestamp, 4.431 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.422 | 32.1% | 90 |
| Wqkv | 0.667 | 15.1% | 90 |
| Attn | 0.453 | 10.2% | 30 |
| W2 | 0.392 | 8.9% | 60 |
| RoPE | 0.384 | 8.7% | 60 |
| Wo | 0.328 | 7.4% | 60 |
| LMH | 0.314 | 7.1% | 1 |
| RMS | 0.307 | 6.9% | 61 |
| Arg | 0.163 | 3.7% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.16 0.13 0.13 0.13 0.13 0.13 0.12 0.15 0.13 0.13 0.13 0.14 0.13 0.12 0.13 0.13 0.13 0.15 0.13 0.12 0.13 0.14 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13
slowest layer: 0 (0.159 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 4.529 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.409 | 31.1% | 90 |
| Wqkv | 0.692 | 15.3% | 90 |
| Attn | 0.447 | 9.9% | 30 |
| W2 | 0.426 | 9.4% | 60 |
| RoPE | 0.403 | 8.9% | 60 |
| Wo | 0.345 | 7.6% | 60 |
| LMH | 0.314 | 6.9% | 1 |
| RMS | 0.311 | 6.9% | 61 |
| Arg | 0.182 | 4.0% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.14 0.13 0.13 0.13 0.13 0.13 0.12 0.13 0.13 0.13 0.15 0.13 0.13 0.12 0.13 0.13 0.13 0.14 0.16 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.13 0.19 0.16 0.13
slowest layer: 27 (0.188 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 5.845 ms

## smollm2_360m_q4

Q4_0, 32 layers, d=960, vocab=49152, 374.30 MiB file / 194.30 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **8.4** | 0.0 | 119.21 | 122.66 | 122.66 | 9.7 | 1.71 | – | ✅ 2.8e-5 | – |
| webgpu | **167.3** | 0.0 | 5.95 | 6.29 | 6.97 | 230.6 | 34.09 | 19.97× | ✅ 6.4e-5 | – |
| hybrid (auto) | **164.8** | 0.0 | 6.10 | 6.30 | 6.40 | 231.7 | 33.57 | 19.66× | ✅ 6.4e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 32/32, 0 switches, steps per split {32:45}; dec(gpu=5.69ms, cpu=125.84ms) pre(gpu=4.46, cpu=109.44ms/tok) res=gpu-only

**Device memory** — wasm: 415.3 MiB (wasm 415.3 + gpu 0.0) · webgpu: 234.7 MiB (wasm 0.0 + gpu 234.7) · hybrid (auto): 234.7 MiB (wasm 0.0 + gpu 234.7)

**Profile — wasm** (cpu-wallclock, 117.480 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 51.291 | 43.7% | 32 |
| W2 | 25.193 | 21.4% | 32 |
| Wqkv | 15.756 | 13.4% | 96 |
| LMH | 15.345 | 13.1% | 1 |
| Wo | 9.471 | 8.1% | 32 |
| Attn | 0.242 | 0.2% | 32 |
| Arg | 0.083 | 0.1% | 1 |
| RMS | 0.069 | 0.1% | 65 |
| RoPE | 0.030 | 0.0% | 32 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 3.13 3.15 3.24 3.17 3.20 3.19 3.18 3.10 3.18 3.17 3.23 3.21 3.19 3.25 3.16 3.17 3.18 3.17 3.13 3.15 3.22 3.13 3.15 3.23 3.15 3.23 3.25 3.14 3.19 3.25 3.25 3.28
slowest layer: 31 (3.282 ms)

**Profile — webgpu** (gpu-timestamp, 6.510 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.451 | 37.7% | 96 |
| Wqkv | 1.007 | 15.5% | 96 |
| W2 | 0.801 | 12.3% | 64 |
| Attn | 0.486 | 7.5% | 32 |
| Wo | 0.448 | 6.9% | 64 |
| RoPE | 0.445 | 6.8% | 64 |
| RMS | 0.360 | 5.5% | 65 |
| LMH | 0.345 | 5.3% | 1 |
| Arg | 0.166 | 2.5% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.19 0.18 0.19 0.20 0.19 0.19 0.16 0.18 0.18 0.18 0.19 0.18 0.18 0.18 0.18 0.18 0.18 0.17 0.19 0.28 0.18 0.20 0.19 0.18 0.18 0.18 0.18 0.18 0.18 0.18 0.19 0.18
slowest layer: 19 (0.279 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 6.475 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.426 | 37.5% | 96 |
| Wqkv | 0.998 | 15.4% | 96 |
| W2 | 0.810 | 12.5% | 64 |
| Attn | 0.478 | 7.4% | 32 |
| Wo | 0.455 | 7.0% | 64 |
| RoPE | 0.446 | 6.9% | 64 |
| RMS | 0.367 | 5.7% | 65 |
| LMH | 0.343 | 5.3% | 1 |
| Arg | 0.151 | 2.3% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.19 0.18 0.18 0.19 0.19 0.19 0.16 0.18 0.18 0.18 0.19 0.18 0.18 0.18 0.18 0.18 0.18 0.17 0.18 0.18 0.18 0.19 0.18 0.19 0.19 0.18 0.18 0.19 0.18 0.19 0.22 0.26
slowest layer: 31 (0.256 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 8.307 ms

## tinyllama_1b_q4

Q4_0, 22 layers, d=2048, vocab=32000, 805.26 MiB file / 555.27 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **3.0** | 0.0 | 336.29 | 337.86 | 337.86 | 3.2 | 1.74 | – | ✅ 1.0e-5 | – |
| webgpu | **104.7** | 0.0 | 9.55 | 10.09 | 10.09 | 123.2 | 60.98 | 35.04× | ✅ 3.3e-5 | – |
| hybrid (auto) | **103.9** | 0.0 | 9.61 | 9.92 | 9.92 | 121.2 | 60.49 | 34.75× | ✅ 3.3e-5 | – |

**Load balancer — hybrid (auto)**: ended at split 22/22, 0 switches, steps per split {22:33}; dec(gpu=9.15ms, cpu=354.43ms) pre(gpu=8.34, cpu=331.98ms/tok) res=gpu-only

**Device memory** — wasm: 828.9 MiB (wasm 828.9 + gpu 0.0) · webgpu: 577.7 MiB (wasm 0.0 + gpu 577.7) · hybrid (auto): 577.7 MiB (wasm 0.0 + gpu 577.7)

**Profile — wasm** (cpu-wallclock, 333.695 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 164.176 | 49.2% | 22 |
| W2 | 81.440 | 24.4% | 22 |
| Wqkv | 37.139 | 11.1% | 66 |
| Wo | 29.541 | 8.9% | 22 |
| LMH | 20.940 | 6.3% | 1 |
| Attn | 0.249 | 0.1% | 22 |
| RMS | 0.094 | 0.0% | 45 |
| RoPE | 0.070 | 0.0% | 22 |
| Arg | 0.044 | 0.0% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 14.13 14.15 14.23 14.14 14.26 14.25 14.22 14.27 14.23 14.36 14.48 14.10 14.27 14.29 14.22 14.04 14.09 14.22 14.11 14.21 14.22 14.21
slowest layer: 10 (14.485 ms)

**Profile — webgpu** (gpu-timestamp, 13.088 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 7.115 | 54.4% | 66 |
| W2 | 1.896 | 14.5% | 44 |
| Wqkv | 1.760 | 13.4% | 66 |
| Wo | 0.819 | 6.3% | 44 |
| LMH | 0.443 | 3.4% | 1 |
| RMS | 0.348 | 2.7% | 45 |
| Attn | 0.307 | 2.3% | 22 |
| RoPE | 0.254 | 1.9% | 44 |
| Arg | 0.144 | 1.1% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.56 0.56 0.55 0.56 0.56 0.57 0.58 0.56 0.56 0.56 0.56 0.56 0.61 0.60 0.57 0.56 0.56 0.56 0.57 0.56 0.58 0.59
slowest layer: 12 (0.612 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 12.518 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.629 | 53.0% | 66 |
| W2 | 1.909 | 15.3% | 44 |
| Wqkv | 1.668 | 13.3% | 66 |
| Wo | 0.798 | 6.4% | 44 |
| LMH | 0.473 | 3.8% | 1 |
| RMS | 0.351 | 2.8% | 45 |
| Attn | 0.305 | 2.4% | 22 |
| RoPE | 0.263 | 2.1% | 44 |
| Arg | 0.120 | 1.0% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.54 0.58 0.51 0.54 0.56 0.53 0.53 0.56 0.54 0.55 0.56 0.53 0.54 0.54 0.54 0.57 0.55 0.52 0.54 0.53 0.53 0.53
slowest layer: 1 (0.580 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 13.604 ms

