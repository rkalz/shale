# Shale Web Benchmark Suite — Wave 6 WebGPU Compute Overhaul & Large Models (`1.7B–3.2B+`), Wave 5 `SAB` `WASM SIMD128`, & Multi-Backend Archive

## Part 0 — Wave 6 WebGPU Compute Overhaul & `1.7B–3.2B+` Large-Model Streaming Verification

- **62/62 Headless Chrome Dawn WebGPU (`subgroups: true`) + 16/16 Headless Firefox (`153.0`) + 16/16 Node `1T+4T` + 90/90 BPE Parity (`0` failures)**:
  - 4-row `vec4<f32>` `GEMV_{FP32,Q4,T158}` / `GEMV_QKV_*` / 1-pass `SwiGLU` `GEMV_FFN_*`: `max|Δlogit| = 1.64e-7 .. 2.59e-6` (`12/12` exact argmax).
  - Multi-chunk `B = 16` batched WGSL prefill (`20` tokens = `16 + 3` prefill + `1` decode): `batch20 max|Δlogit| = 2.01e-7 .. 1.79e-6` (`16.0x` lower prefill weight DRAM traffic; observed `1.25x–1.87x` speedup even on ALU-bound CPU Lavapipe Vulkan).
  - Zero-scratch Online FlashDecoding at `head_dim = 128` (`Llama-3.2-3B` head dim): `max|Δlogit| = 1.07e-4`, `batch20 = 6.37e-5`.
  - Universal WGSL 1.0 `KV-FP16` (`pack2x16float`) + live bidirectional `Hybrid` `KV-FP16 <-> WASM FP32` KV migration: `max|Δlogit| = 1.89e-4 .. 3.14e-4`.
  - Split-binding `maxStorageBufferBindingSize` row-chunking (`row_off > 0`): `max|Δlogit| = 3.05e-7 .. 5.07e-7` (`FP32` / `Q4_0`), `1.62e-4` (`T158` with auto `KV-FP16` fallback).

| Large Model (`SilByteSource` Streamed) | `.sil` Size | Peak HTTP/JS Slice | Host `TokenEmbedTable` | Active Weights / Tok | WebGPU VRAM (`KV-FP16`) | Observed Parity vs Native C99 |
|:--|:--:|--:|--:|--:|--:|:--|
| **`smollm2_1_7b_q4`** (`SmolLM2-1.7B-Instruct`, `L=24, d=2048, ff=8192, V=49152, ctx=512`) | **`1,302.4 MiB`** (`1.272 GiB`) | **`54.01 MiB`** (`50` HTTP `206` ranges) | `384.0 MiB` (`FP32`, saves `918.4 MiB` vs pinned `.sil`) | `918.39 MiB` | **`1,016.2 MiB`** (`918.4` W + `96.0` `KV-FP16`, **`-50%` KV**) | ✅ **`100%` greedy** (`relErr = 2.90e-4 .. 5.77e-4` WebGPU; `8/8` exact Node `WASM SIMD128`) |
| **`Llama-3.2-3B` Shape** (`L=28, d=3072, H=24/8, hd=128, ff=8192, V=128256, Q4_0`) | **`3,227.0 MiB`** (`3.151 GiB`, **`>2 GiB`**) | **`57.66 MiB`** (layer-by-layer) | **`751.5 MiB` (`FP16` LUT, `-50%` vs `1,503.0 MiB`)** | `1,808.51 MiB` | `322.0 MiB` *(2L+head VM test)* / `~1,837 MiB` *(28L `ctx=64`)* | ✅ Streams & executes `hd=128` Online FlashDecoding + `B<=16` prefill bypassing V8 `2.0 GiB` buffer cap |

*(Run `make web-bench-suite` and `node build/web/js/scripts/web/web_browser_runner.js --models extended --adaptive 1 --repeats 1` on Apple M4 Pro `Metal-3` to append hardware Metal-3 `tok/s` rows for Wave 6 WebGPU & `SmolLM2-1.7B`.)*

---

## Part A — Wave 5 Zero-Copy `SharedArrayBuffer` Multi-Worker `WASM SIMD128` Suite (Apple M4 Pro `10P + 4E`, `Node v26.15.0`)

- when: 2026-12-15T12:05:12.596Z
- agent: node v26.15.0 (`Apple M4 Pro`, `14` threads = `10` P-cores + `4` E-cores, `build/web/shale_mt.wasm` `111,205 B`)
- prompt 32, decode 64/run × 1 runs, warmup 8, zero-regret `chooseWasmThreads` (`auto`: `1T` `2M`, `4T` `13M`, `6T` `25M`, `10T` `135M`/`360M`/`1.1B`)

| model | quant & shape | threads (`auto` / peak) | scalar `1T` tok/s | Wave 4 `1T SIMD128` | **Wave 5 `SAB` decode (`auto` / peak)** | **`burst8` (`K=8`)** | **Wave 5 prefill** | p50 / p99 ms | **eff. GB/s** | SAB RAM (vs `1T`) | verify |
|:--|:--|:--:|--:|--:|--:|--:|--:|--:|--:|--:|:--:|
| **shale_2m_8k_muon_best_t158** | T158 (L=4, d=160) | `1T` *(2T b8)* | 6108.3 | 9488.2 | **9046.1 / 9488.2** | **13593.9** *(2T)* | **11349.2** | 0.11 / 0.26 | **3.55–3.73** | 4.0 MiB (1.00×) | ✅ 3.5e-4 |
| **shale_13m_15k_best_t158** | T158 (L=10, d=320) | `4T SAB` | 1171.7 | 2226.1 | **3095.8 / 3478.0** | **3376.0–3521.7** | **3287.2–3616.3** | 0.27 / 0.51 | **8.34–9.37** | 19.4 MiB | ✅ 3.9e-4 |
| **shale_25m_organic_v3_sft_t158** | T158 (L=12, d=448) | `6T SAB` | 580.4 | 1157.5 | **2037.6 / 2067.6** | **2232.3** | **2055.1–2080.9** | 0.46 / 0.85 | **12.33–12.51** | 34.3 MiB | ✅ 2.2e-4 |
| **smollm2_135m_q4** | Q4_0 (L=30, d=576) | `10T SAB` | 18.5 | 122.3 | **544.9 / 563.9** | – | **607.6 / 663.9** | 1.68 / 2.30 | **41.30–42.73** | 213.8 MiB (+4.9%) | ✅ 1.2e-2 |
| **smollm2_360m_q4** | Q4_0 (L=32, d=960) | `10T SAB` | 7.0 | 45.7 | **265.2 / 269.4** | – | **291.0 / 311.9** | 3.65 / 4.06 | **54.03–54.90** | 430.1 MiB (+3.5%) | ✅ 2.1e-2 |
| **tinyllama_1b_q4** | Q4_0 (L=22, d=2048) | `10T SAB` | 2.5 | 16.0 | **119.6 / 120.2** | – | **140.5** | 8.41 / 8.48 | **69.62–69.96** | 842.1 MiB (**+1.5%**) | ✅ 5.3e-3 |

### Wave 5 Multi-Worker `SharedArrayBuffer` `WASM SIMD128` 10-Bucket Decode Kernel Profiles (`ms/token`)

| model | threads | total ms | FFN | W2 | Wqkv | Wo | LMH | Attn | RoPE | RMS | Arg | Emb |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **shale_2m_8k_muon_best_t158** | `1T` | **0.074** | 0.022 | 0.013 | 0.006 | 0.005 | 0.019 | 0.006 | 0.001 | 0.001 | 0.001 | 0.000 |
| **shale_13m_15k_best_t158** | `4T SAB` | **0.317** | 0.123 | 0.049 | 0.031 | 0.030 | 0.015 | 0.061 | 0.003 | 0.004 | 0.001 | 0.000 |
| **shale_25m_organic_v3_sft_t158** | `6T SAB` | **0.436** | 0.192 | 0.081 | 0.049 | 0.046 | 0.013 | 0.049 | 0.002 | 0.003 | 0.001 | 0.000 |
| **smollm2_135m_q4** | `10T SAB` | **1.651** | 0.567 | 0.298 | 0.214 | 0.172 | 0.229 | 0.085 | 0.063 | 0.013 | 0.009 | 0.000 |
| **smollm2_360m_q4** | `10T SAB` | **3.719** | 1.522 | 0.791 | 0.475 | 0.349 | 0.361 | 0.158 | 0.029 | 0.019 | 0.014 | 0.001 |
| **tinyllama_1b_q4** | `10T SAB` | **8.272** | 3.847 | 2.129 | 0.907 | 0.759 | 0.450 | 0.132 | 0.018 | 0.023 | 0.006 | 0.001 |

---

## Part B — Wave 4 Freestanding `WASM SIMD128` vs. Scalar `WASM` Suite (Apple M4 Pro, `Node v26.15.0`)

- when: 2026-12-15T11:00:18.112Z
- agent: node v26.15.0 (`Apple M4 Pro`, `24 GB`, freestanding `clang --target=wasm32 -O3 -msimd128`, `93,042 B` `shale.wasm`)
- baseline: `WASM_SIMD=0` scalar freestanding `shale.wasm` (`30,710 B`) on identical runtime
- prompt 32, decode 64/run × 1 runs (plus 3-repeat `m4pro-simd-v2` runs), warmup 8, `K=8` multi-token decode burst

| model | quant & shape | streamed/tok | scalar `wasm` tok/s | **Wave 4 `WASM SIMD128` tok/s** | **`burst8` (`K=8`) tok/s** | prefill tok/s (vs scalar) | p50 / p95 / p99 ms | eff. GB/s | Δ scalar | verify |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|
| **shale_2m_8k_muon_best_t158** | T158 (L=4, d=160, V=4096) | 0.37 MiB | 6108.3 | **9325.6** *(10017.7 3x)* | **11956.8** | **12372.8** *(vs 9420.6)* | 0.10 / 0.13 / 0.27 | **3.66–3.94** | **+52.7% (1.64×)** | ✅ 3.5e-4 (16/16) |
| **shale_13m_15k_best_t158** | T158 (L=10, d=320, V=4096) | 2.57 MiB | 1171.7 | **2260.3** *(2278.8 3x)* | **2355.1** | **2390.6** *(vs 1456.7)* | 0.43 / 0.50 / 0.64 | **6.09–6.14** | **+92.9% (1.94×)** | ✅ 3.9e-4 (16/16) |
| **shale_25m_organic_v3_sft_t158** | T158 (L=12, d=448, V=4096) | 5.77 MiB | 580.4 | **1151.2** *(1153.8 3x)* | **1215.6** | **1194.3** *(vs 693.4)* | 0.86 / 1.01 / 1.33 | **6.96–6.98** | **+98.3% (1.99×)** | ✅ 2.2e-4 (16/16) |
| **smollm2_135m_q4** | Q4_0 (L=30, d=576, V=49152) | 72.28 MiB | 18.5 | **121.7** | – | **181.2** *(vs 23.7, **7.65×**)* | 8.22 / 8.52 / 8.52 | **9.23** | **+556.4% (6.58×)** | ✅ 1.2e-2 (16/16) |
| **smollm2_360m_q4** | Q4_0 (L=32, d=960, V=49152) | 194.30 MiB | 7.0 | **46.0** | – | **62.5** *(vs 8.1, **7.72×**)* | 21.82 / 22.22 / 22.22 | **9.36** | **+555.5% (6.57×)** | ✅ 2.1e-2 (16/16) |
| **tinyllama_1b_q4** | Q4_0 (L=22, d=2048, V=32000) | 555.27 MiB | 2.5 | **16.2** | – | **20.9** *(vs 2.6, **8.04×**)* | 62.03 / 62.11 / 62.11 | **9.44** | **+557.6% (6.58×)** | ✅ 5.3e-3 (16/16) |

### Wave 4 `WASM SIMD128` 10-Bucket Decode Kernel Profiles (`ms/token`)

| model | total ms | FFN | W2 | Wqkv | Wo | LMH | Attn | RoPE | RMS | Arg | Emb | WASM RAM |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **shale_2m_8k_muon_best_t158** | **0.073** | 0.021 | 0.013 | 0.006 | 0.005 | 0.018 | 0.006 | 0.001 | 0.001 | 0.001 | 0.000 | 4.0 MiB |
| **shale_13m_15k_best_t158** | **0.354** | 0.144 | 0.074 | 0.042 | 0.034 | 0.031 | 0.027 | 0.001 | 0.001 | 0.001 | 0.000 | 13.9 MiB |
| **shale_25m_organic_v3_sft_t158** | **0.721** | 0.306 | 0.169 | 0.085 | 0.070 | 0.043 | 0.044 | 0.001 | 0.002 | 0.001 | 0.000 | 26.6 MiB |
| **smollm2_135m_q4** | **8.294** | 3.477 | 1.536 | 0.960 | 0.581 | 1.590 | 0.072 | 0.061 | 0.008 | 0.008 | 0.001 | 203.8 MiB |
| **smollm2_360m_q4** | **22.097** | 9.907 | 4.635 | 2.881 | 1.738 | 2.763 | 0.127 | 0.022 | 0.015 | 0.009 | 0.001 | 415.6 MiB |
| **tinyllama_1b_q4** | **61.951** | 29.615 | 16.720 | 6.481 | 5.198 | 3.773 | 0.117 | 0.019 | 0.023 | 0.006 | 0.001 | 829.6 MiB |

---

## Part C — 6-Model × 6-Backend Browser Suite (`HeadlessChrome 158.0`, `apple metal-3` / `CoreML ANE`)

- when: 2026-12-11T16:27:32.516Z
- agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36
- gpu: apple metal-3 (timestamp-query: yes)
- cpu threads: 14
- prompt 16, decode 32/run × 1 runs, warmup 8

## Multi-Model Suite Summary

| model | quant & shape | streamed/tok | wasm tok/s | webgpu tok/s | hybrid (auto) tok/s | webnn-cpu tok/s | webnn-gpu tok/s | webnn-npu tok/s | vs wasm | peak GB/s | verify |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--:|
| **shale_2m_8k_muon_best_t158** | T158 (L=4, d=160, V=4096) | 0.37 MiB | 4761.9 | 1732.5 | **6219.6** | 2265.5 | 2358.1 | 2109.4 | 1.31× | 2.44 | ✅ 5.6e-2 |
| **shale_13m_15k_best_t158** | T158 (L=10, d=320, V=4096) | 2.57 MiB | 998.8 | 904.5 | **1028.6** | 763.6 | 733.8 | 695.4 | 1.03× | 2.77 | ✅ 8.3e-2 |
| **shale_25m_organic_v3_sft_t158** | T158 (L=12, d=448, V=4096) | 5.77 MiB | 446.2 | 690.4 | **728.3** | 464.1 | 481.2 | 556.8 | 1.63× | 4.41 | ✅ 6.2e-2 |
| **smollm2_135m_q4** | Q4_0 (L=30, d=576, V=49152) | 72.28 MiB | 22.2 | 115.5 | 106.3 | **127.6** | 123.3 | 125.5 | 5.76× | 9.67 | ✅ 7.5e-1 |
| **smollm2_360m_q4** | Q4_0 (L=32, d=960, V=49152) | 194.30 MiB | 8.3 | **168.1** | 163.8 | 77.1 | 80.2 | 76.1 | 20.32× | 34.24 | ✅ 1.1e+0 |
| **tinyllama_1b_q4** | Q4_0 (L=22, d=2048, V=32000) | 555.27 MiB | 2.9 | **107.0** | 101.1 | 38.4 | 39.5 | 38.7 | 36.43× | 62.33 | ✅ 1.5e-1 |

## shale_2m_8k_muon_best_t158

T158, 4 layers, d=160, vocab=4096, 2.87 MiB file / 0.37 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **4761.9** | 0.0 | 0.21 | 0.26 | 0.28 | 7853.4 | 1.87 | – | ✅ 8.6e-6 | – |
| webgpu | **1732.5** | 0.0 | 0.55 | 0.96 | 0.98 | 4207.6 | 0.68 | 0.36× | ✅ 5.7e-6 | – |
| hybrid (auto) | **6219.6** | 0.0 | 0.15 | 0.19 | 0.21 | 9259.3 | 2.44 | 1.31× | ✅ 8.6e-6 | – |
| webnn-cpu | **2265.5** | 0.0 | 0.42 | 0.62 | 0.64 | 2964.4 | 0.89 | 0.48× | ✅ 5.6e-2 | – |
| webnn-gpu | **2358.1** | 0.0 | 0.42 | 0.53 | 0.59 | 2973.2 | 0.93 | 0.50× | ✅ 5.6e-2 | – |
| webnn-npu | **2109.4** | 0.0 | 0.43 | 0.75 | 0.83 | 3148.0 | 0.83 | 0.44× | ✅ 5.6e-2 | – |

**Load balancer — hybrid (auto)**: ended at split 0/4, 0 switches, steps per split {0:63}; dec(gpu=0.50ms, cpu=0.18ms) pre(gpu=0.23, cpu=0.12ms/tok, pipe@1 0.15ms/tok) res=wasm-only

**Device memory** — wasm: 3.4 MiB (wasm 3.4 + gpu 0.0) · webgpu: 0.7 MiB (wasm 0.0 + gpu 0.7) · hybrid (auto): 3.4 MiB (wasm 3.4 + gpu 0.0) · webnn-cpu: 3.8 MiB (webnn 3.8) · webnn-gpu: 3.8 MiB (webnn 3.8) · webnn-npu: 3.8 MiB (webnn 3.8)

**Profile — wasm** (cpu-wallclock(33x), 0.159 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.039 | 24.8% | 1 |
| FFN | 0.038 | 23.7% | 4 |
| W2 | 0.034 | 21.4% | 4 |
| Wqkv | 0.013 | 8.4% | 12 |
| Attn | 0.012 | 7.8% | 4 |
| Wo | 0.011 | 7.0% | 4 |
| Arg | 0.010 | 6.0% | 1 |
| RMS | 0.001 | 0.8% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.03 0.03
slowest layer: 0 (0.028 ms)

**Profile — webgpu** (gpu-timestamp(32x), 0.787 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| Arg | 0.245 | 31.2% | 1 |
| FFN | 0.106 | 13.4% | 12 |
| Wqkv | 0.085 | 10.8% | 12 |
| Attn | 0.072 | 9.1% | 4 |
| RoPE | 0.071 | 9.1% | 8 |
| RMS | 0.070 | 8.9% | 9 |
| LMH | 0.048 | 6.1% | 1 |
| Wo | 0.045 | 5.7% | 8 |
| W2 | 0.044 | 5.6% | 8 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.14 0.12 0.11 0.11
slowest layer: 0 (0.139 ms)

**Profile — hybrid (auto)** (cpu-wallclock(33x), 0.161 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| LMH | 0.041 | 25.7% | 1 |
| FFN | 0.038 | 23.6% | 4 |
| W2 | 0.034 | 21.3% | 4 |
| Wqkv | 0.014 | 8.6% | 12 |
| Wo | 0.011 | 6.9% | 4 |
| Attn | 0.011 | 6.8% | 4 |
| Arg | 0.010 | 6.1% | 1 |
| RMS | 0.001 | 0.8% | 9 |
| RoPE | 0.000 | 0.2% | 4 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.03 0.03 0.03 0.03
slowest layer: 0 (0.028 ms)

**Profile — webnn-cpu** (webnn-cpu-fp16, 0.601 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.236 | 39.2% | 4 |
| W2 | 0.118 | 19.6% | 4 |
| LMH | 0.087 | 14.6% | 1 |
| Wqkv | 0.055 | 9.1% | 4 |
| Wo | 0.039 | 6.5% | 4 |
| Attn | 0.022 | 3.7% | 4 |
| RoPE | 0.015 | 2.5% | 4 |
| RMS | 0.012 | 2.1% | 9 |
| Emb | 0.011 | 1.9% | 1 |
| Arg | 0.005 | 0.8% | 1 |

per-layer ms: 0.14 0.12 0.12 0.12
slowest layer: 0 (0.136 ms)

**Profile — webnn-gpu** (webnn-gpu-fp16, 0.649 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.258 | 39.8% | 4 |
| W2 | 0.129 | 19.9% | 4 |
| LMH | 0.094 | 14.5% | 1 |
| Wqkv | 0.060 | 9.3% | 4 |
| Wo | 0.043 | 6.6% | 4 |
| Attn | 0.025 | 3.8% | 4 |
| RoPE | 0.016 | 2.5% | 4 |
| RMS | 0.014 | 2.1% | 9 |
| Emb | 0.009 | 1.3% | 1 |
| Arg | 0.001 | 0.2% | 1 |

per-layer ms: 0.14 0.14 0.13 0.13
slowest layer: 0 (0.141 ms)

**Profile — webnn-npu** (webnn-npu-fp16, 0.690 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.275 | 39.8% | 4 |
| W2 | 0.137 | 19.9% | 4 |
| LMH | 0.100 | 14.5% | 1 |
| Wqkv | 0.064 | 9.3% | 4 |
| Wo | 0.046 | 6.6% | 4 |
| Attn | 0.026 | 3.8% | 4 |
| RoPE | 0.017 | 2.5% | 4 |
| RMS | 0.014 | 2.1% | 9 |
| Emb | 0.009 | 1.3% | 1 |
| Arg | 0.001 | 0.2% | 1 |

per-layer ms: 0.15 0.14 0.15 0.14
slowest layer: 0 (0.149 ms)

**Hybrid phase breakdown (hybrid (auto))**: cpu_layers 0.214 ms

## shale_13m_15k_best_t158

T158, 10 layers, d=320, vocab=4096, 7.57 MiB file / 2.57 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **998.8** | 0.0 | 0.99 | 1.09 | 1.12 | 1171.4 | 2.69 | – | ✅ 7.6e-6 | – |
| webgpu | **904.5** | 0.0 | 1.05 | 1.44 | 1.71 | 1461.3 | 2.44 | 0.91× | ✅ 9.5e-6 | – |
| hybrid (auto) | **1028.6** | 0.0 | 0.96 | 1.02 | 1.17 | 1722.2 | 2.77 | 1.03× | ✅ 7.6e-6 | – |
| webnn-cpu | **763.6** | 0.0 | 1.25 | 1.75 | 1.79 | 819.7 | 2.06 | 0.76× | ✅ 8.3e-2 | – |
| webnn-gpu | **733.8** | 0.0 | 1.30 | 1.84 | 2.31 | 858.4 | 1.98 | 0.73× | ✅ 8.3e-2 | – |
| webnn-npu | **695.4** | 0.0 | 1.46 | 1.83 | 2.03 | 814.3 | 1.87 | 0.70× | ✅ 8.3e-2 | – |

**Load balancer — hybrid (auto)**: ended at split 0/10, 0 switches, steps per split {0:40 5:23}; dec(gpu=1.02ms, cpu=0.93ms) pre(gpu=0.70, cpu=0.85ms/tok, pipe@5 0.62ms/tok) res=dual[0..5]

**Device memory** — wasm: 9.2 MiB (wasm 9.2 + gpu 0.0) · webgpu: 3.9 MiB (wasm 0.0 + gpu 3.9) · hybrid (auto): 11.7 MiB (wasm 9.2 + gpu 2.5) · webnn-cpu: 26.2 MiB (webnn 26.2) · webnn-gpu: 26.2 MiB (webnn 26.2) · webnn-npu: 26.2 MiB (webnn 26.2)

**Profile — wasm** (cpu-wallclock(5x), 0.929 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.325 | 35.0% | 10 |
| FFN | 0.288 | 31.0% | 10 |
| Wqkv | 0.109 | 11.7% | 30 |
| Wo | 0.086 | 9.3% | 10 |
| LMH | 0.076 | 8.2% | 1 |
| Attn | 0.034 | 3.7% | 10 |
| RMS | 0.006 | 0.7% | 21 |
| Arg | 0.001 | 0.2% | 1 |
| RoPE | 0.001 | 0.1% | 10 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.09 0.09 0.08 0.08 0.08 0.08 0.08 0.09 0.08 0.08
slowest layer: 0 (0.095 ms)

**Profile — webgpu** (gpu-timestamp(5x), 1.094 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.237 | 21.7% | 30 |
| Arg | 0.194 | 17.7% | 1 |
| Wqkv | 0.138 | 12.6% | 30 |
| Attn | 0.119 | 10.9% | 10 |
| RMS | 0.113 | 10.3% | 21 |
| RoPE | 0.110 | 10.0% | 20 |
| W2 | 0.088 | 8.0% | 20 |
| Wo | 0.073 | 6.7% | 20 |
| LMH | 0.022 | 2.0% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.10 0.08 0.08 0.09 0.08 0.10 0.08 0.08 0.08 0.08
slowest layer: 0 (0.101 ms)

**Profile — hybrid (auto)** (cpu-wallclock(5x), 0.930 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.327 | 35.2% | 10 |
| FFN | 0.290 | 31.2% | 10 |
| Wqkv | 0.109 | 11.7% | 30 |
| Wo | 0.083 | 8.9% | 10 |
| LMH | 0.077 | 8.3% | 1 |
| Attn | 0.035 | 3.8% | 10 |
| RMS | 0.005 | 0.6% | 21 |
| Arg | 0.002 | 0.3% | 1 |
| RoPE | 0.001 | 0.1% | 10 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 0.10 0.09 0.08 0.08 0.08 0.08 0.08 0.08 0.08 0.08
slowest layer: 0 (0.095 ms)

**Profile — webnn-cpu** (webnn-cpu-fp16, 1.957 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.839 | 42.9% | 10 |
| W2 | 0.420 | 21.4% | 10 |
| Wqkv | 0.196 | 10.0% | 10 |
| LMH | 0.167 | 8.6% | 1 |
| Wo | 0.140 | 7.1% | 10 |
| Attn | 0.080 | 4.1% | 10 |
| RoPE | 0.053 | 2.7% | 10 |
| RMS | 0.044 | 2.3% | 21 |
| Emb | 0.016 | 0.8% | 1 |
| Arg | 0.002 | 0.1% | 1 |

per-layer ms: 0.19 0.17 0.17 0.17 0.17 0.17 0.17 0.19 0.19 0.18
slowest layer: 7 (0.191 ms)

**Profile — webnn-gpu** (webnn-gpu-fp16, 1.960 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.863 | 44.0% | 10 |
| W2 | 0.431 | 22.0% | 10 |
| Wqkv | 0.201 | 10.3% | 10 |
| Wo | 0.144 | 7.3% | 10 |
| LMH | 0.121 | 6.2% | 1 |
| Attn | 0.082 | 4.2% | 10 |
| RoPE | 0.055 | 2.8% | 10 |
| RMS | 0.046 | 2.3% | 21 |
| Emb | 0.013 | 0.6% | 1 |
| Arg | 0.005 | 0.3% | 1 |

per-layer ms: 0.21 0.18 0.17 0.18 0.19 0.18 0.17 0.17 0.18 0.17
slowest layer: 0 (0.215 ms)

**Profile — webnn-npu** (webnn-npu-fp16, 1.980 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.869 | 43.9% | 10 |
| W2 | 0.434 | 21.9% | 10 |
| Wqkv | 0.203 | 10.2% | 10 |
| Wo | 0.145 | 7.3% | 10 |
| LMH | 0.130 | 6.6% | 1 |
| Attn | 0.083 | 4.2% | 10 |
| RoPE | 0.055 | 2.8% | 10 |
| RMS | 0.046 | 2.3% | 21 |
| Emb | 0.015 | 0.8% | 1 |
| Arg | 0.001 | 0.1% | 1 |

per-layer ms: 0.20 0.18 0.18 0.18 0.18 0.20 0.19 0.18 0.18 0.17
slowest layer: 0 (0.196 ms)

**Hybrid phase breakdown (hybrid (auto))**: migrate 0.303 ms · gpu 1.665 ms · cpu_layers 1.145 ms

## shale_25m_organic_v3_sft_t158

T158, 12 layers, d=448, vocab=4096, 12.77 MiB file / 5.77 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **446.2** | 0.0 | 2.23 | 2.41 | 2.83 | 525.3 | 2.70 | – | ✅ 4.8e-6 | – |
| webgpu | **690.4** | 0.0 | 1.44 | 1.62 | 1.74 | 1093.3 | 4.18 | 1.55× | ✅ 1.0e-5 | – |
| hybrid (auto) | **728.3** | 0.0 | 1.38 | 1.44 | 1.46 | 1157.0 | 4.41 | 1.63× | ✅ 1.0e-5 | – |
| webnn-cpu | **464.1** | 0.0 | 2.13 | 2.52 | 3.07 | 520.4 | 2.81 | 1.04× | ✅ 6.2e-2 | – |
| webnn-gpu | **481.2** | 0.0 | 2.07 | 2.49 | 2.54 | 538.0 | 2.91 | 1.08× | ✅ 6.2e-2 | – |
| webnn-npu | **556.8** | 0.0 | 1.75 | 2.13 | 2.25 | 575.0 | 3.37 | 1.25× | ✅ 6.2e-2 | – |

**Load balancer — hybrid (auto)**: ended at split 12/12, 0 switches, steps per split {12:63}; dec(gpu=1.31ms, cpu=2.19ms) pre(gpu=0.89, cpu=1.98ms/tok, pipe@8 0.98ms/tok) res=gpu-only

**Device memory** — wasm: 16.3 MiB (wasm 16.3 + gpu 0.0) · webgpu: 8.9 MiB (wasm 0.0 + gpu 8.9) · hybrid (auto): 9.0 MiB (wasm 0.0 + gpu 9.0) · webnn-cpu: 56.7 MiB (webnn 56.7) · webnn-gpu: 56.7 MiB (webnn 56.7) · webnn-npu: 56.7 MiB (webnn 56.7)

**Profile — wasm** (cpu-wallclock(2x), 2.196 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| W2 | 0.730 | 33.2% | 12 |
| FFN | 0.718 | 32.7% | 12 |
| Wqkv | 0.255 | 11.6% | 36 |
| Wo | 0.214 | 9.7% | 12 |
| LMH | 0.128 | 5.8% | 1 |
| Attn | 0.118 | 5.4% | 12 |
| RMS | 0.017 | 0.8% | 25 |
| Arg | 0.013 | 0.6% | 1 |
| RoPE | 0.003 | 0.1% | 12 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.19 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17
slowest layer: 0 (0.192 ms)

**Profile — webgpu** (gpu-timestamp(2x), 1.357 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.423 | 31.2% | 36 |
| Wqkv | 0.193 | 14.2% | 36 |
| Attn | 0.145 | 10.7% | 12 |
| W2 | 0.138 | 10.2% | 24 |
| RoPE | 0.111 | 8.2% | 24 |
| RMS | 0.110 | 8.1% | 25 |
| Arg | 0.106 | 7.8% | 1 |
| Wo | 0.104 | 7.7% | 24 |
| LMH | 0.027 | 2.0% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.11 0.11 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.11 0.10 0.10
slowest layer: 9 (0.106 ms)

**Profile — hybrid (auto)** (gpu-timestamp(2x), 1.382 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 0.454 | 32.8% | 36 |
| Wqkv | 0.191 | 13.8% | 36 |
| W2 | 0.156 | 11.3% | 24 |
| Attn | 0.142 | 10.3% | 12 |
| RMS | 0.112 | 8.1% | 25 |
| RoPE | 0.108 | 7.8% | 24 |
| Wo | 0.102 | 7.4% | 24 |
| Arg | 0.090 | 6.5% | 1 |
| LMH | 0.027 | 1.9% | 1 |
| Emb | 0.001 | 0.1% | 1 |

per-layer ms: 0.11 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.10 0.12 0.11
slowest layer: 10 (0.121 ms)

**Profile — webnn-cpu** (webnn-cpu-fp16, 2.826 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.265 | 44.8% | 12 |
| W2 | 0.633 | 22.4% | 12 |
| Wqkv | 0.285 | 10.1% | 12 |
| Wo | 0.221 | 7.8% | 12 |
| LMH | 0.136 | 4.8% | 1 |
| Attn | 0.120 | 4.3% | 12 |
| RoPE | 0.080 | 2.8% | 12 |
| RMS | 0.067 | 2.4% | 25 |
| Emb | 0.016 | 0.6% | 1 |
| Arg | 0.002 | 0.1% | 1 |

per-layer ms: 0.25 0.26 0.21 0.21 0.20 0.21 0.25 0.21 0.21 0.23 0.21 0.23
slowest layer: 1 (0.258 ms)

**Profile — webnn-gpu** (webnn-gpu-fp16, 2.759 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.232 | 44.6% | 12 |
| W2 | 0.616 | 22.3% | 12 |
| Wqkv | 0.277 | 10.0% | 12 |
| Wo | 0.216 | 7.8% | 12 |
| LMH | 0.139 | 5.0% | 1 |
| Attn | 0.117 | 4.2% | 12 |
| RoPE | 0.078 | 2.8% | 12 |
| RMS | 0.065 | 2.4% | 25 |
| Emb | 0.016 | 0.6% | 1 |
| Arg | 0.004 | 0.1% | 1 |

per-layer ms: 0.22 0.20 0.23 0.21 0.24 0.22 0.22 0.24 0.21 0.21 0.20 0.19
slowest layer: 4 (0.242 ms)

**Profile — webnn-npu** (webnn-npu-fp16, 2.368 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.054 | 44.5% | 12 |
| W2 | 0.527 | 22.3% | 12 |
| Wqkv | 0.237 | 10.0% | 12 |
| Wo | 0.184 | 7.8% | 12 |
| LMH | 0.124 | 5.2% | 1 |
| Attn | 0.100 | 4.2% | 12 |
| RoPE | 0.067 | 2.8% | 12 |
| RMS | 0.056 | 2.3% | 25 |
| Emb | 0.014 | 0.6% | 1 |
| Arg | 0.005 | 0.2% | 1 |

per-layer ms: 0.20 0.19 0.18 0.18 0.18 0.18 0.18 0.18 0.18 0.20 0.19 0.19
slowest layer: 9 (0.204 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 1.791 ms

## smollm2_135m_q4

Q4_0, 30 layers, d=576, vocab=49152, 180.27 MiB file / 72.28 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **22.2** | 0.0 | 44.98 | 46.20 | 46.20 | 28.0 | 1.68 | – | ✅ 3.4e-5 | – |
| webgpu | **115.5** | 0.0 | 8.81 | 9.90 | 10.08 | 183.8 | 8.76 | 5.21× | ✅ 7.1e-5 | – |
| hybrid (auto) | **106.3** | 0.0 | 8.63 | 15.95 | 25.41 | 178.5 | 8.06 | 4.80× | ✅ 7.1e-5 | – |
| webnn-cpu | **127.6** | 0.0 | 7.17 | 12.94 | 14.92 | 147.0 | 9.67 | 5.76× | ✅ 7.5e-1 | – |
| webnn-gpu | **123.3** | 0.0 | 8.20 | 9.41 | 9.75 | 147.4 | 9.35 | 5.56× | ✅ 7.5e-1 | – |
| webnn-npu | **125.5** | 0.0 | 7.79 | 9.57 | 10.40 | 142.5 | 9.51 | 5.66× | ✅ 7.5e-1 | – |

**Load balancer — hybrid (auto)**: ended at split 30/30, 0 switches, steps per split {30:49}; dec(gpu=4.47ms, cpu=45.80ms) pre(gpu=3.00, cpu=36.15ms/tok) res=gpu-only

**Device memory** — wasm: 203.6 MiB (wasm 203.6 + gpu 0.0) · webgpu: 95.1 MiB (wasm 0.0 + gpu 95.1) · hybrid (auto): 95.1 MiB (wasm 0.0 + gpu 95.1) · webnn-cpu: 280.1 MiB (webnn 280.1) · webnn-gpu: 280.1 MiB (webnn 280.1) · webnn-npu: 280.1 MiB (webnn 280.1)

**Profile — wasm** (cpu-wallclock, 45.861 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 18.152 | 39.6% | 30 |
| LMH | 9.445 | 20.6% | 1 |
| W2 | 8.985 | 19.6% | 30 |
| Wqkv | 5.619 | 12.3% | 90 |
| Wo | 3.310 | 7.2% | 30 |
| Attn | 0.171 | 0.4% | 30 |
| RoPE | 0.071 | 0.2% | 30 |
| Arg | 0.063 | 0.1% | 1 |
| RMS | 0.045 | 0.1% | 61 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 1.19 1.30 1.21 1.17 1.18 1.30 1.16 1.21 1.22 1.21 1.17 1.27 1.19 1.16 1.19 1.24 1.24 1.20 1.24 1.18 1.20 1.18 1.31 1.18 1.19 1.21 1.27 1.18 1.21 1.21
slowest layer: 22 (1.314 ms)

**Profile — webgpu** (gpu-timestamp, 5.588 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.561 | 27.9% | 90 |
| Wqkv | 0.849 | 15.2% | 90 |
| RoPE | 0.604 | 10.8% | 60 |
| Attn | 0.545 | 9.7% | 30 |
| W2 | 0.525 | 9.4% | 60 |
| Wo | 0.516 | 9.2% | 60 |
| LMH | 0.416 | 7.4% | 1 |
| RMS | 0.399 | 7.1% | 61 |
| Arg | 0.172 | 3.1% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.19 0.21 0.17 0.20 0.20 0.18 0.19 0.20 0.22 0.18 0.17 0.22 0.13 0.13 0.17 0.13 0.13 0.13 0.13 0.13 0.13 0.12 0.15 0.18 0.22 0.15 0.16 0.16 0.15 0.18
slowest layer: 24 (0.218 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 7.570 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 1.938 | 25.6% | 90 |
| Wqkv | 1.164 | 15.4% | 90 |
| RoPE | 0.836 | 11.0% | 60 |
| W2 | 0.794 | 10.5% | 60 |
| Wo | 0.741 | 9.8% | 60 |
| Attn | 0.679 | 9.0% | 30 |
| LMH | 0.636 | 8.4% | 1 |
| RMS | 0.593 | 7.8% | 61 |
| Arg | 0.188 | 2.5% | 1 |
| Emb | 0.001 | 0.0% | 1 |

per-layer ms: 0.27 0.29 0.20 0.16 0.13 0.15 0.12 0.13 0.16 0.17 0.20 0.18 0.25 0.24 0.29 0.28 0.23 0.19 0.27 0.27 0.26 0.24 0.21 0.26 0.27 0.30 0.26 0.22 0.24 0.30
slowest layer: 29 (0.297 ms)

**Profile — webnn-cpu** (webnn-cpu-fp16, 11.591 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 4.885 | 42.1% | 30 |
| W2 | 2.442 | 21.1% | 30 |
| Wqkv | 1.526 | 13.2% | 30 |
| Wo | 0.916 | 7.9% | 30 |
| LMH | 0.688 | 5.9% | 1 |
| Attn | 0.488 | 4.2% | 30 |
| RoPE | 0.326 | 2.8% | 30 |
| RMS | 0.271 | 2.3% | 61 |
| Arg | 0.025 | 0.2% | 1 |
| Emb | 0.024 | 0.2% | 1 |

per-layer ms: 0.38 0.37 0.35 0.34 0.34 0.41 0.44 0.38 0.34 0.34 0.33 0.32 0.34 0.33 0.36 0.39 0.35 0.35 0.37 0.33 0.35 0.33 0.53 0.36 0.35 0.35 0.37 0.36 0.34 0.34
slowest layer: 22 (0.534 ms)

**Profile — webnn-gpu** (webnn-gpu-fp16, 9.252 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 3.878 | 41.9% | 30 |
| W2 | 1.939 | 21.0% | 30 |
| Wqkv | 1.212 | 13.1% | 30 |
| Wo | 0.727 | 7.9% | 30 |
| LMH | 0.587 | 6.3% | 1 |
| Attn | 0.388 | 4.2% | 30 |
| RoPE | 0.259 | 2.8% | 30 |
| RMS | 0.215 | 2.3% | 61 |
| Emb | 0.024 | 0.3% | 1 |
| Arg | 0.024 | 0.3% | 1 |

per-layer ms: 0.34 0.31 0.31 0.31 0.31 0.29 0.28 0.29 0.30 0.31 0.28 0.28 0.30 0.29 0.30 0.28 0.29 0.27 0.27 0.27 0.28 0.27 0.27 0.27 0.29 0.27 0.26 0.27 0.27 0.28
slowest layer: 0 (0.337 ms)

**Profile — webnn-npu** (webnn-npu-fp16, 9.159 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 3.845 | 42.0% | 30 |
| W2 | 1.922 | 21.0% | 30 |
| Wqkv | 1.201 | 13.1% | 30 |
| Wo | 0.721 | 7.9% | 30 |
| LMH | 0.570 | 6.2% | 1 |
| Attn | 0.384 | 4.2% | 30 |
| RoPE | 0.256 | 2.8% | 30 |
| RMS | 0.214 | 2.3% | 61 |
| Emb | 0.024 | 0.3% | 1 |
| Arg | 0.021 | 0.2% | 1 |

per-layer ms: 0.38 0.32 0.28 0.28 0.28 0.28 0.28 0.27 0.27 0.27 0.27 0.26 0.26 0.27 0.27 0.35 0.29 0.29 0.27 0.28 0.30 0.28 0.27 0.27 0.29 0.28 0.27 0.30 0.29 0.29
slowest layer: 0 (0.378 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 12.256 ms

## smollm2_360m_q4

Q4_0, 32 layers, d=960, vocab=49152, 374.30 MiB file / 194.30 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **8.3** | 0.0 | 120.61 | 124.31 | 124.31 | 9.3 | 1.69 | – | ✅ 2.8e-5 | – |
| webgpu | **168.1** | 0.0 | 5.95 | 6.19 | 6.39 | 229.9 | 34.24 | 20.32× | ✅ 6.4e-5 | – |
| hybrid (auto) | **163.8** | 0.0 | 6.14 | 6.35 | 6.38 | 225.7 | 33.38 | 19.81× | ✅ 6.4e-5 | – |
| webnn-cpu | **77.1** | 0.0 | 12.90 | 13.45 | 13.70 | 85.1 | 15.72 | 9.33× | ✅ 1.1e+0 | – |
| webnn-gpu | **80.2** | 0.0 | 12.44 | 12.97 | 13.02 | 87.1 | 16.34 | 9.70× | ✅ 1.1e+0 | – |
| webnn-npu | **76.1** | 0.0 | 13.28 | 13.74 | 13.90 | 80.5 | 15.50 | 9.20× | ✅ 1.1e+0 | – |

**Load balancer — hybrid (auto)**: ended at split 32/32, 0 switches, steps per split {32:45}; dec(gpu=5.89ms, cpu=131.54ms) pre(gpu=4.51, cpu=114.40ms/tok) res=gpu-only

**Device memory** — wasm: 415.3 MiB (wasm 415.3 + gpu 0.0) · webgpu: 234.7 MiB (wasm 0.0 + gpu 234.7) · hybrid (auto): 234.7 MiB (wasm 0.0 + gpu 234.7) · webnn-cpu: 731.7 MiB (webnn 731.7) · webnn-gpu: 731.7 MiB (webnn 731.7) · webnn-npu: 731.7 MiB (webnn 731.7)

**Profile — wasm** (cpu-wallclock, 121.650 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 53.223 | 43.8% | 32 |
| W2 | 26.119 | 21.5% | 32 |
| Wqkv | 16.475 | 13.5% | 96 |
| LMH | 15.530 | 12.8% | 1 |
| Wo | 9.821 | 8.1% | 32 |
| Attn | 0.254 | 0.2% | 32 |
| RMS | 0.078 | 0.1% | 65 |
| RoPE | 0.076 | 0.1% | 32 |
| Arg | 0.070 | 0.1% | 1 |
| Emb | 0.005 | 0.0% | 1 |

per-layer ms: 3.32 3.37 3.38 3.36 3.29 3.24 3.36 3.36 3.38 3.31 3.31 3.32 3.30 3.35 3.31 3.27 3.27 3.23 3.29 3.28 3.25 3.27 3.35 3.39 3.30 3.27 3.31 3.35 3.30 3.36 3.30 3.29
slowest layer: 23 (3.390 ms)

**Profile — webgpu** (gpu-timestamp, 6.387 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.402 | 37.6% | 96 |
| Wqkv | 0.975 | 15.3% | 96 |
| W2 | 0.789 | 12.3% | 64 |
| Attn | 0.478 | 7.5% | 32 |
| RoPE | 0.444 | 7.0% | 64 |
| Wo | 0.432 | 6.8% | 64 |
| RMS | 0.357 | 5.6% | 65 |
| LMH | 0.348 | 5.4% | 1 |
| Arg | 0.160 | 2.5% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.19 0.19 0.19 0.19 0.18 0.18 0.17 0.18 0.18 0.18 0.19 0.18 0.19 0.18 0.18 0.18 0.19 0.18 0.19 0.18 0.18 0.19 0.18 0.18 0.18 0.19 0.19 0.19 0.19 0.18 0.18 0.19
slowest layer: 28 (0.194 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 6.603 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 2.483 | 37.6% | 96 |
| Wqkv | 1.028 | 15.6% | 96 |
| W2 | 0.808 | 12.2% | 64 |
| Attn | 0.481 | 7.3% | 32 |
| RoPE | 0.446 | 6.7% | 64 |
| Wo | 0.441 | 6.7% | 64 |
| RMS | 0.391 | 5.9% | 65 |
| LMH | 0.347 | 5.3% | 1 |
| Arg | 0.177 | 2.7% | 1 |
| Emb | 0.002 | 0.0% | 1 |

per-layer ms: 0.24 0.18 0.19 0.19 0.19 0.19 0.17 0.18 0.18 0.18 0.20 0.19 0.20 0.19 0.19 0.21 0.19 0.21 0.19 0.18 0.19 0.19 0.19 0.19 0.18 0.18 0.19 0.19 0.19 0.19 0.18 0.19
slowest layer: 0 (0.242 ms)

**Profile — webnn-cpu** (webnn-cpu-fp16, 15.618 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.542 | 41.9% | 32 |
| W2 | 3.271 | 20.9% | 32 |
| Wqkv | 2.045 | 13.1% | 32 |
| Wo | 1.227 | 7.9% | 32 |
| LMH | 1.030 | 6.6% | 1 |
| Attn | 0.654 | 4.2% | 32 |
| RoPE | 0.436 | 2.8% | 32 |
| RMS | 0.363 | 2.3% | 65 |
| Emb | 0.028 | 0.2% | 1 |
| Arg | 0.021 | 0.1% | 1 |

per-layer ms: 0.49 0.46 0.45 0.43 0.44 0.46 0.44 0.44 0.44 0.47 0.49 0.43 0.45 0.52 0.49 0.45 0.48 0.45 0.45 0.45 0.45 0.44 0.44 0.42 0.43 0.44 0.44 0.44 0.47 0.45 0.45 0.48
slowest layer: 13 (0.519 ms)

**Profile — webnn-gpu** (webnn-gpu-fp16, 15.362 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.420 | 41.8% | 32 |
| W2 | 3.210 | 20.9% | 32 |
| Wqkv | 2.006 | 13.1% | 32 |
| Wo | 1.204 | 7.8% | 32 |
| LMH | 1.051 | 6.8% | 1 |
| Attn | 0.642 | 4.2% | 32 |
| RoPE | 0.428 | 2.8% | 32 |
| RMS | 0.357 | 2.3% | 65 |
| Arg | 0.023 | 0.1% | 1 |
| Emb | 0.021 | 0.1% | 1 |

per-layer ms: 0.46 0.45 0.43 0.44 0.44 0.45 0.44 0.45 0.46 0.46 0.46 0.46 0.44 0.44 0.46 0.45 0.47 0.45 0.45 0.43 0.42 0.43 0.43 0.44 0.44 0.43 0.41 0.47 0.44 0.46 0.46 0.46
slowest layer: 27 (0.474 ms)

**Profile — webnn-npu** (webnn-npu-fp16, 16.135 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.329 | 39.2% | 32 |
| W2 | 3.164 | 19.6% | 32 |
| LMH | 2.026 | 12.6% | 1 |
| Wqkv | 1.978 | 12.3% | 32 |
| Wo | 1.187 | 7.4% | 32 |
| Attn | 0.633 | 3.9% | 32 |
| RoPE | 0.422 | 2.6% | 32 |
| RMS | 0.352 | 2.2% | 65 |
| Emb | 0.024 | 0.1% | 1 |
| Arg | 0.021 | 0.1% | 1 |

per-layer ms: 0.43 0.47 0.45 0.44 0.43 0.43 0.42 0.45 0.45 0.48 0.48 0.46 0.43 0.43 0.42 0.43 0.42 0.43 0.42 0.42 0.43 0.44 0.43 0.43 0.43 0.43 0.45 0.46 0.46 0.46 0.44 0.42
slowest layer: 10 (0.476 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 8.443 ms

## tinyllama_1b_q4

Q4_0, 22 layers, d=2048, vocab=32000, 805.26 MiB file / 555.27 MiB streamed per token

| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|
| wasm | **2.9** | 0.0 | 341.46 | 343.58 | 343.58 | 3.2 | 1.71 | – | ✅ 1.0e-5 | – |
| webgpu | **107.0** | 0.0 | 9.25 | 10.17 | 10.17 | 120.5 | 62.33 | 36.43× | ✅ 3.3e-5 | – |
| hybrid (auto) | **101.1** | 0.0 | 9.86 | 10.41 | 10.41 | 117.9 | 58.87 | 34.41× | ✅ 3.3e-5 | – |
| webnn-cpu | **38.4** | 0.0 | 26.09 | 28.00 | 28.00 | 39.6 | 22.34 | 13.06× | ✅ 1.4e-1 | – |
| webnn-gpu | **39.5** | 0.0 | 25.37 | 26.75 | 26.75 | 40.9 | 23.02 | 13.45× | ✅ 1.4e-1 | – |
| webnn-npu | **38.7** | 0.0 | 25.91 | 26.97 | 26.97 | 39.1 | 22.54 | 13.17× | ✅ 1.5e-1 | – |

**Load balancer — hybrid (auto)**: ended at split 22/22, 0 switches, steps per split {22:33}; dec(gpu=9.36ms, cpu=365.23ms) pre(gpu=8.66, cpu=342.10ms/tok) res=gpu-only

**Device memory** — wasm: 828.9 MiB (wasm 828.9 + gpu 0.0) · webgpu: 577.7 MiB (wasm 0.0 + gpu 577.7) · hybrid (auto): 577.7 MiB (wasm 0.0 + gpu 577.7) · webnn-cpu: 1996.5 MiB (webnn 1996.5) · webnn-gpu: 1996.5 MiB (webnn 1996.5) · webnn-npu: 1996.5 MiB (webnn 1996.5)

**Profile — wasm** (cpu-wallclock, 342.650 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 168.576 | 49.2% | 22 |
| W2 | 83.614 | 24.4% | 22 |
| Wqkv | 38.161 | 11.1% | 66 |
| Wo | 30.276 | 8.8% | 22 |
| LMH | 21.509 | 6.3% | 1 |
| Attn | 0.269 | 0.1% | 22 |
| RoPE | 0.107 | 0.0% | 22 |
| RMS | 0.094 | 0.0% | 45 |
| Arg | 0.044 | 0.0% | 1 |
| Emb | 0.000 | 0.0% | 1 |

per-layer ms: 14.59 14.50 14.78 14.82 14.63 14.57 14.54 14.63 14.58 14.62 14.62 14.58 14.60 14.55 14.53 14.59 14.70 14.71 14.47 14.51 14.47 14.48
slowest layer: 3 (14.825 ms)

**Profile — webgpu** (gpu-timestamp, 12.273 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.392 | 52.1% | 66 |
| W2 | 1.871 | 15.2% | 44 |
| Wqkv | 1.758 | 14.3% | 66 |
| Wo | 0.794 | 6.5% | 44 |
| LMH | 0.448 | 3.7% | 1 |
| RMS | 0.336 | 2.7% | 45 |
| Attn | 0.302 | 2.5% | 22 |
| RoPE | 0.244 | 2.0% | 44 |
| Arg | 0.126 | 1.0% | 1 |
| Emb | 0.003 | 0.0% | 1 |

per-layer ms: 0.54 0.53 0.53 0.54 0.54 0.54 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53 0.53
slowest layer: 4 (0.543 ms)

**Profile — hybrid (auto)** (gpu-timestamp, 13.170 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 6.785 | 51.5% | 66 |
| W2 | 2.132 | 16.2% | 44 |
| Wqkv | 1.767 | 13.4% | 66 |
| Wo | 0.961 | 7.3% | 44 |
| LMH | 0.448 | 3.4% | 1 |
| RMS | 0.368 | 2.8% | 45 |
| Attn | 0.300 | 2.3% | 22 |
| RoPE | 0.236 | 1.8% | 44 |
| Arg | 0.170 | 1.3% | 1 |
| Emb | 0.003 | 0.0% | 1 |

per-layer ms: 0.63 0.54 0.63 0.55 0.54 0.54 0.54 0.60 0.65 0.60 0.54 0.54 0.54 0.54 0.54 0.67 0.58 0.56 0.53 0.53 0.53 0.63
slowest layer: 15 (0.670 ms)

**Profile — webnn-cpu** (webnn-cpu-fp16, 29.064 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 13.231 | 45.5% | 22 |
| W2 | 6.615 | 22.8% | 22 |
| Wqkv | 3.007 | 10.3% | 22 |
| Wo | 2.406 | 8.3% | 22 |
| Attn | 1.263 | 4.3% | 22 |
| LMH | 0.951 | 3.3% | 1 |
| RoPE | 0.842 | 2.9% | 22 |
| RMS | 0.702 | 2.4% | 45 |
| Emb | 0.029 | 0.1% | 1 |
| Arg | 0.019 | 0.1% | 1 |

per-layer ms: 1.32 1.24 1.18 1.26 1.21 1.35 1.32 1.25 1.23 1.32 1.31 1.22 1.33 1.40 1.26 1.21 1.31 1.15 1.37 1.30 1.24 1.29
slowest layer: 13 (1.404 ms)

**Profile — webnn-gpu** (webnn-gpu-fp16, 33.401 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 15.256 | 45.7% | 22 |
| W2 | 7.628 | 22.8% | 22 |
| Wqkv | 3.467 | 10.4% | 22 |
| Wo | 2.774 | 8.3% | 22 |
| Attn | 1.456 | 4.4% | 22 |
| LMH | 0.991 | 3.0% | 1 |
| RoPE | 0.971 | 2.9% | 22 |
| RMS | 0.809 | 2.4% | 45 |
| Emb | 0.030 | 0.1% | 1 |
| Arg | 0.019 | 0.1% | 1 |

per-layer ms: 1.40 1.40 1.51 1.39 1.42 1.29 1.52 2.05 2.12 1.39 1.52 1.43 1.37 1.45 1.56 1.39 1.35 1.37 1.20 1.51 1.42 1.29
slowest layer: 8 (2.121 ms)

**Profile — webnn-npu** (webnn-npu-fp16, 28.541 ms/token profiled)

| kernel | ms/token | % | dispatches |
|:--|--:|--:|--:|
| FFN | 12.635 | 44.3% | 22 |
| W2 | 6.318 | 22.1% | 22 |
| Wqkv | 2.872 | 10.1% | 22 |
| Wo | 2.297 | 8.0% | 22 |
| LMH | 1.700 | 6.0% | 1 |
| Attn | 1.206 | 4.2% | 22 |
| RoPE | 0.804 | 2.8% | 22 |
| RMS | 0.670 | 2.3% | 45 |
| Emb | 0.022 | 0.1% | 1 |
| Arg | 0.016 | 0.1% | 1 |

per-layer ms: 1.20 1.21 1.19 1.18 1.22 1.23 1.35 1.24 1.22 1.14 1.29 1.26 1.19 1.19 1.13 1.23 1.16 1.27 1.20 1.31 1.19 1.20
slowest layer: 6 (1.350 ms)

**Hybrid phase breakdown (hybrid (auto))**: gpu 13.996 ms

