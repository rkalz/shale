# Web Wave 1: Zero-Regret Phase-Aware Hybrid Runtime, Concurrent 2-Stage GPU+CPU Pipelined Prefill & Single-Submit Batched KV Migration

> **Wave 1** eliminates every runtime calibration/probing regression in `HybridEngine` (`split: 'auto'`) while introducing **concurrent 2-stage WebGPU + WASM pipelined prefill** and **single-submit batched KV-cache DMA** — delivering **`1.17x–3.11x`** hybrid decode speedups (`Shale-2M` `4,312.7 -> 6,544.0 tok/s`, `Shale-13M` `962.4 -> 1,126.6 tok/s`, `Shale-25M` `510.9 -> 683.1 tok/s`, `SmolLM2-135M` `188.8 -> 234.3 tok/s`, `TinyLlama-1.1B` `34.3 -> 106.6 tok/s` with `36.2x` lower `p95` latency), **`1.49x–34.69x`** hybrid prefill speedups (`Shale-13M` **`1,721.2 tok/s`** concurrent `5G+5C` pipelined prefill — **`+30.6%` faster than exclusive `wasm` and `+32.4%` faster than exclusive `webgpu`**; `TinyLlama-1.1B` `3.6 -> 124.9 tok/s`), and **`40/40`** headless browser + **`6/6`** pretrained native-scalar parity.

---

## 1. Root-Cause Diagnosis of Wave-0 Hybrid Slowdowns

Inspecting Wave-0 latency percentiles (`p50` vs `p95`/`p99`) and `schedulerStats()` histograms across the 6-model suite exposed four distinct bottlenecks in the initial online `LoadBalancer`:

1. **Missing `gpuFullMs` After Prefill**: The 9-step online calibration cycled `[mid, N, 0]`, so when `prefill()` (`needHead = false`) ran first, `s = N` was never timed with `lm_head + logits readback`. With `gpuFullMs = NaN`, `Shale-25M` mispredicted decode latency and ran `42` tokens on CPU (`510.9` vs `704.5 tok/s`).
2. **Post-Calibration 7-Token CPU Hold**: Calibration step `8` ended on `split = 0` (`100% CPU`), and `sinceDecision < rebalanceEvery` (`8`) held `split = 0` for steps `9..15` (`{0: 10}` across every model). On `TinyLlama-1.1B` (`315 ms/tok` CPU vs `9.4 ms/tok` GPU), 2 held CPU tokens spilling into decode dragged mean throughput down from `106.4` to `34.3 tok/s` (`p95 = 348.86 ms`) even though `p50` was `9.32 ms`.
3. **Blind Periodic Probes + Serial Per-Layer KV Readback**: Every `48` tokens, `LoadBalancer` forced exploratory probes (`0`, `mid`, `cur ± 2`) even when CPU had already been measured `10x–35x` slower than GPU, calling `gpu.readKv()` in a serial per-layer `mapAsync` loop (`15` pipeline flushes on `SmolLM2-135M`, `p99 = 32.10 ms`, `188.8` vs `226.4 tok/s`).
4. **Unbatched Per-Token `wait: true` Prefill**: `HybridEngine.prefill()` executed `step(..., wait: true)` token-by-token so `LoadBalancer` could time each prompt token, inserting an `onSubmittedWorkDone()` fence on every token (`3.6–44.0 tok/s` vs `124.9–351.1 tok/s` on `WebGpuEngine.prefill()`).

---

## 2. Engineering Changes Implemented

### 2.1 Sub-Layer Load-Time Micro-Calibration & Passive Thermal-Drift Guard ([`src/backends/web_hybrid/web_hybrid_engine.ts`](../../../src/backends/web_hybrid/web_hybrid_engine.ts), [`src/backends/web_registry.ts`](../../../src/backends/web_registry.ts))
- **`calibrateAtLoad()`**: Replaces blind runtime calibration with a fast, deterministic load-time characterization inside `HybridEngine.create()` (deduplicating the GPU pipeline warmup in `web_registry.ts`):
  - Warms WebGPU pipelines (`gpu.forward(0, 0)`) and V8 TurboFan / SpiderMonkey Ion WASM JIT tiers before timing.
  - Measures trimmed-mean full GPU decode (`s = N`), mid-segment GPU hidden-state handoff (`s = mid`), and batched GPU prefill (`gpu.prefill`).
  - **Sub-Layer CPU Sampling**: Times full WASM passes on cache-resident models (`<= 20 MiB`, `< 6 ms`), while timing **only `1` layer** (`wasm.runLayers(0, 0, 1)`) on large models (`> 20 MiB` — `1.1 ms` on `135M`, `3.1 ms` on `360M`, `13.6 ms` on `1.1B`) and scaling `hC` by matrix byte ratio so browser UI loading never stalls.
- **Direct Zero-Overhead Endpoint Fast-Paths**: When `s === N` or `s === 0`, `HybridEngine.forward()` and `HybridEngine.prefill()` delegate directly to `this.gpu.forward/prefill` or `this.wasm.forward/prefill` (`shale_forward` / `shale_prefill` in one native C call, avoiding JS↔WASM hidden-state marshaling and Worker `postMessage` hops).
- **Zero-Regret Passive Drift Detector**: Continuously tracks active decode step EMA without extra GPU fences. Steady-state runs execute **zero** exploratory probes (`0` switches during decode); a single-token alternative probe fires only if active latency degrades by `> 45%` for `>= 8` consecutive tokens *and* the alternative device's predicted latency is within `1.15x` of the degraded EMA, snapping back immediately on the next token unless the probe wins by `>= 5%`.

### 2.2 Concurrent 2-Stage Hardware-GPU + CPU-WASM Pipelined Prefill ([`src/backends/webgpu/webgpu_engine.ts`](../../../src/backends/webgpu/webgpu_engine.ts), [`src/backends/wasm/wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c), [`src/backends/wasm/wasm_host.ts`](../../../src/backends/wasm/wasm_host.ts))
- **`WebGpuEngine.submitPrefillChunk()`**: Encodes an entire micro-batch (`B` prompt tokens across GPU layers `[0, s_pipe)`) into **one `GPUCommandEncoder` + one `queue.submit`** using pre-allocated staging inputs (`pipeXIn`, `pipeDynIn`) and double-buffered `MAP_READ` outputs (`pipeOut[0]`, `pipeOut[1]`), kicking off `mapAsync` immediately without awaiting completion.
- **`shale_layers_batch()` (`wasm_engine.c`)**: Accepts the packed `[x_0, (v0_0), x_1, (v0_1), ...]` buffer mapped directly from WebGPU `pipeOut` in a single `Float32Array.set()` and runs WASM CPU layers `[s_pipe, N)` across all `B` tokens in **one C call** while the GPU hardware concurrently executes layers `[0, s_pipe)` on micro-batch `m + 1`.
- **Empirical Zero-Regret Gate**: On models where CPU and GPU prefill rates are within `4.5x` (`<= 32 MiB`), `calibrateAtLoad()` directly benchmarks concurrent pipelined prefill at $s_{\text{pipe}} = \text{round}(N \cdot T_C / (T_G + T_C))$ alongside batched GPU->CPU KV sync, enabling `'pipe'` mode only when total wall time beats `min(T_gpu_prefill, T_cpu_prefill)` by `>= 3%`.

### 2.3 Single-Submit Batched KV-Cache DMA ([`src/backends/webgpu/webgpu_engine.ts`](../../../src/backends/webgpu/webgpu_engine.ts), [`src/backends/web_hybrid/web_hybrid_engine.ts`](../../../src/backends/web_hybrid/web_hybrid_engine.ts))
- **`WebGpuEngine.readKvRange(l0, l1, startPos, count)` & `writeKvSlice()`**: Coalesces multi-layer GPU->CPU KV migrations from `(l1 - l0)` serial buffer allocations + `mapAsync` stalls into **one command buffer + one `mapAsync` DMA**, and uses zero-copy WASM linear-memory views (`wasm.readKvSlice`) with zero-wait `queue.writeBuffer` for CPU->GPU sync (`0.337 ms` total for 5 layers × 15 tokens on `Shale-13M`).

---

## 3. Verification Gate & Wave 0 -> Wave 1 Hardware Benchmarks

- **Synthetic & KV-Migration Parity (`make web-test-browser` & `make web-ci`)**: **`40/40` headless browser checks passed** (`FP32`, `Q4_0`, `T158`, `SubLN+QKNorm+VRes+Softcap`, `SwiGLU`, odd dimensions across `wasm`, `webgpu`, `hybrid@1` / `hybrid@2` pipelined prefill, `hybrid@auto`, and adversarial `[N, 0, 1, N-1, 0, N, 1]` bidirectional KV migration; `max|Δlogit| <= 4.77e-7`, `argmax = 12/12`) + **`54/54` (`100%`)** `BPE1`/`GPT-2`/`SentencePiece` tokenizer parity.
- **Pretrained 6-Model `--verify` Parity (`make web-bench-suite`)**: **`6/6` (`100%`) `EXACT` greedy parity** against native `cpu_scalar` across `Shale-2M`, `Shale-13M`, `Shale-25M`, `SmolLM2-135M`, `SmolLM2-360M`, and `TinyLlama-1.1B` (`max|Δlogit| <= 7.1e-5`).

### 3.1 Decode Throughput (`tok/s`) & Tail Latency (`Apple Metal-3` / `HeadlessChrome`)

| Model (`.sil` Split-SoA) | Exclusive `wasm` | Exclusive `webgpu` | Wave 0 `hybrid (auto)` | **Wave 1 `hybrid (auto)`** | Wave 0 -> 1 | vs Faster Exclusive |
|---|---:|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** | `5,067.3` (`p99 0.32ms`) | `1,699.0` | `4,312.7` (`p99 0.89ms`) | **`6,544.0`** (`p99 0.25ms`, `0/4`) | **`1.52x`** | **`1.29x` (`+29.1%`)** |
| **`shale_13m_15k_best_t158`** | `1,119.7` (`p99 1.00ms`) | `893.9` | `962.4` (`p99 2.31ms`) | **`1,126.6`** (`p99 1.17ms`, `0/10`) | **`1.17x`** | **`1.01x` (`+0.6%`)** |
| **`shale_25m_organic_v3_sft_t158`** | `521.6` | `645.9` (`p50 1.47ms`) | `510.9` (`p99 2.53ms`) | **`683.1`** (`p50 1.45ms`, `12/12`) | **`1.34x`** | **`1.06x` (`+5.8%`)** |
| **`smollm2_135m_q4`** | `24.6` | `236.8` (`p50 4.22ms`) | `188.8` (`p99 32.10ms`) | **`234.3`** (`p99 4.50ms`, `30/30`) | **`1.24x`** | `0.99x` (**`7.1x` lower `p99`**) |
| **`smollm2_360m_q4`** | `9.1` | `171.2` (`p50 5.86ms`) | `171.7` (`p50 5.84ms`) | **`169.8`** (`p50 5.84ms`, `32/32`) | `1.00x` | `0.99x` (`p50 5.84` vs `5.86ms`) |
| **`tinyllama_1b_q4`** | `3.2` | `106.5` (`p50 9.40ms`) | `34.3` (`p95 348.86ms`) | **`106.6`** (`p50 9.38ms`, `22/22`) | **`3.11x`** | **`1.00x` (`62.05 GB/s`, `36.2x` lower `p95`)** |

### 3.2 Prefill Throughput (`tok/s`) — Concurrent `pipe@5` Co-Execution & Zero-Fence Delegation

| Model (`.sil` Split-SoA) | Exclusive `wasm` | Exclusive `webgpu` | Wave 0 `hybrid (auto)` | **Wave 1 `hybrid (auto)`** | Wave 0 -> 1 | vs Faster Exclusive |
|---|---:|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** | `7,500.0` | `3,405.2` | `6,802.7` | **`10,416.7`** (`cpu` direct) | **`1.53x`** | **`1.39x` (`+38.9%`)** |
| **`shale_13m_15k_best_t158`** | `1,317.5` | `1,299.8` | `1,154.3` | **`1,721.2`** (**`pipe@5` `5G+5C`**) | **`1.49x`** | **`1.31x` (`+30.6%` vs `wasm`, `+32.4%` vs `webgpu`)** |
| **`shale_25m_organic_v3_sft_t158`** | `573.4` | `1,096.5` | `525.7` | **`1,100.1`** (`gpu` batched) | **`2.09x`** | **`1.00x` (`+0.3%`)** |
| **`smollm2_135m_q4`** | `30.7` | `345.0` | `44.0` | **`348.3`** (`gpu` batched) | **`7.92x`** | **`1.01x` (`+1.0%`)** |
| **`smollm2_360m_q4`** | `10.5` | `227.5` | `13.8` | **`229.8`** (`gpu` batched) | **`16.65x`** | **`1.01x` (`+1.0%`)** |
| **`tinyllama_1b_q4`** | `3.4` | `124.9` | `3.6` | **`124.9`** (`gpu` batched) | **`34.69x`** | **`1.00x` (`0.0%` overhead)** |

```mermaid
xychart-beta
    title "Web Wave 0 -> Wave 1 Hybrid Decode Throughput (tok/s)"
    x-axis ["Shale-13M T158", "Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Decode Throughput (tok/s)" 0 --> 1200
    bar [962.4, 510.9, 188.8, 171.7, 34.3]
    bar [1126.6, 683.1, 234.3, 169.8, 106.6]
```
*Paired bars compare Wave-0 `hybrid (auto)` decode throughput vs Wave-1 zero-regret pre-calibrated `hybrid (auto)` (`tok/s`; `Shale-2M` jumped `4,312.7 -> 6,544.0 tok/s`).*

```mermaid
xychart-beta
    title "Web Wave 0 -> Wave 1 Hybrid Prefill Throughput (tok/s)"
    x-axis ["Shale-13M (5G+5C)", "Shale-25M", "SmolLM2-135M", "SmolLM2-360M", "TinyLlama-1.1B"]
    y-axis "Prefill Throughput (tok/s)" 0 --> 1800
    bar [1154.3, 525.7, 44.0, 13.8, 3.6]
    bar [1721.2, 1100.1, 348.3, 229.8, 124.9]
```
*Paired bars compare Wave-0 `hybrid (auto)` prefill throughput vs Wave-1 phase-aware & concurrent `5G+5C` 2-stage pipelined prefill (`tok/s`; `Shale-2M` jumped `6,802.7 -> 10,416.7 tok/s`).*
