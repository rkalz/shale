# Web Wave 5: Zero-Copy `SharedArrayBuffer` Multi-Worker `WASM SIMD128` Thread Pool (`69.96 GB/s`, `120.2 tok/s` `TinyLlama-1.1B`, `563.9 tok/s` `SmolLM2-135M`)

> **Wave 5** adds a freestanding, zero-weight-duplication **`SharedArrayBuffer` Multi-Worker `WASM SIMD128` Thread Pool** ([`src/backends/wasm/wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c), [`wasm_pool.ts`](../../../src/backends/wasm/wasm_pool.ts), [`wasm_pool_worker.ts`](../../../src/backends/wasm/wasm_pool_worker.ts)) compiled directly via `clang --target=wasm32 -msimd128 -matomics -mmutable-globals` (`build/web/shale_mt.wasm`, `111.2 KB`) alongside the universal unshared `shale.wasm` (`96.6 KB`) fallback. Across **Apple M4 Pro (`10P + 4E` cores)**, pure CPU WebAssembly now reaches **`119.6–120.2 tok/s` decode / `140.5 tok/s` prefill at `69.96 GB/s`** on `TinyLlama-1.1B Q4_0` (**`7.51x`** over Wave 4 1-thread SIMD128, **`48.08x`** over scalar WASM, **`+1.5%` RAM overhead** — surpassing Wave 3 `WebGPU` `107.0 tok/s` and `WebNN` `39.5 tok/s` on pure CPU WASM), **`265.2–269.4 tok/s`** (`54.90 GB/s`, **`5.89x`** vs 1T, **`38.49x`** vs scalar) on `SmolLM2-360M Q4_0`, **`544.9–563.9 tok/s`** (`42.73 GB/s`, **`4.61x`** vs 1T, **`30.48x`** vs scalar) on `SmolLM2-135M Q4_0`, **`2,037.6–2,067.6 tok/s`** (**`2,232.3 tok/s` `burst8`**, `12.51 GB/s`) on `Shale-25M T158`, and **`3,095.8–3,478.0 tok/s`** (**`3,521.7 tok/s` `burst8`**, **`3,616.3 tok/s`** prefill) on `Shale-13M T158` — with **`0.00e+0` bit-for-bit identical logits** vs. 1-thread SIMD128 (`12/12` `web_parity_cli.ts` `< 1e-4` and `16/16` greedy parity across all 6 pretrained models).

---

## 1. Engineering Changes Implemented

### 1.1 Dual Freestanding Build (`shale.wasm` + `shale_mt.wasm`) & Disjoint Worker Stacks ([`scripts/web/build_wasm.sh`](../../../scripts/web/build_wasm.sh), [`wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c))

- **Zero-Breakage Dual-Module Strategy**:
  - `build/web/shale.wasm` (`96.6 KB` SIMD128 / `30.7 KB` `WASM_SIMD=0`): Standard exported linear memory with zero `-matomics` instructions, guaranteeing universal execution even on non-`Cross-Origin-Isolated` origins (`http://<LAN-IP>`, sandboxes, or browsers with `SharedArrayBuffer` disabled).
  - `build/web/shale_mt.wasm` (`111.2 KB` SIMD128 / `36.8 KB` `WASM_SIMD=0`): Built with `-matomics -mmutable-globals -Wl,--import-memory,--shared-memory,--initial-memory=1048576,--max-memory=2147483648,-z,stack-size=65536,--export=__stack_pointer`, bundled automatically by `stage_pages.sh` and built across Linux, macOS, and Windows CI.
- **Zero Weight Duplication & Disjoint Per-Worker `__stack_pointer` Isolation**:
  - All `T` workers instantiate `shale_mt.wasm` over **one shared `WebAssembly.Memory({ initial, maximum, shared: true })`** sized tightly to the model's `.sil` weights + KV cache + packed `T158` tiles (`TinyLlama-1.1B` 10-thread total WASM heap is **`842.1 MiB` vs `829.6 MiB` single-threaded — only `+12.5 MiB` / `+1.5%` total overhead for 9 helper workers**).
  - Because every WASM instance defaults its mutable global `$__stack_pointer` to `65536`, `shale_pool_init(n_threads, out_stack_tops)` bump-allocates `T - 1` disjoint 16-byte-aligned `64 KiB` C stacks before `shale_heap_mark()`, and each helper worker sets `(inst.exports.__stack_pointer as WebAssembly.Global).value = stackTop` prior to entering `shale_worker_loop(tid)`.

### 1.2 Lock-Free 128-Byte Cache-Line-Aligned Work-Stealing Pool (`PoolState` in [`wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c))

- **Dynamic Atomic Work-Stealing (`128 B` Apple M-Series Cache-Line Alignment)**:
  - Rather than partitioning rows statically (`rows / T`), workers claim fine-grained `32`-row (`128 B` of `float` output — matching Apple Silicon's `128 B` L1/L2 coherency line so two cores never write to the same cache line) or `64`-row (`256 B`, sparse `W2^T`) tiles via `__atomic_fetch_add(&g_pool.next_unit, 1, __ATOMIC_RELAXED)` on a dedicated 64B-padded cache line.
  - Because every tile computes the exact same column accumulation order (`0 .. cols-1`) as 1-thread `WASM SIMD128`, multi-worker outputs are **bit-for-bit deterministic (`0.00e+0` difference across `1T..12T`)** regardless of dynamic thread scheduling.
- **7 Parallelized Operator Families (`4` Barriers/Layer on `SwiGLU` `Q4_0`)**:
  1. **`POOL_JOB_QKV` (`3 -> 1` Barrier)**: Pre-quantizes `xb` once on Thread 0 and dispatches all `ceil(qDim/32) + 2*ceil(kvDim/32)` tiles of `[wq, wk, wv]` inside a single barrier.
  2. **`POOL_JOB_ATTN`**: Parallelizes causal GQA heads (`h = 0 .. n_heads - 1`) across workers for `pos >= 32, n_heads >= 4` using per-head disjoint `g_att` and `xb2` slices.
  3. **`POOL_JOB_GEMV`**: Parallelizes `Wo`, dense `W2`, `ReLU^2` `W1`, and `lm_head` (`4,096 .. 49,152` vocabulary rows) across `T158` 16-row swizzle pairs (`2` row-blocks = `32` rows/unit), `Q4_0` 4-row `i32x4.dot_i16x8_s` tiles (`8 × 4 = 32` rows/unit), unpacked `T158` LUT blocks, and `FP32` 4-row SIMD tiles.
  4. **`POOL_JOB_FFN_SWIGLU` (`3 -> 1` Barrier)**: Pre-quantizes `xb` once and dispatches `32`-row chunks computing `W1[r0..r1)`, `W3[r0..r1)`, and in-cache `SiLU(g) * up` inside a single barrier — reducing `SmolLM2` / `TinyLlama` to **just `4` barriers per transformer layer** (`89` barriers/token on 22-layer `1.1B`).
  5. **`POOL_JOB_W3_SPARSE_T158`**: Compacts active `ReLU^2` `hb[r] > 0` indices into `g_nz_idx[0..na-1]` and dispatches `32`-active-row exact FP32 T-MAC batches across workers.
  6. **`POOL_JOB_W2_SPARSE_COL`**: Parallelizes `int8_t` column-major sparse `W2^T` accumulation across `64`-row (`256 B`) output blocks.
  7. **`POOL_JOB_GEMM_BATCH`**: Pre-quantizes `cnt <= 4` prompt tokens and parallelizes `B = 4` batched prefill (`shale_prefill` & `shale_layers_batch`) across `32`-row output blocks.

### 1.3 Cross-Platform Browser + Node Pool Host & Per-Thread Task Manager Telemetry ([`wasm_pool.ts`](../../../src/backends/wasm/wasm_pool.ts), [`wasm_worker_host.ts`](../../../src/backends/wasm/wasm_worker_host.ts), [`web_app.ts`](../../../src/ui/web/web_app.ts))

- **Top-Level Browser Web Workers + Node `worker_threads`**:
  - In browsers (`WasmWorkerEngine`), the main UI thread spawns `Worker 0` (off-main-thread coordinator) plus `T - 1` top-level `wasm_pool_worker.js` helpers (avoiding nested-Worker WebKit restrictions). Main-to-coordinator communication remains `1` `postMessage` per token/burst/prefill (`0` `postMessage` traffic to helpers during inference) while keeping the UI at `60 FPS`.
  - In Node.js (`WasmEngine`), `spawnPoolHelpers` dynamically imports `node:worker_threads` (zero static `node:*` imports in browser ES modules) and calls `worker.unref()` plus `shale_pool_shutdown()` + `worker.terminate()` on `destroy()`.
- **Authentic Per-Core Task Manager Utilization (`Thread 1 .. Thread T`)**:
  - Each worker records claimed tiles in 64B-strided `g_pool.worker_units[tid * 16]`; `web_registry.ts` publishes `wasm.pool_threads` and `wasm.thread_shares`, driving real measured per-worker utilization across `Thread 1 .. Thread T` in the Web Task Manager UI.

---

## 2. Hardware Microarchitecture Analysis (Apple M4 Pro `10P + 4E`)

### 2.1 The XNU `ulock_wake` Inter-Token Futex Trap vs. `131K`-Spin Grace Window

In our first multi-worker prototype, `pool_leave()` cleared `g_pool.active = 0` at the end of every `shale_forward` call and helpers immediately called `__builtin_wasm_memory_atomic_wait32` (`spin_limit = 0` when `active == 0`). During token-by-token streaming (`await eng.forwardGreedy(...)`), the `~5–20 µs` JS await gap between consecutive tokens caused all `T - 1` helpers to enter the macOS XNU kernel (`ulock_wait`) after every token and forced `T - 1` kernel `ulock_wake` syscalls (`~20–40 µs` each) on the very next token — collapsing `Shale-13M` `4T` to `1,180.2 tok/s` and `SmolLM2-135M` `8T` to `187.8 tok/s` (whereas `burst8` on `Shale-2M` jumped to `13,219.3 tok/s` because `active` stayed `1` across 8 tokens!).

Adding an **inter-token grace spin (`131,072` iterations `~55 µs` when `n_threads <= hwConcurrency`, `0` spins when oversubscribed `n_threads > hwConcurrency` on 2-vCPU CI VMs)** kept all worker threads in L2 user-space across consecutive streaming tokens while dropping cleanly to `0.0%` CPU `55 µs` after generation ends:

| Model & Thread Count | Immediate Inter-Token Futex (`0` grace spin) | **`131K`-Cycle Grace Spin (Shipped)** | Futex-Elimination Gain |
| :--- | :---: | :---: | :---: |
| **`Shale-13M T158` (`4T`)** | `1,180.2 tok/s` (`p50 0.84 ms`) | **`3,478.0 tok/s`** (`p50 0.27 ms`) | **`2.95x` faster** |
| **`Shale-25M T158` (`6T`)** | `541.8 tok/s` (`p50 1.84 ms`) | **`2,067.6 tok/s`** (`p50 0.47 ms`, `2,228.6` `burst8`) | **`3.82x` faster** |
| **`SmolLM2-135M Q4_0` (`8T`)** | `187.8 tok/s` (`14.23 GB/s`) | **`525.1 tok/s`** (`39.80 GB/s`; **`563.9`** @ `10T`) | **`2.80x` faster** |
| **`SmolLM2-360M Q4_0` (`8T`)** | `124.5 tok/s` (`25.37 GB/s`) | **`239.4 tok/s`** (`48.77 GB/s`; **`269.4`** @ `10T`) | **`1.92x` faster** |
| **`TinyLlama-1.1B Q4_0` (`10T`)** | `78.0 tok/s` (`45.44 GB/s`) | **`120.2 tok/s`** (`69.96 GB/s`, `p50 8.47 ms`) | **`1.54x` faster** |

### 2.2 Full `1T .. 12T` Scaling Matrix & The `10P + 4E` Efficiency-Core Cliff

Sweeping `1, 2, 4, 6, 8, 10, 12` threads across all 6 models on the 14-core (`10` Performance + `4` Efficiency) Apple M4 Pro revealed the exact cache-vs-bandwidth and P-core-vs-E-core boundaries:

| Model (`.sil` Split-SoA) | `1T` `tok/s` | `2T` `tok/s` | `4T` `tok/s` | `6T` `tok/s` | `8T` `tok/s` | `10T` (`10` P-Cores) | `12T` (`10P + 2E` Spill) | `auto` Default Selected |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`shale_2m_8k_muon_best_t158`** | **`9,488.2`** *(b8 `12,167`)* | `7,727.4` *(b8 **`13,594`**)* | `7,803.3` | `7,802.0` | `6,878.9` | `5,056.0` | `2,716.0` | **`1T` (`9,046–9,488 tok/s`)** |
| **`shale_13m_15k_best_t158`** | `2,226.1` | `3,079.0` | **`3,478.0`** | `3,233.9` *(pre `3,485`)* | `3,054.0` *(b8 **`3,522`**, pre **`3,616`**)* | `2,807.4` | `542.4` | **`4T` (`3,096–3,478 tok/s`)** |
| **`shale_25m_organic_v3_sft_t158`** | `1,157.5` | `1,690.3` | `1,990.6` | **`2,067.6`** *(b8 **`2,229`**)* | `2,017.3` *(pre **`2,081`**)* | `1,768.4` | `970.6` | **`6T` (`2,038–2,068 tok/s`)** |
| **`smollm2_135m_q4`** | `122.3` | `207.5` | `336.1` | `454.7` | `525.1` | **`563.9`** *(pre **`663.9`**, `42.73 GB/s`)* | `476.6` | **`10T` (`544.9–563.9 tok/s`)** |
| **`smollm2_360m_q4`** | `45.7` | `79.2` | `139.7` | `194.4` | `239.4` | **`269.4`** *(pre **`311.9`**, `54.90 GB/s`)* | `235.0` | **`10T` (`265.2–269.4 tok/s`)** |
| **`tinyllama_1b_q4`** | `16.0` | `29.5` | `55.5` | `79.3` | `103.1` | **`120.2`** *(pre **`138.9`**, **`69.96 GB/s`**)* | `116.6` | **`10T` (`119.6–120.2 tok/s`)** |

**Why `12T` Drops Sharply**: Once `T > 10` on M4 Pro, macOS schedules workers `10..11` onto **Efficiency (E) cores**. Even with atomic work-stealing, an E-core claiming one of the final `32`-row tiles at the tail of a barrier adds `~15–25 µs` of barrier tail latency across `60–150` barriers/token. Setting `chooseWasmThreads` to `Math.min(10, Math.floor(hc * 0.75))` (`10` on `14`-thread M4 Pro, `6` on `8`-thread M1/M2/M3) saturates 100% of Performance cores without touching Efficiency cores.

```mermaid
xychart-beta
    title "Apple M4 Pro WASM Progression: Scalar vs 1T SIMD128 vs Wave 5 Multi-Worker SAB (tok/s)"
    x-axis ["SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Decode Throughput (tok/s)" 0 --> 600
    bar [18.5, 7.0, 2.5]
    bar [122.3, 45.7, 16.0]
    bar [563.9, 269.4, 120.2]
```
*Bars (left to right per model): M4 Pro Scalar `WASM` (`WASM_SIMD=0`), Wave 4 `1T WASM SIMD128`, and Wave 5 `10T SharedArrayBuffer WASM SIMD128`.*

```mermaid
xychart-beta
    title "TinyLlama-1.1B Q4_0 Pure WebAssembly Thread Scaling on Apple M4 Pro (1T to 12T)"
    x-axis ["1T", "2T", "4T", "6T", "8T", "10T (All P-Cores)", "12T (E-Core Spill)"]
    y-axis "Decode Throughput (tok/s) & Bandwidth (GB/s)" 0 --> 130
    bar [16.0, 29.5, 55.5, 79.3, 103.1, 120.2, 116.6]
    line [9.32, 17.16, 32.33, 46.18, 60.05, 69.96, 67.88]
```
*Bars: `TinyLlama-1.1B` decode `tok/s`; Line: effective weight-streaming bandwidth (`GB/s`), peaking at **`120.2 tok/s` / `69.96 GB/s`** on `10` P-cores.*

---

## 3. Per-Kernel `10`-Bucket `[DECODE-PROF]` Breakdown (`1T` -> `10T SAB`) & Parity

### 3.1 `TinyLlama-1.1B Q4_0` Kernel Speedup (`Scalar` -> `1T SIMD128` -> `10T SAB SIMD128`)

| Kernel Bucket | Scalar `1T` (`ms`) | Wave 4 `1T SIMD128` (`ms`) | **Wave 5 `10T SAB` (`ms`)** | `10T` vs `1T SIMD128` | `10T` vs Scalar |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **`FFN` (Fused `W1 + W3 + SiLU`)** | `200.208` | `29.615` | **`3.847`** | **`7.70x`** | **`52.04x`** |
| **`W2` (Down-Projection)** | `99.133` | `16.720` | **`2.129`** | **`7.85x`** | **`46.56x`** |
| **`Wqkv` (Fused `Q/K/V` Barrier)** | `45.402` | `6.481` | **`0.907`** | **`7.15x`** | **`50.06x`** |
| **`Wo` (Attention Output)** | `36.201` | `5.198` | **`0.759`** | **`6.85x`** | **`47.70x`** |
| **`LMH` (`32,000 × 2,048` `lm_head`)** | `25.649` | `3.773` | **`0.450`** | **`8.38x`** | **`57.00x`** |
| **`Attn` (Multi-Head GQA)** | `0.249` | `0.117` | **`0.132`** | `0.89x` | **`1.89x`** |
| **`RMS` + `RoPE` + `Arg` + `Emb`** | `0.139` | `0.049` | **`0.048`** | `1.02x` | **`2.90x`** |
| **Total Profiled (`ms/tok`)** | `406.981` | `61.951` | **`8.272`** | **`7.49x`** | **`49.20x`** |

### 3.2 Bit-Exact `1T` vs `4T` `SharedArrayBuffer` Determinism (`web_parity_cli.ts`, `tol = 1e-4`)

| Synthetic Fixture | `1T` `max\|Δlogit\|` (vs C99 Scalar) | `4T SAB` `max\|Δlogit\|` (vs C99 Scalar) | `\|4T - 1T\|` Drift | Greedy Match |
| :--- | :---: | :---: | :---: | :---: |
| **`fp32`** | `3.28e-7` (`prefill 2.68e-7`) | **`3.28e-7`** (`prefill 2.68e-7`) | **`0.00e+0` (Bit-Exact)** | ✅ `12/12` |
| **`q4`** | `6.34e-5` (`prefill 5.49e-5`) | **`6.34e-5`** (`prefill 5.49e-5`) | **`0.00e+0` (Bit-Exact)** | ✅ `12/12` |
| **`t158`** | `1.95e-5` (`prefill 1.52e-5`) | **`1.95e-5`** (`prefill 1.52e-5`) | **`0.00e+0` (Bit-Exact)** | ✅ `12/12` |
| **`t158_subln`** | `4.77e-5` (`prefill 3.68e-5`) | **`4.77e-5`** (`prefill 3.68e-5`) | **`0.00e+0` (Bit-Exact)** | ✅ `12/12` |
| **`q4_silu`** | `7.81e-5` (`prefill 5.00e-5`) | **`7.81e-5`** (`prefill 5.00e-5`) | **`0.00e+0` (Bit-Exact)** | ✅ `12/12` |
| **`t158_odd`** | `2.73e-5` (`prefill 2.08e-5`) | **`2.73e-5`** (`prefill 2.08e-5`) | **`0.00e+0` (Bit-Exact)** | ✅ `12/12` |
