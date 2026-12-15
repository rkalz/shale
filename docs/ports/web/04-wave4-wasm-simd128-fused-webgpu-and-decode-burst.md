# Web Wave 4: Freestanding `WASM SIMD128` (`i8x16.swizzle` `T158` & `i32x4.dot_i16x8_s` `Q4_0`), Fused 7-Dispatch WebGPU WGSL, `subgroups` & Multi-Token Decode Burst

> **Wave 4** executes all three compute pillars from the Wave 3 roadmap: (1) zero-Emscripten freestanding **`WASM SIMD128` (`<wasm_simd128.h>`)** microkernels in [`src/backends/wasm/wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c) with graceful `-Werror` `WASM_SIMD=0` scalar fallback — lifting single-thread Apple M4 Pro WASM decode to **`9,325.6–10,017.7 tok/s`** (**`11,956.8 tok/s` `burst8`**) on `Shale-2M T158`, **`2,260.3–2,278.8 tok/s`** (**`2,355.1 tok/s` `burst8`**, **`+92.9%` / `1.94x`** vs scalar, **`2.28x`** vs Wave 3 Chrome) on `Shale-13M T158`, **`1,151.2–1,153.8 tok/s`** (**`1,215.6 tok/s` `burst8`**, **`+98.3%` / `1.99x`** vs scalar, **`2.59x`** vs Wave 3 Chrome — surpassing Wave 3 single-step `webgpu` `690.4` and `webnn-npu` `556.8` on 1 CPU thread) on `Shale-25M T158`, and **`121.7 tok/s`** (`SmolLM2-135M`), **`46.0 tok/s`** (`SmolLM2-360M`), and **`16.2 tok/s`** (`TinyLlama-1.1B`) on `Q4_0` (**`6.48x–6.58x` decode / `7.65x–8.04x` prefill** vs scalar, **`9.23–9.44 GB/s`** single-core streaming bandwidth, **`100%` `16/16` greedy token parity**); and (2) a **fused 7-dispatch-per-layer WebGPU WGSL pipeline** ([`kernels/webgpu_infer.wgsl`](../../../kernels/webgpu_infer.wgsl), [`src/backends/webgpu/webgpu_engine.ts`](../../../src/backends/webgpu/webgpu_engine.ts)) cutting per-layer dispatches **`13 -> 7` (`-46.2%`)**, eliminating 72% `Q4_0` lane idleness via coalesced `u32`/`vec4<f32>` loads, adding runtime-probed WGSL `subgroups` (`subgroupAdd`), 32-token single-submit batched prefill, 4-byte GPU-side `ARGMAX` (`forwardGreedy`), and multi-token `EMBED_STEP` GPU decode bursts (`forwardBurst`).

---

## 1. Engineering Changes Implemented

### 1.1 Freestanding `WASM SIMD128` Microkernels ([`src/backends/wasm/wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c), [`wasm_host.ts`](../../../src/backends/wasm/wasm_host.ts), [`wasm_worker.ts`](../../../src/backends/wasm/wasm_worker.ts))

All SIMD intrinsics are gated under `#if defined(__wasm_simd128__)` (`build_wasm.sh` defaults to `WASM_SIMD=1` -> `-msimd128`, producing a `93.0 KB` `shale.wasm`; `WASM_SIMD=0 ./scripts/web/build_wasm.sh` compiles the `30.7 KB` pure-scalar fallback with zero warnings under `-Wall -Wextra -Werror`).

- **16-Row `i8x16.swizzle` Full-16-Bit (`[-32767, +32767]`) Dual-Byte `INT16` LUT for `T158`**:
  - Pre-packs dense `T158` matrices (`wq`, `wk`, `wv`, `wo`, `w1`, plus `lm_head` when `<= 64 MiB`) once at `shale_load` / `shale_load_slice` into 16-row pair-nibble tiles (`t158_prepack_rows`: `4` trits/byte = two 2-trit indices `idx0 = t0 + 3*t1` in the low nibble and `idx1 = t2 + 3*t3` in the high nibble across `16` output rows simultaneously).
  - Quantizes each 20-column (`5`-quad) activation block to full signed 16-bit precision (`lim = 32767`, `int16_t` `lo`/`hi` byte tables of `9` valid pair sums `{±x0 ± x1}` padded to 16 bytes for `wasm_i8x16_swizzle`), reconstructing exact 16-bit pair sums via `(wasm_i16x8_shl(hi, 8) | wasm_u16x8_shr(wasm_u16x8_shl(lo, 8), 8))` and widening directly into **`i32x4` accumulators across 2 row-blocks (`32` output rows) per inner loop** (`t158_gemv_simd`).
  - Achieves **`max|Δlogit| = 1.95e-5..4.77e-5`** across all synthetic `T158` / `SubLN` / odd-dimension fixtures — passing `web_parity_cli.ts`'s strict `1e-4` FP32 scalar tolerance with `> 2x` margin.
- **Active-Row `ReLU^2` `W3` Zero-Skipping & SIMD `int8_t` Column-Major `W2^T`**:
  - Because `ReLU^2` zeros `~85–93%` of FFN hidden units, `W3` and `W2` omit 16-row `pk.qs` pre-packing (saving **`1.4 MiB` on `Shale-13M`** and **`3.4 MiB` on `Shale-25M`** vs full pre-packing).
  - `ffn_glu` scans `hb[0..ff-1]` with `wasm_f32x4_gt`, compacts active `hb[r] > 0` indices into 32-row L1d-blocked batches (`t158_w3_active_f32`), and evaluates **only non-zero `W3` rows** against exact `float[256]` 5-trit LUTs (`100%` dead-row skip, zero quantization drift on squared gates).
  - When FFN sparsity `>= 60%`, `W2` switches to pre-transposed `int8_t` column-major `w2t` (`[-1, 0, +1]`), expanding 16 int8 trits -> four `f32x4` vectors per load (`wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(wasm_i16x8_extend_low_i8x16(vb)))`) and FMA-accumulating only active columns (`W2` latency drops **`0.534 -> 0.169 ms/tok`, `3.16x`** on `Shale-25M`).
- **Zero-Copy 4-Row `Q4_0` `i32x4.dot_i16x8_s` Microkernel (`0` Extra Weight RAM)**:
  - Streams `.sil` Split-SoA `Q4_0` nibbles and IEEE FP16 scales directly in place (`0` pre-packed weight buffers — critical for keeping `TinyLlama-1.1B` at `829.6 MiB`).
  - Quantizes the input activation vector once per GEMV (`q4_quantize_x`, shared across `wq`/`wk`/`wv` and `w1`/`w3`) into deinterleaved 32-element blocks (`lo` elements `0..15` and `hi` elements `16..31` matching `gguf.c`'s split-half nibble layout) at 15-bit `int16_t` precision (`[-16384, +16384]`).
  - Unpacks `16` packed bytes (`32` 4-bit weights biased by `-8`) via `wasm_i16x8_extend_{low,high}_i8x16` and accumulates **4 output rows simultaneously** via `wasm_i32x4_dot_i16x8` (`i32x4.dot_i16x8_s`), multiplying `Q4_0` decode throughput **`6.48x–6.58x`** (`1.44 -> 9.44 GB/s` on `TinyLlama-1.1B`) with `max|Δlogit| = 6.34e-5..7.81e-5` on synthetic parity fixtures and `16/16` (`100%`) greedy token parity across `135M`, `360M`, and `1.1B`.
- **4-Row `f32x4` `FP32` GEMV, Vectorized Norms/Attention/Argmax, `B=4` Batched Prefill & Fast Greedy Exports**:
  - Vectorized `FP32` 4-row GEMV, `rmsnorm` (`wasm_f32x4` sum-of-squares + scale), `rope_qk` + `QKNorm`, causal GQA `attention` (`Q·K` dot product + `V` FMA across `head_dim`), `i32x4.bitmask` fast-skip `argmax`, and branchless IEEE-754 FP16->FP32 conversion (`fp16_to_f32`, eliminating subnormal/ldexp branches).
  - Added `B = 4` multi-token batched prefill (`gemm_batch` inside `shale_prefill` and `shale_layers_batch`), reusing weight streams across 4 prompt tokens per pass (`SmolLM2-135M` prefill `23.7 -> 181.2 tok/s`, **`7.65x`**; `TinyLlama-1.1B` prefill `2.6 -> 20.9 tok/s`, **`8.04x`**).
  - Exported `shale_forward_greedy`, `shale_forward_penalized`, and `shale_forward_burst` across `WasmEngine` and `WasmWorkerEngine` so greedy decode and `K`-step decode bursts skip copying `vocab * 4` logit bytes (`196 KB/tok` on `SmolLM2`'s `49,152` vocab) across WASM linear memory and Web Worker `postMessage`.

### 1.2 Fused 7-Dispatch WebGPU WGSL Pipeline, Coalesced `Q4_0`, `subgroups` & GPU Decode Burst ([`kernels/webgpu_infer.wgsl`](../../../kernels/webgpu_infer.wgsl), [`src/backends/webgpu/webgpu_engine.ts`](../../../src/backends/webgpu/webgpu_engine.ts))

- **`13 -> 7` Dispatches per Layer (`-46.2%`; `15 -> 9` with `SubLN`)**:
  1. **`GEMV_QKV_{FP32,Q4,T158}` (`3 -> 1` dispatch)**: Concatenates `[wq; wk; wv]` rows into a single stacked `[qDim + 2*kvDim, dModel]` GPU matrix at load time (`uploadStackedQkv`), routing rows `< qDim` to `q`, `< qDim + kvDim` to `k`, and the remainder to `v`.
  2. **`ROPE_QK_KV` (`2 -> 1` dispatch, `8` storage bindings)**: Fuses split-half `RoPE`, optional per-head `QKNorm`, `Value-Residual` (`V0` capture on layer 0 / `0.5*(V + V0)` blend on layers `>= 1`), and FP32 `kc`/`vc` cache writes into a single `[ceil((nHeads + nKvHeads + kvDim)/64), 1, 1]` dispatch — staying strictly within WebGPU's default `maxStorageBuffersPerShaderStage = 8` limit.
  3. **Residual-Accumulating `GEMV_*` (`accum = 1` on `Wo` & `W2`, `4 -> 2` dispatches)**: Fuses residual addition directly into `Wo` and `W2` (`y[row] += val`), eliminating standalone `ADD` dispatches and the temporary `b.o` activation buffer.
  4. **`GEMV_FFN_{FP32,Q4,T158}` (`3 -> 1` dispatch + GPU `ReLU^2` `W3` Zero-Skipping)**: Computes `gate = W1[row] · x`, synchronizes across the 64-lane workgroup, and **skips the entire `W3[row] · x` global-memory loop whenever `mode == 0` (`ReLU^2`) and `gate <= 0.0`** (preserving WGSL barrier uniformity because all `workgroupBarrier()` calls remain outside the `gate > 0.0` conditional), writing `ReLU^2(gate) * up` or `SiLU(gate) * up` in one pass.
- **Coalesced `u32` / `vec4<f32>` `Q4_0` & Magic-Multiply `T158` WGSL Kernels**:
  - Previously, `GEMV_Q4` looped `for (var blk = lane; blk < nb; blk += 64u)` with 1 thread per 32-element block (`16 B` strided byte reads). On `SmolLM2-135M` (`d = 576`, `nb = 18` blocks), **`46` of `64` lanes (`71.9%`) sat completely idle**!
  - Wave 4 switches `GEMV_Q4`, `GEMV_QKV_Q4`, and `GEMV_FFN_Q4` to coalesced 32-bit word loads (`nw = pcols / 8u`, `8` nibbles per lane per step -> `512` columns per 64-lane wave, **`100%` lane occupancy** at `d = 576` with `nw = 72`) and native `vec4<f32>` `dot(w0, x0) + dot(w1, x1)` accumulation.
  - Replaces `GEMV_T158`'s 5-iteration integer `/ 3u` & `% 3u` division loop with exact unrolled `(code * 171u) >> 9u` magic multiplies (`floor(c / 3)` for all `c in [0, 242]`).
- **Validated Runtime WGSL `subgroups` Specialization (`adaptSubgroups64`)**:
  - Requests WebGPU's `'subgroups'` feature when advertised by the adapter (`webgpu_device.ts`), probes both `GEMV_FP32` and `GEMV_FFN_T158` subgroup-adapted shaders inside `device.pushErrorScope('validation')`, and replaces 6-step shared-memory tree reductions with hardware `subgroupAdd(acc)` + 1 cross-subgroup reduction (`lane == 0u` writes `red[0]` so `gate` stays provably workgroup-uniform), falling back cleanly when unsupported.
- **Single-Submit Batched Prefill, 4-Byte GPU `ARGMAX` & Multi-Token `EMBED_STEP` Decode Burst**:
  - **`prefill()`**: Packs up to `32` prompt tokens into `pipeXIn` / `pipeDynIn` and submits all `32 * layerOps` dispatches inside **one `GPUCommandEncoder` + one `queue.submit`**, eliminating `N - 1` browser-to-GPU IPC submissions.
  - **`ARGMAX` (`forwardGreedy`)**: `256`-lane parallel reduction on GPU applying optional `30 * tanh(x / 30)` softcap and deduplicated `<= 64`-token repetition penalty (`repPenalty > 1.0`) with deterministic lowest-index tie-breaking — cutting per-token `mapAsync` readback from **`196,608 B` (`49,152 × 4 B` on `SmolLM2`) down to `4 B` (`49,152x` smaller)**.
  - **`EMBED_STEP` (`forwardBurst`)**: Lazily uploads `tokEmb` (`<= 32 MiB`, covering all `Shale-2M`/`13M`/`25M` models) to GPU storage and chains `K` (`<= 32`) full autoregressive decode steps (`ARGMAX[s-1] -> EMBED_STEP[s] -> Layers[0..L) -> LMH -> ARGMAX[s]`) inside **a single `CommandEncoder` and a single `4*K`-byte `mapAsync`**, wired through `HybridEngine` (`s = 0` WASM burst and `s = N` WebGPU burst), `web_parity.ts`, and `web_bench.ts` (`decodeBurstTokPerSec`).

---

## 2. Ablation & Precision Root-Cause: Why `20-Col` Full-16-Bit `i8x16.swizzle` Won

Designing a `wasm_i8x16_swizzle` (`pshufb`-equivalent) LUT kernel for `T158` required reconciling throughput against `web_parity_cli.ts`'s strict `1e-4` FP32 logit tolerance across deep `SubLN + QKNorm + Value-Residual` stacks:

| `T158` SIMD128 Quantization Design | `i16` Accumulator Safety | Synthetic `t158` `max\|Δlogit\|` | Synthetic `t158_subln` `max\|Δlogit\|` | `Shale-13M` / `25M` WASM RAM | `Shale-13M` / `25M` M4 Pro `tok/s` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`80-col` blocks, `lim = 768` (`i16x8` inner sum)** | `40 × 768 = 30,720 < 32,767` | `1.16e-3` | `3.95e-3` *(1 near-tie flip)* | `15.3` / `30.0 MiB` | `2,210` / `1,105` | Rejected (`> 1e-4` tol) |
| **`20-col` blocks, `lim = 3200` (`i16x8` inner sum)** | `10 × 3200 = 32,000 < 32,767` | `2.23e-4` | `4.63e-4` (`12/12` tokens) | `15.3` / `30.0 MiB` | `2,175.4` / `1,094.7` | Rejected (`> 1e-4` tol) |
| **`20-col` blocks, `lim = 16383` (half `i32` widen)** | Exact `i32x4` widen | `4.10e-5` | `1.13e-4` (`12/12` tokens) | `15.3` / `30.0 MiB` | `2,170` / `1,092` | Close (`t158_subln` `+0.13e-4` over `1e-4`) |
| **`20-col` blocks, `lim = 32767` (`i32x4` widen) + active-row FP32 `W3` (Shipped)** | Exact `i32x4` widen (`0` overflow) | **`1.95e-5`** | **`4.77e-5`** (**`12/12`**, `< 0.5 × tol`) | **`13.9` / `26.6 MiB`** | **`2,278.8` / `1,153.8`** | **Shipped (fastest, smallest & `2x` under `1e-4`)** |

**Key Hardware Insights**:
1. Reconstructing full signed 16-bit (`[-32767, +32767]`) pair sums from two `i8x16.swizzle` lookups (`lo` & `hi` bytes) and widening directly into `i32x4` accumulators removes the `32767 / N_pairs` dynamic-range cap that forces `i16`-accumulating kernels down to `9.5–11.6` effective bits.
2. Keeping `W3` un-prepacked and compacting active `ReLU^2` rows into 32-row L1d-blocked exact FP32 `256`-entry LUT batches simultaneously eliminated squared-gate quantization amplification, shrank `13M`/`25M` WASM heap by **`1.4–3.4 MiB`**, and **increased** end-to-end decode speed by **`+4.8%` to `+5.4%`** because skipping 85–93% of `W3` rows beats dense 16-row SIMD evaluation of dead rows.

---

## 3. Observed Wave 4 Benchmarks & Parity Verification

### 3.1 Apple M4 Pro `WASM SIMD128` vs. Scalar `WASM` (`WASM_SIMD=0`) & Wave 3 Baselines (`6`-Model Suite)

Measured directly on **Apple M4 Pro (`24 GB`, `Node v26.15.0`, freestanding `clang --target=wasm32 -O3 -msimd128`)** via `web_bench_cli.js --suite` (`prompt = 32, decode = 64, warmup = 8`, plus 3-repeat `m4pro-simd-v2` runs on `2M`/`13M`/`25M`) against native C99 `cpu_scalar` `.ref.json` reference logits:

| Model (`.sil` Split-SoA) | Stream / Tok | Wave 3 Chrome `wasm` | M4 Pro Scalar (`WASM_SIMD=0`) | **Wave 4 `WASM SIMD128`** (1-step / **`burst8`**) | **Wave 4 Prefill** (vs Scalar) | **SIMD Stream BW** | Speedup vs Scalar / Wave 3 Chrome | `--verify` Greedy Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shale_2m_8k_muon_best_t158`** | `0.37 MiB` | `4,761.9 tok/s` | `6,108.3` (`7,398.7` b8) | **`9,325.6`–`10,017.7`** / **`11,956.8 tok/s`** | **`12,372.8`–`12,822.2`** (`9,420.6`) | **`3.66–3.94 GB/s`** | **`1.64x`** / **`2.10x–2.51x`** | ✅ `16/16` (`3.5e-4`) |
| **`shale_13m_15k_best_t158`** | `2.57 MiB` | `998.8 tok/s` | `1,171.7` (`1,223.7` b8) | **`2,260.3`–`2,278.8`** / **`2,355.1 tok/s`** | **`2,390.6 tok/s`** (`1,456.7`) | **`6.09–6.14 GB/s`** | **`1.94x`** / **`2.28x–2.36x`** | ✅ `16/16` (`3.9e-4`) |
| **`shale_25m_organic_v3_sft_t158`** | `5.77 MiB` | `446.2 tok/s` | `580.4` (`616.1` b8) | **`1,151.2`–`1,153.8`** / **`1,215.6 tok/s`** | **`1,194.3 tok/s`** (`693.4`) | **`6.96–6.98 GB/s`** | **`1.99x`** / **`2.59x–2.72x`** | ✅ `16/16` (`2.2e-4`) |
| **`smollm2_135m_q4`** | `72.28 MiB` | `22.2 tok/s` | `18.5 tok/s` | **`121.7 tok/s`** (`p50 8.22 ms`) | **`181.2 tok/s`** (`23.7`, **`7.65x`**) | **`9.23 GB/s`** | **`6.58x`** / **`5.48x`** | ✅ `16/16` (`1.2e-2`) |
| **`smollm2_360m_q4`** | `194.30 MiB` | `8.3 tok/s` | `7.0 tok/s` | **`46.0 tok/s`** (`p50 21.82 ms`) | **`62.5 tok/s`** (`8.1`, **`7.72x`**) | **`9.36 GB/s`** | **`6.57x`** / **`5.54x`** | ✅ `16/16` (`2.1e-2`) |
| **`tinyllama_1b_q4`** | `555.27 MiB` | `2.9 tok/s` | `2.5 tok/s` | **`16.2 tok/s`** (`p50 62.03 ms`) | **`20.9 tok/s`** (`2.6`, **`8.04x`**) | **`9.44 GB/s`** | **`6.48x`** / **`5.59x`** | ✅ `16/16` (`5.3e-3`) |

```mermaid
xychart-beta
    title "Apple M4 Pro Freestanding WASM Decode Speedup: Scalar vs Wave 4 SIMD128 (tok/s)"
    x-axis ["Shale-13M T158", "Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Decode Throughput (tok/s)" 0 --> 2400
    bar [1171.7, 580.4, 18.5, 7.0, 2.5]
    bar [2260.3, 1151.2, 121.7, 46.0, 16.2]
```
*Bars (left to right per model): M4 Pro Scalar `WASM` (`WASM_SIMD=0`) and Wave 4 `WASM SIMD128` (`WASM_SIMD=1`).*

```mermaid
xychart-beta
    title "Single-Thread WASM Effective Weight-Streaming Bandwidth: Scalar vs SIMD128 (GB/s)"
    x-axis ["Shale-2M T158", "Shale-13M T158", "Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Effective Bandwidth (GB/s)" 0 --> 10
    bar [2.40, 3.16, 3.51, 1.41, 1.43, 1.44]
    bar [3.66, 6.09, 6.96, 9.23, 9.36, 9.44]
```
*Bars (left to right per model): M4 Pro Scalar `WASM` (`1.41–3.51 GB/s`) and Wave 4 `WASM SIMD128` (`3.66–9.44 GB/s`).*

### 3.2 Per-Kernel 10-Bucket `[DECODE-PROF]` Speedup Breakdown (Apple M4 Pro)

| Kernel Bucket | `Shale-25M T158` Scalar (`ms`) | `Shale-25M T158` SIMD128 (`ms`) | `T158` Speedup | `TinyLlama-1.1B Q4_0` Scalar (`ms`) | `TinyLlama-1.1B Q4_0` SIMD128 (`ms`) | `Q4_0` Speedup |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **`FFN` (`W1 + W3 + GLU`)** | `0.466` | **`0.306`** | **`1.52x`** | `200.208` | **`29.615`** | **`6.76x`** |
| **`W2` (Down-Proj / Sparse `W2^T`)** | `0.534` | **`0.169`** | **`3.16x`** | `99.133` | **`16.720`** | **`5.93x`** |
| **`Wqkv` (`Q/K/V` Projections)** | `0.176` | **`0.085`** | **`2.07x`** | `45.402` | **`6.481`** | **`7.01x`** |
| **`Wo` (Attention Out-Proj)** | `0.149` | **`0.070`** | **`2.13x`** | `36.201` | **`5.198`** | **`6.96x`** |
| **`LMH` (`lm_head`)** | `0.082` | **`0.043`** | **`1.91x`** | `25.649` | **`3.773`** | **`6.80x`** |
| **`Attn` (Causal GQA)** | `0.070` | **`0.044`** | **`1.59x`** | `0.249` | **`0.117`** | **`2.13x`** |
| **`RMS` (`RMSNorm`)** | `0.011` | **`0.002`** | **`5.50x`** | `0.086` | **`0.023`** | **`3.74x`** |
| **`RoPE` (`RoPE + QKNorm`)** | `0.003` | **`0.001`** | **`3.00x`** | `0.036` | **`0.019`** | **`1.89x`** |
| **`Arg` (`Softcap + Argmax`)** | `0.002` | **`0.001`** | **`2.00x`** | `0.016` | **`0.006`** | **`2.67x`** |
| **Total Profiled (`ms/tok`)** | `1.493` | **`0.721`** | **`2.07x`** | `406.981` | **`61.951`** | **`6.57x`** |

### 3.3 Synthetic Engine Parity (`tol = 1e-4`) & `81/81` Tokenizer Parity (`make web-ci`)

| Verification Gate | Configurations Tested | Observed Max `\|Δlogit\|` | Greedy Token Match | Status |
| :--- | :--- | :---: | :---: | :---: |
| **`web_parity_cli.ts` (`WASM SIMD128`)** | `fp32`, `q4`, `t158`, `t158_subln`, `q4_silu`, `t158_odd` + `forwardGreedy` + `forwardBurst` | `3.28e-7` (`FP32`), `1.95e-5..4.77e-5` (`T158`), `6.34e-5..7.81e-5` (`Q4_0`) — **all `< 1e-4`** | **`72/72` (`6 × 12`, `100%`)** | ✅ `PASS` |
| **`web_tokenizer_cli.ts` (`shale_bpe.wasm`)** | `9` edge-case Unicode/code/whitespace strings × `9` `.silbpe` tokenizers (`BPE1`, `GPT-2`, `SPM`) | `0` token diffs (byte-exact vs native C `bpe.c`) | **`81/81` (`100%`)** | ✅ `PASS` |
| **Native Portable C99 (`make PORTABLE=1 WERROR=1`)** | `shale_portable --self-test` & `gen_reference.c` | `0` compiler warnings, all self-tests pass | **`100%`** | ✅ `PASS` |
| **Static Pages Bundle (`make web-pages`)** | `build/web/pages` (`shale.wasm` `93 KB`, `shale_bpe.wasm` `18.6 KB`, `webgpu_infer.wgsl`, 6 release `.sil` + `.silbpe` + `.ref.json`) | `70 MiB` total, all files `< 14 MiB` (`< 95 MiB` limit) | **`100%`** | ✅ `PASS` |

> **Refreshing Full Browser WebGPU / Hybrid / WebNN Tables (`make web-bench-suite`)**: In an un-sandboxed terminal session on macOS (where GUI browser spawning `/Applications/Google Chrome.app` is permitted), run `make web-test-browsers && make web-bench-suite` to measure the fused 7-dispatch WebGPU + `subgroups` + `forwardBurst` + SIMD128 `HybridEngine` numbers directly on Apple Metal-3 alongside the automated GitHub Actions `linux-web`, `macos-arm64`, and `windows-web` headless browser CI jobs.
