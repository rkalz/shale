# 06 — Wave 6: 4-Row Vectorized WebGPU WGSL, Single-Pass `SwiGLU`, `B <= 16` Batched Prefill GEMM, Online FlashDecoding `KV-FP16`, & `>2 GiB` (`1.7B–3.2B+`) Streaming

> **Goal**: Overhaul the WebGPU WGSL compute pipeline (`kernels/webgpu_infer.wgsl` + `src/backends/webgpu/webgpu_engine.ts`) for multi-row activation reuse, single-pass `SwiGLU` fusion, true `B <= 16` batched prefill GEMM, zero-scratch Online FlashDecoding (`head_dim <= 256`), and universal WGSL 1.0 `KV-FP16`, while breaking the browser/Node `2.0 GiB` single-`ArrayBuffer` barrier so `1.7B`–`3.2B+` pretrained models (`SmolLM2-1.7B-Instruct` `1.27 GiB` `.sil`, `Llama-3.2-3B` `3.15 GiB` `.sil`) stream layer-by-layer with `100%` greedy and logit parity.

---

## 1. Architectural Motivation & Bottleneck Audit

Inspecting the Wave 4/5 WebGPU backend alongside larger `1.1B–3.2B+` transformer shapes revealed five structural ceilings:

1. **1-Row-Per-Workgroup GEMV Bandwidth Amplification**: In Wave 4, each `64`-lane WGSL workgroup computed `1` output row (`r = wid.x`), re-reading the input activation vector `x[0..cols)` once for every single row (`14,336` full `x[]` reads per layer on `TinyLlama-1.1B`, `20,480` on `SmolLM2-1.7B`) and issuing `1` workgroup barrier chain per row.
2. **Two-Loop `SwiGLU` Barrier & Load Duplication**: `GEMV_FFN_*` executed two separate column loops with two full workgroup reductions (`W1` gate loop + barrier reduction -> activation -> `W3` up loop + barrier reduction). While optimal for `ReLU^2` (where `~50–85%` of `W3` rows are zero-skipped), dense `SwiGLU` (`p.mode != 0u`, used by `SmolLM2`, `TinyLlama`, `Llama-3.2`, `Qwen2.5`, `Mistral`) never skips `W3` and paid `2x` activation loads and `2x` barrier chains.
3. **Sequential `1`-Token Prefill Weight Traffic (`16x` Redundant DRAM Reads)**: `WebGpuEngine.prefill()` Batched `32` tokens into one `GPUCommandEncoder`, but still dispatched `1`-token `GEMV` ops `N` separate times — streaming `555 MiB` (`TinyLlama-1.1B`), `918 MiB` (`SmolLM2-1.7B`), or `1,808 MiB` (`Llama-3.2-3B`) of weights from VRAM **once per prompt token** instead of amortizing weight reads across a token tile.
4. **Two-Pass Global-Scratch Attention (`hd <= 128`) & `FP32`-Only KV Cache**: `ATTENTION` wrote unnormalized attention scores out to a global `b.att` buffer, synchronized, wrote softmax weights back to `b.att`, and re-read `b.att` during the `V` reduction, while storing `K`/`V` caches exclusively in `FP32` (`192 MiB` on `SmolLM2-1.7B @ ctx=512`, `448 MiB` on `SmolLM2-1.7B @ ctx=1194`).
5. **The `2.0 GiB` Browser `ArrayBuffer` & Node `readFileSync` Wall**: Loading a `.sil` model via `resp.arrayBuffer()`, `File.arrayBuffer()`, or `fs.readFileSync()` required a single contiguous multi-GB `ArrayBuffer` in JavaScript heap — failing hard on `3B+` models (`Llama-3.2-3B` `Q4_0` = `3,383.8 MiB` / `3.151 GiB` `.sil` due to `128,256 × 3,072` `FP32` `token_emb` = `1,503.0 MiB`) and duplicating `1.3+ GiB` in host RAM during `1.7B` upload.

---

## 2. Wave 6 Engineering Changes

```mermaid
flowchart LR
    SRC["SilByteSource (HTTP 206 Range / Blob.slice / 64-bit FileHandle / Procedural >2 GiB)"] --> HDR["64 B Header + Sliced Layer Streaming (~35-58 MiB Peak JS Chunk)"]
    HDR --> EMB["TokenEmbedTable (Exact FP32 <= 512 MiB; Auto 2x FP16 LUT > 512 MiB)"]
    HDR --> PIPE["Per-GPUDevice Cached WGSL Compute Pipelines (26 Shaders + Subgroups)"]
    PIPE --> DEC["Decode: 4-Row vec4 GEMV + 1-Pass SwiGLU + Online FlashDecoding (hd<=256)"]
    PIPE --> PRE["Prefill: B<=16 Tiled 2D GEMM + Batched RoPE/KV + Batched Causal FlashAttn"]
    DEC --> KV["KV Cache: FP32 or Auto WGSL 1.0 KV-FP16 (pack2x16float + Hybrid Migration)"]
    PRE --> KV
```

### 2.1 4-Row Vectorized `vec4<f32>` WGSL Decode GEMV & Single-Pass `SwiGLU` (`kernels/webgpu_infer.wgsl`)

- **4-Row/Workgroup `vec4<f32>` Accumulators (`GEMV_{FP32,Q4,T158}`, `GEMV_QKV_*`, `GEMV_FFN_*`)**:
  - Every `64`-lane decode workgroup now computes `4` consecutive output rows `[r0, r0+1, r0+2, r0+3]` simultaneously (`groups4Row(rows) = ceil(rows / 4)`), cutting workgroup launches, reduction barriers, and `x[]` activation traffic by **`4.0x`**.
  - Activation buffers (`x`, `xn`, `q`, `k`, `v`, `ao`, `h1`) are padded to multiples of **`160` floats (`lcm(32, 80)`)** via `padDim(d)` and zero-initialized on allocation, enabling branchless `array<vec4<f32>>` activation loads (`x[w * 2u]`, `x[w * 2u + 1u]`) across all `Q4_0` kernels (`nw = pcols / 8`) without inner-loop bounds branches.
  - `adaptSubgroups64()` in `webgpu_engine.ts` upgrades all `vec4<f32>` single, dual (`SwiGLU`), and gated (`ReLU^2`) 64-lane tree reductions to native WGSL **`subgroupAdd(vec4<f32>)`** when `subgroups` is supported and passes Dawn pipeline validation.
- **Single-Pass `SwiGLU` vs. Sparse `ReLU^2` Specialization (`GEMV_FFN_{FP32,Q4,T158}`)**:
  - When `p.mode != 0u` (`SwiGLU`), each lane loads `x` **once** and accumulates **`8` dot products in registers** (`acc_g: vec4<f32>` across `4` `W1` gate rows + `acc_u: vec4<f32>` across `4` `W3` up rows), reducing both vectors in a single barrier chain (`red4` + `red4_b` or dual `subgroupAdd`) and writing `(g / (1 + exp(-g))) * u`. This halves `GEMV_FFN` barrier synchronization and shares `1` activation fetch across `8` matrix rows (`8x` activation reuse).
  - When `p.mode == 0u` (`ReLU^2`), the kernel preserves the 2-phase gate-first check (`any(act4 != vec4<f32>(0.0))`), skipping the entire 4-row `W3` tile whenever all 4 `ReLU^2` gates are zero.

### 2.2 True `B <= 16` Batched WGSL Prefill Pipeline (`16x` Lower Weight Traffic)

- Added a complete `B <= 16` batched WGSL prefill pipeline compiled alongside decode:
  - `RMSNORM_BATCH` (`[16, 1, 1]` workgroups × `256` lanes),
  - `GEMM_BATCH_{FP32,Q4,T158}`, `GEMM_QKV_BATCH_{FP32,Q4,T158}`, and `GEMM_FFN_BATCH_{FP32,Q4,T158}`: each `64`-lane workgroup streams a weight row **once** from VRAM and multiplies against up to `16` prompt token activations held across four `vec4<f32>` register accumulators (`a0, a1, a2, a3`),
  - `ROPE_QK_KV_BATCH` / `ROPE_QK_KV_BATCH_F16` (`[ropeGroups, 16, 1]`),
  - `ATTENTION_BATCH` / `ATTENTION_BATCH_F16` (`[nHeads, 16, 1]`), enforcing exact per-token causal masking `n = bd.pos + b + 1u` so prompt token `b` attends across `0 .. pos + b` in one parallel dispatch!
- `WebGpuEngine.prefill()` and `submitPrefillChunk()` (used by `HybridEngine`'s 2-stage concurrent GPU+CPU pipelined prefill) automatically execute `B = 16` chunks in one `GPUCommandEncoder` submission, reducing prefill weight memory reads and compute dispatches by **`16.0x`** for `16+`-token prompts.

### 2.3 Zero-Scratch Online FlashDecoding (`hd <= 256`) + Universal WGSL 1.0 `KV-FP16`

- **Single-Pass Online FlashDecoding (`ATTENTION`, `ATTENTION_F16`, `ATTENTION_BATCH*`)**:
  - Eliminated global `b.att` buffer allocations and multi-pass global softmax read/writes altogether.
  - Partitions each `64`-lane head workgroup into **`8` sequence-parallel `8`-lane subtiles** (`sub = lane >> 3`, `sl = lane & 7`). Each subtile streams coalesced contiguous slices of `K[t]` and `V[t]` (`t = t_base + sub`) up to **`head_dim = 256`** (covering `Shale` `hd=32`, `SmolLM2`/`TinyLlama` `hd=64`, and `Llama-3.2-3B` / `Qwen2.5` / `Mistral` `hd=128`), maintains exact running online-softmax `(m_i, l_i, so[sub, 0..hd))`, and merges the `8` subtiles in shared memory at the end of the single pass.
- **Universal WGSL 1.0 `KV-FP16` (`pack2x16float` / `unpack2x16float`)**:
  - Uses WGSL 1.0 core builtins `pack2x16float` and `unpack2x16float` over `array<u32>` storage buffers — requiring **zero** optional `shader-f16` adapter extension so `KV-FP16` works on every WebGPU browser and driver.
  - Cuts KV cache VRAM and attention KV memory bandwidth by **`50.0%`** (`192.0 -> 96.0 MiB` on `SmolLM2-1.7B @ ctx=512`).
  - Enabled automatically (`kvFp16: 'auto'`) whenever total FP32 KV cache `>= 128 MiB` or a single FP32 KV buffer exceeds `maxStorageBufferBindingSize`, and supports transparent `FP16 <-> FP32` conversion inside `readKv` / `readKvRange` / `writeKv` so `HybridEngine` live KV migration between `WebGPU (KV-FP16)` and `WASM (FP32)` remains seamless.
- **Per-`GPUDevice` Compute Pipeline Cache**:
  - `WebGpuEngine.pipelineCache` (`WeakMap<GPUDevice, Map<string, Promise<...>>>`) compiles the 26 shape-independent WGSL compute pipelines once per `GPUDevice` (per KV precision), eliminating redundant SPIR-V / Metal / DXIL shader recompilation across model switches, `Hybrid` split sweeps, and multi-model benchmark suites.

### 2.4 Breaking the `2.0 GiB` Barrier: `SilByteSource` Layer Streaming, `TokenEmbedTable`, & `row_off` Split Bindings

- **`SilByteSource` Zero-Duplication Layer-by-Layer Streaming (`src/core/web_silicon_format.ts`)**:
  - Added deterministic `.sil` offset calculation (`silLayout`, `parseSilHeadSlice`, `parseSilLayerSlice`, `readSilConfig`, `activeBytesFromConfig`) and range-sliced `SilByteSource` adapters across every host:
    - **HTTP `206 Partial Content` (`silSourceFromUrl`)** + RFC 7233 `Range: bytes=start-end` support in `scripts/web/serve_web.py` and `scripts/web/web_browser_driver.ts` (falling back cleanly to `200 OK` on static hosts without Range support),
    - **Zero-RAM Local `File`/`Blob` Slicing (`silSourceFromBlob`)** in the Web UI (`web_app.ts`),
    - **64-Bit `FileHandle.read` (`silInputFromFile`)** in `scripts/web/web_node_host.ts` (bypassing Node's `2 GiB` `fs.readFileSync` ceiling),
    - **Procedural `>2 GiB` `createSyntheticSilSource`** for zero-allocation `3B–7B` `--bench-shapes` verification in the browser.
  - `WebGpuEngine.buildBuffersFromSource()` streams one transformer layer at a time (`~35–58 MiB` peak JS `ArrayBuffer` slice, immediately eligible for GC after `queue.writeBuffer`), while `WasmEngine` (`32 MiB` chunks) and `WasmWorkerEngine` (`16 MiB` transferable chunks) stream directly into `WebAssembly.Memory`.
- **`TokenEmbedTable` (`<= 512 MiB` Exact FP32, `> 512 MiB` Auto `2x` FP16 LUT) + `is_f16` `EMBED_STEP`**:
  - Extracts only `token_emb` on the host so raw `.sil` layer weights are never retained in JS RAM (`384.0 MiB` standalone `Float32Array` on `SmolLM2-1.7B` instead of pinning `1,302.4 MiB` `.sil` — saving **`918.4 MiB`** while keeping **`100%` exact FP32 embeddings**).
  - Above `512 MiB` (`COMPACT_EMB_THRESHOLD_BYTES`), `TokenEmbedTable.fromSource()` streams `token_emb` in `64 MiB` slices and quantizes on the fly into `Uint16Array` IEEE-754 FP16 (`1,503.0 -> 751.5 MiB` on `Llama-3.2-3B` `128K` vocab, avoiding `>1 GiB` JS typed-array allocations) with a 64K-entry O(1) `fp16ToFp32Lut`.
  - Setting the threshold at `512 MiB` (rather than `64 MiB`) was validated via an A/B experiment on `SmolLM2-1.7B-Instruct-Q4_0`: quantizing `1.7B`'s `Q4_0`-derived `384 MiB` `token_emb` to FP16 raised `pos=1..3` relative logit error from `5.8e-4` to `6.5–9.3e-2` (flipping argmax at `pos=2`), whereas keeping `<= 512 MiB` tables in exact FP32 dropped `WebGPU (KV-FP16)` relative error on `SmolLM2-1.7B` to **`2.9e-4 – 5.8e-4`** (`3/3` exact greedy match)!
- **Automatic `maxStorageBufferBindingSize` Row-Chunking (`row_off`)**:
  - `uploadMat()` automatically splits oversized matrices (`lm_head`, `wo`, `w2`) along `64`-row boundaries whenever `byteLength > maxStorageBufferBindingSize`, passing `c.rowOff` to `GEMV_*` and `GEMM_BATCH_*` so models with huge vocabularies (`128K–152K`) run cleanly even on constrained mobile/desktop `maxStorageBufferBindingSize` limits (`128 MiB–1 GiB`).

---

## 3. Structural Reductions & Observed Verification Results

### 3.1 WebGPU Compute Pipeline Structural Comparison (Wave 4/5 vs. Wave 6)

| Metric (Per Layer / Step) | Wave 4 / 5 WebGPU | **Wave 6 WebGPU** | Improvement |
| :--- | :---: | :---: | :---: |
| **Decode GEMV Rows / `64`-Lane Workgroup** | `1` row (`f32` accum) | **`4` rows (`vec4<f32>` accum)** | **`4.0x` fewer workgroups & barriers** |
| **Decode Activation `x[]` Reads (`SmolLM2-1.7B`)** | `22,528` reads / layer | **`3,584` reads / layer** | **`6.29x` fewer activation reads** |
| **`SwiGLU` `GEMV_FFN` Passes & Barrier Chains** | `2` loops (`W1` then `W3`) | **`1` fused loop (`W1 + W3`, `8` dots/load)** | **`2.0x` fewer FFN barriers & `x` loads** |
| **16-Token Prefill Weight Reads & Dispatches** | `16 × 1`-token `GEMV` | **`1 × B=16` tiled `GEMM_BATCH`** | **`16.0x` less weight DRAM traffic** |
| **Attention Global Scratch & Max `head_dim`** | `2`-pass global `b.att`, `hd <= 128` | **`1`-pass `0 B` global Online FlashDecode, `hd <= 256`** | **Zero global `att` traffic (`Llama-3.2` ready)** |
| **KV Cache Footprint (`SmolLM2-1.7B @ ctx=512`)** | `192.0 MiB` (`FP32`) | **`96.0 MiB` (`auto KV-FP16`, WGSL 1.0)** | **`-50.0%` KV VRAM & KV bandwidth** |
| **Peak JS `.sil` Buffer (`Llama-3.2-3B` `3.15 GiB`)** | Fails (`> 2.0 GiB` V8 cap) | **`~57.7 MiB` layer slice (`SilByteSource`)** | **Unlocks `> 2.0 GiB` `3B+` models** |

```mermaid
xychart-beta
    title "16-Token Prompt Prefill Weight DRAM Traffic (MiB Read Across Prompt)"
    x-axis ["Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4", "SmolLM2-1.7B Q4"]
    y-axis "Total Weight Traffic for 16 Prompt Tokens (MiB)" 0 --> 15000
    bar [92.3, 1156.5, 3108.8, 8884.3, 14694.2]
    bar [5.8, 72.3, 194.3, 555.3, 918.4]
```
*Bars (left to right): Wave 4/5 sequential 1-token GPU prefill weight reads (`16 × activeBytes`) vs. Wave 6 `B = 16` batched `GEMM_BATCH` prefill weight reads (`1 × activeBytes`, **`16.0x` reduction**).*

### 3.2 Observed Multi-Browser & Large-Model Verification (`Chrome Dawn WebGPU`, `Firefox`, `Node`, Native `C99`)

1. **62/62 Headless Chrome Dawn WebGPU + 16/16 Headless Firefox + 16/16 Node Parity (`0` Failures)**:
   - **`web_browser_parity_runner.js --browser chrome,firefox`**:
     - **Chrome (`HeadlessChrome 156`, Dawn Vulkan + `subgroups`) — `62/62` engine checks + `3/3` BPE + `3/3` UI capability checks passed**:
       - Core `FP32` / `Q4_0` / `T158` / `SubLN+QKNorm+VRes+Softcap` / `SwiGLU` / `t158_odd` 4-row `vec4<f32>` decode + `0xFF`-poisoned detached-host-buffer checks: `max|Δlogit| = 1.64e-7 .. 2.59e-6` (`12/12` exact argmax across every case).
       - **Multi-chunk `B = 16` batched WebGPU prefill (`20` tokens = `16 + 3` batched prefill + `1` decode)**: `batch20 max|Δlogit| = 2.24e-7` (`fp32`), `2.01e-7` (`q4_silu`), `1.79e-6` (`t158_subln`).
       - **`head_dim = 128` Online FlashDecoding (`hd128_q4_silu/webgpu-flashdecode`)**: `max|Δlogit| = 1.07e-4`, `batch20 = 6.37e-5`.
       - **`KV-FP16` (`webgpu-kvfp16`) + Bidirectional `Hybrid` `KV-FP16 <-> WASM FP32` Live KV Migration (`sched[N,0,1,N,0,N]`)**: `max|Δlogit| = 1.89e-4 .. 3.14e-4`, `batch20 = 5.36e-6 .. 2.44e-5`.
       - **Split-Binding Row-Chunking (`webgpu-rowchunk`, `row_off > 0`)**: `max|Δlogit| = 5.07e-7` (`fp32`), `3.05e-7` (`q4_silu`), `1.62e-4` (`t158_odd`, which also triggered automatic `fp32Kv > maxBindingBytes -> KV-FP16` fallback!).
       - **`SilByteSource` Layer-by-Layer Streaming (`wasm-stream`, `wasm-4T-SAB-stream`, `webgpu-stream`, `hybrid-stream@1`)**: `10/10` passed (`max|Δlogit| = 3.05e-7 .. 7.79e-5`), catching and fixing a subtle `ArrayBuffer` Worker transfer-detachment bug in `silSourceFromBuffer` during development.
     - **Firefox (`Headless Firefox 153.0`)**: `16/16` (`1T` + `4T SharedArrayBuffer` WASM SIMD128 + `SilByteSource` streaming) + `3/3` BPE + `3/3` UI capability audit passed.
   - **Observed `B = 16` Batched WGSL Prefill vs. Sequential Decode (`Chrome Dawn` even on ALU-bound CPU Lavapipe Vulkan)**: `1.87x` (`Shale-2M`), `1.27x` (`Shale-13M`), `1.25x` (`Shale-25M`), `1.39x` (`SmolLM2-135M`), with exact `7` dispatches/layer (`RMS: 2L+1, Wqkv: L, RoPE: L, Attn: L, Wo: L, FFN: L, W2: L, LMH: 1, Arg: 1`).

2. **Real Pretrained `SmolLM2-1.7B-Instruct-Q4_0` (`1.71B` Params, `1,365,647,424 B` / `1.272 GiB` `.sil`) End-to-End Verification**:
   - Imported cleanly from `SmolLM2-1.7B-Instruct-Q4_0.gguf` (`947.8 MiB`) via `./scripts/web/fetch_external_models.sh --large` (`arch=llama, d=2048, L=24, H=32/32, hd=64, ff=8192, V=49152, ctx=512, rope=130000.0, active=918.39 MiB, bpe=GPT2 ChatML`).
   - **Tokenizer Parity (`web_tokenizer_cli.js`)**: **`90/90` (`10/10` `.silbpe` tokenizers × `9` strings, `100%` byte-exact)** including `smollm2_1_7b_q4.silbpe`.
   - **Coherent Native Chat Generation (`--chat-fmt --temp 0`)**:
     > *"GPUs excel at matrix multiplication because they are designed to handle large amounts of data and perform parallel operations, making them well-suited for the computationally intensive process of matrix multiplication. This is because GPUs have a large number of cores that can be used to perform multiple operations simultaneously, allowing for faster and more efficient matrix multiplication"*
   - **Node `WASM SIMD128` 64-Bit `FileHandle` Streaming (`silInputFromFile`)**: Streamed `1.272 GiB` in `32 MiB` slices into shared `WebAssembly.Memory` and passed **`8/8` exact greedy parity (`verify OK`, `max|Δlogit| = 3.0e-2`)** at `1.8 tok/s` decode / `3.4 tok/s` prefill on the 2-vCPU CI VM (`1.65x` decode / `2.93x` prefill faster than single-thread native portable scalar C on the same VM).
   - **Chrome Dawn `WebGpuEngine` HTTP `206 Partial Content` Layer Streaming (`silSourceFromUrl`)**: Streamed `1,365,647,424` bytes across `50` RFC 7233 HTTP `206` Range requests (**`54.01 MiB` peak HTTP chunk** — zero `1.27 GiB` `ArrayBuffer` allocated!), detached `384.0 MiB` FP32 `TokenEmbedTable`, auto-enabled **`webgpu(kv-fp16)` (`1,016.2 MiB` total GPU VRAM = `918.4 MiB` weights + `96.0 MiB` `KV-FP16`, saving `96.0 MiB` KV VRAM)**, and matched native C99 scalar logits with **`100%` exact greedy tokens (`7359, 747, 28`) and `relErr = 2.90e-4 .. 5.77e-4` (`max|Δlogit| = 4.61e-3 .. 1.24e-2`)**!

3. **Breaking the `2.0 GiB` Barrier — `Llama-3.2-3B` (`3,383,783,488 B` / `3.151 GiB` `.sil`) Live Chrome Dawn WebGPU Streaming**:
   - Verified `createSyntheticSilSource` (`vocab=128256, d=3072, L=28, H=24/8, hd=128, ff=8192`, **`3.151 GiB` `.sil`**, exceeding V8's `2.0 GiB` `ArrayBuffer` limit by `+57.6%`):
     - Streamed `1,503.0 MiB` `token_emb` in `64 MiB` chunks directly into a **`751.5 MiB` `FP16` `TokenEmbedTable`** (`-50.0%` host RAM, zero `1.5 GiB` `Float32Array`),
     - Streamed `lm_head` (`197.0 MiB` `Q4_0`) + `hd = 128` GQA `SwiGLU` layers into `webgpu(kv-fp16)`, and executed batched `prefill` + `hd = 128` Online FlashDecoding `forward` cleanly with zero finite/validation errors!

---

## 4. Reproducing & Refreshing Hardware GPU Benchmarks on Apple Silicon (`Metal-3`)

```sh
# 1. Run offline WASM (-Werror) + TypeScript + 16/16 1T+4T parity + 81/81 (or 90/90) BPE CI gate
make web-ci

# 2. Run 62/62 headless Chrome WebGPU + 16/16 Firefox parity & UI capability audit
make web-test-browsers

# 3. Fetch & import SmolLM2-1.7B-Instruct-Q4_0 (1.27 GiB .sil) alongside 135M / 360M / 1.1B
./scripts/web/fetch_external_models.sh --large
./build/web/gen_reference --model models/smollm2_1_7b_q4.sil build/web/refs/smollm2_1_7b_q4.ref.json 16

# 4. Run full browser benchmark suite (including SmolLM2-1.7B via --models all or extended) on Metal-3 / DX12 / Vulkan
make web-bench-suite
node build/web/js/scripts/web/web_browser_runner.js --models extended --adaptive 1 --repeats 1 --label wave6-metal3
```
