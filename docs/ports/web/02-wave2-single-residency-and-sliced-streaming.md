# Web Wave 2: Single-Residency Hybrid Memory, Zero-Waste Sliced `.sil` Streaming & Mobile Large-Model Support

> **Wave 2** eliminates dual CPU+GPU weight and KV-cache residency across `HybridEngine`, `WebGpuEngine`, `WasmEngine`, and the Web Task Manager UI — cutting `TinyLlama-1.1B` (`805.3 MiB` `.sil`) `hybrid (auto)` device allocations from **`1,406.6 MiB -> 577.7 MiB` (`-58.9%`, `0.0 MiB` steady-state WASM, `26.5 MiB` 1-layer calibration probe peak vs `828.9 MiB`)** and total interactive Web UI memory from **`2,211.9 MiB -> 827.7 MiB` (`-62.6%`, `-1.35 GiB`, fitting comfortably inside iOS Safari's ~1.5–1.8 GiB tab Jetsam limit)**, cutting `SmolLM2-360M` device memory **`650.0 -> 234.7 MiB` (`-63.9%`)**, cutting `SmolLM2-135M` device memory **`298.7 -> 95.1 MiB` (`-68.2%`)** while disjoint 50/50 `hybrid (gpu 15/30)` runs in **`95.7 MiB` (`wasm 55.8 + gpu 40.0 MiB` = `1.006x` exclusive `webgpu`)**, and freeing 100% of GPU buffers on CPU-winning micro-models (`Shale-2M` `gpu 0.7 -> 0.0 MiB`), with **`40/40`** `0xFF`-poisoned detached-buffer browser parity and **`6/6`** pretrained native-scalar parity.

---

## 1. Diagnosis of Wave-1 Multi-Residency Memory Bloat

Profiling host JS heap, `WebAssembly.Memory`, and `GPUBuffer` allocations on unified-memory platforms (Apple Silicon macOS and iOS/iPadOS Safari, where `GPUBuffer`s and JS/WASM buffers share physical DRAM and count against WebKit's per-tab Jetsam ceiling) revealed **three simultaneous weight copies** on large models such as `TinyLlama-1.1B` (`805.3 MiB` `.sil` = `250.0 MiB` FP32 `token_emb` + `555.3 MiB` `Q4_0` layers and `lm_head`):

1. **Full `WebAssembly.Memory` Allocation Even for `s = N` (`828.9 MiB` on `1.1B`)**:
   - `HybridEngine.create()` instantiated a full `WasmEngine` (`805.3 MiB` `.sil` copy + `22` layers of FP32 KV cache) before running `calibrateAtLoad()`, even though on `> 20 MiB` models calibration only timed **1 single CPU layer** (`L = 0`) and immediately converged to `s = 22/22` (`100% WebGPU`, `34.8x` faster than WASM).
   - Because the WebAssembly specification provides `memory.grow()` with **no `memory.shrink()`**, freeing layer pointers inside C cannot return pages to the OS — releasing WASM RAM requires either dropping the `WasmEngine` instance (`WebAssembly.Memory` GC unmap) or instantiating WASM with a **sliced `.sil` image** upfront so peak load-time memory never spikes either.
2. **Duplicated Weights & KV Across Fixed / Pipelined Splits (`298.7 MiB` vs `95.1 MiB` on `135M`)**:
   - On interior splits (`0 < s < N`, e.g. `hybrid@15` or concurrent `pipe@s`), both `WebGpuEngine` and `WasmEngine` previously held all `N` layers, `lm_head`, and `token_emb`, doubling memory even when GPU only executed `[0, s)` and WASM only executed `[s, N)`.
3. **Pinned Raw `.sil` `ArrayBuffer` Views in `WebGpuEngine` & `web_app.ts` (`805.3 MiB` on `1.1B`)**:
   - `parseSil()` creates zero-copy `TypedArray` views into the `.sil` `ArrayBuffer`. Retaining `this.model` on `WebGpuEngine` / `HybridEngine` (just to read `tokEmb` during CPU embedding gather) pinned the entire `805.3 MiB` `ArrayBuffer` in V8/JavaScriptCore heap, preventing GC of the `555.3 MiB` of layer bytes already uploaded to `GPUBuffer`s. In addition, `web_app.ts` kept `silBuf` (`805.3 MiB`) and `model: SilModel` pinned globally after engine creation.

---

## 2. Engineering Changes Implemented

### 2.1 Deterministic `.sil` Section Layout & Zero-Waste Sliced WASM Loader ([`src/core/web_silicon_format.ts`](../../../src/core/web_silicon_format.ts), [`src/backends/wasm/wasm_engine.c`](../../../src/backends/wasm/wasm_engine.c), [`src/backends/wasm/wasm_host.ts`](../../../src/backends/wasm/wasm_host.ts))
- **`silLayout(cfg)` & `silMatrixBytes()`**: Computes exact byte offsets and section lengths (`64 B` header, `embOffset`/`embBytes`, `headOffset`/`headBytes`, `layersOffset`, uniform `layerBytes`) purely from the 64-byte `SilConfig` header.
- **`shale_load_slice()` & `shale_create_range()` (`wasm_engine.c`)**: Extends the freestanding C99 WASM engine (`32.1 KB` `shale.wasm`, `0` warnings under `-Wall -Wextra -Werror`) to accept compact partial `.sil` images containing `[Cfg (64B)] + [tok_emb if has_emb] + [rms_final + head if has_head] + [layers[first_layer .. last_layer)]`, allocating FP32 KV cache solely for `(last_layer - first_layer)` layers and skipping the `vocab * 4` logits buffer when `has_head == 0`.
- **Direct Span Streaming (`WasmEngine.create`)**: Streams only the requested `.sil` byte spans directly from the source `ArrayBuffer` into `wasm.memory.buffer` in `32 MiB` non-blocking chunks (`0` intermediate JS buffer allocations):
  - **1-Layer Calibration Probe (`> 20 MiB` models)**: `firstLayer: 0, lastLayer: 1, includeEmb: false` allocates only **`26.5 MiB`** on `TinyLlama-1.1B` (`7.8 MiB` on `SmolLM2-360M`, `17.5 MiB` with head on `SmolLM2-135M`) instead of `828.9 MiB` / `415.3 MiB` / `203.6 MiB` — cutting **peak load-time WASM memory by `11.8x–53x`**.
  - **Disjoint Fixed & Pipelined Tail Slices**: Fixed splits `0 < s < N` and `pipe@s` tails load `{ firstLayer: s, lastLayer: N, includeEmb: false, includeHead: true }`, omitting `250 MiB` `tok_emb` and all GPU-owned lower layers `[0, s)`.

### 2.2 Post-Calibration Device Eviction, GPU Layer Trimming & `tokEmb` Buffer Detachment ([`src/backends/webgpu/webgpu_engine.ts`](../../../src/backends/webgpu/webgpu_engine.ts), [`src/backends/web_hybrid/web_hybrid_engine.ts`](../../../src/backends/web_hybrid/web_hybrid_engine.ts), [`src/backends/web_registry.ts`](../../../src/backends/web_registry.ts))
- **Active Split Envelope `[sMin, sMax]`**: After `calibrateAtLoad()`, `HybridEngine` queries `LoadBalancer.pickPrefill()` across prompt lengths `[1, 4, 8, 16, 32, 128]` alongside `decodeSplit` to compute the exact runtime split envelope `[sMin, sMax]`:
  - **`gpu-only` (`sMin === N`, GPU faster by `>= 1.35x` or `activeMB > 20`)**: Drops WASM completely (`this.wasm = null` -> **`0.0 MiB` steady-state WASM** on `Shale-25M`, `SmolLM2-135M`, `SmolLM2-360M`, and `TinyLlama-1.1B`).
  - **`wasm-only` (`sMax === 0`, CPU faster by `>= 1.35x`)**: Calls `this.gpu.destroy()` and sets `this.gpu = null` -> **`0.0 MiB` steady-state GPU buffers** on cache-resident `Shale-2M`.
  - **`sliced-pipe` / `partitioned` (`0 < sMin < N` or `0 < sMax < N`)**: Trims upper GPU layer/head buffers via `WebGpuEngine.trimLayers(sMax, sMax === N)` (tracking per-layer weight + uniform `GPUBuffer` ownership and subtracting freed bytes from `gpuBytes`) and retains only WASM tail layers `[sMin, N)`.
- **`detachHostBuffer()` (`WebGpuEngine` & `HybridEngine`)**: Drops all `SilModel` layer/head `TypedArray` references immediately after `buildPlan()` and slices `tokEmb` into a single compact `Float32Array` shared between `HybridEngine` and `WebGpuEngine`, allowing V8/JSC to garbage-collect all raw `.sil` layer bytes as soon as the caller drops `sil`.

### 2.3 `64 MiB` Raw Buffer Cap & Zero-RAM `File` Handles in Web UI ([`src/ui/web/web_app.ts`](../../../src/ui/web/web_app.ts), [`src/bench/web_report.ts`](../../../src/bench/web_report.ts))
- Replaced `let model: SilModel | null` in `web_app.ts` with lightweight `{ cfg: SilConfig }` metadata and capped pinned in-RAM `.sil` caching at `MAX_PINNED_SIL_BYTES = 64 MiB`:
  - Models `<= 64 MiB` (`Shale-2M..25M`) stay cached in RAM for `0 ms` instant backend toggles.
  - Models `> 64 MiB` (`SmolLM2-135M`, `SmolLM2-360M`, `TinyLlama-1.1B`, future `3B+`) pass `detachHostBuffer: true` to `createEngine()` and immediately release `silBuf` (re-streaming from browser HTTP cache or zero-RAM disk-backed `File` handles on backend switch, and probing local `<input type="file">` uploads via `f.slice(0, 64)` without reading the full file into `blobCache`).
- Added automatic per-backend `**Device memory**` reporting (`wasm MiB + gpu MiB`) and `res=` residency tags to [`src/bench/web_report.ts`](../../../src/bench/web_report.ts) and the Web Task Manager `Memory` tab.

---

## 3. Verification Gate & Wave 1 -> Wave 2 Memory and Speed Benchmarks

- **`0xFF`-Poisoned Detached-Buffer & Disjoint Split Browser Parity (`make web-test-browser`)**: **`40/40` headless Chrome checks passed** (`max|Δlogit| <= 4.77e-7`, `argmax = 12/12`). On every `webgpu` and `hybrid@1` test across all 6 synthetic architectures (`FP32`, `Q4_0`, `T158`, `SubLN+QKNorm+VRes+Softcap`, `SwiGLU`, odd dims), [`web_parity.ts`](../../../src/bench/web_parity.ts) now clones `sil`, calls `eng.detachHostBuffer()`, **overwrites every byte of the caller's `sil` buffer with `0xFF` (`NaN`)** before running `forward()` and `prefill()`, and asserts `hybrid@1` allocates strictly fewer GPU buffer bytes than full `webgpu`.
- **Node CI & Pretrained `--verify` Parity (`make web-ci`, `make web-bench-suite`)**: `6/6` Node WASM parity + `54/54` (`9x6`) tokenizer parity + **`6/6` (`100%`) `EXACT` pretrained model parity** (`max|Δlogit| <= 7.1e-5`).

### 3.1 Observed Device & Total Browser Memory Footprint (`Apple Metal-3` / `HeadlessChrome`)

| Model (`.sil` Size) | Wave 1 `hybrid (auto)` Device (`WASM + GPU`) | **Wave 2 `hybrid (auto)` Device (`WASM + GPU`)** | Device Savings | Wave 1 Web UI Steady-State (`+ silBuf`) | **Wave 2 Web UI Steady-State (`+ tokEmb`)** | Total UI Savings |
|---|---:|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** (`2.9 MiB`) | `4.1 MiB` (`3.4 + 0.7`) | **`3.4 MiB`** (`3.4 + 0.0`, `wasm-only`) | **`-17.1%`** | `7.0 MiB` | **`6.3 MiB`** (cached `<=64M`) | `-10.0%` |
| **`shale_13m_15k_best_t158`** (`7.6 MiB`) | `13.1 MiB` (`9.2 + 3.9`) | **`13.1 MiB`** (`9.2 + 4.0`, `pipe@6` `dual`) | `0.0%` (`pipe` active) | `20.7 MiB` | **`20.7 MiB`** (cached `<=64M`) | `0.0%` |
| **`shale_25m_organic_v3_sft_t158`** (`12.8 MiB`) | `25.2 MiB` (`16.3 + 8.9`) | **`9.0 MiB`** (`0.0 + 9.0`, `gpu-only`) | **`-64.3%`** | `38.0 MiB` | **`21.8 MiB`** (cached `<=64M`) | **`-42.6%`** |
| **`smollm2_135m_q4`** (`180.3 MiB`) | `298.7 MiB` (`203.6 + 95.1`) | **`95.1 MiB`** (`0.0 + 95.1`, `gpu-only`) | **`-68.2%`** | `479.0 MiB` | **`203.1 MiB`** (`95.1 + 108.0 emb`) | **`-57.6%`** |
| **`smollm2_360m_q4`** (`374.3 MiB`) | `650.0 MiB` (`415.3 + 234.7`) | **`234.7 MiB`** (`0.0 + 234.7`, `gpu-only`) | **`-63.9%`** | `1,024.3 MiB` | **`414.7 MiB`** (`234.7 + 180.0 emb`) | **`-59.5%`** |
| **`tinyllama_1b_q4`** (`805.3 MiB`) | `1,406.6 MiB` (`828.9 + 577.7`) | **`577.7 MiB`** (`0.0 + 577.7`, `gpu-only`) | **`-58.9%`** | `2,211.9 MiB` *(Jetsam risk)* | **`827.7 MiB`** (`577.7 + 250.0 emb`) | **`-62.6%` (`-1.35 GiB`)** |

*Disjoint Fixed-Split Verification (`SmolLM2-135M`, `L = 30`)*: `hybrid (gpu 15/30)` (`res=part[0..15|15..30)`) allocated **`95.7 MiB`** total (`wasm 55.8 MiB + gpu 40.0 MiB` — **`-68.0%`** vs Wave 1's `298.7 MiB`, within **`0.6%`** of single-device `webgpu` `95.1 MiB`) while verifying `EXACT` (`max|Δlogit| = 4.9e-5`).

```mermaid
xychart-beta
    title "Web Wave 1 vs Wave 2 Hybrid Total Browser Memory Footprint (MiB)"
    x-axis ["Shale-25M", "SmolLM2-135M", "SmolLM2-360M", "TinyLlama-1.1B"]
    y-axis "Steady-State Memory (MiB)" 0 --> 2300
    bar [38.0, 479.0, 1024.3, 2211.9]
    bar [21.8, 203.1, 414.7, 827.7]
```
*Paired bars compare Wave-1 `hybrid (auto)` interactive browser footprint (`WASM + WebGPU + pinned silBuf`) vs Wave-2 single-residency + detached-`tokEmb` footprint (`MiB`).*

### 3.2 Wave 2 Throughput & Parity Confirmation (`make web-bench-suite`)

| Model (`.sil` Split-SoA) | `wasm` Decode / Prefill | `webgpu` Decode / Prefill | **Wave 2 `hybrid (auto)` Decode / Prefill** | Residency Mode | `--verify` Parity |
|---|---:|---:|---:|:---:|:---:|
| **`shale_2m_8k_muon_best_t158`** | `5,023.5` / `8,152.2 tok/s` | `1,629.7` / `2,671.4 tok/s` | **`6,317.9` / `9,868.4 tok/s`** | `wasm-only` (`0.0 MiB` GPU) | ✅ `8.6e-6` |
| **`shale_13m_15k_best_t158`** | `1,051.4` / `1,219.0 tok/s` | `906.8` / `1,589.8 tok/s` | **`1,074.4` / `1,694.9 tok/s`** | `pipe@6` (`6G+4C` prefill) | ✅ `7.6e-6` |
| **`shale_25m_organic_v3_sft_t158`** | `487.9` / `539.7 tok/s` | `677.6` / `1,095.3 tok/s` | **`690.7`** / `1,093.3 tok/s` | `gpu-only` (`0.0 MiB` WASM) | ✅ `1.0e-5` |
| **`smollm2_135m_q4`** | `22.5` / `28.7 tok/s` | `222.9` / `352.3 tok/s` | `221.2` / `338.9 tok/s` (`244.0` warm) | `gpu-only` (`0.0 MiB` WASM) | ✅ `7.1e-5` |
| **`smollm2_360m_q4`** | `8.4` / `9.7 tok/s` | `167.3` / `230.6 tok/s` | `164.8` / **`231.7 tok/s`** | `gpu-only` (`0.0 MiB` WASM) | ✅ `6.4e-5` |
| **`tinyllama_1b_q4`** | `3.0` / `3.2 tok/s` | `104.7` / `123.2 tok/s` | `103.9` / `121.2 tok/s` (**`60.49 GB/s`**) | `gpu-only` (`0.0 MiB` WASM) | ✅ `3.3e-5` |
