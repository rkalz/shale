# Web Port (`WebAssembly` + `WebGPU` + `Hybrid` + `WebNN`): Handoff (as of Wave 3 + GitHub Pages @ `29981ea`)

## 1. Current State

- **Active Branch**: `web` (tracking `origin/web` at `29981ea`). **Do not merge into `main` until explicitly instructed.**
- **CI & Deployment Status**:
  - **`Shale CI` (`10/10` green)**: `Windows MinGW`, `Xbox One S UWP`, unified `macOS ARM64 (Portable + Xbox UWP + Web Chrome/Firefox/Ladybird)`, `Linux Web (Node WASM + BPE + Smoke Bench)`, parallel `Linux Web (Headless chrome, firefox, ladybird)`, parallel `Windows Web (Headless chrome, firefox)`, and `Mermaid Chart Syntax Lint`.
  - **`Deploy Shale Web to GitHub Pages` (`2/2` green)**: Live over HTTPS at `https://rkalz.github.io/shale/` (plus `/bench.html` and `/parity.html`), bundling `shale.wasm` (`32.1 KB`), `shale_bpe.wasm` (`18.6 KB`), `kernels/webgpu_infer.wgsl`, `coi_sw.js`, and all 6 SHA256-verified Shale `v1.0.0` release `.sil` models + `.silbpe` tokenizers + native C99 scalar `.ref.json` files (`~73 MiB` total, all files `< 14 MiB`).
- **Local Dev Server**: `python3 scripts/web/serve_web.py` running on `http://localhost:8137/src/ui/web/index.html` and `https://localhost:8443/src/ui/web/index.html` (Secure Context for LAN / iPhone Safari WebGPU).
- **Local Untracked Assets (`/Users/rofael/.gemini/antigravity/scratch/shale/models/`)**: All 6 Shale release `.sil` models (`2M`, `13M`, `25M`), 3 external GGUF conversions (`smollm2_135m_q4`, `smollm2_360m_q4`, `tinyllama_1b_q4`), 6 `.silbpe` tokenizers, `models/manifest.json`, and 9 native scalar reference files in `build/web/refs/`.
- **Documentation**: [`docs/ports/web.md`](../web.md), [`BENCHMARKS.md`](BENCHMARKS.md), [`01-wave1-zero-regret-hybrid-and-pipelined-prefill.md`](01-wave1-zero-regret-hybrid-and-pipelined-prefill.md), [`02-wave2-single-residency-and-sliced-streaming.md`](02-wave2-single-residency-and-sliced-streaming.md), and [`03-wave3-webnn-multi-browser-and-ci.md`](03-wave3-webnn-multi-browser-and-ci.md), indexed in [`docs/TOC.md`](../../TOC.md).

---

## 2. Observed Baselines to Beat (Apple Silicon `Metal-3` / `CoreML ANE`)

| Model (`.sil` Split-SoA) | `wasm` (`Chrome` / `Firefox` / `Ladybird`) | `webgpu` Decode / Prefill | `hybrid (auto)` Decode / Prefill | `webnn` (`cpu` / `gpu` / `npu`) | `hybrid (auto)` Device + UI RAM |
|---|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** | `4,761.9` / `4,210.5` / `3,312.6` | `1,732.5` / `4,207.6` | **`6,219.6` / `9,259.3`** | `2,265.5` / `2,358.1` / `2,109.4` | `3.4 MiB` (`wasm-only`, `0.0` GPU) |
| **`shale_13m_15k_best_t158`** | `998.8` / `1,016.5` / `736.3` | `904.5` / `1,461.3` | **`1,028.6` / `1,722.2`** (`pipe`) | `763.6` / `733.8` / `841.3`* | `11.7–13.1 MiB` (`pipe` active) |
| **`shale_25m_organic_v3_sft_t158`** | `446.2` / `486.6` / `356.7` | `690.4` / `1,093.3` | **`728.3` / `1,157.0`** | `464.1` / `481.2` / **`556.8`** | `9.0 MiB` (`gpu-only`, `0.0` WASM) |
| **`smollm2_135m_q4`** | `22.2` / `21.5` / `19.0` | `232.4` / `363.6` | **`237.3`** / `353.9` (`17.99 GB/s`) | `149.4` / `141.4` / `131.8`* | `95.1 MiB` dev / `203.1 MiB` UI (`-57.6%`) |
| **`smollm2_360m_q4`** | `8.3` | **`168.1` / `229.9`** (`34.24 GB/s`) | `163.8` / `225.7` | `77.1` / `80.2` / `76.1` | `234.7 MiB` dev / `414.7 MiB` UI (`-59.5%`) |
| **`tinyllama_1b_q4`** | `2.9` | **`107.0` / `120.5`** (`62.33 GB/s`) | `103.9` / `122.5` | `40.0` / `39.5` / `38.7` | `577.7 MiB` dev / `827.7 MiB` UI (`-62.6%`) |

*\*Peak single-model warm WebNN runs (`BENCHMARKS.md` records both single-pass 36-run suite numbers and per-kernel 10-bucket `[DECODE-PROF]` breakdowns; `16/16` `100%` greedy token parity across all 36 runs).*

---

## 3. How to Work on This

```sh
cd /Users/rofael/.gemini/antigravity/scratch/shale

# 1. Build freestanding WASM (-Werror) + strict TypeScript and run offline Node CI gate
make web-ci

# 2. Run parallel headless Chrome + Firefox + Ladybird engine parity, BPE parity & UI DOM/badge audit
make web-test-browsers

# 3. Run full 6-model x 6-backend Chrome benchmark suite & update docs/ports/web/BENCHMARKS.md
make web-bench-suite

# 4. Stage & verify static GitHub Pages bundle (build/web/pages, < 95 MiB per file)
make web-pages

# 5. Start dual HTTP (:8137) + HTTPS (:8443) local dev server
make web-serve
```

### Rules & Invariants
- **Branch & Hygiene**: Stay on branch `web` until told to merge. Never commit `build/`, `models/`, or `node_modules/`. Keep `.github/workflows/ci.yml` and `scripts/github-actions-ci.yml` byte-for-byte identical (`cmp -s .github/workflows/ci.yml scripts/github-actions-ci.yml`).
- **Port Layout**: Keep shared portable C (`src/core/`, `src/layers/`, `src/compat/`) untouched; prefix all web/TypeScript files (`wasm_*`, `webgpu_*`, `webnn_*`, `web_*`) inside their matching subsystem directory (`src/backends/`, `src/core/`, `src/runtime/`, `src/bench/`, `src/ui/web/`, `scripts/web/`).
- **Subpath Safety**: Resolve browser asset URLs through `SITE_ROOT` / `URLS` in [`src/ui/web/web_host.ts`](../../../src/ui/web/web_host.ts) (`import.meta.url`-relative) — never hardcode root-absolute `/build/...` or `/models/...` paths, which break `https://rkalz.github.io/shale/`.
- **WebNN Chrome Flags**: Headless/local Chrome WebNN testing requires `--enable-features=WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU --disable_webnn_for_npu=0` and `ignoreDefaultArgs: ['--enable-features=PdfOopif']` in Puppeteer so Puppeteer's default `--enable-features=PdfOopif` does not shadow CoreML/TFLite flags.
- **Documentation & Commits**: Keep all port docs under `docs/ports/web.md` and `docs/ports/web/`; never use quoted series labels in Mermaid `xychart-beta` (`! grep -rnE '^    (bar|line) "' *.md docs/*.md docs/ports/*.md docs/ports/*/*.md`); never refer to Shale's general UI/profiler conventions as "Xbox conventions"; commit with `--author="Rofael Aleezada <me@rofael.com>"` and `Co-authored-by: Google Antigravity <antigravity@google.com>`.

---

## 4. Hardware & Browser Lessons That Mattered (Waves 1–3)

- **Firefox `10.0 tok/s` WebGPU Cap (Mozilla Bug 1870699)**: Firefox's `WebGPUParent.cpp` polls `mapAsync` callbacks on a 100 ms (`10 Hz`) timer unless queue activity pokes the IPC channel; `awaitGpu()` in [`webgpu_device.ts`](../../../src/backends/webgpu/webgpu_device.ts) pumps `MessageChannel` `queue.submit([])` ticks while a map is pending (`10.0 -> 833.9 tok/s` on `2M`, `158.5 tok/s` on `135M`).
- **Small-Model IPC vs. Large-Model Bandwidth Crossover**: On `Shale-2M`, pure WGSL shader execution is `0.296 ms/tok` across 62 dispatches while `mapAsync` readback adds `~0.35 ms/tok`; `HybridEngine`'s zero-overhead endpoint fast-paths (`s = 0` and `s = N`) plus concurrent 2-stage `submitPrefillChunk` + `shale_layers_batch` pipelining (`1,722.2 tok/s` `13M` prefill) ensure `hybrid (auto)` matches or beats the faster standalone backend at every scale.
- **No `WebAssembly.Memory.shrink()`**: Freeing pointers inside WASM linear memory never returns OS pages. Wave 2's 1-layer `shale_load_slice` calibration probe (`26.5 MiB` vs `828.9 MiB` on `TinyLlama-1.1B`), post-calibration device eviction (`this.wasm = null` / `this.gpu.destroy()`), and `detachHostBuffer()` (`64 MiB` raw `.sil` retention cap) cut `1.1B` interactive UI memory by `-62.6%` (`2,211.9 -> 827.7 MiB`, safely under iOS Safari's ~1.5–1.8 GiB tab Jetsam limit).
- **WebNN Cross-OS Portability & Compile Traps**:
  - CoreML MIL takes `1,356 ms`/matrix to compile `uint4` `dequantizeLinear` and `6,704 ms`/matrix to constant-fold `cast(const_fp16, 'float32')`; pre-unpacking `T158`/`Q4_0` into `float16` constants (`3.56x` `Q4_0` weight expansion, `~2x` `.sil` size) and casting only the 1D `[1, K]` activation compiles `53x` faster (`~125 ms`/matrix).
  - Linux Chromium's TFLite/XNNPACK WebNN backend rejects dynamic `scatterElements` indices (`scatterElements only supports constant indices`); updating KV slots via a 1-hot `[1, maxSeq, 1]` broadcast mask `kc * (1 - wMask) + kUpd * wMask` + `(spareK, spareV)` pointer rotation runs cleanly across macOS CoreML/ANE, Linux TFLite, and Windows DirectML.

---

## 5. Candidate Next Steps (Wave 4 Compute Roadmap, Ranked)

1. **`WASM SIMD128` (`wasm_simd128.h`) `T158` & `Q4_0` Microkernels (+ Optional `SharedArrayBuffer` Worker Pool)**:
   - `build_wasm.sh` already compiles with `-msimd128`, and `coi_sw.js` already enables `Cross-Origin-Isolated` `SharedArrayBuffer` on GitHub Pages. Porting `i8x16.swizzle` 16-way INT8 LUT accumulation (`T158`, `bias = 63`) and `f32x4` `Q4_0` dot products into `wasm_engine.c` should lift browser CPU throughput `3x–4x` single-threaded (and `8x+` across 4 workers) across Chrome, Firefox, Ladybird, and non-WebGPU mobile browsers.
2. **Multi-Token WebGPU Decode Burst & GPU-Side `argmax`**:
   - Keeping the greedy token ID inside a `GPUBuffer` (`ARGMAX` WGSL kernel + GPU-resident embedding row lookup or `K`-step burst) eliminates `K - 1` `mapAsync` round-trips per `K` tokens, unlocking the `0.296 ms/tok` (`> 3,300 tok/s`) pure-shader ceiling on small models.
3. **Fused `Wqkv` / `W1+W3+GLU` WGSL Dispatches, `subgroups`, & `KV-FP16` / `KV-INT8`**:
   - Halving per-layer dispatches (`15 -> 7`), using `subgroupAdd` where supported to eliminate workgroup shared-memory barriers, and adding `FP16`/`INT8` KV cache modes to cut long-context (`ctx = 1024..2048`) memory and attention bandwidth by `2x–4x`.
