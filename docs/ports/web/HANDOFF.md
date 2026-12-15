# Web Port (`WebAssembly SIMD128` + `WebGPU` + `Hybrid` + `WebNN`): Handoff (as of Wave 4)

## 1. Current State

- **Active Branch**: `web` (tracking `origin/web`). **Do not merge into `main` until explicitly instructed.**
- **CI & Deployment Status**:
  - **`Shale CI` (`10/10` jobs)**: `Windows MinGW`, `Xbox One S UWP`, unified `macOS ARM64 (Portable + Xbox UWP + Web Chrome/Firefox/Ladybird)`, `Linux Web (Node WASM + BPE + Smoke Bench)`, parallel `Linux Web (Headless chrome, firefox, ladybird)`, parallel `Windows Web (Headless chrome, firefox)`, and `Mermaid Chart Syntax Lint`.
  - **`Deploy Shale Web to GitHub Pages`**: Live over HTTPS at `https://rkalz.github.io/shale/` (plus `/bench.html` and `/parity.html`), bundling `shale.wasm` (`93.0 KB` `WASM SIMD128`, or `30.7 KB` `WASM_SIMD=0` fallback), `shale_bpe.wasm` (`18.6 KB`), `kernels/webgpu_infer.wgsl`, `coi_sw.js`, and all 6 SHA256-verified Shale `v1.0.0` release `.sil` models + `.silbpe` tokenizers + native C99 scalar `.ref.json` files (`~70 MiB` staged, all files `< 14 MiB`).
- **Local Dev Server**: `python3 scripts/web/serve_web.py` running on `http://localhost:8137/src/ui/web/index.html` and `https://localhost:8443/src/ui/web/index.html` (Secure Context for LAN / iPhone Safari WebGPU).
- **Local Untracked Assets (`/Users/rofael/gemini/shale/models/`)**: All 6 Shale release `.sil` models (`2M`, `13M`, `25M`), 3 external GGUF conversions (`smollm2_135m_q4`, `smollm2_360m_q4`, `tinyllama_1b_q4`), 9 `.silbpe` tokenizers (`81/81` byte-exact BPE parity), `models/manifest.json`, and 9 native scalar reference files in `build/web/refs/`.
- **Documentation**: [`docs/ports/web.md`](../web.md), [`BENCHMARKS.md`](BENCHMARKS.md), [`01-wave1-zero-regret-hybrid-and-pipelined-prefill.md`](01-wave1-zero-regret-hybrid-and-pipelined-prefill.md), [`02-wave2-single-residency-and-sliced-streaming.md`](02-wave2-single-residency-and-sliced-streaming.md), [`03-wave3-webnn-multi-browser-and-ci.md`](03-wave3-webnn-multi-browser-and-ci.md), and [`04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md`](04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md), indexed in [`docs/TOC.md`](../../TOC.md).

---

## 2. Observed Baselines to Beat (Apple M4 Pro `WASM SIMD128` + Apple Silicon `Metal-3` / `CoreML ANE`)

| Model (`.sil` Split-SoA) | **Wave 4 `WASM SIMD128`** (1-step / **`burst8`**, Prefill) | Wave 3 `wasm` (`Chrome` / `FF` / `LB`) | Wave 3 `webgpu` Decode / Prefill | Wave 3 `hybrid (auto)` Decode / Prefill | Wave 3 `webnn` (`cpu` / `gpu` / `npu`) | `hybrid (auto)` Device + UI RAM |
|---|---:|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** | **`9,325.6–10,017.7` / `11,956.8`** (`12,372.8–12,822.2`) | `4,761.9` / `4,210.5` / `3,312.6` | `1,732.5` / `4,207.6` | `6,219.6` / `9,259.3` | `2,265.5` / `2,358.1` / `2,109.4` | `3.4–4.0 MiB` (`wasm-only`) |
| **`shale_13m_15k_best_t158`** | **`2,260.3–2,278.8` / `2,355.1`** (`2,390.6`, `6.14 GB/s`) | `998.8` / `1,016.5` / `736.3` | `904.5` / `1,461.3` | `1,028.6` / `1,722.2` (`pipe`) | `763.6` / `733.8` / `841.3`* | `11.7–13.9 MiB` |
| **`shale_25m_organic_v3_sft_t158`** | **`1,151.2–1,153.8` / `1,215.6`** (`1,194.3`, `6.98 GB/s`) | `446.2` / `486.6` / `356.7` | `690.4` / `1,093.3` | `728.3` / `1,157.0` | `464.1` / `481.2` / `556.8` | `9.0 MiB` (`gpu-only`) |
| **`smollm2_135m_q4`** | **`121.7` / `181.2`** (`9.23 GB/s`, **`6.58x`** vs scalar) | `22.2` / `21.5` / `19.0` | `232.4` / `363.6` | **`237.3`** / `353.9` (`17.99 GB/s`) | `149.4` / `141.4` / `131.8`* | `95.1 MiB` dev / `203.1 MiB` UI |
| **`smollm2_360m_q4`** | **`46.0` / `62.5`** (`9.36 GB/s`, **`6.57x`** vs scalar) | `8.3` | **`168.1` / `229.9`** (`34.24 GB/s`) | `163.8` / `225.7` | `77.1` / `80.2` / `76.1` | `234.7 MiB` dev / `414.7 MiB` UI |
| **`tinyllama_1b_q4`** | **`16.2` / `20.9`** (`9.44 GB/s`, **`6.48x`** vs scalar) | `2.9` | **`107.0` / `120.5`** (`62.33 GB/s`) | `103.9` / `122.5` | `40.0` / `39.5` / `38.7` | `577.7 MiB` dev / `827.7 MiB` UI |

*\*Wave 4 `WASM SIMD128` columns measured on Apple M4 Pro (`Node v26.15.0`, `16/16` `100%` greedy token parity); run `make web-bench-suite` in an un-sandboxed macOS terminal to refresh the Chrome `webgpu` + `hybrid` columns with Wave 4's fused 7-dispatch WGSL + `subgroups` + `forwardBurst` engine.*

---

## 3. How to Work on This

```sh
cd /Users/rofael/gemini/shale

# 1. Build freestanding WASM SIMD128 (-Werror; set WASM_SIMD=0 for scalar fallback) + TypeScript & run offline CI gate
make web-ci

# 2. Run parallel headless Chrome + Firefox + Ladybird engine parity, BPE parity & UI DOM/badge audit
make web-test-browsers

# 3. Run full 6-model Node WASM SIMD128 suite or full 6-model x 6-backend Chrome benchmark suite
make web-bench-node-suite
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

## 4. Hardware & Browser Lessons That Mattered (Waves 1–4)

- **Wave 4 `T158` `i8x16.swizzle` Precision vs. `i16` Accumulator Saturation**: Accumulating `40` `i16` pair sums before widening (`80-col`, `lim = 768`) caused `max|Δlogit| = 3.95e-3` on `t158_subln`. Quantizing `20-col` (`5`-quad) blocks to full signed 16-bit (`lim = 32767`) via dual `lo`/`hi` byte swizzle tables widened immediately into `i32x4` — paired with active-row compacted exact FP32 `W3` — yielded **`max|Δlogit| = 1.95e-5..4.77e-5`** (`< 0.5 × 1e-4`), trimmed `1.4–3.4 MiB` WASM RAM, and lifted single-core `Shale-25M` WASM decode to **`1,153.8 tok/s` (`1,215.6` `burst8`)**.
- **Wave 4 WGSL `Q4_0` Lane Occupancy & `subgroups` Uniformity**: Assigning 1 WGSL lane per 32-weight `Q4_0` block left `46/64` (`72%`) lanes idle at `d = 576`; switching to coalesced `u32` words (`nw = pcols/8`, 8 nibbles/lane + `vec4<f32>` `dot()`) restored 100% lane occupancy across all dimensions. When specializing `GEMV_FFN_*` with `enable subgroups;`, summing per-subgroup partials on `lane == 0u` into `red[0]` avoids tainting `gate` with `SubgroupUniform` `@builtin(subgroup_size)` while keeping all barriers outside the `ReLU^2` `W3` zero-skip branch.
- **Firefox `10.0 tok/s` WebGPU Cap (Mozilla Bug 1870699)**: Firefox's `WebGPUParent.cpp` polls `mapAsync` callbacks on a 100 ms (`10 Hz`) timer unless queue activity pokes the IPC channel; `awaitGpu()` in [`webgpu_device.ts`](../../../src/backends/webgpu/webgpu_device.ts) pumps `MessageChannel` `queue.submit([])` ticks while a map is pending (`10.0 -> 833.9 tok/s` on `2M`, `158.5 tok/s` on `135M`).
- **No `WebAssembly.Memory.shrink()`**: Freeing pointers inside WASM linear memory never returns OS pages. Wave 2's 1-layer `shale_load_slice` calibration probe (`26.5 MiB` vs `828.9 MiB` on `TinyLlama-1.1B`), post-calibration device eviction, and `detachHostBuffer()` cut `1.1B` interactive UI memory by `-62.6%` (`2,211.9 -> 827.7 MiB`).
- **WebNN Cross-OS Portability & Compile Traps**: Pre-unpacking `T158`/`Q4_0` into `float16` constants compiles `53x` faster (`~125 ms`/matrix) on CoreML MIL, and 1-hot `[1, maxSeq, 1]` broadcast masks + `(spareK, spareV)` pointer rotation run cleanly across macOS CoreML/ANE, Linux TFLite, and Windows DirectML.

---

## 5. Candidate Next Steps (Wave 5 Compute Roadmap, Ranked)

1. **Multi-Worker `SharedArrayBuffer` `WASM SIMD128` Thread Pool (`2–6` Workers)**:
   - Single-thread `WASM SIMD128` already streams **`9.44 GB/s`** (`121.7 tok/s` `135M`, `16.2 tok/s` `1.1B`), and `coi_sw.js` already enables `Cross-Origin-Isolated` `SharedArrayBuffer` on GitHub Pages. Partitioning GEMV row blocks across `N` persistent Web Workers synchronized via `Atomics.wait`/`notify` should lift pure-CPU browser throughput `3x–4x` (`> 350 tok/s` `135M`, `> 50 tok/s` `1.1B`) on Firefox, Ladybird, and non-WebGPU mobile browsers.
2. **WebGPU `shader-f16` & `KV-FP16` / `KV-INT8` Split-K FlashDecoding**:
   - Adding `f16` / `int8` KV cache storage modes and multi-workgroup Split-K FlashDecoding for `pos >= 256` will halve or quarter KV VRAM and remove single-workgroup attention serialization at long context (`ctx = 512..2048`).
3. **In-Browser Speculative Decoding (`SSD`: `WASM SIMD128` `2M` Draft -> `WebGPU` `25M`/`135M`/`1.1B` Target)**:
   - Using `10,000+ tok/s` `WASM SIMD128` `Shale-2M` bursts to draft `K = 4..6` candidate tokens while a batched `B = K + 1` WebGPU target pass verifies them in one `queue.submit`.
