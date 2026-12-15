# Web Port (`WebAssembly SIMD128` + `SharedArrayBuffer` Pool + `WebGPU` + `Hybrid` + `WebNN`): Handoff (as of Wave 6)

## 1. Current State

- **Active Branch**: `web` (tracking `origin/web`). **Do not merge into `main` until explicitly instructed.**
- **CI & Deployment Status**:
  - **`Shale CI` (`10/10` green on `75da6da`)**: `Windows MinGW`, `Xbox One S UWP`, unified `macOS ARM64 (Portable + Xbox UWP + Web Chrome/Firefox/Ladybird)`, `Linux Web (Node WASM + BPE + Smoke Bench)`, parallel `Linux Web (Headless chrome, firefox, ladybird)`, parallel `Windows Web (Headless chrome, firefox)`, and `Mermaid Chart Syntax Lint`.
  - **`Deploy Shale Web to GitHub Pages` (`2/2` green on `75da6da`)**: Live over HTTPS at `https://rkalz.github.io/shale/` (plus `/bench.html` and `/parity.html`), bundling `shale.wasm` (`98.9 KB` unshared fallback), `shale_mt.wasm` (`114.0 KB` `SharedArrayBuffer` multi-worker SIMD128), `shale_bpe.wasm` (`18.6 KB`), `kernels/webgpu_infer.wgsl` (`26` device-cached WGSL compute shaders), `coi_sw.js`, and all 6 SHA256-verified Shale `v1.0.0` release `.sil` models + `.silbpe` tokenizers + native C99 scalar `.ref.json` files (`~74 MiB` staged, all files `< 14 MiB`).
- **Local Dev Server**: `python3 scripts/web/serve_web.py` running on `http://localhost:8137/src/ui/web/index.html` and `https://localhost:8443/src/ui/web/index.html` (`COOP`/`COEP` `Cross-Origin-Isolated` headers + RFC 7233 `Range: bytes=start-end` `206 Partial Content` streaming for `1.7B–3.2B+` `.sil` models + Secure Context for LAN / iPhone Safari WebGPU).
- **Local Untracked Assets (`models/`)**: All 6 Shale release `.sil` models (`2M`, `13M`, `25M`), 4 external GGUF conversions (`smollm2_135m_q4`, `smollm2_360m_q4`, `tinyllama_1b_q4`, and `smollm2_1_7b_q4` via `scripts/web/fetch_external_models.sh --large`), 10 `.silbpe` tokenizers (`90/90` byte-exact BPE parity), `models/manifest.json`, and native scalar reference files in `build/web/refs/`.
- **Documentation**: [`docs/ports/web.md`](../web.md), [`BENCHMARKS.md`](BENCHMARKS.md), [`01-wave1-zero-regret-hybrid-and-pipelined-prefill.md`](01-wave1-zero-regret-hybrid-and-pipelined-prefill.md), [`02-wave2-single-residency-and-sliced-streaming.md`](02-wave2-single-residency-and-sliced-streaming.md), [`03-wave3-webnn-multi-browser-and-ci.md`](03-wave3-webnn-multi-browser-and-ci.md), [`04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md`](04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md), [`05-wave5-sharedarraybuffer-multiworker-wasm-simd128-pool.md`](05-wave5-sharedarraybuffer-multiworker-wasm-simd128-pool.md), and [`06-wave6-webgpu-multirow-batched-prefill-kv-fp16-and-large-models.md`](06-wave6-webgpu-multirow-batched-prefill-kv-fp16-and-large-models.md), indexed in [`docs/TOC.md`](../../TOC.md).

---

## 2. Observed Baselines & Wave 6 Large-Model / WebGPU Verification

| Model (`.sil` Split-SoA) | **Wave 5 `SAB` `WASM SIMD128`** (`auto` / peak, **`burst8`**, Prefill) | Wave 4 `1T` `WASM SIMD128` | Wave 3 `webgpu` Decode / Prefill | Wave 3 `hybrid (auto)` | Wave 3 `webnn` (`cpu` / `gpu` / `npu`) |
|---|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** | **`9,488.2` (`1T`) / `13,593.9` (`2T` b8)** (`11,349`–`12,822` pre) | `9,325.6–10,017.7` (`11,957` b8) | `1,732.5` / `4,207.6` | `6,219.6` / `9,259.3` | `2,265.5` / `2,358.1` / `2,109.4` |
| **`shale_13m_15k_best_t158`** | **`3,095.8–3,478.0` (`4T`) / `3,521.7` b8** (`3,616.3` pre, `9.37 GB/s`) | `2,260.3–2,278.8` (`2,355` b8) | `904.5` / `1,461.3` | `1,028.6` / `1,722.2` | `763.6` / `733.8` / `841.3`* |
| **`shale_25m_organic_v3_sft_t158`** | **`2,037.6–2,067.6` (`6T`) / `2,232.3` b8** (`2,080.9` pre, `12.51 GB/s`) | `1,151.2–1,153.8` (`1,216` b8) | `690.4` / `1,093.3` | `728.3` / `1,157.0` | `464.1` / `481.2` / `556.8` |
| **`smollm2_135m_q4`** | **`544.9–563.9` (`10T`)** (`663.9` pre, **`42.73 GB/s`**, `213.8 MiB`) | `121.7–122.3` (`181.2` pre) | `232.4` / `363.6` | `237.3` / `353.9` | `149.4` / `141.4` / `131.8`* |
| **`smollm2_360m_q4`** | **`265.2–269.4` (`10T`)** (`311.9` pre, **`54.90 GB/s`**, `430.1 MiB`) | `45.7–46.0` (`62.5` pre) | `168.1` / `229.9` | `163.8` / `225.7` | `77.1` / `80.2` / `76.1` |
| **`tinyllama_1b_q4`** | **`119.6–120.2` (`10T`)** (`140.5` pre, **`69.96 GB/s`**, `842.1 MiB`) | `16.0–16.2` (`20.9` pre) | `107.0` / `120.5` | `103.9` / `122.5` | `40.0` / `39.5` / `38.7` |
| **`smollm2_1_7b_q4`** *(Wave 6 `1.7B`)* | Verified `8/8` exact via 64-bit `FileHandle` `SilByteSource` (`1.27 GiB`) | – | Verified **`3/3` exact (`relErr <= 5.8e-4`)** via HTTP `206` `webgpu(kv-fp16)` (`1,016.2 MiB` VRAM, `-50%` KV) | Auto `KV-FP16 <-> FP32` migration ready | – |
| **`Llama-3.2-3B` Shape** *(Wave 6 `3.2B`)* | `>2 GiB` (`wasm32` `4 GiB` heap guard -> `gpu-only`) | – | Verified **`3.151 GiB` `.sil` streaming** (`751.5 MiB` `FP16` `tokEmb`, `hd=128` Online FlashDecoding) | Auto `gpu-only` + 1-layer WASM probe | – |

*\*Run `make web-bench-suite` and `node build/web/js/scripts/web/web_browser_runner.js --models extended --adaptive 1 --repeats 1` on Apple M4 Pro `Metal-3` to capture hardware `Metal-3` `tok/s` numbers for Wave 6's 4-row `vec4<f32>` GEMV, 1-pass `SwiGLU`, `B <= 16` batched prefill, Online FlashDecoding `KV-FP16`, and `SmolLM2-1.7B`.*

---

## 3. How to Work on This

```sh
cd /Users/rofael/gemini/shale

# 1. Build freestanding shale.wasm + shale_mt.wasm (-Werror; WASM_SIMD=0 for scalar) + TypeScript & run 16/16 1T+4T parity CI gate
make web-ci

# 2. Run parallel headless Chrome (62/62 WebGPU + KV-FP16 + B=16 prefill + rowchunk + stream) + Firefox + Ladybird parity & UI audit
make web-test-browsers

# 3. (Optional) Fetch & convert SmolLM2-1.7B-Instruct-Q4_0 (1.27 GiB .sil) alongside 135M / 360M / 1.1B
./scripts/web/fetch_external_models.sh --large
./build/web/gen_reference --model models/smollm2_1_7b_q4.sil build/web/refs/smollm2_1_7b_q4.ref.json 16

# 4. Run full Node SharedArrayBuffer WASM SIMD128 suite or Chrome 6-backend suite (use --models extended to include SmolLM2-1.7B)
make web-bench-node-suite
make web-bench-suite
node build/web/js/scripts/web/web_browser_runner.js --models extended --adaptive 1 --repeats 1 --label wave6-metal3

# 5. Stage & verify static GitHub Pages bundle (build/web/pages, < 95 MiB per file) & start HTTP/HTTPS dev server
make web-pages
make web-serve
```

### Rules & Invariants
- **Branch & Hygiene**: Stay on branch `web` until told to merge. Never commit `build/`, `models/`, or `node_modules/`. Keep `.github/workflows/ci.yml` and `scripts/github-actions-ci.yml` byte-for-byte identical (`cmp -s .github/workflows/ci.yml scripts/github-actions-ci.yml`).
- **Port Layout**: Keep shared portable C (`src/core/`, `src/layers/`, `src/compat/`) untouched; prefix all web/TypeScript files (`wasm_*`, `webgpu_*`, `webnn_*`, `web_*`) inside their matching subsystem directory (`src/backends/`, `src/core/`, `src/runtime/`, `src/bench/`, `src/ui/web/`, `scripts/web/`). Always avoid static `node:*` imports inside `src/` so browser ES modules load cleanly without a bundler.
- **Subpath Safety**: Resolve browser asset URLs through `SITE_ROOT` / `URLS` in [`src/ui/web/web_host.ts`](../../../src/ui/web/web_host.ts) (`import.meta.url`-relative) — never hardcode root-absolute `/build/...` or `/models/...` paths, which break `https://rkalz.github.io/shale/`.
- **WebNN Chrome Flags**: Headless/local Chrome WebNN testing requires `--enable-features=WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU --disable_webnn_for_npu=0` and `ignoreDefaultArgs: ['--enable-features=PdfOopif']` in Puppeteer so Puppeteer's default `--enable-features=PdfOopif` does not shadow CoreML/TFLite flags.
- **Documentation & Commits**: Keep all port docs under `docs/ports/web.md` and `docs/ports/web/`; never use quoted series labels in Mermaid `xychart-beta` (`! grep -rnE '^    (bar|line) "' *.md docs/*.md docs/ports/*.md docs/ports/*/*.md`); attribute Shale's UI and profiler conventions directly to Shale rather than console ports; commit with `--author="Rofael Aleezada <me@rofael.com>"` and `Co-authored-by: Google Antigravity <antigravity@google.com>`.

---

## 4. Hardware & Browser Lessons That Mattered (Waves 1–6)

- **Wave 6 `TokenEmbedTable` FP16 Threshold (`512 MiB` vs `64 MiB`), Transferable `SilByteSource` Slices, & Per-`GPUDevice` Pipeline Caching**:
  - Quantizing `Q4_0`-derived `token_emb` tables to FP16 at `> 64 MiB` introduced `6.5–9.3%` relative logit drift across 24 deep `SwiGLU` layers on `SmolLM2-1.7B` (`384 MiB` `token_emb`), flipping greedy argmax at `pos = 2`. Raising `COMPACT_EMB_THRESHOLD_BYTES` to `512 MiB` keeps `135M`–`1.7B` models in exact standalone FP32 (`relErr = 2.9e-4 .. 5.8e-4`, `100%` greedy parity even with `KV-FP16` cutting KV VRAM `-50%`) while still auto-compressing `> 512 MiB` ultra-large-vocab `3B+` tables (`Llama-3.2-3B` `1,503 -> 751.5 MiB` FP16).
  - Because `WasmWorkerEngine` transfers chunks returned by `SilByteSource.sliceBytes()` to a Web Worker via `postMessage(..., [chunk])`, `silSourceFromBuffer()` must always return a freshly sliced `ArrayBuffer` (`buf.slice(s, e)`), never the caller's backing buffer reference.
  - Caching compiled WGSL `GPUComputePipeline` maps per `GPUDevice` (`WeakMap<GPUDevice, ...>`) avoids recompiling 26 shaders across model switches, `Hybrid` split sweeps, and `62`-check parity suites.
  - Using WGSL 1.0 core builtins `pack2x16float` / `unpack2x16float` over `array<u32>` delivers `50%` `KV-FP16` VRAM and bandwidth savings on every WebGPU adapter without requiring the optional `shader-f16` device extension.
- **Wave 5 Inter-Token XNU `ulock_wake` Trap & `10P + 4E` Efficiency-Core Cliff**: `131K`-iteration (`~55 µs`) post-token grace spinning when `n_threads <= hwConcurrency` jumped `SmolLM2-135M` `8T` `2.80x` (`525.1 tok/s`) and `Shale-13M` `4T` `2.95x` (`3,478.0 tok/s`), while `chooseWasmThreads` (`<= 10T` on `14`-core M4 Pro) avoids spilling onto E-cores.
- **Wave 4 `T158` `20-Col` Full-16-Bit `i8x16.swizzle` & Firefox `10.0 tok/s` WebGPU Cap (Bug 1870699)**: Dual-byte `INT16` swizzle tables widened to `i32x4` hold `max|Δlogit| <= 4.77e-5`; `MessageChannel` `queue.submit([])` pumping in `awaitGpu()` bypasses Firefox's 10 Hz `mapAsync` timer.

---

## 5. Candidate Next Steps (Wave 7 Compute Roadmap, Ranked)

1. **In-Browser Speculative Decoding (`SSD`: Multi-Worker `WASM SIMD128` Draft -> `WebGPU` `B <= 16` Batched Target Verify)**:
   - Use `13,594 tok/s` `Shale-2M` `burst8` (or `3,522 tok/s` `Shale-13M` `4T`) CPU bursts to draft `K = 4..8` candidate tokens and verify all `K + 1` tokens in a single Wave 6 `GEMM_BATCH` WebGPU pass (`1x` weight read instead of `(K + 1)x`).
2. **Multi-Workgroup Split-K FlashDecoding (`pos >= 256`) & WGSL `KV-INT8` Cache**:
   - Split long-context (`ctx = 512..4096`) single-query attention across multiple workgroups per head (eliminating low-head-count GPU under-utilization at long context) and add symmetric `INT8` KV cache storage (`4x` lower KV VRAM than `FP32`).
3. **Browser Cache API / OPFS Persistent Sliced Weight Caching for `1.1B–3.2B+` Models**:
   - Persist streamed `SilByteSource` layer slices in Origin Private File System (OPFS) so second-visit loads of `1.3–3.2 GiB` models stream from local NVMe at `2+ GB/s` with zero network re-fetch.
