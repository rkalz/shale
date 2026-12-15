# Web Port (`WebAssembly SIMD128` + `SharedArrayBuffer` Pool + `WebGPU` + `Hybrid` + `WebNN`): Handoff (as of Wave 5)

## 1. Current State

- **Active Branch**: `web` (tracking `origin/web`). **Do not merge into `main` until explicitly instructed.**
- **CI & Deployment Status**:
  - **`Shale CI` (`10/10` green on `346b313`)**: `Windows MinGW`, `Xbox One S UWP`, unified `macOS ARM64 (Portable + Xbox UWP + Web Chrome/Firefox/Ladybird)`, `Linux Web (Node WASM + BPE + Smoke Bench)`, parallel `Linux Web (Headless chrome, firefox, ladybird)`, parallel `Windows Web (Headless chrome, firefox)`, and `Mermaid Chart Syntax Lint`.
  - **`Deploy Shale Web to GitHub Pages` (`2/2` green)**: Live over HTTPS at `https://rkalz.github.io/shale/` (plus `/bench.html` and `/parity.html`), bundling `shale.wasm` (`96.6 KB` unshared fallback), `shale_mt.wasm` (`111.2 KB` `SharedArrayBuffer` multi-worker SIMD128), `shale_bpe.wasm` (`18.6 KB`), `kernels/webgpu_infer.wgsl`, `coi_sw.js`, and all 6 SHA256-verified Shale `v1.0.0` release `.sil` models + `.silbpe` tokenizers + native C99 scalar `.ref.json` files (`~74 MiB` staged, all files `< 14 MiB`).
- **Local Dev Server**: `python3 scripts/web/serve_web.py` running on `http://localhost:8137/src/ui/web/index.html` and `https://localhost:8443/src/ui/web/index.html` (`COOP`/`COEP` `Cross-Origin-Isolated` headers enabled by default for `SharedArrayBuffer` + Secure Context for LAN / iPhone Safari WebGPU).
- **Local Untracked Assets (`/Users/rofael/gemini/shale/models/`)**: All 6 Shale release `.sil` models (`2M`, `13M`, `25M`), 3 external GGUF conversions (`smollm2_135m_q4`, `smollm2_360m_q4`, `tinyllama_1b_q4`), 9 `.silbpe` tokenizers (`81/81` byte-exact BPE parity), `models/manifest.json`, and 9 native scalar reference files in `build/web/refs/`.
- **Documentation**: [`docs/ports/web.md`](../web.md), [`BENCHMARKS.md`](BENCHMARKS.md), [`01-wave1-zero-regret-hybrid-and-pipelined-prefill.md`](01-wave1-zero-regret-hybrid-and-pipelined-prefill.md), [`02-wave2-single-residency-and-sliced-streaming.md`](02-wave2-single-residency-and-sliced-streaming.md), [`03-wave3-webnn-multi-browser-and-ci.md`](03-wave3-webnn-multi-browser-and-ci.md), [`04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md`](04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md), and [`05-wave5-sharedarraybuffer-multiworker-wasm-simd128-pool.md`](05-wave5-sharedarraybuffer-multiworker-wasm-simd128-pool.md), indexed in [`docs/TOC.md`](../../TOC.md).

---

## 2. Observed Baselines to Beat (Apple M4 Pro `10P+4E` `SharedArrayBuffer` `WASM SIMD128` + `Metal-3` / `CoreML ANE`)

| Model (`.sil` Split-SoA) | **Wave 5 `SAB` `WASM SIMD128`** (`auto` / peak, **`burst8`**, Prefill) | Wave 4 `1T` `WASM SIMD128` | Wave 3 `webgpu` Decode / Prefill | Wave 3 `hybrid (auto)` | Wave 3 `webnn` (`cpu` / `gpu` / `npu`) |
|---|---:|---:|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** | **`9,488.2` (`1T`) / `13,593.9` (`2T` b8)** (`11,349`–`12,822` pre) | `9,325.6–10,017.7` (`11,957` b8) | `1,732.5` / `4,207.6` | `6,219.6` / `9,259.3` | `2,265.5` / `2,358.1` / `2,109.4` |
| **`shale_13m_15k_best_t158`** | **`3,095.8–3,478.0` (`4T`) / `3,521.7` b8** (`3,616.3` pre, `9.37 GB/s`) | `2,260.3–2,278.8` (`2,355` b8) | `904.5` / `1,461.3` | `1,028.6` / `1,722.2` | `763.6` / `733.8` / `841.3`* |
| **`shale_25m_organic_v3_sft_t158`** | **`2,037.6–2,067.6` (`6T`) / `2,232.3` b8** (`2,080.9` pre, `12.51 GB/s`) | `1,151.2–1,153.8` (`1,216` b8) | `690.4` / `1,093.3` | `728.3` / `1,157.0` | `464.1` / `481.2` / `556.8` |
| **`smollm2_135m_q4`** | **`544.9–563.9` (`10T`)** (`663.9` pre, **`42.73 GB/s`**, `213.8 MiB`) | `121.7–122.3` (`181.2` pre) | `232.4` / `363.6` | `237.3` / `353.9` | `149.4` / `141.4` / `131.8`* |
| **`smollm2_360m_q4`** | **`265.2–269.4` (`10T`)** (`311.9` pre, **`54.90 GB/s`**, `430.1 MiB`) | `45.7–46.0` (`62.5` pre) | `168.1` / `229.9` | `163.8` / `225.7` | `77.1` / `80.2` / `76.1` |
| **`tinyllama_1b_q4`** | **`119.6–120.2` (`10T`)** (`140.5` pre, **`69.96 GB/s`**, `842.1 MiB`) | `16.0–16.2` (`20.9` pre) | `107.0` / `120.5` | `103.9` / `122.5` | `40.0` / `39.5` / `38.7` |

*\*Wave 5 `SAB` `WASM SIMD128` measured on Apple M4 Pro (`Node v26.15.0`, `16/16` `100%` greedy parity, `0.00e+0` bit-exact multi-thread determinism); run `make web-bench-suite` in a regular macOS Terminal (outside `/Applications` sandbox restrictions) to refresh Chrome `webgpu` + `hybrid` columns with Wave 4/5 improvements.*

---

## 3. How to Work on This

```sh
cd /Users/rofael/gemini/shale

# 1. Build freestanding shale.wasm + shale_mt.wasm (-Werror; WASM_SIMD=0 for scalar) + TypeScript & run 12/12 1T+4T parity CI gate
make web-ci

# 2. Run parallel headless Chrome + Firefox + Ladybird engine parity (incl. 4T SAB), BPE parity & UI DOM/badge audit
make web-test-browsers

# 3. Run full 6-model Node SharedArrayBuffer WASM SIMD128 suite (or pass --threads 1|2|4|6|8|10) or Chrome 6-backend suite
make web-bench-node-suite
node build/web/js/scripts/web/web_bench_cli.js --suite --threads 10
make web-bench-suite

# 4. Stage & verify static GitHub Pages bundle (build/web/pages, < 95 MiB per file)
make web-pages

# 5. Start dual HTTP (:8137) + HTTPS (:8443) local dev server (COOP/COEP Cross-Origin-Isolated enabled)
make web-serve
```

### Rules & Invariants
- **Branch & Hygiene**: Stay on branch `web` until told to merge. Never commit `build/`, `models/`, or `node_modules/`. Keep `.github/workflows/ci.yml` and `scripts/github-actions-ci.yml` byte-for-byte identical (`cmp -s .github/workflows/ci.yml scripts/github-actions-ci.yml`).
- **Port Layout**: Keep shared portable C (`src/core/`, `src/layers/`, `src/compat/`) untouched; prefix all web/TypeScript files (`wasm_*`, `webgpu_*`, `webnn_*`, `web_*`) inside their matching subsystem directory (`src/backends/`, `src/core/`, `src/runtime/`, `src/bench/`, `src/ui/web/`, `scripts/web/`). Always avoid static `node:*` imports inside `src/` so browser ES modules load cleanly without a bundler.
- **Subpath Safety**: Resolve browser asset URLs through `SITE_ROOT` / `URLS` in [`src/ui/web/web_host.ts`](../../../src/ui/web/web_host.ts) (`import.meta.url`-relative) — never hardcode root-absolute `/build/...` or `/models/...` paths, which break `https://rkalz.github.io/shale/`.
- **WebNN Chrome Flags**: Headless/local Chrome WebNN testing requires `--enable-features=WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU --disable_webnn_for_npu=0` and `ignoreDefaultArgs: ['--enable-features=PdfOopif']` in Puppeteer so Puppeteer's default `--enable-features=PdfOopif` does not shadow CoreML/TFLite flags.
- **Documentation & Commits**: Keep all port docs under `docs/ports/web.md` and `docs/ports/web/`; never use quoted series labels in Mermaid `xychart-beta` (`! grep -rnE '^    (bar|line) "' *.md docs/*.md docs/ports/*.md docs/ports/*/*.md`); attribute Shale's UI and profiler conventions directly to Shale rather than console ports; commit with `--author="Rofael Aleezada <me@rofael.com>"` and `Co-authored-by: Google Antigravity <antigravity@google.com>`.

---

## 4. Hardware & Browser Lessons That Mattered (Waves 1–5)

- **Wave 5 Inter-Token XNU `ulock_wake` Trap & `10P + 4E` Efficiency-Core Cliff**:
  - Sleeping helper workers immediately after `shale_forward` (`spin_limit = 0` when `active == 0`) incurred `T - 1` macOS XNU kernel `ulock_wait`/`ulock_wake` syscalls (`~20–40 µs`/thread) across the `5–20 µs` JS `await` gap between consecutive tokens. Adding a `131K`-iteration (`~55 µs`) post-token grace spin when `n_threads <= hwConcurrency` jumped `SmolLM2-135M` `8T` **`187.8 -> 525.1 tok/s` (`2.80x`)** and `Shale-13M` `4T` **`1,180.2 -> 3,478.0 tok/s` (`2.95x`)**, while oversubscribed 2-vCPU CI VMs (`n_threads > hwConcurrency`) use `512`-spin + `1 ms` `atomic_wait32` yields.
  - On heterogeneous `10P + 4E` Apple M4 Pro silicon, scaling peaks cleanly at **`10T` (`120.2 tok/s` `1.1B` / `69.96 GB/s`, `269.4` `360M`, `563.9` `135M`)** and drops at `12T` (`116.6` / `235.0` / `476.6`) once 2 workers spill onto Efficiency cores; `chooseWasmThreads` (`Math.min(10, Math.floor(hc * 0.75))`) saturates P-cores without E-core stragglers.
  - Exporting `--export=__stack_pointer` (`-mmutable-globals`) and assigning each helper worker a disjoint `64 KiB` bump-allocated C stack prevents silent C stack corruption across instances sharing one `WebAssembly.Memory({ shared: true })`.
- **Wave 4 `T158` `20-Col` Full-16-Bit `i8x16.swizzle` & WGSL Coalesced `Q4_0`**: Dual-byte `lo`/`hi` 16-bit (`[-32767, +32767]`) swizzle tables widened into `i32x4` + active-row FP32 `W3` achieved `max|Δlogit| <= 4.77e-5` (`< 0.5 × 1e-4`), while coalesced `u32` `nw = pcols/8` WGSL `Q4_0` loads eliminated 72% lane idleness at `d = 576`.
- **Firefox `10.0 tok/s` WebGPU Cap (Mozilla Bug 1870699) & Wave 2/3 Residency/WebNN Lessons**: `MessageChannel` `queue.submit([])` pumping in `awaitGpu()` bypasses Firefox's 10 Hz `mapAsync` timer; 1-layer `shale_load_slice` probes + `detachHostBuffer()` cut `1.1B` UI RAM `-62.6%`; and LUT-unpacked `float16` WebNN constants compile `53x` faster on CoreML MIL.

---

## 5. Candidate Next Steps (Wave 6 Compute Roadmap, Ranked)

1. **WebGPU `shader-f16` & `KV-FP16` / `KV-INT8` Split-K FlashDecoding**:
   - Adding `f16` / `int8` KV cache storage modes and multi-workgroup Split-K FlashDecoding for `pos >= 256` will halve or quarter KV VRAM and eliminate single-workgroup-per-head attention serialization at long context (`ctx = 512..2048`).
2. **In-Browser Speculative Decoding (`SSD`: Multi-Worker `WASM SIMD128` Draft -> `WebGPU` Target)**:
   - Using `13,594 tok/s` `Shale-2M` `burst8` (or `3,522 tok/s` `Shale-13M` `4T`) CPU bursts to draft `K = 4..6` candidate tokens verified in a single batched `B = K + 1` WebGPU target pass.
3. **True Batched `B = 4..16` WebGPU WGSL Prefill GEMM**:
   - Replacing per-token compute-pass loops inside `WebGpuEngine.prefill`'s 32-token single-submit encoder with tiled 2D `[B, Rows]` WGSL `GEMM_Q4` / `GEMM_T158` shaders so GPU prefill reuses weight reads across `B` prompt tokens simultaneously.
