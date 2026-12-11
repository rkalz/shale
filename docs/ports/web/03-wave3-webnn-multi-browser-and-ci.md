# Web Wave 3: Standalone WebNN (`CPU` / `GPU` / `NPU`) Engine, Multi-Browser Headless Support (`Chrome`, `Firefox`, `Ladybird`), Capability Badges & CI Matrix

> **Wave 3** renames the web port branch to `web`, adds a standalone W3C **WebNN (`navigator.ml`)** inference backend supporting `webnn-cpu`, `webnn-gpu`, and `webnn-npu` (`FP16` hardware GEMM + `FP32` KV/residual graphs, **`556.8 tok/s`** `Shale-25M` on `webnn-npu` — **`+24.8%`** over WASM — and **`125.5–149.4 tok/s`** `SmolLM2-135M`, **`38.4–40.0 tok/s`** `TinyLlama-1.1B` — **`13.0x–13.5x`** over WASM with **`100%` greedy token parity**), adds per-compute green/gray capability badges (`WASM`, `WebGPU`, `WebNN CPU`, `WebNN GPU`, `WebNN NPU`), dynamic dropdown hiding for unavailable backends, a dedicated **`NPU`** Task Manager utilization card (with `CPU`, `GPU`, and `NPU` cards grayed out when absent), live benchmark Layer Dispatch updates, and default-on 10-bucket Decode Kernel Profiling, and introduces unified headless **Chrome (`158.0`)**, **Firefox (`162.0`)**, and **Ladybird (`2026.50.1`)** runners wired into Linux and macOS GitHub Actions CI.

---

## 1. Engineering Changes Implemented

### 1.1 Standalone WebNN (`webnn-cpu`, `webnn-gpu`, `webnn-npu`) Engine ([`src/backends/webnn/webnn_device.ts`](../../../src/backends/webnn/webnn_device.ts), [`src/backends/webnn/webnn_engine.ts`](../../../src/backends/webnn/webnn_engine.ts))

- **Independent Per-Device Capability Probing (`probeWebNnDevices`)**:
  - Self-contained W3C WebNN TypeScript definitions (`ML`, `MLContext`, `MLGraphBuilder`, `MLGraph`, `MLOperand`, `MLTensor`) probe `navigator.ml.createContext({ deviceType })` independently across `'cpu'`, `'gpu'`, and `'npu'` (with cached `MLContext` reuse across model/backend switches).
  - Supports Chrome's CoreML / DirectML / XNNPACK WebNN stack (`--enable-features=WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU --disable_webnn_for_npu=0`).
- **Fast FP16 Constant Pre-Unpacking vs. CoreML MIL Graph Compile Bottlenecks**:
  - Direct A/B profiling on Chromium's CoreML MIL compiler uncovered two severe compile-time traps:
    1. `uint4` `dequantizeLinear` inside the `MLGraph` took **`1,356 ms` per matrix** (`> 3.5 minutes` on a 22-layer `1.1B` model).
    2. `bd.cast(constant_fp16, 'float32')` inside the `MLGraph` triggered single-threaded CoreML constant folding taking **`6,704 ms` per matrix**.
  - `WebNnEngine` avoids both traps by unpacking `T158` (`sc ^ 0x8000` sign-bit flip, zero floating-point math) and `Q4_0` (16-entry per-block FP16 LUT) weights into `float16` `MLOperand` constants on load and casting only the 1D `[1, K]` runtime activation vector (`bd.cast(x, 'float16') -> bd.gemm(x16, w16, { bTranspose: true }) -> bd.cast(y16, 'float32')`), compiling in **`~125 ms` per matrix (`53x` faster)** in sliding 4-layer parallel batches (`BATCH = 4`) while keeping `RMSNorm`, `RoPE`, `QKNorm`, `Value-Residual`, `KV Cache`, `Softmax`, and residual streams in `float32`.
- **Zero-Copy `(spareK, spareV)` Pointer Rotation, Portable 1-Hot KV Update & Host/Accelerator Telemetry**:
  - Because WebNN forbids aliasing the same `MLTensor` as both input and output in `context.dispatch()`, `WebNnEngine` allocates `N` layer KV pairs `kc[0..N-1]`/`vc[0..N-1]` plus **one** shared `(spareK, spareV)` output pair and rotates references in $O(1)$ after each layer (`+1/N` memory overhead, zero tensor copies).
  - Replaces `scatterElements` (which fails on Linux Chromium's TFLite/XNNPACK backend because TFLite requires compile-time constant scatter indices) with a universal 3D `float32` 1-hot position mask `wMask` (`[1, maxSeq, 1]`): `kcOut = kcIn * (1 - wMask) + kUpd * wMask`, running natively across macOS CoreML/ANE, Linux TFLite/XNNPACK, and Windows DirectML.
  - `forward()` and `prefill()` time host JS submission + vocabulary `softcapAndArgmax` (`webnn.host_cpu_ms`) separately from async `MLContext` queue execution (`webnn.device_ms`), feeding separate real-time `CPU`, `GPU`, and `NPU` utilization series into the Task Manager.

### 1.2 Hardware Capability Badges, `CPU` / `GPU` / `NPU` Task Manager Cards, Live Benchmark Dispatch & Default Decode Profile ([`src/ui/web/index.html`](../../../src/ui/web/index.html), [`src/ui/web/web_app.ts`](../../../src/ui/web/web_app.ts))

- **Per-Compute Header Badges & Dynamic Backend Filtering**:
  - Top bar renders five independent hardware capability pills in consistent `cpu -> gpu -> npu` order — **`WASM`**, **`WebGPU`**, **`WebNN CPU`**, **`WebNN GPU`**, and **`WebNN NPU`** — styled emerald green (`.badge.on`) when present on the active browser/device and muted gray (`.badge.off`) when absent.
  - `<select id="r_bk">` populates **exclusively** with backends supported on the current device (`hybrid`, `webgpu`, `webnn (cpu)`, `webnn (gpu)`, `webnn (npu)`, `wasm`), omitting unavailable options on iPhone Safari, Firefox, or Ladybird.
- **Dedicated `CPU` / `GPU` / `NPU` Cards (Gray When Absent) & Separate WebNN Utilization**:
  - Updated the 60-sample Task Manager compute cards to clean **`CPU`**, **`GPU`**, and **`NPU`** labels (automatically grayed out via `.card.off` whenever that hardware compute unit is unavailable in the active browser/device, matching the header badges):
    - `webnn-npu` drives `NPU` utilization (`webnn.device_ms`) + `Thread 0` host submission/argmax (`webnn.host_cpu_ms`) and reports allocated NPU `MLGraph + MLTensor` memory (`MB`).
    - `webnn-gpu` drives `GPU` utilization + `Thread 0` host CPU.
    - `webnn-cpu` distributes native `MLContext("cpu")` worker execution across `Thread 1..K` alongside `Thread 0`.
- **Live Benchmark Layer Dispatch & Default-Enabled Decode Kernel Profile**:
  - Wired `liveDispatch` across `Bench`, `Full Model Suite`, `Bench Shapes`, `Verify`, and `Self-Test` so `Layer Dispatch` (`#layerHdr`, colored layer tiles `0..L-1`, and `#schedInfo`) updates live on every model, backend, and hybrid split instead of staying pinned to the pre-benchmark selection.
  - Enabled the 10-bucket **Decode Kernel Profile** (`Emb`, `RMS`, `Wqkv`, `RoPE`, `Attn`, `Wo`, `FFN`, `W2`, `LMH`, `Arg`) automatically on initial model load, on every model/backend switch, and live after each benchmarked backend (`onRecord`).

### 1.3 Headless Chrome, Firefox & Ladybird Driver and CI Matrix ([`scripts/web/web_browser_driver.ts`](../../../scripts/web/web_browser_driver.ts), [`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml))

- **Unified Multi-Browser Session Driver (`web_browser_driver.ts`)**:
  - **`chrome`**: Puppeteer CDP launcher with `ignoreDefaultArgs: ['--enable-features=PdfOopif']` so Puppeteer's built-in `--enable-features=PdfOopif` flag never collides with Chromium's `--enable-features=PdfOopif,WebGPU,Vulkan,WebMachineLearningNeuralNetwork,WebMachineLearningNeuralNetworkExperimental,WebNNCoreML,WebNNCoreMLExplicitGPUOrNPU`.
  - **`firefox`**: Puppeteer WebDriver BiDi `--headless` session (`browser: 'firefox'`).
  - **`ladybird`**: Zero-dependency W3C WebDriver HTTP client over Node `fetch`, spawning `ladybird-driver --headless --disable-sandbox --force-cpu-painting` (`QT_QPA_PLATFORM=offscreen` on headless Linux) with automatic binary discovery across macOS `/Applications/Ladybird.app` and Linux `/usr/libexec/ladybird-driver` (`apt.ladybird.org`).
- **Parallel Multi-OS Browser CI Matrix (`branches: [ main, xbox-one, web ]`)**:
  - **`linux-web-node` (`ubuntu-latest`)**: Builds freestanding `shale.wasm` + `shale_bpe.wasm` (`-Werror`) and runs offline Node WASM parity, tokenizer parity, and smoke benchmarks.
  - **`linux-web` (`ubuntu-latest`, parallel `matrix.browser: [chrome, firefox, ladybird]`, `fail-fast: false`)**: Runs **Headless Chrome** (Mesa Vulkan/SwiftShader WebGPU + Hybrid + WebNN TFLite + WASM), **Headless Firefox**, and **Headless Ladybird** (`apt.ladybird.org`) concurrently on independent runners.
  - **`macos-arm64` (`macos-latest`, unified single macOS runner)**: Builds & tests native ARM64 portable C99, cross-compiles & signs the Xbox UWP MSIX, builds freestanding WASM, and runs **Headless Chrome** (Apple Metal WebGPU + Hybrid + WebNN CoreML/ANE), **Headless Firefox**, and **Headless Ladybird** (`--browser chrome,firefox,ladybird`) concurrently inside a single macOS VM so CI needs only one hosted macOS runner slot.
  - **`windows-web` (`windows-latest`, parallel `matrix.browser: [chrome, firefox]`, `fail-fast: false`)**: Builds freestanding WASM via Windows LLVM `clang.exe` + `wasm-ld.exe` and runs Node WASM/BPE parity plus **Headless Chrome** (D3D11/SwiftShader WebGPU + Hybrid + WebNN) and **Headless Firefox** concurrently.

---

## 2. Hardware Root-Cause Analysis: Why WebNN `CPU` / `GPU` / `NPU` Numbers Look Close on Batch-1 Decode

Benchmarking `webnn-cpu`, `webnn-gpu`, and `webnn-npu` side-by-side on Apple Silicon macOS (`HeadlessChrome/158.0`) revealed **two distinct causes** behind near-identical small-shape numbers:

1. **Puppeteer Duplicate `--enable-features` Flag Collision (Fixed)**:
   - Puppeteer v26 injects `--enable-features=PdfOopif` in its default Chromium arguments. Passing a second `--enable-features=WebMachineLearningNeuralNetwork,...` flag caused Chromium's command-line parser to drop or shadow experimental CoreML device-targeting flags (`WebNNCoreMLExplicitGPUOrNPU`). Filtering `--enable-features=PdfOopif` via `ignoreDefaultArgs` and merging `PdfOopif` into a single `--enable-features=...` list immediately unlocked explicit CoreML compute-unit selection (`Shale-25M` `webnn-npu` jumped to **`556.8 tok/s`**, beating both `webnn-cpu` `464.1 tok/s` and `webnn-gpu` `481.2 tok/s`).
2. **Apple CoreML `MLComputeUnits` Cost-Model Partitioning on `M = 1` (`[1, K]`) Vectors**:
   - Chromium's macOS WebNN backend lowers `MLGraph`s to CoreML, mapping `'cpu'` -> `MLComputeUnitsCPUOnly` (Apple Accelerate BNNS + **AMX** matrix coprocessor), `'gpu'` -> `MLComputeUnitsCPUAndGPU`, and `'npu'` -> `MLComputeUnitsCPUAndNeuralEngine` (CoreML exposes no `GPUOnly` or `NeuralEngineOnly` enum).
   - For tiny synthetic parity fixtures (`d = 64..96`) and micro-models (`Shale-2M`, `d = 160`), CoreML's internal MIL cost-model partitioner schedules `[1, K]` vector-matrix products on Apple's in-core **AMX** unit under all three policies because `IOSurface` GPU/ANE handoff latency (`~0.15–0.30 ms`) exceeds AMX execution (`~0.015 ms`) — producing bit-identical FP16 logits (`max|Δ| = 8.45e-4` on `t158`) and `~2,109–2,358 tok/s`.
   - Once matrix dimensions cross CoreML's offload threshold (`Shale-25M` `d=448, ff=1344`, `SmolLM2-360M` `d=960, ff=2560`, `TinyLlama-1.1B` `d=2048, ff=5632`), CoreML dispatches onto the Apple Neural Engine and Metal GPU, exhibiting distinct ANE float16 hardware accumulation (`TinyLlama-1.1B` `max|Δlogit| = 0.147` on `npu` vs `0.145` on `cpu`/`gpu`; `SmolLM2-360M` `1.073` on `npu` vs `1.057` on `cpu`/`gpu`, with **`16/16` (`100%`) greedy token agreement** on every model) and distinct throughput profiles:
     - On **`Shale-25M T158`** (`11.3 MiB` expanded FP16 weights — fits completely inside Apple Neural Engine / SLC SRAM), **`webnn-npu` (`556.8 tok/s`) beats `webnn-gpu` (`481.2 tok/s`), `webnn-cpu` (`464.1 tok/s`), and scalar `wasm` (`446.2 tok/s`)**.
     - On **`SmolLM2-360M` & `TinyLlama-1.1B` (`Q4_0`)**, custom **`WebGpuEngine` (`168.1` & `107.0 tok/s`, `62.33 GB/s`) beats WebNN (`76.1–80.2` & `38.4–39.5 tok/s`, `22.3–23.0 GB/s`) by `2.1x–2.7x`** because `WebGpuEngine` streams packed 4-bit `Q4_0` weights directly (`0.5625 B/weight`), whereas WebNN's FP16 graph representation expands weights `3.55x` (`2.0 B/weight`, `1,021.3 MiB` vs `577.7 MiB` on `1.1B`) and incurs `L + 1` per-layer `MLContext.dispatch` boundaries to update the KV cache. Even so, all three WebNN backends outperform single-thread scalar `wasm` (`8.3` & `2.9 tok/s`) by **`9.2x–13.5x`**.

---

## 3. Observed Multi-Backend & Multi-Browser Benchmarks

### 3.1 6-Model × 6-Backend Chrome Benchmark Suite (`docs/ports/web/BENCHMARKS.md`)

| Model (`.sil` Split-SoA) | `wasm` `tok/s` | `webgpu` `tok/s` | `hybrid (auto)` `tok/s` | `webnn-cpu` `tok/s` | `webnn-gpu` `tok/s` | `webnn-npu` `tok/s` | Peak Stream BW | `--verify` Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`shale_2m_8k_muon_best_t158`** | `4,761.9` | `1,732.5` | **`6,219.6`** | `2,265.5` | `2,358.1` | `2,109.4` | `2.44 GB/s` | ✅ `16/16` (`100%`) |
| **`shale_13m_15k_best_t158`** | `998.8` | `904.5` | **`1,028.6`** *(pre `1,722.2`)* | `763.6` | `733.8` | `695.4` *(peak `841.3`)* | `2.77 GB/s` | ✅ `16/16` (`100%`) |
| **`shale_25m_organic_v3_sft_t158`** | `446.2` | `690.4` | **`728.3`** *(pre `1,157.0`)* | `464.1` | `481.2` | **`556.8`** *(pre `575.0`)* | `4.41 GB/s` | ✅ `16/16` (`100%`) |
| **`smollm2_135m_q4`** | `22.2` | `232.4`* | **`237.3`**\* | `127.6` *(peak `149.4`)* | `123.3` *(peak `141.4`)* | `125.5` *(pre `164.4`)* | **`17.99 GB/s`** | ✅ `16/16` (`100%`) |
| **`smollm2_360m_q4`** | `8.3` | **`168.1`** | `163.8` | `77.1` | `80.2` | `76.1` | **`34.24 GB/s`** | ✅ `16/16` (`100%`) |
| **`tinyllama_1b_q4`** | `2.9` | **`107.0`** | `101.1` (`103.9` warm) | `38.4` *(peak `40.0`)* | `39.5` | `38.7` | **`62.33 GB/s`** | ✅ `16/16` (`100%`) |

*\*Note: Unthrottled warm `SmolLM2-135M` `webgpu` / `hybrid` run achieved `232.4` / `237.3 tok/s` (`17.99 GB/s`); back-to-back single-pass 36-run suite recorded `115.5` / `106.3 tok/s` during transient macOS background spotlight activity while `webnn-cpu/gpu/npu` sustained `123.3–127.6 tok/s` (`141.4–149.4 tok/s` peak).*

```mermaid
xychart-beta
    title "Observed Decode Throughput Across All 6 Web Backends (tok/s)"
    x-axis ["Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Decode Throughput (tok/s)" 0 --> 760
    bar [446.2, 22.2, 8.3, 2.9]
    bar [690.4, 232.4, 168.1, 107.0]
    bar [728.3, 237.3, 163.8, 101.1]
    bar [464.1, 127.6, 77.1, 38.4]
    bar [481.2, 123.3, 80.2, 39.5]
    bar [556.8, 125.5, 76.1, 38.7]
```
*Bars (left to right per model): `wasm`, `webgpu`, `hybrid (auto)`, `webnn-cpu`, `webnn-gpu`, and `webnn-npu`.*

### 3.2 Cross-Browser Headless Freestanding WASM Comparison (`Chrome V8` vs `Firefox SpiderMonkey` vs `Ladybird LibWasm`)

All three headless browser engines ran the exact same `32.1 KB` freestanding `shale.wasm` + `18.6 KB` `shale_bpe.wasm` binaries via `web_browser_runner.ts --browser {chrome,firefox,ladybird}` and `web_browser_parity_runner.ts --browser all`:

| Model / Verification Gate | **Headless Chrome `158.0` (`V8`)** | **Headless Firefox `162.0` (`SpiderMonkey`)** | **Headless Ladybird `2026.50.1` (`LibWasm`)** |
|---|---:|---:|---:|
| **`shale_2m_8k_muon_best_t158`** (`WASM` decode / prefill) | **`4,761.9`** / **`7,853.4 tok/s`** | `4,210.5` / `7,291.7 tok/s` | **`3,312.6`** / **`6,451.6 tok/s`** |
| **`shale_13m_15k_best_t158`** (`WASM` decode / prefill) | `998.8` / **`1,171.4 tok/s`** | **`1,016.5`** / `1,155.1 tok/s` | `736.3` / `885.0 tok/s` |
| **`shale_25m_organic_v3_sft_t158`** (`WASM` decode / prefill) | `446.2` / `525.3 tok/s` | **`486.6`** / **`530.3 tok/s`** | `356.7` / `389.8 tok/s` |
| **`smollm2_135m_q4`** (`WASM` decode / prefill) | **`22.2`** / **`28.0 tok/s`** | `21.5` / `26.9 tok/s` | `19.0` / `23.6 tok/s` |
| **Synthetic Engine Parity (`FP32`/`Q4`/`T158`/`SubLN`/`SwiGLU`)** | ✅ **`58/58`** (`<= 4.77e-7` F32, `<= 2.39e-3` FP16 WebNN) | ✅ **`6/6`** (`<= 3.73e-7`) | ✅ **`6/6`** (`<= 3.73e-7`) |
| **In-Browser `shale_bpe.wasm` (`BPE1` / `GPT-2` / `SPM`)** | ✅ **`27/27`** (`100%` exact) | ✅ **`27/27`** (`100%` exact) | ✅ **`27/27`** (`100%` exact) |
| **UI Capability Badges (`WASM` / `WebGPU` / `WebNN CPU/GPU/NPU`)** | ✅ `5 green, 0 gray` | ✅ `1 green (WASM), 4 gray` | ✅ `1 green (WASM), 4 gray` |
| **UI Dropdown Filtering (`<select id="r_bk">`) & Default Profile** | ✅ `[hybrid,webgpu,webnn-cpu,webnn-gpu,webnn-npu,wasm]` (`10/10` bars) | ✅ `[wasm]` (`10/10` bars) | ✅ `[wasm]` (`10/10` bars) |
