# Porting Shale to the Web (`WebAssembly` + `WebGPU` + Dynamic Hybrid Inference)

> **Target**: Modern Web Browsers (`WebAssembly` `wasm32` + `WebGPU` WGSL Compute) & Headless Node/Chromium CI  
> **Scope**: Inference-only (`FP32`, `Q4_0`, `T158`; `ReLU^2-GLU` & `SwiGLU`; `SubLN`, `QKNorm`, `Value-Residual`, `Softcap`; `BPE1` / `GPT-2` / `SentencePiece` `.silbpe` tokenizers) — zero training code  
> **Build Toolchain**: Zero-Emscripten `clang --target=wasm32` + `wasm-ld` (`32.6 KB` `shale.wasm`, `18.7 KB` `shale_bpe.wasm`) + strict TypeScript (`tsc`)  
> **Observed Highlights (Apple Silicon Metal-3 / Chromium WebGPU + Node v26)**: **`5,333.3 tok/s`** (`Shale-2M T158` Hybrid auto, **`5,977.2`** Node WASM), **`1,059.6 tok/s`** (`Shale-13M T158` WASM, **`1,612.9 tok/s`** WebGPU prefill), **`682.3 tok/s`** (`Shale-25M T158` WebGPU, **`1.41x`** vs WASM, **`1,102.9 tok/s`** prefill), **`234.3 tok/s`** (`SmolLM2-135M Q4_0` WebGPU, **`8.09x`** vs WASM), **`171.7 tok/s`** (`SmolLM2-360M Q4_0` Hybrid auto, **`15.70x`** vs WASM, `34.98 GB/s`), **`105.2–107.0 tok/s`** (`TinyLlama-1.1B Q4_0` WebGPU, **`27.45x`** vs WASM, **`61.25–62.31 GB/s`**), **`100%` greedy parity** across synthetic & 6-model pretrained suite, and **`54/54` (`100%`) byte-exact tokenizer parity** across `BPE1`, `GPT-2`, and `SentencePiece` vocabularies.

---

## 1. Observed Performance & Parity Snapshot (`make web-bench-suite`)

All numbers below were measured directly via `web_browser_runner.ts --suite` (`HeadlessChrome` with `WebGPU` `apple metal-3`, `COOP`/`COEP` high-resolution timers, and `timestamp-query` enabled) and `web_bench_cli.ts` (Node v26 `wasm`) against native `cpu_scalar` reference logits (`make web-refs`). Full per-model latency distributions and 10-bucket `0.001 ms` kernel profiles are recorded in [`docs/ports/web/BENCHMARKS.md`](web/BENCHMARKS.md).

| Model (`.sil` Split-SoA) | Quant & Shape | Streamed / Token | `wasm` Decode / Prefill | `webgpu` Decode / Prefill | `hybrid (auto)` Decode | Peak Stream BW | `--verify` Max `\|Δlogit\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shale_2m_8k_muon_best`** | `T158` (`d=160, L=4, V=4096`) | `0.37 MiB` | `5,161.3` (`5,977.2` Node) / **`8,823.5 tok/s`** | `1,839.1` / `4,285.7 tok/s` | **`5,333.3 tok/s`** | `2.35 GB/s` | `8.6e-6` (`100%`) |
| **`shale_13m_15k_best`** | `T158` (`d=320, L=10, V=4096`) | `2.57 MiB` | **`1,059.6`** (`1,132.8` Node) / `1,200.0 tok/s` | `911.7` / **`1,612.9 tok/s`** | `1,015.9 tok/s` | `3.05 GB/s` | `9.5e-6` (`100%`) |
| **`shale_25m_organic_v3_sft`** | `T158` (`d=448, L=12, V=4096`) | `5.77 MiB` | `483.4` (`508.8` Node) / `545.5 tok/s` | **`682.3`** (**`1.41x`**) / **`1,102.9 tok/s`** | `600.4 tok/s` | `4.13 GB/s` | `1.0e-5` (`100%`) |
| **`smollm2_135m_q4`** | `Q4_0` (`d=576, L=30, V=49152`) | `72.28 MiB` | `29.0` / `36.7 tok/s` | **`234.3`** (**`8.09x`**) / **`344.0 tok/s`** | `195.3 tok/s` | **`17.76 GB/s`** | `7.1e-5` (`100%`) |
| **`smollm2_360m_q4`** | `Q4_0` (`d=960, L=32, V=49152`) | `194.30 MiB` | `10.9` / `12.6 tok/s` | `163.2` / **`228.0 tok/s`** | **`171.7 tok/s`** (**`15.70x`**) | **`34.98 GB/s`** | `6.4e-5` (`100%`) |
| **`tinyllama_1b_q4`** | `Q4_0` (`d=2048, L=22, V=32000`) | `555.27 MiB` | `3.8` / `4.0 tok/s` | **`105.2`** (**`27.45x`**) / **`126.4 tok/s`** | `94.9 tok/s` | **`61.25 GB/s`** | `3.3e-5` (`100%`) |

```mermaid
xychart-beta
    title "Browser Decode Throughput: WASM vs WebGPU Across 6-Model Suite (tok/s)"
    x-axis ["Shale-13M T158", "Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Decode Throughput (tok/s)" 0 --> 1100
    bar [1059.6, 483.4, 29.0, 10.9, 3.8]
    bar [911.7, 682.3, 234.3, 163.2, 105.2]
```
*Bars (left to right): `wasm` freestanding CPU decode (`tok/s`), `webgpu` WGSL compute decode (`tok/s`).*

---

## 2. Execution Architecture & Repository Layout

```mermaid
flowchart LR
    SIL[".sil Split-SoA Blob + .silbpe Tokenizer"] --> TOK["shale_bpe.wasm (Unmodified src/core/bpe.c)"]
    TOK --> REG["web_registry.ts (Engine Registry & 1-Token Warmup)"]
    REG --> WASM["wasm: wasm_engine.c (All Layers + lm_head in Linear Memory)"]
    REG --> WGPU["webgpu: webgpu_engine.ts + kernels/webgpu_infer.wgsl"]
    REG --> HYB["hybrid: LoadBalancer (Layers 0..s-1 WebGPU -> Layers s..N-1 WASM + Live KV Migration)"]
    WASM --> UI["src/ui/web/ (Task Manager + Control Panel + 10-Bucket Decode Profiler)"]
    WGPU --> UI
    HYB --> UI
```

Following Shale's modular port conventions, all shared portable C files (`src/core/`, `src/layers/`, `src/compat/`) remain completely untouched, while every browser/TypeScript file is explicitly labeled (`wasm_*`, `webgpu_*`, `web_*`) inside its matching subsystem directory:

| Subsystem | Files | Responsibility |
| :--- | :--- | :--- |
| **WASM Inference & Tokenizer (`C99`)** | [`src/backends/wasm/wasm_engine.c`](../../src/backends/wasm/wasm_engine.c), [`wasm_bpe.c`](../../src/backends/wasm/wasm_bpe.c), [`libc/`](../../src/backends/wasm/libc/) | Freestanding `wasm32` transformer engine (layer-granular `embed` / `layers[l0,l1)` / `head` + 10-bucket profiler) and freestanding libc shim compiling unmodified [`src/core/bpe.c`](../../src/core/bpe.c). |
| **WASM TypeScript Hosts** | [`src/backends/wasm/wasm_host.ts`](../../src/backends/wasm/wasm_host.ts), [`wasm_worker.ts`](../../src/backends/wasm/wasm_worker.ts), [`wasm_worker_host.ts`](../../src/backends/wasm/wasm_worker_host.ts), [`wasm_tokenizer.ts`](../../src/backends/wasm/wasm_tokenizer.ts) | Zero-copy linear-memory loader, dedicated off-main-thread Web Worker WASM host (`16 MiB` transferable chunked load + instant `worker.terminate()` RAM free), KV accessors, and `TokenStream`. |
| **WebGPU Compute Engine & WGSL** | [`src/backends/webgpu/webgpu_engine.ts`](../../src/backends/webgpu/webgpu_engine.ts), [`webgpu_device.ts`](../../src/backends/webgpu/webgpu_device.ts), [`kernels/webgpu_infer.wgsl`](../../kernels/webgpu_infer.wgsl) | Runtime-loaded `@kernel` WGSL shaders (`FP32`/`Q4_0`/`T158` GEMV, `RMSNorm`, `RoPE+QKNorm`, `KV_STORE+VRes`, `GQA Attention`, `ReLU^2`/`SwiGLU`), pre-recorded dispatch plan, `timestamp-query` profiler, and `GPUBuffer.destroy()` lifecycle. |
| **Dynamic Hybrid Engine** | [`src/backends/web_hybrid/web_hybrid_engine.ts`](../../src/backends/web_hybrid/web_hybrid_engine.ts) | Online `LoadBalancer` (`split: 'auto'`), runtime CPU/GPU layer splitting (`0..N`), and bidirectional KV-cache migration (`migrate`). |
| **Backend Interface & Registry** | [`src/backends/web_backend.ts`](../../src/backends/web_backend.ts), [`web_registry.ts`](../../src/backends/web_registry.ts) | `Engine` interface, canonical 10-bucket `[DECODE-PROF]` keys (`Emb`, `RMS`, `Wqkv`, `RoPE`, `Attn`, `Wo`, `FFN`, `W2`, `LMH`, `Arg`), telemetry wrapping, and 1-token GPU warmup on load. |
| **Format, Generation & Telemetry** | [`src/core/web_silicon_format.ts`](../../src/core/web_silicon_format.ts), [`src/runtime/web_generate.ts`](../../src/runtime/web_generate.ts), [`web_telemetry.ts`](../../src/runtime/web_telemetry.ts) | Zero-copy `.sil` parser, `.sil`/`.silbpe` header probers, direct in-browser synthetic `.sil` generator (`--self-test` / `--bench-shapes`), repetition-penalized generator, and phase/gauge telemetry. |
| **Benchmarks, Parity & Reports** | [`src/bench/web_bench.ts`](../../src/bench/web_bench.ts), [`web_parity.ts`](../../src/bench/web_parity.ts), [`web_report.ts`](../../src/bench/web_report.ts) | Platform-agnostic benchmark runner (`decode`/`prefill` `tok/s`, `p50`/`p95`/`p99`, effective `GB/s`, `--verify`, 10-bucket `--profile`), hybrid split sweeps, and baseline regression renderer. |
| **Web Control & Task Manager UI** | [`src/ui/web/index.html`](../../src/ui/web/index.html), [`web_app.ts`](../../src/ui/web/web_app.ts), [`bench.html`](../../src/ui/web/bench.html), [`parity.html`](../../src/ui/web/parity.html) | Full-viewport split Task Manager (5 live 60-sample hardware graphs, active CPU/GPU utilization, layer dispatch map, 10-bucket kernel profile) + tabbed Control Panel (`Run & Chat`, `Bench & Shapes`, `Models & I/O`) and live console. |
| **Build & Automation Scripts** | [`scripts/web/`](../../scripts/web/), [`scripts/fetch_models.sh`](../../scripts/fetch_models.sh) | `build_wasm.sh`, `fetch_external_models.sh`, `make_manifest.sh`, `gen_reference.c`, `gen_tokenizer_ref.c`, Node CLIs (`web_bench_cli.ts`, `web_parity_cli.ts`, `web_tokenizer_cli.ts`, `web_analyze_cli.ts`), and Puppeteer headless Chrome runner (`web_browser_runner.ts`). |

All compiled artifacts (`build/web/shale.wasm`, `build/web/shale_bpe.wasm`, `build/web/js/`, `build/web/fixtures/`, `build/web/refs/`, `build/web/results/`) and model weights (`models/`) remain untracked.

---

## 3. Engine Design Deep-Dive

### 3.1 Freestanding WebAssembly Engine (`wasm_engine.c`)

- **Zero Emscripten / Zero System Libc**: Compiled directly with `clang --target=wasm32 -nostdlib -ffreestanding -mbulk-memory -msimd128` and linked via `wasm-ld` into a self-contained **`32.6 KB`** module (`build/web/shale.wasm`). Hardware square-root and absolute value lower directly to native WASM `f32.sqrt` and `f32.abs` instructions (`__builtin_sqrtf`, `__builtin_fabsf`), while transcendentals (`expf`, `tanhf`, `powf`, `sinf`, `cosf`) are imported from `Math.*`.
- **Zero-Copy `.sil` Weight Addressing**: `shale_load(ptr, len)` validates the 64-byte `SilConfig` header and points every `Mat` (`qs`, `scales`, `f32`) directly into the `.sil` buffer placed in WASM linear memory by the host — zero weight duplication and zero deserialization overhead.
- **Bespoke `T158` `T-MAC` LUT & `ReLU^2` Zero-Skipping**: Mirrors [`cpu_scalar.c`](../../src/backends/cpu/cpu_scalar.c) op-for-op, building the `243`-entry 5-trit activation LUT once per input vector (`wq`/`wk`/`wv` share a single LUT build; `ReLU^2` gate zeros skip `w3` rows completely and record live FFN sparsity).
- **Layer-Granular Entry Points**: Exposes `shale_embed(token)`, `shale_layers(pos, l0, l1)`, `shale_head()`, and `shale_kv_ptr(which, layer)` so the host can execute any contiguous slice of transformer layers on the CPU and migrate KV rows cleanly.

### 3.2 Unmodified Native BPE Tokenizer in WASM (`wasm_bpe.c` + `libc/`)

Rather than re-implementing `BPE1`, GPT-2 ByteLevel BPE, and SentencePiece merge-priority rules in TypeScript (risking subtle Unicode/whitespace divergences), [`wasm_bpe.c`](../../src/backends/wasm/wasm_bpe.c) compiles the **unmodified [`src/core/bpe.c`](../../src/core/bpe.c)** against a minimal 135-line freestanding shim ([`src/backends/wasm/libc/wasm_libc.c`](../../src/backends/wasm/libc/wasm_libc.c)):

- Provides a 16-byte-aligned free-list `malloc`/`free`/`realloc` over `__builtin_wasm_memory_grow`, non-recursive heapsort `qsort`, `string.h`/`ctype.h`, and a single read-only in-memory `FILE` stream so `bpe_load()` parses `.silbpe` buffers straight from RAM.
- Verified via [`web_tokenizer_cli.ts`](../../scripts/web/web_tokenizer_cli.ts) against native C [`gen_tokenizer_ref.c`](../../scripts/web/gen_tokenizer_ref.c): **`54/54` (`9/9` test strings × `6` `.silbpe` files — `BPE1 4K`, `Organic 4K`, `Organic v3 8K`, `SmolLM2 GPT-2 49K`, `TinyLlama SentencePiece 32K`) match 100% token-for-token**.

### 3.3 WebGPU Compute Engine (`webgpu_engine.ts` + `kernels/webgpu_infer.wgsl`)

- **Runtime-Loaded WGSL Kernels**: Just as the OpenCL and D3D12 backends load kernel sources from `kernels/`, the WebGPU backend fetches [`kernels/webgpu_infer.wgsl`](../../kernels/webgpu_infer.wgsl) and compiles its 9 `@kernel` sections asynchronously via `createComputePipelineAsync`:
  - `GEMV_FP32`, `GEMV_Q4`, `GEMV_T158`: 1 workgroup (`64` lanes) per output row with 2D workgroup indexing (`row = wid.y * 65535 + wid.x`) so large vocabularies (`V = 49,152` or `151,936`) never hit WebGPU's `65535` per-dimension dispatch cap. Split-SoA `qs[]` bytes and IEEE-754 FP16 `scales[]` (`unpack2x16float`) stream from `array<u32>` storage buffers.
  - `RMSNORM` (`256`-lane parallel reduction), `ROPE_QK` (fused split-half RoPE + optional per-head `QKNorm`), `KV_STORE` (optional `Value-Residual` `0.5*(V + V_0)` + FP32 KV cache write), `ATTENTION` (1 workgroup per query head, parallel max/sum online softmax + GQA value accumulation), `GLU` (`mode=0` `ReLU^2-GLU`, `mode=1` `SwiGLU`), and `ADD` (residual stream accumulate).
- **Pre-Recorded Dispatch Plan & 1-Token Warmup**: All bind groups and uniform buffers are pre-built once at load time into `ops[]` indexed by `layerStart[0..L]`. `createEngine()` runs one warmup token (`forward(0, 0)` + `resetKv()`) during model load so Dawn/Metal/DX12 shader JIT compilation is never counted inside generation `tok/s`.
- **Shared `GPUDevice`, Firefox `POLL_TIME_MS = 100` Workaround & Explicit VRAM Reclamation**: `requestDevice()` caches a single `GPUDevice` across model/backend switches (with tiered limit fallbacks for iOS Safari), `awaitGpu()` works around Mozilla Bug 1870699 (`dom/webgpu/ipc/WebGPUParent.cpp`'s 100 ms / 10 Hz `mapAsync` polling timer) via a zero-cost `MessageChannel` `queue.submit([])` poll pump on Firefox (`10.0 tok/s -> 833.9 tok/s` on `Shale-2M`, `158.5 tok/s` on `SmolLM2-135M`), and `WebGpuEngine.destroy()` destroys every allocated `GPUBuffer` immediately when switching models or running multi-shape benchmark sweeps.

### 3.4 Dynamic Hybrid Load Balancer & Live KV Migration (`web_hybrid_engine.ts`)

In `hybrid` mode (`split: 'auto'`, the default when WebGPU is present), layers `[0, s)` execute on WebGPU while layers `[s, N)` (and `lm_head` when `s < N`) execute on WASM:

1. **Single Handoff Per Token**: At most one vector (`d_model` floats, plus `kv_dim` floats for `V0` when `SIL_FLAG_VRES` is set) crosses the GPU→CPU boundary per token. At the extremes, `s = N` runs the entire forward pass + `lm_head` on WebGPU (`0` WASM layers), while `s = 0` runs `100%` in WASM (`0` GPU submits).
2. **Online Least-Squares Cost Model (`LoadBalancer`)**:
   - Models GPU segment latency as $T_{\text{GPU}}(s) \approx a + b \cdot s$ (capturing fixed WebGPU queue submit + `mapAsync` readback latency $a$ separately from per-layer GPU compute $b$) via online least-squares over recent observations, alongside an EMA of full-GPU decode $T_{\text{GPU,full}}$ (`s = N`) and CPU per-layer / `lm_head` costs ($b_{\text{CPU}}, h_{\text{CPU}}$).
   - Runs a 9-step 3-point calibration (`mid`, `N`, `0`), re-evaluates $\arg\min_{s \in [0, N]} \hat{T}(s)$ every 8 tokens with a `5%` hysteresis threshold to prevent thrashing, and periodically probes neighboring splits to adapt to thermal or background load shifts.
3. **Bidirectional KV-Cache Migration (`migrate`)**: Whenever `s` moves from `s_old` to `s_new` at sequence position `pos > 0`, only the layers changing ownership (`l in [min(s_old, s_new), max(s_old, s_new))`) copy their `[0, pos)` K/V slices (`wasm.readKv` -> `gpu.writeKv` or `gpu.readKv` -> `wasm.writeKv`), preserving exact attention state mid-generation. Verified bit-accurately under adversarial per-token migration schedules (`[N, 0, 1, N-1, 0, N, 1]`).

---

## 4. Hardware Root-Cause Analysis: Small-Model WASM Win vs. `27.4x` Large-Model WebGPU Win

Comparing `Shale-2M`/`13M` against `SmolLM2-135M`/`360M` and `TinyLlama-1.1B` highlights a classic dispatch-latency vs. memory-bandwidth crossover:

1. **Sub-3 MB Active Footprint (`Shale-2M` `0.37 MiB`, `Shale-13M` `2.57 MiB`) — Dispatch-Latency Bound**:
   - The entire active weight set fits inside CPU L2 / Apple Silicon SLC cache, allowing single-thread freestanding WASM (`T-MAC` 256-entry float LUT) to sustain `2.35–2.89 GB/s` (`0.17 ms/tok` on `2M`, `0.98 ms/tok` on `13M`) with zero async IPC.
   - Hardware GPU `timestamp-query` profiling on `Shale-2M` (`[WEBGPU-DECODE-PROF]`) shows actual GPU shader execution takes only **`0.296 ms/tok`** across `62` dispatches (`Wqkv`/`Wo`/`FFN`/`W2` GEMVs = `0.153 ms`, `Attn` = `0.044 ms`, `RMS` = `0.035 ms`), while browser WebGPU command submission + `mapAsync` buffer readback adds **`~0.35 ms/tok`** of fixed IPC overhead (`0.65 ms/tok` total = `1,539 tok/s`).
2. **72 MB – 555 MB Active Footprint (`SmolLM2-135M` -> `TinyLlama-1.1B`) — DRAM-Bandwidth Bound**:
   - Once weights exceed CPU cache, single-thread scalar WASM remains flat at **`2.22–2.26 GB/s`** (`34.2 ms` -> `258.1 ms/tok`).
   - WebGPU's parallel workgroups saturate unified memory bandwidth while the fixed `~0.35 ms` `mapAsync` cost becomes negligible (`< 4%` of step time), scaling effective weight-streaming bandwidth to **`16.66 GB/s`** (`SmolLM2-135M`, **`219.8 tok/s`**, **`7.50x`**), **`34.50 GB/s`** (`SmolLM2-360M`, **`169.3 tok/s`**, **`15.53x`**), and **`62.31 GB/s`** (`TinyLlama-1.1B`, **`107.0 tok/s`**, **`27.44x`**).
   - Because `LoadBalancer` includes endpoints `s = 0` (`100%` WASM) and `s = N` (`100%` WebGPU) in its search space `[0, N]`, `hybrid (auto)` automatically converges to `0G+NC` on cache-resident micro-models and `NG+0C` on bandwidth-bound models without manual tuning.

---

## 5. Web Control & Task Manager UI (`src/ui/web/`)

Opening `/src/ui/web/index.html` launches Shale's split-screen browser workstation:

- **Left Pane — 5-Card Real-Time Task Manager (`60`-sample `250 ms` ring buffers)**:
  - **`CPU (WASM)`**: Active thread utilization (`0–100%`) + host aggregate CPU (`%` across all logical cores), **Per-Thread Mini-Chart Grid** (`Thread 0 [UI/Host]`, `Thread 1 [Worker]`, `Thread 2..N-1` live `60`-sample graphs), and WASM linear heap (`MB`).
  - **`Memory & Stream BW`**: Dual-series high-DPI chart overlaying total engine footprint (`WASM + WebGPU MB`) with live effective weight-streaming bandwidth (`GB/s` + session peak).
  - **`GPU (WebGPU)`**: Active GPU queue utilization (`%`), allocated storage buffer footprint (`MB`), and hardware `timestamp-query` availability.
  - **`Network & I/O`**: Live streaming HTTP/file transfer rate (`MB/s`), session total (`MB`), and active transfer progress bar.
  - **`Shale Engine`**: Live decode `tok/s`, prefill `tok/s`, FFN activation sparsity (`%`), **Hybrid Layer Dispatch Map** (`0..L-1` tiles colored WebGPU vs WASM CPU in real time), and **10-Bucket Decode Kernel Profile** (`Emb`, `RMS`, `Wqkv`, `RoPE`, `Attn`, `Wo`, `FFN`, `W2`, `LMH`, `Arg` in `ms/tok`).
- **Right Pane — Tabbed Control Panel & Live Console**:
  - **`Run & Chat`**: Auto-populated `.sil` model & `.silbpe` tokenizer dropdowns (from `models/manifest.json`) with automatic `vocab_size` pairing, red mismatch guard banner, `hybrid` (`Auto` or manual slider) / `webgpu` / `wasm` selector (auto-reloads on switch), `Chat Fmt` template toggle (`ChatML` / `Zephyr` / `User-Assistant`), prompt presets, repetition-penalized (`1.15`) token-by-token streaming transcript, and 1-click quick actions (`Self-Test`, `Bench`, `Bench Shapes`, `Verify`, `Profile`).
  - **`Bench & Shapes`**: Visual benchmark scoreboard (`tok/s`, `ms/tok`, `prefill tok/s`, `eff. GB/s`, `EXACT` parity badge), optional full hybrid split sweep (`1..L-1`), zero-download synthetic **Industry Shape Sweep** (`Shale-2M`, `Shale-13M`, `Shale-25M`, `SmolLM2-135M`), and visual 10-bucket decode profiler.
  - **`Models & I/O`**: Drag/pick local `.sil` & `.silbpe` files (instant 64-byte/12-byte header probing with zero server upload), stream remote URLs with byte progress, and switch models with one click.
  - **Live Console Output**: Auto-scrolling CLI log (`[INIT]`, `[BPE]`, `[LOAD]`, `[GEN]`, `[BENCH]`, `[SHAPES]`, `[VERIFY]`, `[WEBGPU-DECODE-PROF]`) with 1-click `.log` download.

---

## 6. Build, Verification & Automated Benchmark Commands

### Prerequisites
- `clang` with `wasm32` target support + `wasm-ld` (`brew install lld` on macOS, `lld` on Linux)
- `Node.js >= 20` + `npm` (for TypeScript compilation, Node WASM tests, and Puppeteer Chrome automation)

### Quick Start & Interactive UI

```sh
# 1. Build freestanding shale.wasm + shale_bpe.wasm (0 warnings, -Werror) and compile TypeScript
make web-wasm web-ts

# 2. Download SHA256-verified Shale v1.0.0 release models & tokenizers (+ write models/manifest.json)
make web-models

# 3. (Optional) Download & convert external GGUF reference models (SmolLM2-135M, SmolLM2-360M, TinyLlama-1.1B)
make web-external-models

# 4. Serve the repository root over HTTP (:8137) + HTTPS (:8443, Secure Context for iPhone / iPad / LAN WebGPU)
make web-serve
# Desktop : http://localhost:8137/src/ui/web/index.html
# iPhone  : https://<LAN-IP>:8443/src/ui/web/index.html (accept local dev cert on first visit)
```

> [!IMPORTANT]
> Browsers only expose `navigator.gpu` (`WebGPU`) inside a **Secure Context** (`https://` or `http://localhost`). Opening `http://<LAN-IP>:8137` on an iPhone, iPad, or another LAN machine hides WebGPU (`WASM ONLY`); use `make web-serve` (`scripts/web/serve_web.py`) and open `https://<LAN-IP>:8443/src/ui/web/index.html` (or tap the UI's **Switch to HTTPS** button).

### Automated Verification, CI, Headless Benchmarks & Regression Analysis

```sh
# Run the full offline CI gate (freestanding WASM -Werror + TypeScript + 6-config parity + BPE1/GPT2/SPM tokenizers + smoke bench)
make web-ci

# Run synthetic 6-config parity suite (FP32, Q4_0, T158, SubLN+QKNorm+VRes+Softcap, SwiGLU, odd dims)
make web-test

# Run headless Chrome 40-check WebGPU + Hybrid KV-migration + WASM parity suite (also runs on Linux CI via Mesa Vulkan)
make web-test-browser

# Verify byte-for-byte WASM vs native C tokenizer parity across all models/*.silbpe (BPE1, GPT-2, SPM)
make web-tok-test

# Generate native cpu_scalar reference logits for real models and benchmark WASM under Node
make web-bench

# Run full 6-model canonical browser suite (2M -> 13M -> 25M -> 135M -> 360M -> 1.1B) across wasm + webgpu + hybrid
make web-bench-suite

# Run automated headless Chrome benchmark on Shale release models (writes JSON + Markdown to build/web/results/)
make web-bench-browser

# Run a full hybrid split sweep or external GGUF sweep in headless Chrome with unquantized GPU timestamps
node build/web/js/scripts/web/web_browser_runner.js \
  --models shale_2m_8k_muon_best_t158,shale_13m_15k_best_t158,smollm2_135m_q4 \
  --backends wasm,webgpu,hybrid --splits sweep --repeats 3 --decode 64 --label sweep

# Render Markdown comparison tables & fail CI (exit 1) if verify fails or decode regresses > 10% vs baseline
make web-analyze ARGS="--baseline build/web/results/baseline.json --threshold 10 --out docs/ports/web/BENCHMARKS.md"
```

---

## 7. Current Scope & Next Optimization Waves

- **Current Boundaries**:
  - Inference-only (`--train` stays on native OpenCL / D3D12 / C backends).
  - `FP32` KV cache in WASM and WGSL (`FP16` / `INT8` KV cache modes not yet wired in WGSL).
  - External `.gguf` weights convert offline via `shale --import-gguf` (`make web-external-models`) into zero-copy Split-SoA `.sil` + `.silbpe`.
- **High-Leverage Next Waves**:
  1. **`WASM SIMD128` `i8x16.swizzle` INT8 LUT (`T158`) + WebWorker `SharedArrayBuffer` Thread Pool**: Porting `cpu_avx1.c`'s `pshufb` pair-LUT (`bias = 63`) to `wasm_simd128.h` across `N` workers will multiply browser CPU throughput `4x–8x` on `T158` models.
  2. **Multi-Token GPU Decode Burst & GPU-Side Argmax**: Running `K` greedy decode steps (`pos..pos+K-1`) + argmax inside a single WebGPU submission eliminates `K-1` `mapAsync` round-trips, lifting `Shale-2M`/`13M` WebGPU speed from `0.65 ms/tok` toward its `0.296 ms/tok` pure-shader ceiling (`> 3,300 tok/s` on `2M`).
  3. **Fused `Wqkv` / `W1+W3+GLU` WGSL Kernels & `shader-f16` / Subgroups**: Halving per-layer dispatch count (`15 -> 7` dispatches/layer) and enabling WGSL `subgroups` (`subgroupAdd`) to remove shared-memory tree-reduction barriers.
