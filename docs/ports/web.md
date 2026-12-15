# Porting Shale to the Web (`WebAssembly` + `WebGPU` + Dynamic Hybrid + `WebNN`)

> **Target**: Modern Web Browsers (`WebAssembly` `wasm32`, `WebGPU` WGSL Compute, Dynamic Hybrid, & W3C `WebNN` `CPU`/`GPU`/`NPU`) + Headless Chrome, Firefox & Ladybird CI  
> **Scope**: Inference-only (`FP32`, `Q4_0`, `T158`; `ReLU^2-GLU` & `SwiGLU`; `SubLN`, `QKNorm`, `Value-Residual`, `Softcap`; `BPE1` / `GPT-2` / `SentencePiece` `.silbpe` tokenizers) — zero training code  
> **Build Toolchain**: Zero-Emscripten `clang --target=wasm32 -msimd128 [-matomics]` + `wasm-ld` (`96.6 KB` `shale.wasm`, `111.2 KB` `SharedArrayBuffer` `shale_mt.wasm`, `30.7 KB` `WASM_SIMD=0` fallback, `18.6 KB` `shale_bpe.wasm`) + strict TypeScript (`tsc`)  
> **Observed Highlights (Wave 5 `SharedArrayBuffer` Multi-Worker `WASM SIMD128` on Apple M4 Pro `10P+4E` — **`120.2 tok/s` / `69.96 GB/s`** `TinyLlama-1.1B` `10T`, **`269.4 tok/s`** `SmolLM2-360M` `10T`, **`563.9 tok/s`** `SmolLM2-135M` `10T`, **`2,067.6` / `2,232.3` `burst8`** `Shale-25M` `6T`, **`3,478.0` / `3,521.7` `burst8`** `Shale-13M` `4T`, **`13,593.9` `burst8`** `Shale-2M` `2T`; plus 1-thread + Apple Silicon Metal-3 / CoreML ANE + Chrome `158`, Firefox `162`, Ladybird `2026.50.1`)**: **`9,325.6–10,017.7 tok/s`** (**`11,956.8 tok/s` `burst8`**, `Shale-2M T158` `WASM SIMD128`), **`2,260.3–2,278.8 tok/s`** (**`2,355.1 tok/s` `burst8`**, **`2,390.6 tok/s`** prefill, `Shale-13M T158` `WASM SIMD128`), **`1,151.2–1,153.8 tok/s`** (**`1,215.6 tok/s` `burst8`**, `Shale-25M T158` `WASM SIMD128` — `2.59x` vs Wave 3 Chrome WASM), **`121.7` / `46.0` / `16.2 tok/s`** (`135M` / `360M` / `1.1B Q4_0` `WASM SIMD128`, **`6.48x–6.58x`** decode / **`7.65x–8.04x`** prefill, **`9.44 GB/s`** 1-thread BW); plus Wave 3 browser baselines: **`6,219.6–6,544.0 tok/s`** (`Shale-2M T158` Hybrid auto decode; **`4,210.5 tok/s`** Firefox WASM; **`3,312.6 tok/s`** Ladybird LibWasm), **`1,028.6–1,126.6 tok/s`** (`Shale-13M T158` Hybrid auto decode, **`1,722.2 tok/s`** concurrent `pipe` prefill), **`728.3 tok/s`** (`Shale-25M T158` Hybrid auto decode, **`556.8 tok/s` `webnn-npu`**), **`232.4–244.0 tok/s`** (`SmolLM2-135M Q4_0` WebGPU/Hybrid, **`125.5–149.4 tok/s` WebNN**, **`-68.2%`** Hybrid device RAM), **`168.1–171.2 tok/s`** (`SmolLM2-360M Q4_0`, **`80.2 tok/s` `webnn-gpu`**), **`106.5–107.0 tok/s`** (`TinyLlama-1.1B Q4_0`, **`36.4x`** vs WASM, **`62.33 GB/s`**, **`39.5 tok/s` WebNN**, **`-62.6%` / `-1.35 GiB` Web UI memory footprint**), **`100%` greedy parity** (`58/58` Chrome + `6/6` Firefox + `6/6` Ladybird + `36/36` pretrained), and **`54/54` (`100%`) byte-exact tokenizer parity**.

---

## 1. Observed Performance & Parity Snapshot (`make web-bench-suite`)

All numbers below were measured directly via `web_browser_runner.ts --suite` (`HeadlessChrome` with `WebGPU` `apple metal-3`, `COOP`/`COEP` high-resolution timers, and `timestamp-query` enabled) against native `cpu_scalar` reference logits (`make web-refs`). Full per-model latency distributions and 10-bucket `0.001 ms` kernel profiles are recorded in [`docs/ports/web/BENCHMARKS.md`](web/BENCHMARKS.md).

| Model (`.sil` Split-SoA) | Quant & Shape | Streamed / Token | `wasm` Decode / Prefill | `webgpu` Decode / Prefill | `hybrid (auto)` Decode / Prefill | Peak Stream BW | `--verify` Max `\|Δlogit\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shale_2m_8k_muon_best`** | `T158` (`d=160, L=4, V=4096`) | `0.37 MiB` | `5,067.3` / `7,500.0 tok/s` | `1,699.0` / `3,405.2 tok/s` | **`6,544.0` / `10,416.7 tok/s`** | `2.57 GB/s` | `8.6e-6` (`100%`) |
| **`shale_13m_15k_best`** | `T158` (`d=320, L=10, V=4096`) | `2.57 MiB` | `1,119.7` / `1,317.5 tok/s` | `893.9` / `1,299.8 tok/s` | **`1,126.6` / `1,721.2 tok/s`** (`pipe@5`) | `3.03 GB/s` | `9.5e-6` (`100%`) |
| **`shale_25m_organic_v3_sft`** | `T158` (`d=448, L=12, V=4096`) | `5.77 MiB` | `521.6` / `573.4 tok/s` | `645.9` / `1,096.5 tok/s` | **`683.1` / `1,100.1 tok/s`** | `4.13 GB/s` | `1.0e-5` (`100%`) |
| **`smollm2_135m_q4`** | `Q4_0` (`d=576, L=30, V=49152`) | `72.28 MiB` | `24.6` / `30.7 tok/s` | **`236.8`** / `345.0 tok/s` | `234.3` / **`348.3 tok/s`** | **`17.95 GB/s`** | `7.1e-5` (`100%`) |
| **`smollm2_360m_q4`** | `Q4_0` (`d=960, L=32, V=49152`) | `194.30 MiB` | `9.1` / `10.5 tok/s` | **`171.2`** / `227.5 tok/s` | `169.8` / **`229.8 tok/s`** | **`34.88 GB/s`** | `6.4e-5` (`100%`) |
| **`tinyllama_1b_q4`** | `Q4_0` (`d=2048, L=22, V=32000`) | `555.27 MiB` | `3.2` / `3.4 tok/s` | `106.5` / `124.9 tok/s` | **`106.6` / `124.9 tok/s`** (**`33.52x`**) | **`62.05 GB/s`** | `3.3e-5` (`100%`) |

```mermaid
xychart-beta
    title "Browser Decode Throughput: WASM vs WebGPU vs Wave-1 Hybrid (tok/s)"
    x-axis ["Shale-13M T158", "Shale-25M T158", "SmolLM2-135M Q4", "SmolLM2-360M Q4", "TinyLlama-1.1B Q4"]
    y-axis "Decode Throughput (tok/s)" 0 --> 1200
    bar [1119.7, 521.6, 24.6, 9.1, 3.2]
    bar [893.9, 645.9, 236.8, 171.2, 106.5]
    bar [1126.6, 683.1, 234.3, 169.8, 106.6]
```
*Bars (left to right): `wasm` freestanding CPU decode (`tok/s`), `webgpu` WGSL compute decode (`tok/s`), and Wave-1 zero-regret `hybrid (auto)` decode (`tok/s`).*

### Per-Wave Porting & Optimization Logs
- [Web Port Handoff & Wave 7 Roadmap](web/HANDOFF.md) — Current branch/CI/GitHub Pages state (as of Wave 6), observed 6-backend & 3-browser baselines, copy-pasteable dev/CI commands, hardware/browser lessons, and ranked Wave 7 compute roadmap
- [Full 6-Model Benchmark & Microsecond Decode Profile Report](web/BENCHMARKS.md) — Complete observed `wasm`, `webgpu`, `hybrid (auto)`, `webnn-cpu`, `webnn-gpu`, and `webnn-npu` throughput, latency percentiles, per-backend device memory footprint, streaming bandwidth, parity verification, and 10-bucket per-kernel timings across `Shale-2M` through `TinyLlama-1.1B`
- [01 — Wave 1: Zero-Regret Phase-Aware Hybrid Runtime, Concurrent 2-Stage GPU+CPU Pipelined Prefill & Single-Submit Batched KV Migration](web/01-wave1-zero-regret-hybrid-and-pipelined-prefill.md) — `1.17x–3.11x` hybrid decode speedups (`TinyLlama-1.1B` `34.3 -> 106.6 tok/s`, `36.2x` lower `p95`; `Shale-2M` `6,544.0 tok/s`), `1.49x–34.69x` hybrid prefill speedups (`Shale-13M` `1,721.2 tok/s` concurrent `5G+5C` pipelined prefill, `+30.6%` vs `wasm` & `+32.4%` vs `webgpu`), & `40/40` browser parity
- [02 — Wave 2: Single-Residency Hybrid Memory, Zero-Waste Sliced `.sil` Streaming & Mobile Large-Model Support](web/02-wave2-single-residency-and-sliced-streaming.md) — `shale_load_slice` 1-layer WASM probes (`26.5` vs `828.9 MiB` peak on `1.1B`) + post-calibration device eviction (`-58.9%` to `-68.2%` `hybrid (auto)` device RAM; `1.006x` disjoint `hybrid@15` RAM) + detached `tokEmb` (`TinyLlama-1.1B` Web UI `2,211.9 -> 827.7 MiB`, `-62.6%` / `-1.35 GiB`) & `40/40` `0xFF`-poisoned detached-buffer parity
- [03 — Wave 3: Standalone WebNN (`CPU` / `GPU` / `NPU`) Engine, Multi-Browser Headless Support (`Chrome`, `Firefox`, `Ladybird`), Capability Badges & CI Matrix](web/03-wave3-webnn-multi-browser-and-ci.md) — `WebNnEngine` (`556.8 tok/s` `Shale-25M` on `webnn-npu`, `127.6–149.4 tok/s` `135M`, `39.5 tok/s` `1.1B`, `53x` faster FP16 `MLGraph` compile, `(spareK, spareV)` zero-copy KV rotation), CoreML `MLComputeUnits` batch-1 partitioning analysis, per-compute green/gray capability badges + `CPU`/`GPU`/`NPU` Task Manager cards (gray when absent) + default-on Decode Kernel Profile, and headless Chrome + Firefox + Ladybird CI targets
- [04 — Wave 4: Freestanding `WASM SIMD128` Microkernels, Fused 7-Dispatch WebGPU WGSL, `subgroups` & Multi-Token Decode Burst](web/04-wave4-wasm-simd128-fused-webgpu-and-decode-burst.md) — `i8x16.swizzle` 16-row full-16-bit (`[-32767, +32767]`) `T158` LUT + active-row `ReLU^2` `W3` skip + SIMD `int8_t` `W2^T` (`9,325.6–10,017.7 tok/s` / `11,956.8` `burst8` on `2M`, `2,260.3–2,278.8` on `13M`, `1,151.2–1,153.8` on `25M`), zero-copy 4-row `Q4_0` `i32x4.dot_i16x8_s` (`121.7` / `46.0` / `16.2 tok/s` on `135M` / `360M` / `1.1B`, `6.48x–6.58x` decode & `7.65x–8.04x` `B=4` prefill, `9.44 GB/s`), fused `13 -> 7`/layer WGSL (`GEMV_QKV`, `ROPE_QK_KV`, `GEMV_FFN` with GPU `ReLU^2` `W3` skip, `Wo`/`W2` accum), coalesced `u32`/`vec4<f32>` `Q4_0`, runtime-probed `subgroups`, 4-byte GPU `ARGMAX`, and `EMBED_STEP` multi-token `forwardBurst` (`100%` parity, `81/81` BPE)
- [05 — Wave 5: Zero-Copy `SharedArrayBuffer` Multi-Worker `WASM SIMD128` Thread Pool (`69.96 GB/s`, `120.2 tok/s` `TinyLlama-1.1B`, `563.9 tok/s` `SmolLM2-135M`)](web/05-wave5-sharedarraybuffer-multiworker-wasm-simd128-pool.md) — Dual `shale.wasm` + `shale_mt.wasm` (`-matomics`), zero-weight-duplication shared memory (`+1.5%` RAM on `1.1B`) + disjoint `64 KiB` worker stacks, `128 B`-aligned atomic work-stealing + `131K`-spin inter-token grace window (`2.80x–3.82x` XNU futex-elimination speedup), `10P+4E` P-core auto-sizing (`120.2` / `269.4` / `563.9 tok/s` on `1.1B` / `360M` / `135M`, `2,067.6` `25M`, `3,478.0` `13M`), live per-core Task Manager telemetry (`Thread 1..T`), and `0.00e+0` bit-exact `1T == 4T` determinism
- [06 — Wave 6: 4-Row Vectorized WebGPU WGSL, Single-Pass `SwiGLU`, `B <= 16` Batched Prefill GEMM, Online FlashDecoding `KV-FP16`, & `>2 GiB` (`1.7B–3.2B+`) Streaming](web/06-wave6-webgpu-multirow-batched-prefill-kv-fp16-and-large-models.md) — `vec4<f32>` 4-row/WG decode GEMV (`4x` fewer workgroups/barriers & `x[]` reads + `vec4<f32>` `subgroupAdd`), single-pass `SwiGLU` (`8` dots/load, `2x` fewer FFN barriers), `B <= 16` tiled 2D batched prefill GEMM (`16x` less weight traffic), zero-scratch Online FlashDecoding (`hd <= 256`) + WGSL 1.0 `KV-FP16` (`-50%` KV VRAM + live Hybrid FP16<->FP32 migration), per-`GPUDevice` pipeline cache, `SilByteSource` HTTP `206` / `Blob` / 64-bit `FileHandle` layer streaming (`SmolLM2-1.7B-Instruct` `1.27 GiB` `relErr <= 5.8e-4`, `Llama-3.2-3B` `3.15 GiB` `>2 GiB` streaming), `TokenEmbedTable`, and `row_off` split bindings (`62/62` Chrome + `16/16` Firefox + `90/90` BPE)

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
| **WebNN (`CPU`/`GPU`/`NPU`) Engine** | [`src/backends/webnn/webnn_engine.ts`](../../src/backends/webnn/webnn_engine.ts), [`webnn_device.ts`](../../src/backends/webnn/webnn_device.ts) | Standalone W3C WebNN `MLGraph` compiler (`webnn-cpu`, `webnn-gpu`, `webnn-npu`) with fast LUT FP16 weight constants, `(spareK, spareV)` zero-copy KV rotation, host/device utilization gauges, and per-device capability probing. |
| **Dynamic Hybrid Engine** | [`src/backends/web_hybrid/web_hybrid_engine.ts`](../../src/backends/web_hybrid/web_hybrid_engine.ts) | Online `LoadBalancer` (`split: 'auto'`), runtime CPU/GPU layer splitting (`0..N`), and bidirectional KV-cache migration (`migrate`). |
| **Backend Interface & Registry** | [`src/backends/web_backend.ts`](../../src/backends/web_backend.ts), [`web_registry.ts`](../../src/backends/web_registry.ts) | `Engine` interface, canonical 10-bucket `[DECODE-PROF]` keys (`Emb`, `RMS`, `Wqkv`, `RoPE`, `Attn`, `Wo`, `FFN`, `W2`, `LMH`, `Arg`), telemetry wrapping, and 1-token GPU warmup on load. |
| **Format, Generation & Telemetry** | [`src/core/web_silicon_format.ts`](../../src/core/web_silicon_format.ts), [`src/runtime/web_generate.ts`](../../src/runtime/web_generate.ts), [`web_telemetry.ts`](../../src/runtime/web_telemetry.ts) | Zero-copy `.sil` parser, `.sil`/`.silbpe` header probers, direct in-browser synthetic `.sil` generator (`--self-test` / `--bench-shapes`), repetition-penalized generator, and phase/gauge telemetry. |
| **Benchmarks, Parity & Reports** | [`src/bench/web_bench.ts`](../../src/bench/web_bench.ts), [`web_parity.ts`](../../src/bench/web_parity.ts), [`web_report.ts`](../../src/bench/web_report.ts) | Platform-agnostic benchmark runner (`decode`/`prefill` `tok/s`, `p50`/`p95`/`p99`, effective `GB/s`, `--verify`, 10-bucket `--profile`), hybrid split sweeps, and baseline regression renderer. |
| **Web Control & Task Manager UI** | [`src/ui/web/index.html`](../../src/ui/web/index.html), [`web_app.ts`](../../src/ui/web/web_app.ts), [`bench.html`](../../src/ui/web/bench.html), [`parity.html`](../../src/ui/web/parity.html) | Full-viewport split Task Manager (5 live 60-sample hardware graphs, active CPU/GPU utilization, layer dispatch map, 10-bucket kernel profile) + tabbed Control Panel (`Run & Chat`, `Bench & Shapes`, `Models & I/O`) and live console. |
| **Build & Automation Scripts** | [`scripts/web/`](../../scripts/web/), [`scripts/fetch_models.sh`](../../scripts/fetch_models.sh) | `build_wasm.sh`, `fetch_external_models.sh`, `make_manifest.sh`, `gen_reference.c`, `gen_tokenizer_ref.c`, Node CLIs (`web_bench_cli.ts`, `web_parity_cli.ts`, `web_tokenizer_cli.ts`, `web_analyze_cli.ts`), and unified headless Chrome / Firefox / Ladybird driver (`web_browser_driver.ts`, `web_browser_runner.ts`, `web_browser_parity_runner.ts`). |

All compiled artifacts (`build/web/shale.wasm`, `build/web/shale_bpe.wasm`, `build/web/js/`, `build/web/fixtures/`, `build/web/refs/`, `build/web/results/`) and model weights (`models/`) remain untracked.

---

## 3. Engine Design Deep-Dive

### 3.1 Freestanding WebAssembly Engine (`wasm_engine.c`)

- **Zero Emscripten / Zero System Libc**: Compiled directly with `clang --target=wasm32 -nostdlib -ffreestanding -mbulk-memory -msimd128` and linked via `wasm-ld` into a self-contained **`32.6 KB`** module (`build/web/shale.wasm`). Hardware square-root and absolute value lower directly to native WASM `f32.sqrt` and `f32.abs` instructions (`__builtin_sqrtf`, `__builtin_fabsf`), while transcendentals (`expf`, `tanhf`, `powf`, `sinf`, `cosf`) are imported from `Math.*`.
- **Zero-Copy `.sil` Weight Addressing**: `shale_load(ptr, len)` validates the 64-byte `SilConfig` header and points every `Mat` (`qs`, `scales`, `f32`) directly into the `.sil` buffer placed in WASM linear memory by the host — zero weight duplication and zero deserialization overhead.
- **Wave 4 `WASM SIMD128` (`<wasm_simd128.h>`) Microkernels (`WASM_SIMD=0` Scalar Fallback)**: Pre-packs dense `T158` matrices (`wq, wk, wv, wo, w1` + `lm_head <= 64 MiB`) into 16-row pair-nibble tiles and accumulates 32 rows/step via `wasm_i8x16_swizzle` full-16-bit (`[-32767, +32767]`) dual-byte `INT16` LUTs widened to `i32x4` (`max|Δlogit| <= 4.77e-5`); compacts active `ReLU^2` `W3` rows into 32-row L1d-blocked exact FP32 batches + SIMD `int8_t` column-major `W2^T` (`3.16x` `W2`); streams zero-copy 4-row `Q4_0` weights via `wasm_i32x4_dot_i16x8` (`6.48x–6.58x` decode, `9.44 GB/s`); and runs `B=4` batched prefill (`7.65x–8.04x`) plus zero-logit-copy `shale_forward_greedy` / `shale_forward_penalized` / `shale_forward_burst`.
- **Layer-Granular Entry Points**: Exposes `shale_embed(token)`, `shale_layers(pos, l0, l1)`, `shale_head()`, and `shale_kv_ptr(which, layer)` so the host can execute any contiguous slice of transformer layers on the CPU and migrate KV rows cleanly.

### 3.2 Unmodified Native BPE Tokenizer in WASM (`wasm_bpe.c` + `libc/`)

Rather than re-implementing `BPE1`, GPT-2 ByteLevel BPE, and SentencePiece merge-priority rules in TypeScript (risking subtle Unicode/whitespace divergences), [`wasm_bpe.c`](../../src/backends/wasm/wasm_bpe.c) compiles the **unmodified [`src/core/bpe.c`](../../src/core/bpe.c)** against a minimal 135-line freestanding shim ([`src/backends/wasm/libc/wasm_libc.c`](../../src/backends/wasm/libc/wasm_libc.c)):

- Provides a 16-byte-aligned free-list `malloc`/`free`/`realloc` over `__builtin_wasm_memory_grow`, non-recursive heapsort `qsort`, `string.h`/`ctype.h`, and a single read-only in-memory `FILE` stream so `bpe_load()` parses `.silbpe` buffers straight from RAM.
- Verified via [`web_tokenizer_cli.ts`](../../scripts/web/web_tokenizer_cli.ts) against native C [`gen_tokenizer_ref.c`](../../scripts/web/gen_tokenizer_ref.c): **`54/54` (`9/9` test strings × `6` `.silbpe` files — `BPE1 4K`, `Organic 4K`, `Organic v3 8K`, `SmolLM2 GPT-2 49K`, `TinyLlama SentencePiece 32K`) match 100% token-for-token**.

### 3.3 WebGPU Compute Engine (`webgpu_engine.ts` + `kernels/webgpu_infer.wgsl`)

- **Runtime-Loaded & Device-Cached WGSL Kernels (`Wave 6`, 26 Shaders)**: Fetches [`kernels/webgpu_infer.wgsl`](../../kernels/webgpu_infer.wgsl) and caches compiled `GPUComputePipeline`s per `GPUDevice` via `createComputePipelineAsync`:
  - **4-Row Vectorized `vec4<f32>` Decode GEMV & Single-Pass `SwiGLU` (`Wave 6`)**: 7 dispatches/layer (`RMSNORM` -> stacked `GEMV_QKV_*` -> `ROPE_QK_KV*` -> `ATTENTION*` -> residual `GEMV_*` `Wo` -> `RMSNORM` -> `GEMV_FFN_*` -> residual `GEMV_*` `W2`), computing `4` output rows per `64`-lane workgroup (`4x` fewer workgroups, barriers, and `x[]` activation loads, with `160`-float `padDim` alignment for branchless `vec4<f32>` loads and `subgroupAdd(vec4<f32>)`). `SwiGLU` (`p.mode != 0u`) fuses `W1 + W3` into one column loop (`8` dot products per `x` fetch, halving FFN barriers), while `ReLU^2` (`p.mode == 0u`) zero-skips inactive 4-row `W3` tiles.
  - **True `B <= 16` Batched Prefill GEMM, Online FlashDecoding (`hd <= 256`), Universal `KV-FP16` & `>2 GiB` Streaming**: `GEMM_BATCH_*` / `GEMM_QKV_BATCH_*` / `GEMM_FFN_BATCH_*` / `ROPE_QK_KV_BATCH*` / `ATTENTION_BATCH*` stream layer weights once per `16` prompt tokens (`16x` less prefill weight traffic); single-pass 8-subtile Online FlashDecoding (`hd <= 256`) eliminates global `att` scratch buffers; WGSL 1.0 `pack2x16float` / `unpack2x16float` `KV-FP16` halves KV VRAM (`192 -> 96 MiB` on `SmolLM2-1.7B @ ctx=512`, with transparent Hybrid FP16<->FP32 migration); `SilByteSource` streams `1.7B–3.2B+` (`>2 GiB`) `.sil` models layer-by-layer (`~35–58 MiB` peak JS slice); and `uploadMat` automatically row-chunks matrices (`row_off`) across `maxStorageBufferBindingSize`.
- **Pre-Recorded Dispatch Plan & 1-Token Warmup**: All bind groups and uniform buffers are pre-built once at load time into `ops[]` indexed by `layerStart[0..L]`. `createEngine()` runs one warmup token (`forward(0, 0)` + `resetKv()`) during model load so Dawn/Metal/DX12 shader JIT compilation is never counted inside generation `tok/s`.
- **Shared `GPUDevice`, Firefox `POLL_TIME_MS = 100` Workaround & Explicit VRAM Reclamation**: `requestDevice()` caches a single `GPUDevice` across model/backend switches (with tiered limit fallbacks for iOS Safari), `awaitGpu()` works around Mozilla Bug 1870699 (`dom/webgpu/ipc/WebGPUParent.cpp`'s 100 ms / 10 Hz `mapAsync` polling timer) via a zero-cost `MessageChannel` `queue.submit([])` poll pump on Firefox (`10.0 tok/s -> 833.9 tok/s` on `Shale-2M`, `158.5 tok/s` on `SmolLM2-135M`), and `WebGpuEngine.destroy()` destroys every allocated `GPUBuffer` immediately when switching models or running multi-shape benchmark sweeps.

### 3.4 Zero-Regret Phase-Aware Hybrid Runtime, Concurrent Pipelined Prefill & Batched KV Migration (`web_hybrid_engine.ts`)

In `hybrid` mode (`split: 'auto'`, the default when WebGPU is present), layers `[0, s)` execute on WebGPU while layers `[s, N)` (and `lm_head` when `s < N`) execute on WASM:

1. **Zero-Overhead Endpoint Fast-Paths (`s = 0` & `s = N`)**: At `s = N`, `HybridEngine` delegates `forward()` and `prefill()` straight to `WebGpuEngine` (`0` WASM calls, `0` extra GPU fences); at `s = 0`, it calls `WasmEngine.forward/prefill` (`shale_forward` / `shale_prefill` in one native C call, skipping Worker `postMessage` hops). Interior splits (`0 < s < N`) cross the GPU→CPU boundary at most once per token (`d_model` floats + optional `kv_dim` floats for `V0`).
2. **Sub-Layer Load-Time Micro-Calibration & Passive Drift Guard (`LoadBalancer`)**:
   - `calibrateAtLoad()` warms GPU pipelines + WASM JIT once during `HybridEngine.create()`, times trimmed-mean GPU decode (`s = N`), mid-segment GPU readback (`s = mid`), and batched GPU prefill, and samples CPU cost using **only `1` layer** on `> 20 MiB` models (`1.1–13.6 ms`, zero browser stall).
   - Eliminates blind periodic runtime probes (`0` spurious switches during steady-state decode); passively monitors active decode step EMA and fires a 1-token re-probe only if latency degrades by `> 45%` for `>= 8` consecutive tokens *and* the alternative split's predicted cost is within `1.15x` of the degraded EMA.
3. **Concurrent 2-Stage GPU + CPU Pipelined Prefill (`submitPrefillChunk` + `shale_layers_batch`)**:
   - When CPU and GPU prefill rates are within `4.5x` (e.g. `Shale-13M`), `HybridEngine.prefill()` double-buffers micro-batches across `pipeOut[0..1]`, dispatching GPU layers `[0, s_pipe)` on micro-batch `m + 1` in one command buffer (`submitPrefillChunk`) **while CPU WASM concurrently executes layers `[s_pipe, N)` on micro-batch `m`** (`shale_layers_batch`), lifting `Shale-13M` prefill to **`1,721.2 tok/s`** (`+30.6%` over `wasm` and `+32.4%` over `webgpu`).
4. **Single-Submit Batched Bidirectional KV-Cache Migration (`migrateSlice`)**: Moving KV ownership `CPU -> GPU` streams zero-copy WASM views via `queue.writeBuffer` (`0` waits); moving `GPU -> CPU` coalesces all `(hi - lo)` layers' `K` and `V` slices into **one `readKvRange` command encoder + one `mapAsync` DMA** (`0.315–0.337 ms` for 5–6 layers on `Shale-13M`). Verified bit-accurately under adversarial per-token migration schedules (`[N, 0, 1, N-1, 0, N, 1]`).
5. **Single/Sliced Weight Residency & Detached `tokEmb` (`Wave 2`)**: On `> 20 MiB` models, `calibrateAtLoad()` benchmarks CPU speed on a tiny 1-layer `shale_load_slice` WASM probe (`7.8–26.5 MiB` instead of `204–829 MiB`), then evicts unused WASM or WebGPU memory (`gpu-only`, `wasm-only`, `sliced-pipe`, or disjoint `1.006x` `partitioned` `[0..s | s..N)`) and detaches `tokEmb` from raw `.sil` layer bytes above `64 MiB` (`TinyLlama-1.1B` Web UI steady-state `2,211.9 -> 827.7 MiB`, `-62.6%`).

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
# Live    : https://rkalz.github.io/shale/ (deployed automatically via .github/workflows/pages.yml)

# 5. Stage a self-contained static bundle (root index.html + coi_sw.js + WASM + WGSL + <95 MiB models) in build/web/pages
make web-pages
```

> [!IMPORTANT]
> Browsers only expose `navigator.gpu` (`WebGPU`) inside a **Secure Context** (`https://` or `http://localhost`). Opening `http://<LAN-IP>:8137` on an iPhone, iPad, or another LAN machine hides WebGPU (`WASM ONLY`); use `make web-serve` (`scripts/web/serve_web.py`) and open `https://<LAN-IP>:8443/src/ui/web/index.html` (or tap the UI's **Switch to HTTPS** button).

### Automated Verification, CI, Headless Benchmarks & Regression Analysis

```sh
# Run the full offline CI gate (freestanding WASM -Werror + TypeScript + 6-config parity + BPE1/GPT2/SPM tokenizers + smoke bench)
make web-ci

# Run synthetic 6-config parity suite (FP32, Q4_0, T158, SubLN+QKNorm+VRes+Softcap, SwiGLU, odd dims)
make web-test

# Run headless Chrome (58-check WebGPU + Hybrid + WebNN + WASM), Firefox, and Ladybird parity + UI capability audits
make web-test-browser
make web-test-firefox
make web-test-ladybird
make web-test-browsers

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
  - `WebGPU` supports automatic/explicit `KV-FP16` (`pack2x16float`) + `FP32` KV (`KV-INT8` not yet wired in WGSL); standalone `wasm32` linear memory caps pure-CPU models at `~1.9 GiB` `.sil`, while `WebGpuEngine` and `HybridEngine` (`gpu-only`) stream `>2 GiB` (`3B+`) `.sil` models layer-by-layer via `SilByteSource`.
  - External `.gguf` weights convert offline via `shale --import-gguf` (`scripts/web/fetch_external_models.sh [--large]`) into Split-SoA `.sil` + `.silbpe`.
- **High-Leverage Next Waves (Wave 7 Candidates)**:
  1. **In-Browser Speculative Decoding (`SSD`: Multi-Worker `WASM SIMD128` `2M`/`13M` Draft -> `WebGPU` `B <= 16` Batched Target Verify)**: Overlapping `13,594 tok/s` CPU `WASM SIMD128` draft bursts with Wave 6's `B <= 16` batched WebGPU `GEMM_BATCH` target verification pass (`B = K + 1` tokens verified in `1x` weight read).
  2. **Multi-Workgroup Split-K FlashDecoding (`pos >= 256`) & `KV-INT8` Quantized KV Cache**: Splitting long-context (`ctx = 512..4096`) single-query attention across multiple workgroups per head and halving KV VRAM another `2x` beyond `KV-FP16`.
