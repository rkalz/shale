# Web port: WebAssembly + WebGPU + hybrid inference

Inference-only (no training) port of Shale to browsers, structured like the Xbox port
([`xbox-one-s.md`](xbox-one-s.md)): platform code lives in labeled files, the shared C core is untouched.

| Mode | Where it runs | Source |
| :--- | :--- | :--- |
| `wasm` | every op on the CPU in WebAssembly | [`src/backends/wasm/wasm_engine.c`](../../src/backends/wasm/wasm_engine.c) + [`wasm_host.ts`](../../src/backends/wasm/wasm_host.ts) |
| `webgpu` | every layer + `lm_head` as WGSL compute | [`src/backends/webgpu/webgpu_engine.ts`](../../src/backends/webgpu/webgpu_engine.ts) + [`kernels/webgpu_infer.wgsl`](../../kernels/webgpu_infer.wgsl) |
| `hybrid` | layers `[0, split)` on WebGPU, `[split, N)` + `lm_head` on WASM | [`src/backends/web_hybrid/web_hybrid_engine.ts`](../../src/backends/web_hybrid/web_hybrid_engine.ts) |

Supported: `FP32`, `Q4_0`, `T158`; ReLU²-GLU and SwiGLU FFN; SubLN, QKNorm, value-residual,
soft-cap. **Not supported yet**: FP16/INT8 KV (FP32 only), training, in-browser GGUF import,
the BPE tokenizer (UI uses raw bytes `id = byte + 1` or explicit ids).

## Layout (Xbox conventions)

| Concern | Xbox | Web |
| :--- | :--- | :--- |
| Engines | `src/backends/d3d12/`, `cpu/cpu_jaguar.c` | `src/backends/wasm/` (C + TS host), `src/backends/webgpu/`, `src/backends/web_hybrid/` |
| Kernels | `kernels/gcn1_*.hlsl` | `kernels/webgpu_infer.wgsl` (one `// @kernel` section per shader, loaded at runtime like `kernel_dir`) |
| App / UI | `src/ui/xbox_uwp/` | `src/ui/web/` (`web_app.ts`, `web_bench_page.ts`, `web_parity_page.ts`, HTML) |
| Host tooling | `scripts/xbox_uwp/` | `scripts/web/` (`build_wasm.sh`, `make_refs.sh`, `gen_reference.c`, `web_*_cli.ts`, `web_browser_runner.ts`) |
| Platform-specific shared code | `xbox_*` prefix | every TypeScript file is web-only and `web_`-prefixed (e.g. `src/core/web_silicon_format.ts`, `src/runtime/web_telemetry.ts`, `src/bench/web_bench.ts`) |
| Docs | `docs/ports/xbox-one-s*` | this file |

TypeScript compiles to `build/web/js` (`tsconfig.json`); the wasm binary is `build/web/shale.wasm`.
Nothing under `build/` or `models/*.sil` is committed.

## Design notes

- The WASM engine is **freestanding** (`clang --target=wasm32`, no libc/Emscripten) and mirrors
  `cpu_scalar.c` op-for-op, reading the `.sil` blob zero-copy. It is layer-granular
  (`embed` / `layers[l0,l1)` / `head`), which makes hybrid cheap: per token only the hidden
  state (`d_model` floats, plus `V0` for value-residual models) crosses GPU→CPU.
- WebGPU: one workgroup per output row for GEMV (`T158` decodes base-3 in the shader), a
  pre-recorded dispatch plan replayed per token, host-side embedding gather.

## Build / run

```sh
make web-wasm        # clang (wasm32) + wasm-ld (brew install lld)
make web-ts          # npm install + tsc
make web-models      # download + SHA256-verify models from the GitHub release (scripts/fetch_models.sh)
make web-refs        # scalar-backend reference logits for every model (used by `verify`)
make web-test        # wasm parity vs native scalar on synthetic fixtures (Node)
python3 -m http.server 8000      # from repo root, then open /src/ui/web/index.html
```

`index.html` is the interactive debug UI (per-layer GPU/CPU map, hybrid split slider, tok/s +
latency sparkline, phase timings, memory/sparsity gauges, top-k logits, filterable/downloadable log).

## Automated runs, profiling and analysis (PC/Xbox `--bench` / `--verify` / `--profile` equivalents)

| Native | Web |
| :--- | :--- |
| `--verify` | every benchmark record carries `verify` (max \|Δlogit\| and argmax match vs the native scalar backend); `src/ui/web/parity.html` + `web_parity_cli.ts` for synthetic fixtures |
| `--bench` | `web_bench.ts`: warmup, N repeats, decode tok/s ± σ, p50/p95/p99 ms, prefill tok/s, effective weight-streaming GB/s, memory, FFN sparsity |
| `--profile` | per-kernel-kind and per-layer time per token: GPU `timestamp-query` when available, else wall-clock; per-layer/head wall-clock for WASM; hybrid merges both |
| sweeps | `--splits sweep` benchmarks every hybrid split and reports the best |

```sh
make web-bench                 # Node, WASM only, on 3 release models
make web-bench-browser         # headless Chrome (puppeteer-core): wasm + webgpu + hybrid, JSON + Markdown
make web-analyze ARGS="--baseline build/web/results/old.json --threshold 10"
# or directly: node build/web/js/scripts/web/web_browser_runner.js --models a,b --backends wasm,webgpu,hybrid --splits sweep
```

Reports are versioned JSON in `build/web/results/`; `web_analyze_cli.ts` renders Markdown tables
(speedup vs wasm, Δ vs baseline) and exits non-zero on failed `verify` or a decode regression
beyond the threshold. Chrome is launched with `disable_timestamp_query_conversion` so GPU
timestamps are not quantized; `performance.now()` is still coarse (~0.1 ms) in browsers, so
per-token p50/p99 are quantized there.

## Verification (observed, Apple M-series, headless Chrome, Metal)

- Synthetic fixtures (6 configs): Node `wasm` 6/6; Chrome `wasm`+`webgpu`+`hybrid` all pass, max |Δlogit| ≤ 4.8e-7.
- Real release models verify against the native scalar backend: `shale_2m_8k_muon` and `shale_13m_15k_best`
  on `wasm`, `webgpu` and every hybrid split in Chrome (max |Δlogit| ≤ 1.0e-5); `shale_25m_organic_v3_sft`
  on `wasm` under Node only (4.8e-6, not yet run on WebGPU).
- Decode tok/s, `shale_13m_15k_best_t158` (T158, 10 layers), 2 repeats × 48 tokens:
  wasm 1013.7, webgpu 751.6, best hybrid (split 4) 868.0. For `shale_2m` wasm 5465.8 beats webgpu 1539.0.
  These models are tiny, so WebGPU is dominated by per-token submit/readback latency
  (GPU kernel time is ~0.3 ms of ~0.65 ms per token for `2m`); WASM wins at this scale, and the
  profile output is what to use to find the crossover on larger models. Single machine, single run
  set: treat as indicative, not a published benchmark.
