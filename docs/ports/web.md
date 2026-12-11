# Web port: WASM + WebGPU + hybrid inference

Inference-only (no training) port of Shale to the browser, following the repo's
CPU / GPU / hybrid pattern.

| Mode | Where it runs | Source |
| :--- | :--- | :--- |
| `wasm` | every op on the CPU in WebAssembly | [`src/backends/wasm/shale_wasm.c`](../../src/backends/wasm/shale_wasm.c) |
| `webgpu` | every layer + `lm_head` as WGSL compute | [`web/src/shale_webgpu.ts`](../../web/src/shale_webgpu.ts), [`shale_wgsl.ts`](../../web/src/shale_wgsl.ts) |
| `hybrid` | layers `[0, split)` on WebGPU, layers `[split, N)` + `lm_head` on WASM | [`web/src/shale.ts`](../../web/src/shale.ts) `HybridEngine` |

Supported: `FP32`, `Q4_0`, `T158` weights; ReLU²-GLU and SwiGLU FFN; SubLN, QKNorm,
value-residual, logit soft-cap. **Not supported yet**: FP16/INT8 KV cache (FP32 only),
training, GGUF import in the browser (convert to `.sil` natively first), BPE tokenizer
(the UI uses raw bytes `id = byte + 1` or explicit ids).

## Design notes

- The WASM engine is **freestanding** (`clang --target=wasm32`, no libc, no Emscripten);
  it mirrors `cpu_scalar.c` op-for-op and reads the `.sil` blob zero-copy from linear
  memory. Transcendentals (`expf`, `powf`, ...) are imported from JS.
- It is layer-granular (`embed` / `layers[l0,l1)` / `head`), which is what makes hybrid
  mode cheap: per token the hidden state (`d_model` floats, plus `V0` for
  value-residual models) crosses the GPU→CPU boundary once.
- WebGPU: one workgroup per output row for GEMV (`T158` decodes base-3 in the shader, no
  LUT), a recorded dispatch plan replayed per token, host-side embedding gather.
- The TypeScript runtime is in [`web/src`](../../web/src) and compiles to `web/dist`.

## Build / run

```sh
make web-wasm        # needs clang (wasm32) + wasm-ld (brew install lld)
make web-ts          # npm install + tsc  (web/dist)
make web-fixtures    # synthetic .sil files + reference logits from the native scalar backend
make web-test        # wasm parity vs native scalar (Node)
python3 -m http.server 8000   # from the repo root
# UI:        http://localhost:8000/web/index.html
# WebGPU parity (wasm + webgpu + hybrid): http://localhost:8000/web/parity.html
```

## Debug UI (`web/index.html`)

Backend picker with a per-layer GPU/CPU map and hybrid split slider, live tok/s and
per-token latency sparkline, per-phase timings (`hybrid.gpu_layers`, `hybrid.handoff`,
`hybrid.wasm_layers`, `hybrid.wasm_head`), GPU-buffer/WASM-memory/FFN-sparsity gauges,
top-8 next-token probabilities, and a filterable log with download. The same
`Telemetry` class ([`shale_telemetry.ts`](../../web/src/shale_telemetry.ts)) can be passed
to `createEngine` programmatically.

## Verification (observed)

Synthetic models (FP32, Q4_0, T158, T158+SubLN/QKNorm/VRes/softcap, Q4_0 SwiGLU,
T158 with padded dims), 12 tokens, compared with `cpu_scalar` logits:

- Node, `wasm`: 6/6 pass, max |Δlogit| ≤ 3.7e-7, argmax 12/12.
- Chrome (real WebGPU), `wasm` + `webgpu` + `hybrid` (splits 1 and 2): all pass,
  max |Δlogit| ≤ 4.8e-7, argmax 12/12, including the prefill path.

Not yet measured: throughput on real models, so no benchmark numbers are claimed.
