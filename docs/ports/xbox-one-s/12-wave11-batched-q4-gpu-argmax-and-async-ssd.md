# Wave 11: De-Spilled `Q4_0`/`T158` Batched GEMM, GPU-Side `argmax` & Async CPU/GPU SSD Speculative Decoding

Wave 11 removes the two biggest speculative-decoding and prefill bottlenecks from Wave 10 — `~1 MB` per-step logit readback and VGPR scratch spilling in `gemm_{q4_0,t158}_gcn` — and adds **Async CPU/GPU Speculative-Speculative Decoding (SSD)** where Jaguar CPU predicts the bonus token and next draft in parallel with GCN 1.1 target verification.

## 1. Kernel & Runtime Optimizations

1. **GPU-Side Batched `argmax_gcn`** ([gcn1_infer.hlsl](file:///Users/rofael/.gemini/antigravity/scratch/shale/kernels/gcn1_infer.hlsl)):
   - Extended `argmax_gcn` (`p1 = row_stride`, `Dispatch(n_tokens, 1, 1)`) so `d3d12_forward_batch_tokens_argmax_submit` / `_wait` reads back only `n_tokens * 4` bytes (`16` bytes for `k=3`, instead of `~1 MB` of FP32 logits).
2. **De-Spilled `gemm_q4_0_gcn` & `gemm_t158_gcn`**:
   - Replaced dynamic-indexed `float acc[8]` / `bsum[8]` arrays with explicit scalar VGPRs (`a0..a3` fast path for `p3 <= 4`, `a4..a7` when `p3 > 4`) and premultiplied `Q4_0` nibbles by the block scale.
3. **Async CPU/GPU SSD Lookahead** ([speculative.c](file:///Users/rofael/.gemini/antigravity/scratch/shale/src/runtime/speculative.c)):
   - After `d3d12_forward_batch_tokens_argmax_submit`, while GCN 1.1 executes verification asynchronously, `Jaguar-INT8` predicts `ssd_pred_bonus` at `pos + k` and drafts `next_k` tokens ahead, achieving **`92%`–`95%` SSD hit rates** on `Shale-2M -> 25M`.

## 2. Verified Xbox One S Benchmarks

### Speculative Decoding (`verify=1`, `64` tokens, `100% EXACT` greedy match on all runs)

| Target ← Draft | Draft Device | `k` | Accepted | SSD Hits | Wave 10 `tok/s` | Wave 11 `tok/s` | Speedup vs Target | Greedy Match |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shale-25M ← Shale-2M** | **`Jaguar-INT8`** | `2` | `42/44 (95.5%)` | `20/21` | `237.15` (`1.06x`) | **`342.95`** | **`1.34x`** | **`64/64 (100% EXACT)`** |
| **Shale-25M ← Shale-2M** | **`Jaguar-INT8`** | `3` | `47/50 (94.0%)` | `15/16` | `248.87` (`1.10x`) | **`362.16`** | **`1.56x`** | **`64/64 (100% EXACT)`** |
| **Shale-25M ← Shale-2M** | **`Jaguar-INT8`** | `4` | `50/54 (92.6%)` | `12/13` | `238.93` (`1.03x`) | **`382.69`** | **`1.67x`** | **`64/64 (100% EXACT)`** |
| **Shale-25M ← Shale-2M** | `GCN-D3D12` | `4` | `50/54 (92.6%)` | — | `212.28` (`0.88x`) | **`258.00`** | **`1.04x`** | **`64/64 (100% EXACT)`** |
| **SmolLM2-360M ← 135M** | `GCN-D3D12` | `2` | `39/50 (78.0%)` | — | `27.06` (`0.42x`) | **`36.06`** | `0.55x` | **`64/64 (100% EXACT)`** |

### `B=8` Long-Prompt Prefill Throughput

- `SmolLM2-360M Q4_0` (`46` tokens): `58.0 tok/s` → **`92.3 tok/s` (`+59%`)**
- `TinyLlama-1.1B Q4_0` (`57` tokens): `26.8 tok/s` → **`38.6 tok/s` (`+44%`)**

```mermaid
xychart-beta
    title "Shale-2M -> Shale-25M Speculative Decode (tok/s)"
    x-axis [Target-Only, W10-Jaguar-k3, W11-GCN-k4, W11-Jaguar-k2, W11-Jaguar-k3, W11-Jaguar-k4]
    y-axis "Tokens per Second" 0 --> 420
    bar [229.38, 248.87, 258.00, 342.95, 362.16, 382.69]
```
