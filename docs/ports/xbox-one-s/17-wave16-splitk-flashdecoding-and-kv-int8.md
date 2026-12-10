# Wave 16: Split-K FlashDecoding (`7.09x @ ctx=512`) & 4-Token Batched `gqa_attn_gcn`

> **Target**: Retail **Xbox One S** (`192.168.4.39`, GCN 1.1 `12 CUs`, `68.3 GB/s` DDR3)  
> **MSIX**: `1.0.0.53` | **Commit**: Wave 16 (`Track 3`)

---

## 1. Bottlenecks & Implementation

1. **4-Token-Batched `gqa_attn_gcn` (`kernels/gcn1_infer.hlsl`)**:
   - Batched 4 KV positions per `float4` tree reduction (`s_att4[64]`), cutting inner attention barriers **4x** (`7` barriers per 4 tokens instead of `28`) and amortizing `exp()` / `alpha` rescaling across 4 tokens.
2. **Split-K FlashDecoding (`gqa_attn_splitk_gcn` + `gqa_attn_reduce_gcn`)**:
   - Previously, `gqa_attn_gcn` launched only `n_heads` wavefronts (`9–32` waves across `12 CUs`), leaving most SIMD units idle at long context.
   - Added `EnsureSplitKScratch` (`splitk_out`, `splitk_ml`) and `DispatchGqaAttn` in `src/backends/d3d12/d3d12_engine.cpp`:
     - `pos < 64`: 4-token-batched `gqa_attn_gcn`.
     - `pos >= 64`: `num_splits = (pos >= 512) ? 8 : ((pos >= 128) ? 4 : 2)`, launching `n_heads * num_splits` wavefronts (`72–256` waves) in parallel followed by `gqa_attn_reduce_gcn` (`n_heads` waves).
   - Added `GCN 1.1 Split-K (pos=128)` parity check (`num_splits=4`) to `src/bench/bench.c`.

---

## 2. Live Xbox One S Verification & Benchmarks (`1.0.0.53`)

### 2.1 `--verify` Parity (including `pos=128` Split-K)
| Model | Check | Max Logit Err | Greedy Match |
|---|---|---:|---|
| `shale_25m_organic_v3_best_t158.sil` | **`GCN 1.1 Split-K (pos=128)`** | `0.001215` | **`100% EXACT` (`125 vs 125`)** |
| `smollm2_360m_q4.sil` | **`GCN 1.1 Split-K (pos=128)`** | `0.015326` | **`100% EXACT` (`520 vs 520`)** |

### 2.2 Long-Context `ctx=512` Decode (`bench-shapes`, `SmolLM2-135M Q4_0`)
| Context / KV Format | Wave 8 (Before) | **Wave 16 (Split-K FlashDecoding)** | Speedup |
|---|---:|---:|---:|
| **`ctx=1024`, `KV-FP16 @512`** | `16.18 tok/s` (`61.80 ms`) | **`114.78 tok/s` (`8.71 ms`)** | **`7.09x`** |
| **`ctx=1024`, `KV-INT8 @512`** | `16.41 tok/s` (`60.94 ms`) | **`113.11 tok/s` (`8.84 ms`)** | **`6.89x`** |
| **`ctx=2048`, `KV-FP16 @512`** | `16.20 tok/s` (`61.73 ms`) | **`114.37 tok/s` (`8.74 ms`)** | **`7.06x`** |
| **`ctx=2048`, `KV-INT8 @512`** | `16.52 tok/s` (`60.53 ms`) | **`112.69 tok/s` (`8.87 ms`)** | **`6.82x`** |
