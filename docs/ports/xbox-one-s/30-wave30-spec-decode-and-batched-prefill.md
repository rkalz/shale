# Wave 30 — Speculative Decoding & Batched Prefill (`Q4_0` GLU + `ctx<=512` 2D Attention)

**Status:** Complete & Verified on Live Xbox One S (`192.168.4.39`, build `1.0.0.80`, `0` compiler warnings, `make PORTABLE=1 WERROR=1` + `--self-test` PASS)

---

## 1. Summary of Changes

1. **Batched `Q4_0` `s_qx_sub8` + `q4_word_dot` & Fused `gemm_q4_0_glu_gcn` (`kernels/gcn1_infer.hlsl`, `src/backends/d3d12/d3d12_engine.cpp`)**:
   - Upgraded `gemm_q4_0_gcn` to precompute `8.0f * sum(x_block)` once per `(token, block)` into `groupshared float s_qx_sub8[8][8]` and use direct `v_bfe_u32` `q4_word_dot` across `batch = 1..8`, guarding the second `s_q4_red4` reduction behind `if (p3 > 4u)`.
   - Added `gemm_q4_0_glu_gcn` (`[numthreads(256, 1, 1)]`, `32 rows/WG x 8 lanes`), fusing `w1 + w3 + SiLU/ReLU^2` into a single dispatch + single `UavBarrier` with shared `s_qx_b4` and `s_qx_sub8` activation loads for `Q4_0` prefill and speculative verification.
   - Added `if (p3 > 4u)` reduction guard to `gemm_t158_gcn`.

2. **Extended 2D Batched `gqa_attn_gcn` Threshold (`pos <= 64 -> pos <= 512`)**:
   - Raised the 2D batched attention threshold in both `d3d12_prefill_tokens()` and `RecordBatchForward()` from `<= 64` to `<= 512`, keeping prefill and 4-token speculative verification on the Wave 27 multi-token `KV-FP16` fast paths (`1` dispatch + `1` barrier per layer instead of `chunk` per-token dispatches).

3. **A/B VGPR Isolation (`T158` Batched GLU Reverted)**:
   - Tested a `32`-row `gemm_t158_glu_gcn` variant (`1.0.0.78`), which regressed `Shale-25M [T158]` prefill (`1,012.6 -> 937.1 tok/s`) due to VGPR spilling (`16` accumulators + `10` decoded trits). Reverting `T158` to `64`-row `gemm_t158_gcn` + `ffn_act_gcn` while keeping `pos<=512` 2D attention and `if (b4)` guard turned `Shale-25M` into a **`+14.5%`** win (**`1,159.1 tok/s`**).

---

## 2. Live Xbox One S Results (`192.168.4.39`, `1.0.0.78`–`1.0.0.80`)

### Batched Prefill (`generate`, `32` output tokens)

| Model | Quant | Prompt Tokens | Baseline (`1.0.0.77`) | Wave 30 (`1.0.0.79`) | Speedup |
| :--- | :--- |---:|---:|---:|---:|
| **`Shale-25M`** | `T158-TMAC` | `129 tok` | `1,012.6 tok/s` | **`1,159.1 tok/s`** | **`+14.5%`** |
| **`SmolLM2-360M`** | `Q4_0` | `88 tok` | `93.8 tok/s` | **`101.1 tok/s`** | **`+7.8%`** |
| **`TinyLlama-1.1B`** | `Q4_0` | `110 tok` | `38.5 tok/s` | **`43.3 tok/s`** | **`+12.5%`** |

### Speculative Decoding & Verification (`verify` `100% EXACT`)

- **`SmolLM2-135M -> 360M [Q4_0]` (`GCN-D3D12`, `k=4`, `gen=64`)**: `46/69 (66.7%)` accept, **`40.14 tok/s`** (`3.96x` vs `10.14 tok/s` Jaguar-INT8 draft), **`greedy=64/64 (100% EXACT)`**.
- **`Shale-13M -> 25M [T158]` (`Jaguar-INT8`, `k=4`, `gen=64`)**: `38/102 (37.3%)` accept, **`124.95 tok/s`** (up from `118.57 tok/s`, `+5.4%`), **`greedy=64/64 (100% EXACT)`**.
- **`verify` (`Shale-25M [T158]`, `SmolLM2-360M [Q4_0]`, `TinyLlama-1.1B [Q4_0]`)**: ALL PASS, **`Batch Verify (4-tok): argmax=4/4 (100% EXACT)`**, **`Split-K (pos=128): 100% EXACT`**.
