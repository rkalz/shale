# Wave 14: Batched `gemm_t158_gcn` / `gemm_q4_0_gcn` & `rmsnorm` / `ffn_act` Dispatch Fusion

> **Target**: Retail **Xbox One S** (`192.168.4.39`, GCN 1.1 `12 CUs`, `68.3 GB/s` DDR3)  
> **MSIX**: `1.0.0.49` | **Commit**: Wave 14 (`Track 2`)

---

## 1. Bottlenecks Addressed

1. **`gemm_t158_gcn` (`kernels/gcn1_infer.hlsl`)**:
   - Replaced slow integer `% 3u` / `/ 3u` divisions per weight byte with exact magic-multiply base-3 decode (`(b * 171u) >> 9u`, exact for `0..255`).
   - Vectorized `s_tx_b` activation tile loads with `Load4` when `(x_cnt & 3u) == 0u && (p4 & 3u) == 0u`.
   - Replaced the `p3`-iteration sequential scalar reduction (`p3 * 3` barriers) with 1–2 `float4` tree reductions via `s_q4_red4` (`2–4` barriers total).
2. **`gemm_q4_0_gcn` (`kernels/gcn1_infer.hlsl`)**:
   - Switched `s_qx_b` to `float4 s_qx_b4[8 * 64]` with `dot(w4, s_qx_b4[...])` across 2-byte pairs (`j2 = 0..1`) and `float4` `s_q4_red4` tree reduction (`2–4` barriers instead of `24`).
   - Kept the inner loop compact without multi-branch `[unroll]` code bloat, keeping on-device `D3DCompile` time at **17.9s** for all 18 shaders and avoiding VGPR spilling.
3. **Batched `rmsnorm_gcn` & `ffn_act_gcn` (`kernels/gcn1_infer.hlsl` + `src/backends/d3d12/d3d12_engine.cpp`)**:
   - Added `p1 = x_stride_f32` (`gid.x * p1`) to `rmsnorm_gcn` and `p2 = stride_f32` (`gid.y * p2`) to `ffn_act_gcn`.
   - Replaced per-token `for (int t = 0; t < chunk; t++)` dispatch loops in `d3d12_prefill_tokens` and `RecordBatchForward` with single `Dispatch(chunk, 1, 1)` and `Dispatch((d_ff+63)/64, chunk, 1)` calls.

---

## 2. Live Xbox One S Benchmarks & Parity

| Workload / Model | Wave 11–12 | **Wave 14** | Speedup / Notes |
|---|---:|---:|---|
| **`Shale-2M -> Shale-25M` Async SSD (`k=4`, `verify=1`)** | `382.69 tok/s` (`1.67x`) | **`469.83 tok/s` (`2.03x`)** | **`+22.8%`** (`ssd=12/13`, `64/64 100% EXACT`) |
| **`Shale-13M-Organic-v3-8K` `B=8` Prefill (`49 tok`)** | `507.6 tok/s` | **`1,141.6 tok/s`** | **`2.25x`** (`1,127.8–1,141.6 tok/s`) |
| **`SmolLM2-360M Q4_0` `B=8` Prefill (`41 tok`)** | `92.3 tok/s` | **`91.2 tok/s`** | Parity (`4/4` batch `argmax=100% EXACT`) |
| **`TinyLlama-1.1B Q4_0` `B=8` Prefill (`47 tok`)** | `38.6 tok/s` | **`38.6 tok/s`** | Parity |
| **`SmolLM2-135M -> 360M` (`d3d12`, `k=2`, `verify=1`)** | `36.06 tok/s` | **`35.47 tok/s`** | `78.0%` accept, `64/64 100% EXACT` |
| **`Shale-25M-Organic-v3` `4-tok` Batch Verify** | `—` | **`max_logit_err=0.001746`** | `argmax=4/4 (100% EXACT)` |
| **`SmolLM2-360M Q4_0` `4-tok` Batch Verify** | `—` | **`max_logit_err=0.009366`** | `argmax=4/4 (100% EXACT)` |
