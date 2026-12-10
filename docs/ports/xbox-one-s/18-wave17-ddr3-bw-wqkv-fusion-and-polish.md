# Wave 17: Fused `Wqkv` Dispatch, `gemv_q4_0_gcn` LDS A/B Study & Final Campaign Polish

> **MSIX Version**: `1.0.0.54`  
> **Hardware**: Retail Xbox One S (`192.168.4.39`, AMD Jaguar `6C @ 1.75 GHz` + GCN 1.1 `12 CUs`, `68.3 GB/s` DDR3, `5120 MB` Game Mode)  
> **Scope**: Fused `Wqkv` projection (`wq` + `wk` + `wv` -> 1 dispatch + 1 barrier per layer) across decode, hybrid, prefill, and batch-verify; A/B evaluation of LDS-cached `x` + `s_q4_sx[16]` in `gemv_q4_0_gcn`; full regression audit across `T158-TMAC`, `Q4_0`, and `train-check`.

---

## 1. Fused `Wqkv` Projection (`UploadWqkvMatrix` + Single-Dispatch QKV)

Previously every transformer layer issued **3 separate GEMV/GEMM dispatches** (`wq`, `wk`, `wv`) reading the identical normalized activation `xb` (`pxb` in prefill/batch) three times and synchronizing with a 3-resource `UavBarrierBatch`.

Wave 17 fuses `wq`, `wk`, and `wv` into one row-concatenated `GpuMatrix gl->wqkv` (`q_dim + 2 * kv_dim` rows) at upload time in [`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp):

- **`UploadWqkvMatrix`**: Concatenates `wq`, `wk`, `wv` quantized `qs` and `scales` (or `FP32` rows) into a single `D3D12` default-heap buffer (`gl->wqkv`) whenever `wq`, `wk`, and `wv` share the same quant type and `total_rows <= 65535` (for `FP32`). To keep UMA footprint zero-overhead, when `gl->has_wqkv` is true, individual `gl->wq`, `gl->wk`, and `gl->wv` GPU buffers are **not** duplicated.
- **Unified Scratch Layout (`g->qkv` / `g->pqkv`)**:
  - Single-token decode (`RecordForwardStep`, `d3d12_forward_token_hybrid`): 1 `DispatchGemvEx(g, &gl->wqkv, &g->xb, &g->qkv, 0, 1)` writes `[Q | K | V]` contiguously (`q_va = g->qkv.va`, `k_va = q_va + q_dim*4`, `v_va = k_va + kv_dim*4`), followed by RoPE + KV write and `DispatchGqaAttn`.
  - Batched prefill & spec-verify (`d3d12_prefill_tokens`, `RecordBatchForward`): 1 `DispatchGemmPrefill(g, &gl->wqkv, &g->pxb, &g->pqkv, ..., g->pqkv_stride, 1)` writes `[Q | K | V]` per token (`pqkv_b = pqkv_stride * 4`), eliminating 2 GEMM dispatches per layer.

---

## 2. `gemv_q4_0_gcn` LDS-Cached `x` A/B Experiment (Reverted)

We hypothesized that caching `x` (`512` floats = `128 x float4`) and block sums `s_q4_sx[16]` in `groupshared` LDS inside `gemv_q4_0_gcn` (`kernels/gcn1_infer.hlsl`) would reduce redundant `srv2` loads across the 16 row-groups in a 256-thread workgroup.

Live A/B benchmark on Xbox One S (`192.168.4.39`):

| Kernel Variant | `Qwen2.5-1.5B [Q4_0]` Burst | `DDR3 BW` | `SmolLM2-135M KV-FP16 @512` | Outcome |
|---|---:|---:|---:|---|
| **Zero-K-loop-barrier `gemv_q4_0_gcn` (L1/L2 `x`)** | **`36.78 tok/s`** | **`31.95 GB/s (46.8%)`** | **`115.61 tok/s`** | **KEPT** |
| LDS-cached `s_q4_x[128]` + `s_q4_sx[16]` (3 barriers / 16 blks) | `27.15 tok/s` | `23.58 GB/s (34.5%)` | `101.70 tok/s` | **REVERTED** |

**Why**: On GCN 1.1 (`12 CUs`), `x` (`d_model <= 4096`, `<= 16 KB`) already hits the shared L1/L2 cache across wavefronts with **zero** `s_barrier` stalls. Inserting `GroupMemoryBarrierWithGroupSync()` inside the `K`-loop stalls all 4 wavefronts per workgroup on every 16-block tile and cuts CU occupancy, costing `~26%` throughput. Keeping the zero-barrier kernel preserved **`31.95 GB/s` (`46.8%` DDR3 BW)**.

---

## 3. Verified Live Xbox One S Results (`1.0.0.54`)

### Exact Numerical Parity (`verify`)

- **`Shale-25M` (`T158-TMAC`, `d=448, L=12`)**: **`100% EXACT`** across `KV-FP32` (`max_logit_err=0.000002`), `KV-FP16` (`0.001729`), `Hybrid LM-Head Split` (`0.001729`), `4-tok Batch Verify` (`0.001746`, `4/4`), `Split-K pos=128` (`0.001215`, `125 vs 125`), and `KV-INT8` (`0.008164`).
- **`SmolLM2-360M` (`Q4_0`, `d=960, L=32`)**: **`100% EXACT`** across `KV-FP32` (`0.000021`), `KV-FP16` (`0.010242`), `Hybrid` (`0.010242`), `4-tok Batch Verify` (`0.009791`, `4/4`), `Split-K pos=128` (`0.015326`, `520 vs 520`), and `KV-INT8` (`0.216989`).
- **`Baguettotron-321M` (`Q4_0`, `d=576, L=80`)**: **`100% EXACT`** greedy parity across `KV-FP32` (`0.000014`), `KV-FP16` (`0.011677`), `Hybrid` (`0.011677`), `4-tok Batch Verify` (`0.011871`, `4/4`), `Split-K pos=128` (`100% EXACT` `65168 vs 65168`, `max_logit_err=0.072720`), and `KV-INT8` (`0.223736`).

### Measured Throughput (`bench` & `bench-shapes`)

| Workload / Model | `GCN 1.1 Compute` | `GCN 1.1 Burst (16-tok)` | `Hybrid 2-Stream Aggr` | Notes |
|---|---:|---:|---:|---|
| **`SmolLM2-135M` (`Q4_0`)** | `149.22 tok/s` (`6.70 ms`) | `166.17 tok/s` (`6.02 ms`) | **`175.01 tok/s`** (`5.71 ms`) | `KV-FP16 @512`: **`115.61–116.25 tok/s`**, `KV-INT8 @512`: **`113.50 tok/s`** |
| **`SmolLM2-360M` (`Q4_0`)** | `92.53 tok/s` (`10.81 ms`) | **`98.48 tok/s`** (`10.15 ms`) | `97.82 tok/s` (`10.22 ms`) | `20.07 GB/s` (`29.4%` DDR3 BW) |
| **`Baguettotron-321M` (`Q4_0`, `L=80`)** | `63.66 tok/s` (`15.71 ms`) | `66.08 tok/s` (`15.13 ms`) | **`70.44 tok/s`** (`14.20 ms`) | 240 -> 80 QKV dispatches/tok |
| **`Qwen2.5-1.5B` (`Q4_0`)** | `36.14 tok/s` (`31.39 GB/s`) | **`36.78 tok/s`** (`31.95 GB/s`) | `32.15 tok/s` (`LM-Head`) | **`46.8%` DDR3 BW** |
| **`Mistral-7B` (`T158-TMAC`)** | `14.48 tok/s` (`20.91 GB/s`) | **`14.61 tok/s`** (`21.10 GB/s`) | `12.96 tok/s` (`LM-Head`) | `30.9%` DDR3 BW (`OOM-GUARD` active) |
