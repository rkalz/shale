# Xbox One S Wave 1: GCN 1.1 `T2+T3` GEMV, `O(S^2)` `attn_bwd_dkv`, Zero-Reupload Workflow & Zero-Warning CI

> **Wave 1** eliminates the primary GCN 1.1 (`SraKmd`) inference and training bottlenecks from Wave 0 — delivering **`3.07x`–`21.13x`** GPU inference speedups (`Shale-13M` `160.99 -> 493.60 tok/s`, `TinyLlama-1.1B T158` `3.17 -> 66.98 tok/s`) and a **`14.57x`** on-console `2M QAT` training speedup (`156.6 -> 2,281.0 tok/s`) — while adding an in-place MSIX upgrade / HLSL hot-reload / LAN `POST /fetch` workflow and zero-warning `fxc /WX` GitHub Actions CI.

---

## 1. Engineering Changes Implemented

### 1.1 GCN 1.1 Inference Kernels & Barrier Batching ([`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl), [`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp))
- **`gemv_t158_gcn`**: Upgraded from 1 row/TG to **`64` output rows/threadgroup** (`4` lanes/row), a division-free `(b * 228u) >> 11u` cooperative `T2+T3` LDS LUT (`s_lut2[64 * 9]`, `s_lut3[64 * 27]`, `11.25 KB` LDS), and `16 B` `Load4` weight reads.
- **`gemv_q4_0_gcn`**: Upgraded to **`32` output rows/threadgroup** (`8` lanes/row) with `8 KB` LDS-cached `x` (`s_qx[2048]`) via `Load4`, keeping all 64 Wave64 lanes saturated even at `d=576`.
- **`gemv_fp32_gcn`**: Vectorized `Load4` FP32 weight & activation reads.
- **Concurrent Projection Barriers (`UavBarrierBatch`)**: Batched `Q/K/V` and `W1/W3` UAV barriers so independent projections overlap concurrently across all 12 GCN CUs.

### 1.2 GCN 1.1 Training Kernels ([`kernels/gcn1_train.hlsl`](../../../kernels/gcn1_train.hlsl), [`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp))
- **Bank-Conflict-Free `SGEMM`**: Padded LDS tiles (`s_A[16][65]`, `s_B[16][65]`) with `Load4` + `[unroll]`, raising `512x512` `SGEMM` from `292.62` to **`327.56 GFLOP/s` (`0.82 ms`, `max_err=0.000000`)**.
- **`O(S^3) -> O(S^2)` `attn_bwd_dkv_gcn`**: Precomputed per-query `d_attn_dot` before the key/value loop, removing the inner `S`-length reduction and cutting `2M QAT` step time by **`14.57x`**.

### 1.3 Zero-Reupload Iteration Workflow & Zero-Warning CI
- **In-Place MSIX Upgrades**: [`build_xbox.sh`](../../../scripts/xbox_uwp/build_xbox.sh) auto-increments `build/xbox/version_rev.txt` (`Version="1.0.0.<REV>"`) and [`xbox_deploy.py`](../../../scripts/xbox_uwp/xbox_deploy.py) stops the running `Rkalz.ShaleXbox` without uninstalling, preserving all `LocalState` models/corpora.
- **Hot-Reload HLSL**: `sil_d3d12_set_override_kernel_dir(local_dir)` lets uploaded `gcn1_{infer,train}.hlsl` files in `LocalState` override packaged shaders immediately on the next run.
- **Direct LAN Fetch**: `POST /fetch` in [`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c) streams `.sil` / `.silbpe` / `.txt` directly from a LAN HTTP server into `LocalState`.
- **Zero-Warning CI**: Added `xbox-uwp` job (`fxc.exe /WX`, `vswhere.exe` + `Enter-VsDevShell`, `clang-cl`, PE import audit, `makemsix`) and upgraded CI actions to `actions/checkout@v7` and `actions/upload-artifact@v7` in [`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml). Resolved all HLSL `warning X3078` loop-variable shadowing warnings.

---

## 2. Verification Gate & Wave-0 -> Wave-1 Hardware Benchmarks

- **Parity**: `train-check` `max_err=0.000000`; `verify` on `Shale-13M` (`T158`) and `SmolLM2-135M` (`Q4_0`) **`100% EXACT`** on both `KV-FP32` and `KV-FP16`.
- **`2M QAT` Training Loss Parity (`B=4, S=128, d=160, L=4`)**: Exact match (`step 1: 8.3283` -> `step 20: 6.6182` -> `step 30: 6.6983`) at **`2,281.0 tok/s`**.

| Benchmark (`GCN 1.1 D3D12`) | Wave 0 (Bring-Up) | **Wave 1** | Speedup |
|---|---:|---:|---:|
| `train-check` `512x512` `SGEMM` | `292.62 GFLOP/s` | **`327.56 GFLOP/s`** (`0.82 ms`) | `1.12x` |
| `Shale-13M` (`T158`) `bench` | `160.99 tok/s` | **`493.60 tok/s`** | **`3.07x`** |
| `Stress-110M` (`T158`) `bench` | `43.35 tok/s` | **`362.33 tok/s`** | **`8.36x`** |
| `Stress-110M` (`Q4_0`) `bench` | `114.65 tok/s` | **`304.60 tok/s`** (`12.19 GB/s`) | **`2.66x`** |
| `SmolLM2-135M` (`T158`) `bench-shapes` | `21.33 tok/s` | **`186.99 tok/s`** | **`8.77x`** |
| `SmolLM2-135M` (`Q4_0`) `bench-shapes` | `55.12 tok/s` | **`145.40 tok/s`** | **`2.64x`** |
| `SmolLM2-135M` (`Q4_0`) `generate` (`64` tok) | `46.68 tok/s` | **`106.12 tok/s`** | **`2.27x`** |
| `SmolLM2-360M` (`T158`) `bench-shapes` | `9.21 tok/s` | **`127.72 tok/s`** | **`13.87x`** |
| `SmolLM2-360M` (`Q4_0`) `bench-shapes` | `25.90 tok/s` | **`73.45 tok/s`** | **`2.84x`** |
| `Qwen2.5-0.5B` (`T158`) `bench-shapes` | `6.03 tok/s` | **`109.34 tok/s`** | **`18.13x`** |
| `Qwen2.5-0.5B` (`Q4_0`) `bench-shapes` | `19.54 tok/s` | **`63.01 tok/s`** (`17.52 GB/s`) | **`3.22x`** |
| `TinyLlama-1.1B` (`T158`) `bench-shapes` | `3.17 tok/s` | **`66.98 tok/s`** | **`21.13x`** |
| `TinyLlama-1.1B` (`Q4_0`) `bench-shapes` | `10.30 tok/s` | **`26.40 tok/s`** | **`2.56x`** |
| `2M` `QAT` GPU Training (`B=4, S=128`) | `156.6 tok/s` | **`2,281.0 tok/s`** | **`14.57x`** |

```mermaid
xychart-beta
    title "Xbox One S Wave 0 -> Wave 1 GCN 1.1 Inference Speedup (tok/s)"
    x-axis ["13M T158", "110M T158", "110M Q4", "135M T158", "135M Q4", "360M T158", "0.5B T158", "1.1B T158"]
    y-axis "Tokens / Sec" 0 --> 520
    bar [161, 43, 115, 21, 55, 9, 6, 3]
    bar [494, 362, 305, 187, 145, 128, 109, 67]
```
*Paired bars compare Wave 0 bring-up baselines vs Wave 1 `64-row/TG` `T2+T3` + `8 KB` LDS `Q4_0` + batched projection barriers on `SraKmd` (`tok/s`).*
