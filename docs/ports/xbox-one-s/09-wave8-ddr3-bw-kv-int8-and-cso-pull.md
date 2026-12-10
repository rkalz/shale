# Wave 8 — DDR3 Bandwidth Optimization, GCN 1.1 `KV-INT8`, & `pull-cso` Packaging

Wave 8 pushes GCN 1.1 `Q4_0` memory bandwidth to **46.7% of Xbox One S DDR3-2133** (`31.92 GB/s`), implements full **D3D12 `SIL_KV_INT8` symmetric quantized KV-cache** with long-context `ctx=1024–2048` verification, and adds **`pull-cso`** to bundle Xbox-compiled Microsoft DXBC `.cso` shaders directly into macOS-built MSIX packages.

---

## 1. Key Changes

### 1.1 Low-VGPR `Q4_0` GEMV & Vectorized `RMSNorm` (`kernels/gcn1_infer.hlsl`, `src/backends/d3d12/d3d12_engine.cpp`)
- **`gemv_q4_0_gcn` (`16 lanes/row` x `2 rows/thread` = `32 rows/TG`)**: Replaced the `32-lane x 4-row` layout with `16 lanes/row` and `2 rows/thread`, halving per-thread `uint4` weight VGPRs to maximize wavefront occupancy on GCN 1.1 `12 CUs` and cutting the `s_q4_red4` tree reduction from 5 barriers to **4 barriers**.
- **`gemv_q4_0_glu_gcn` (`16 lanes/row` x `1 row/thread` = `16 rows/TG`)**: Low-VGPR fused `W1 + W3 + Act` kernel (`2 uint4`s per thread, 4-barrier `s_q4_red4` reduction).
- **`rmsnorm_gcn`**: Vectorized `Load4` / `Store4` path when `(d_model & 3u) == 0u`.
- **`T158` Empirical Tuning**: Benchmarked `gemv_t158_4r_gcn` (`12.81 tok/s` on `Mistral-7B T158`) and `gemv_t158_direct_gcn` (zero-LDS multiply-shift unpack, `43.74 tok/s` on `TinyLlama-1.1B`) against Wave 7's LDS-LUT `gemv_t158_2r_gcn` (`67.75 tok/s` / `14.43 tok/s`), confirming the LDS-LUT `2r` kernel remains fastest on GCN 1.1 VALU and retaining it in `DispatchGemvEx`.

### 1.2 GCN 1.1 D3D12 `KV-INT8` & Long-Context (`ctx=1024–2048`)
- **Single-Buffer Packed Layout (`d3d12_engine.cpp`)**: Enabled `SIL_KV_INT8` in `d3d12_state_create_kv` (when `(head_dim & 3) == 0`). Each layer's `k_cache` and `v_cache` stores `int8_t[max_seq_len * kv_dim]` followed at 256-byte-aligned `kv_i8_scale_off` by per-head-token `float` absmax scales (`[max_seq_len * n_kv_heads]`), requiring zero extra root signature slots.
- **`rope_kv_write_i8_gcn` & `gqa_attn_gcn` (`kernels/gcn1_infer.hlsl`)**: Wavefront-per-head RoPE + parallel absmax reduction + race-free 4-byte packed `int8` stores (`uav1.Store`), plus sign-extended `read_i8` dequantization in `gqa_attn_gcn` (`p4 == 2u`).
- **Verification & Long-Context Benchmark (`src/bench/bench.c`)**: Extended `cmd_verify` (`#if SIL_HAVE_D3D12`) to verify `KV-INT8` against FP32 CPU reference, and added `ctx=1024` / `ctx=2048` `SmolLM2-135M Q4_0` benchmarks to `cmd_bench_shapes`.

### 1.3 `pull-cso` Packaging & HLSL Timestamp Override (`xbox_server.c`, `xbox_deploy.py`, `build_xbox.sh`, `d3d12_engine.cpp`)
- Added `GET /cso` and `GET /cso?name=<file>` to `src/ui/xbox_uwp/xbox_server.c` to list and stream `LocalState\dxbc_cache\*.cso`.
- Added `pull-cso` to `scripts/xbox_uwp/xbox_deploy.py` to pull hash-matched DXBC `.cso` blobs into `build/xbox/cso/` and prune stale hashes, and updated `scripts/xbox_uwp/build_xbox.sh` to bundle only hash-matched `.cso`s (`43` shaders staged in `1.0.0.33`).
- Added `CompareFileTime` check in `sil_d3d12_read_hlsl` so MSIX upgrades always prefer newer packaged HLSL over stale `LocalState` overrides, plus `-2147021830` (`ERROR_PACKAGE_UPDATING`) retry in `cmd_launch`.

---

## 2. Live Xbox One S Verification & Benchmarks

### 2.1 `--verify` Parity (including `KV-INT8`)
| Model | Backend | Max Logit Err | Greedy Match |
| :--- | :--- | :---: | :---: |
| `shale_xbox_25m_t158.sil` | `GCN 1.1 D3D12 (KV-FP32)` | `0.000000` | `100% EXACT` |
| `shale_xbox_25m_t158.sil` | `GCN 1.1 D3D12 (KV-FP16)` | `0.000081` | `100% EXACT` |
| `shale_xbox_25m_t158.sil` | `Hybrid CPU+GPU (LM-Head Split)` | `0.000081` | `100% EXACT` |
| `shale_xbox_25m_t158.sil` | **`GCN 1.1 D3D12 (KV-INT8)`** | **`0.000584`** | **`100% EXACT`** |
| `shale_xbox_13m_q4.sil` | `GCN 1.1 D3D12 (KV-FP32)` | `0.000001` | `100% EXACT` |
| `shale_xbox_13m_q4.sil` | `GCN 1.1 D3D12 (KV-FP16)` | `0.005960` | `100% EXACT` |
| `shale_xbox_13m_q4.sil` | `Hybrid CPU+GPU (LM-Head Split)` | `0.005960` | `100% EXACT` |
| `shale_xbox_13m_q4.sil` | **`GCN 1.1 D3D12 (KV-INT8)`** | **`0.006417`** | **`100% EXACT`** |

### 2.2 `Q4_0` DDR3 Bandwidth & Long-Context `KV-INT8` (`bench-shapes`)
| Model (`Q4_0`) | GCN 1.1 Single | GCN 1.1 16-Tok Burst | DDR3 BW (vs 68.3 GB/s) |
| :--- | :---: | :---: | :---: |
| `SmolLM2-135M Q4_0` | `156.69 tok/s` | **`169.10 tok/s`** | `12.82 GB/s (18.8%)` (`202.73 tok/s` 2-Stream) |
| `SmolLM2-360M Q4_0` | `100.25 tok/s` | **`103.53 tok/s`** | `21.09 GB/s (30.9%)` (`112.48 tok/s` 2-Stream) |
| `Qwen2.5-0.5B Q4_0` | `88.30 tok/s` | **`92.87 tok/s`** | `25.82 GB/s (37.8%)` (`94.60 tok/s` 2-Stream) |
| `TinyLlama-1.1B Q4_0` | `39.01 tok/s` | **`40.51 tok/s`** | `23.59 GB/s (34.5%)` |
| **`Qwen2.5-1.5B Q4_0`** | `36.33 tok/s` | **`36.75 tok/s`** | **`31.92 GB/s (46.7%)`** |

- **Long-Context `SmolLM2-135M Q4_0`**:
  - `ctx=1024`: `KV-FP32 = 45.0 MB` -> `KV-FP16 = 22.5 MB` (`16.18 tok/s @512`) -> **`KV-INT8 = 12.0 MB`** (`3.75x` smaller, **`16.41 tok/s @512`**).
  - `ctx=2048`: `KV-FP32 = 90.0 MB` -> `KV-FP16 = 45.0 MB` (`16.20 tok/s @512`) -> **`KV-INT8 = 23.9 MB`** (`3.77x` smaller, **`16.52 tok/s @512`**).
