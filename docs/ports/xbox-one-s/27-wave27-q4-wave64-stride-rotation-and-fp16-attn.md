# Wave 27 — Inference Decode Deep-Dive: Wave64 `Q4_0` + Stride Rotation & Multi-Token `KV-FP16` Attention

**Status:** Complete & Verified on Live Xbox One S (`192.168.4.39`, build `1.0.0.72`, `35` pre-compiled `.cso` shaders, `0` compiler warnings, `make PORTABLE=1 WERROR=1` + `--self-test` PASS)

---

## 1. Profile-Driven Root Causes (from Wave 26 `[D3D12-DECODE-PROF]`)

1. **`1024 B` Power-of-2 DDR3 / L2 Set Aliasing & Low WG Occupancy on `Q4_0` (`K <= 2048`)**:
   - On `TinyLlama-1.1B` (`K=2048`, `stride_b = 64 * 16 = 1024 B`), `Wo` (`64` WGs) and `Wqkv` (`80` WGs) hit only `13.0–14.0 GB/s`, whereas `W2` (`64` WGs, `stride_b = 2816 B`) hit `29.1 GB/s` and `FFN` hit `35.6 GB/s`.
   - Added `gemv_q4_0_w64_gcn` (`[numthreads(64, 1, 1)]`, 1 wavefront/WG, `4` rows/WG, `16` lanes/row) with row-staggered block rotation `rot = ((n_blocks & 15u) == 0u && n_blocks >= 64u) ? ((row & 3u) * 16u) : 0u` in [`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl), and applied the same rotation in `gemv_q4_0_glu_gcn`.
   - Scoped `gemv_q4_0_w64_gcn` in [`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp) to `w->rows <= 4096 && w->padded_cols <= 2048` so wide `W2` (`K=5632`) stays on the `256`-thread `gemv_q4_0_gcn` (`x` shared across 32 rows/TG: `4.52 ms` vs `8.10 ms` on `w64`).

2. **Multi-Token Parallel `KV-FP16` Attention (`gqa_attn_gcn`)**:
   - Added register-resident `Load2` (`4` FP16s/load) multi-token wavefront fast paths to `gqa_attn_gcn` when `p4 == 1u` (`SIL_KV_FP16`):
     - `hd == 64u`: `4` tokens/wavefront (`16` lanes/token) + 4-way online softmax merge.
     - `hd == 32u`: `8` tokens/wavefront (`8` lanes/token) + 8-way online softmax merge.

3. **Single-Pass Wave64 `rmsnorm_gcn` & `Load4` `argmax_gcn`**:
   - Switched `rmsnorm_gcn` to `[numthreads(64, 1, 1)]` with register-cached single-pass `Load4`/`Store4` for `n4 <= 256u` (`d <= 1024`).
   - Vectorized `argmax_gcn` with `srv0.Load4` while preserving exact `>` tie-breaking order.

---

## 2. Live Xbox One S Results (`192.168.4.39`, build `1.0.0.72`)

### Decode Throughput & DDR3 Bandwidth

| Model | Baseline (`1.0.0.69`) | Wave 27 (`1.0.0.72`) | Speedup |
| :--- | :--- | :--- | :--- |
| **`TinyLlama-1.1B [Q4_0]`** (`16-tok` burst) | `38.51 tok/s` (`22.42 GB/s`, `32.8%`) | **`47.75 tok/s` (`27.80 GB/s`, `40.7%`)** | **`+24.0%`** (`1-tok`: `37.95 -> 46.99 tok/s`, **`+23.8%`**) |
| **`SmolLM2-360M [Q4_0]`** (`16-tok` burst) | `98.78 tok/s` (`20.13 GB/s`, `29.5%`) | **`104.81 tok/s` (`21.35 GB/s`, `31.3%`)** | **`+6.1%`** (`1-tok`: `92.98 -> 98.71 tok/s`, **`+6.2%`**) |
| **`Shale-25M [T158-TMAC]`** (`16-tok` burst) | `524.44 tok/s` (`3.17 GB/s`) | **`654.30 tok/s` (`3.96 GB/s`)** | **`+24.8%`** (`1-tok`: `404.13 -> 491.50 tok/s`, **`+21.6%`**) |

### `[D3D12-DECODE-PROF] pos=32` Comparison

- **`TinyLlama-1.1B [Q4_0]`**: `24.67 -> 20.39 ms` (`Wqkv 4.65->3.86`, `Wo 3.99->2.34` [`1.71x`], `FFN 8.03->7.38`, `W2 4.90->4.52`, `Attn 1.00->0.48` [`2.08x`], `RoPE 0.60->0.10` [`6.0x`], `Arg 0.08->0.03`).
- **`SmolLM2-360M [Q4_0]`**: `10.52 -> 9.93 ms` (`Attn 1.97->0.68` [`2.90x`], `FFN 3.19->2.54`, `Arg 0.12->0.04`).
- **`Shale-25M [T158-TMAC]`**: `1.78 -> 1.44 ms` (`Attn 0.55->0.18` [`3.06x`]).

### Parity & Self-Test Verification

- **`verify` (`TinyLlama-1.1B`, `SmolLM2-360M`, `Shale-25M`)**: **ALL 100% EXACT** (`KV-FP32`, `KV-FP16`, `Hybrid`, `Batch Verify 4/4`, `Split-K`, `KV-INT8`).
- **`self-test`** (Xbox & Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`): **ALL CHECKS PASSED**.
