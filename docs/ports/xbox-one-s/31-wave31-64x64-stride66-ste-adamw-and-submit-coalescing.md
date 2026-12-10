# Wave 31: Training Push (`64x64` Stride `66`, Single-Pass `float4` `STE`, `256T` `AdamW`, Submit Coalescing & Full `62`-CSO Pull)

> **Target**: Xbox One S (`SraKmd`, GCN 1.1 `12 CU` + Jaguar `6C`, UWP `1.0.0.84`–`1.0.0.87`)  
> **Scope**: `kernels/gcn1_train.hlsl`, `src/backends/d3d12/d3d12_train.cpp`, `src/ui/xbox_uwp/xbox_server.c`

---

## 1. Summary of Changes

1. **`64x64` `BK=16` SGEMM Bank-Conflict-Free LDS Stride (`66`) & Occupancy A/B**:
   - Updated `s_A[2][16][66]` and `s_B[2][16][66]` (`16.9 KB` LDS total, maintaining `2 WG/CU` occupancy on GCN 1.1) in `sgemm_nn_gcn`, `sgemm_nt_gcn`, and `sgemm_tn_gcn` (`kernels/gcn1_train.hlsl`).
   - **A/B Rejected (`s_A64_4`/`s_B64_4`)**: Adding separate `float4`-packed LDS staging arrays pushed `sgemm_tn_gcn` to `34,304 B` (`error X4586` > `32 KB` LDS limit) and `sgemm_nn_gcn` to `25.6 KB` (`1 WG/CU`), regressing `Shale-25M` SGEMM (`141.7 -> 145.8 ms`). Reverted `s_A64_4`/`s_B64_4`, keeping clean stride `66`.
   - Updated `DispatchSgemmEx` `NN` branch (`src/backends/d3d12/d3d12_train.cpp`) to route `NN 512x448x1152` to `64x64` (`397.42–418.97 GFLOP/s` vs `379.31–391.78 GFLOP/s` for `128x64` and `292.53–346.35 GFLOP/s` for `128x128`).

2. **Single-Pass `float4` `STE`, `256T` `AdamW`, & GPU Submit Coalescing**:
   - Upgraded `quantize_ste_t158_gcn` (`[numthreads(256, 1, 1)]`) to single-pass `float4` register-cached `Load4`/`Store4` for `p1 <= 2048` aligned matrices, cutting `Shale-25M` `STE` time from `6.1 ms` to **`4.5 ms`** (`1.36x`).
   - Upgraded `adamw_step_gcn` to `[numthreads(256, 1, 1)]` (`(p->elems + 1023) / 1024` dispatch) with host-precomputed `inv_bc1` / `inv_bc2` (`ap[5..6]`), cutting `Opt` from `21.0 ms` to **`19.4–20.0 ms`**.
   - Coalesced GPU command-list submits (`Zero + STE + ga=0 Fwd`, and `Bwd + AdamW` when `!dual_active && !use_muon`) while preserving 60-FPS Forward/Mid-Backward splits.

3. **`GET /cso` `256 KB` Buffer Fix (`xbox_server.c`)**:
   - Increased the `/cso` directory listing response buffer in `src/ui/xbox_uwp/xbox_server.c` from `16,384 B` (which truncated `dxbc_cache` alphabetically around `g` at 28 files) to `262,144 B` (`256 KB`) with an OOM guard, allowing `pull-cso` to retrieve all **62** matching `.cso` shaders (`40` train + `22` infer) and reducing `gcn1_train.hlsl` startup from `103,698.5 ms` (`40 compiled`) to **`481.6 ms`** (`40 cso/disk, 0 compiled`, **`215x`** faster).

---

## 2. Verified Live Xbox One S Benchmarks

### `TRAIN-CHECK` Parity & SGEMM (`1.0.0.84` / `1.0.0.87`, `SraKmd`)
- All `TRAIN-CHECK` parity & FlashAttention checks **PASS** (`max_err = 0.000000–0.000002`; `FlashAttn LDS S=256`: `3.55x–3.65x`; `hd32 S=256`: `11.66x–12.05x`).
- `1024x1024` SGEMM (`1.0.0.84`): `NN` **`540.30 GFLOP/s`** (`3.97 ms`), `NT` **`528.01 GFLOP/s`** (`4.07 ms`), `TN` **`535.44 GFLOP/s`** (`4.01 ms`).
- 6-Shape `A/B` Sweep (`1.0.0.84`):
  - `NT 512x448x1152`: `128x128` `297.22 GF` | **`128x64` `404.07 GF`** | `64x64` `339.89 GF`
  - `NT 512x1152x448`: `128x128` `426.24 GF` | `128x64` `369.86 GF` | **`64x64` `516.60 GF`**
  - `NN 512x448x1152`: `128x128` `292.53 GF` | `128x64` `391.78 GF` | **`64x64` `397.42 GF`**
  - `TN 1152x448x512`: `128x128` `381.46 GF` | `128x64` `360.45 GF` | **`64x64` `527.99 GF`**
  - `NT 1024x1024x1024`: `128x128` `343.43 GF` | `128x64` `428.02 GF` | **`64x64` `519.26 GF`**
  - `TN 448x448x512`: `128x128` `243.76 GF` | `128x64` `236.64 GF` | **`64x64` `368.52 GF`**

### `Shale-25M` QAT Training (`organic_valid.txt`, `opt=adamw`, `qat=1`, `profile=1`)

| Config | Wave 29 | **Wave 31 (`1.0.0.84`)** | Delta |
|---|---:|---:|---:|
| **`S=128, B=4` (20 steps)** | `2,528.1` avg / `2,532.9` peak tok/s (`200.5 ms`) | **`2,552.4` avg / `2,562.2` peak tok/s (`198.2 ms`)** | **`+24.3` avg / `+29.3` peak tok/s** (`STE 6.1->4.5ms`, `Opt 21.0->20.0ms`) |
| **`S=256, B=2` (10 steps)** | `2,401.5 tok/s` (`Opt=21.0 ms`, `val_loss=7.4738`) | **`2,411.7 tok/s`** (`Opt=19.4 ms`, `val_loss=7.4582`) | **`+10.2 tok/s`** (`Opt -1.6 ms`) |

- Host portable check: `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` — **ALL CHECKS PASSED**.
