# Wave 35: `16`-Token Batched Prefill (`chunk=16`) & Fused GLU for `T158` Models (`1,969.2` & `3,119.5 tok/s`)

> **Target**: Xbox One S (`SraKmd`, GCN 1.1 `12 CU` + Jaguar `6C`, UWP `1.0.0.96`–`1.0.0.97`)  
> **Scope**: `kernels/gcn1_infer.hlsl`, `src/backends/d3d12/d3d12_engine.cpp`, `scripts/xbox_uwp/build_xbox.ps1`

---

## 1. Summary of Changes

1. **`3-WG/CU` (`10.0 KB` LDS) `16`-Token `gemm_t158_gcn` & Fused `gemm_t158_glu_gcn` (`kernels/gcn1_infer.hlsl`)**:
   - Retiled `gemm_t158_gcn` (`[numthreads(256, 1, 1)]`, `64 rows/WG x 4 lanes`) from `8` tokens x `g_tile=64` (`320` cols) to **`16` tokens x `g_tile=32` (`160` cols, `8` groups/lane via `srv0.Load2`)** in `s_tx_b[16 * 160]` (`10,240 B`), reusing `s_tx_b` for post-loop `lane4` reduction so total LDS stays **`10,240 B` (`<= 10,922 B` -> `3 WGs/CU = 12 waves/CU`)**.
   - Added flat-coalesced `load_t158_batch_tx32` (`batch * 40` `Load4`s) and 4-token-grouped accumulation (`0..3`, `if (b4) 4..7`, `if (b8) 8..11`, `if (b12) 12..15`).
   - Added **`gemm_t158_glu_gcn`** (`64 rows/WG x 4 lanes`, `batch=1..16`, simultaneous 2-barrier `gate+up` reduction in `s_tx_b[0..2047]`), fusing `W1 + W3 + SiLU/ReLU^2` into a single dispatch + single `UavBarrier` for both `T158` prefill and `4`-token speculative verification (`64` total pre-compiled `.cso` shaders).

2. **`80`-Col Safe Prefill Strides & `chunk=16` `T158` Enablement (`src/backends/d3d12/d3d12_engine.cpp`)**:
   - Rounded `EnsurePrefillScratch` token strides (`px_stride`, `pq_stride`, `pk_stride`, `pqkv_stride`, `phb_stride`) up to `(((dim + 79) / 80) * 80 + 63) & ~63` so `T158` `80`-column zero-padded tail reads stay strictly within each token's zero-initialized slice.
   - Enabled `max_chunk = 16` for `SIL_QUANT_T158` (alongside `SIL_QUANT_Q4_0`) in `d3d12_prefill_tokens()` and routed `SIL_QUANT_T158` through `DispatchGemmPrefillGlu` in both `d3d12_prefill_tokens()` and `RecordBatchForward()`.

---

## 2. Verified Parity & Live Xbox One S Benchmarks (`1.0.0.96` / `1.0.0.97`, `SraKmd`)

- **Parity**:
  - `self-test`: **ALL CHECKS PASSED** (`24 cso/disk, 0 compiled`; `D3D12 hd=128 KV-FP16` & `KV-INT8` **`100% EXACT`**).
  - `verify shale_25m_organic_v3_best_t158.sil`: **ALL 12/12 `100% EXACT`** (`KV-FP32` `0.000002`, `Batch Verify 4/4` `0.001412`, `Split-K FP16 pos=128` `0.002091`, `Split-K INT8 pos=128` `0.004108`).
  - Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`: **ALL CHECKS PASSED** (`0` warnings).

### Warm Batched Prefill (`generate`, `backend=d3d12`, `tokens=32`)

| Model | Quant | Prompt | Previous Peak (`chunk=8`) | **Wave 35 (`chunk=16` + Fused GLU)** | Speedup |
|---|---|---:|---:|---:|---:|
| **`Shale-25M`** | `T158` | `128 tok` | `1,159.1 tok/s` (Wave 30) | **`1,969.2 tok/s`** (`1,614.0` cold) | **`+69.9%` (`1.70x`)** |
| **`Shale-25M`** | `T158` | `163 tok` | `1,290.4 tok/s` (Wave 33) | **`1,909.0 tok/s`** | **`+47.9%` (`1.48x`)** |
| **`Shale-13M`** | `T158` | `128 tok` | `1,141.6 tok/s` (Wave 14) | **`3,119.5 tok/s`** (`2,288.5` cold) | **`+173.3%` (`2.73x`)** |
