# Wave 33: `16`-Token Batched Prefill (`chunk=16`) for `Q4_0` Models (`SmolLM2-360M` & `TinyLlama-1.1B`)

> **Target**: Xbox One S (`SraKmd`, GCN 1.1 `12 CU` + Jaguar `6C`, UWP `1.0.0.90`–`1.0.0.91`)  
> **Scope**: `kernels/gcn1_infer.hlsl`, `src/backends/d3d12/d3d12_engine.cpp`

---

## 1. Summary of Changes

1. **`64 rows/WG x 4 lanes` (`batch <= 16`) `Q4_0` Batched Prefill & Fused GLU Kernels (`kernels/gcn1_infer.hlsl`)**:
   - Resized `s_qx_b4[16 * 32]` (`8,192 B`) and `s_qx_sub4[16][4]` (`256 B`) (`12,544 B` total LDS with `s_q4_red4[256]`, staying `<= 16 KB` for **`2 WG/CU`** occupancy on GCN 1.1).
   - Upgraded `gemm_q4_0_gcn` and `gemm_q4_0_glu_gcn` (`[numthreads(256, 1, 1)]`) to `64 rows/WG x 4 lanes` (`b_tile = 4`), flat-coalesced `s_qx_b4` loading when `b_tile == 4u`, and 4-token-grouped inner accumulation (`0..3`, `if (b4) 4..7`, `if (b8) 8..11`, `if (b12) 12..15`) reusing `k0..k3` / `kg0..kg3` + `ku0..ku3` registers to avoid VGPR spilling.

2. **Host `chunk=16` Enablement (`src/backends/d3d12/d3d12_engine.cpp`)**:
   - Updated `DispatchGemmPrefill` (`SIL_QUANT_Q4_0`) and `DispatchGemmPrefillGlu` grid X dispatch from `(rows + 31) / 32` to `(rows + 63) / 64`.
   - Expanded `EnsurePrefillScratch` (all 9 scratch buffers) and `emb_row_up` from `8u` to `16u` token capacity.
   - Set `max_chunk = (g->m->cfg.quant_type == SIL_QUANT_Q4_0) ? 16 : 8` in `d3d12_prefill_tokens()`, halving DDR3 weight reads and GPU submit/barrier overhead for `Q4_0` prompt processing.

---

## 2. Verified Parity & Live Xbox One S Benchmarks

### Parity (`1.0.0.90` / `1.0.0.91`, `SraKmd`)
- `self-test`: **ALL CHECKS PASSED** (`D3D12 hd=128 KV-FP16` `err7=0.005298`, `err128=0.012827` **`100% EXACT`**; `D3D12 hd=128 KV-INT8` `err7=0.002435`, `err128=0.006425` **`100% EXACT`** via `chunk=16` 128-token `Q4_0` prefill).
- `verify smollm2_360m_q4.sil`: **ALL PASS `100% EXACT`** (`Batch Verify 4/4` `0.008043`, `Split-K FP16` `0.042142`, `Split-K INT8` `0.276856`).
- `verify tinyllama_1b_q4.sil`: **ALL PASS `100% EXACT`** (`Batch Verify 4/4` `0.009538`, `Split-K FP16` `0.025879`, `Split-K INT8` `0.143487`).
- Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`: **ALL CHECKS PASSED** (`0` warnings).

### Warm Batched Prefill (`generate`, `backend=d3d12`, `tokens=32`)

| Model | Quant | Prompt | Wave 30 (`chunk=8`) | **Wave 33 (`chunk=16`)** | Speedup |
|---|---|---:|---:|---:|---:|
| **`SmolLM2-360M`** | `Q4_0` | `109 tok` | `101.1 tok/s` | **`158.4 tok/s`** (`156.4` cold) | **`+56.7%` (`1.57x`)** |
| **`TinyLlama-1.1B`** | `Q4_0` | `123 tok` | `43.3 tok/s` | **`69.9 tok/s`** (`69.7` warm) | **`+61.4%` (`1.61x`)** |
| **`Shale-25M`** | `T158` | `169 tok` | `1,159.1 tok/s` | **`1,290.4 tok/s`** (`1,197.2` cold) | **`+11.3%`** (`0` regression) |
