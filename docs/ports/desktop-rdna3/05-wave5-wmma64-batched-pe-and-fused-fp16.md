# Wave 5 — `64x64` WMMA, 12-Way Batched Polar Express, Zero-Atomic 2-Stage GNorm, `BR=64` FlashAttention-2 & Direct-FP16 Fused Ops

> **Branch**: `desktop-rdna3` (not merged to `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6`), Intel Core i7-13700K, Intel UHD Graphics 770  
> **Peak Observed Wave 5 Performance**: **`67,780.4 tok/s`** (`Shale-85M QAT` `B=16, S=256`, **`6.46x`** Wave 2 / **`~244M tok/hr`**), **`53,632.5 tok/s`** (`Shale-125M QAT` `B=16, S=256`, **`4.61x`** Wave 2 / **`~193M tok/hr`**), **`49,770.1 tok/s`** (`Shale-125M QAT` `B=16, S=512`, **`~179M tok/hr`**), **`38,700.6 tok/s`** (`Shale-125M B=32` exact Polar Express `NorMuon`, **`+61.2%`** vs W4, **`loss 6.2441 -> 0.9676`** in 10 steps!)

---

## 1. Summary of Changes

1. **`64x64` Hardware WMMA Tile Mode (`kernels/rdna3_wmma.comp`)**
   - Added `#ifdef WMMA_TILE64` (`4×Wave32` = `128` threads/WG, `BK=32`, `2×2` `16×16×16` accumulators/subgroup, `9.2–10.2 KB` LDS) compiling 3 new SPIR-V modules (`rdna3_wmma64_{nn,nt,tn}.spv`, `40` SPIR-V objects total).
   - Auto-dispatched in `vk_wmma_train.cpp` when `tiles128 < 192u` for higher CU occupancy on smaller matrices (`35.92 TFLOP/s` on `768×768×4096 TN accum=1`).
2. **`BR=64` WMMA FlashAttention-2 & Precomputed `D_vec` (`kernels/rdna3_vk_flashattn_wmma.comp`, `kernels/rdna3_vk_train_ops.comp`)**
   - Upgraded `FA_NSG=4, BR=64, BC=32` (keeping `FA_MODE=0, hd=128` at `NSG=2, BR=32` to stay within `64 KB` LDS), coalesced 4-float tile loads (zero integer division), LPT causal block scheduling, full-tile fast paths, batched `2`-tile `sO` updates (`2×` fewer `sg_sync()` in `fwd`), and zero-`sdS` register-cached `dS` in `bwd_dkv` (reusing `sP`, fitting `hd=64` inside `30.25 KB` LDS for `2 WGs/CU`).
   - Added `OP_ATTN_PRE_D` (`tr_attn_pre_d.spv`, `4` rows/WG, zero barriers) so `bwd_dq` no longer reads `O`, and launched `bwd_dq` + `bwd_dkv` **concurrently** behind a single barrier.
3. **Zero-Atomic 2-Stage `OP_GNORM` + `OP_REDUCE_SUM` & 12-Way Batched Polar Express**
   - Replaced atomic CAS in `OP_GNORM` with deterministic grid-stride partial sums + new `OP_REDUCE_SUM` (`tr_reduce_sum.spv`).
   - Added `polar_express_wmma_batch` (up to `12` same-shape matrices in lockstep across all barriers) with single-cast `&f16_A, &f16_A` / `&f16_B, &f16_B`, coalesced 4-float `OP_MUON_PREP` / `OP_MUON_SCALE`, and zero-atomic batched Frobenius norms.
4. **Direct-FP16 Fused Ops, Register-Cached RMSNorm & Full-Wave32 RoPE (`kernels/rdna3_vk_train_ops.comp`)**
   - Added `vec2 vr[2]` register-cached fast paths (`n <= 1024`) + optional direct packed FP16 output in `OP_RMS_FWD` and `OP_ADD_RMS_FWD`, and `float dyr[4]/xvr[4]/wvr[4]` register caching in `OP_RMS_BWD_DX`.
   - Added coalesced 2-pair (`4`-float) direct FP16 outputs to `OP_GLU_FWD`, `OP_GLU_BWD` (overlapped with `xn_ffn` cast), and `OP_CE` (eliminating FP32 `dlogits`, `d_g`, `d_u` allocations and LM-head backward casts).
   - Upgraded `OP_ROPE` to full-Wave32 (`32×4`, `4` heads/WG, `4×` fewer workgroups).

---

## 2. Hardware Alignment Finding & Fix During Wave 5

- **`BC_P = 36` broke RDNA 3 `coopMatLoad` stride alignment (`S=64 hd=64 dK_e=0.91695`):** Halving padding from `BC_P = 40` to `36` (`72 B`, not `16 B`-aligned) caused `VK_KHR_cooperative_matrix` on `gfx1100` to misread lanes during `coopMatLoad` on `float16_t` `sP`, causing `dK`/`dV` errors and `NaN` in the 1-batch overfit tests. Restoring **`BC_P = 40`** (`80 B`, `16 B`-aligned) keeps `bwd_dkv hd=64` at `30.25 KB <= 32 KB` LDS and immediately restored **every** `hd=32/64/128` check to `0.00000–0.00019`!

---

## 3. Observed Wave 5 Results (RX 7900 XTX, Windows)

### 3.1 `Shale-125M` (`B=16, S=256`, QAT, AdamW) GPU Timestamp Profile (`--profile`, step 2)

| Bucket | Wave 3 | Wave 3.5 | Wave 4 | **Wave 5** | W4 → W5 | W3 → W5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zero_ste`** | `1.80 ms` | `1.48 ms` | `1.51 ms` | `1.50 ms` (`2.0%`) | `-0.7%` | `-16.7%` |
| **`cast_act`** | `10.85 ms` | `6.04 ms` | `5.62 ms` | **`2.91 ms`** (`3.9%`) | **`-48.2%` (`1.93x`)** | **`-73.2%`** |
| **`wmma_fwd`** | `18.63 ms` | `13.94 ms` | `13.92 ms` | `14.07 ms` (`18.7%`) | `+1.1%` | `-24.5%` |
| **`wmma_bwd_dw`** | `33.38 ms` | `19.80 ms` | `18.56 ms` | **`18.19 ms`** (`24.2%`) | `-2.0%` | **`-45.5%`** |
| **`wmma_bwd_dx`** | `15.99 ms` | `9.59 ms` | `9.30 ms` | `10.56 ms` (`14.1%`) | `+13.5%` | `-34.0%` |
| **`attn_fwd`** | `25.78 ms` | `19.05 ms` | `10.50 ms` | **`5.26 ms`** (`7.0%`) | **`-49.9%` (`2.00x`)** | **`-79.6%` (`4.90x`)** |
| **`attn_bwd`** | `44.73 ms` | `46.94 ms` | `25.45 ms` | **`6.94 ms`** (`9.3%`) | **`-72.7%` (`3.67x`)** | **`-84.5%` (`6.45x`)** |
| **`rms`** | `8.01 ms` | `5.52 ms` | `6.13 ms` | `6.38 ms` (`8.5%`) | `+4.1%` | `-20.3%` |
| **`misc_ops`** | `5.70 ms` | `5.85 ms` | `5.74 ms` | **`4.89 ms`** (`6.5%`) | **`-14.8%`** | `-14.2%` |
| **`opt`** | `11.66 ms` | `10.23 ms` | `9.11 ms` | **`4.35 ms`** (`5.8%`) | **`-52.3%` (`2.09x`)** | **`-62.7%`** |
| **GPU Total** | `176.51 ms` | `138.43 ms` | `105.83 ms` | **`75.07 ms`** (`54.6K tok/s`) | **`-29.1%`** | **`-57.5%` (`2.35x`)** |

*Note: On `Shale-125M` (`B=32, S=256`, `NorMuon(PE)` + `RelaxQAT(w=5)` + `QKNorm/VRes/Softcap`), step 2 GPU total was **`151.25 ms` (`54,160.3 tok/s` theoretical)** with all 126 matrices orthogonalized in just **`opt: 5.63 ms` (`3.7%`)**!*

### 3.2 End-to-End 10-Step QAT Training Throughput (`smoke_corpus.txt`, Windows)

| Model / Batch / Seq | Optimizer / Flags | Wave 2 D3D12 | Wave 3.5 VK | Wave 4 VK | **Wave 5 VK-WMMA** | Loss (`1 -> 10`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Shale-85M` (`B=16, S=256`)** | AdamW, QAT | `10,488.3` | `29,653.8` | `53,614.2` | **`67,780.4 tok/s`** (`6.46x` W2 / **`~244M tok/hr`**) | `6.2372 -> 4.1106` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, QAT | `11,641.3` | `29,148.5` | `39,357.1` | **`53,632.5 tok/s`** (`4.61x` W2 / **`~193M tok/hr`**) | `6.2019 -> 3.9081` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | `27,199.2` | `36,211.5` | **`51,359.8 tok/s`** (`~185M tok/hr`) | `6.2507 -> 0.6688` |
| **`Shale-125M` (`B=16, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | `16,056.5` | `16,934.5` | **`32,907.2 tok/s`** (`+94.3%` vs W4) | **`6.2507 -> 1.0635`** |
| **`Shale-125M` (`B=32, S=256`)** | AdamW, QAT | — | `29,779.1` | `39,140.4` | **`52,873.3 tok/s`** (`~190M tok/hr`) | `6.2041 -> 3.9873` |
| **`Shale-125M` (`B=32, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | `21,075.3` | `24,008.7` | **`38,700.6 tok/s`** (`+61.2%` vs W4 / **`~139M tok/hr`**) | **`6.2441 -> 0.9676`** |
| **`Shale-125M` (`B=16, S=512`)** | AdamW, QAT | — | — | `32,549.8` | **`49,770.1 tok/s`** (`+52.9%` vs W4 / **`~179M tok/hr`**) | `6.2120 -> 3.9381` |

```mermaid
xychart-beta
    title "Shale-85M & Shale-125M QAT Training Progression (tok/s, RX 7900 XTX)"
    x-axis ["W2 85M", "W4 85M", "W5 85M", "W2 125M", "W4 125M", "W5 125M", "W4 125M NM32", "W5 125M NM32"]
    y-axis "Training Throughput (tok/s)" 0 --> 70000
    bar [10488.3, 53614.2, 67780.4, 11641.3, 39357.1, 53632.5, 24008.7, 38700.6]
```
*Observed 10-step QAT training throughput on AMD Radeon RX 7900 XTX (`smoke_corpus.txt`; `NM32` = `B=32` exact Polar Express `NorMuon` + `RelaxQAT` + `QKNorm/VRes/Softcap`).*

### 3.3 Verification & Parity
- **Build & PE imports:** `build\win\shale.exe` (`0` warnings `-Werror`, `dxc -WX`, `glslang`, `70 DXIL + 40 SPV`); `llvm-readobj --coff-imports` shows **ONLY `KERNEL32.dll` + UCRT**.
- **WMMA, FlashAttn-2 & Polar Express (`--wmma-check`):**
  - `WMMA 2048x2048`: `61.15 NN / 51.06 NT / 50.27 TN TFLOP/s`, `TN accum=1` `max_err=0.000027` (`PASS`).
  - `WMMA 4096x4096`: `65.06 NN / 67.56 NT / 67.69 TN TFLOP/s` (`max_err=0.000044–0.000048`, `PASS`).
  - `VK WMMA 64x64 TN accum=1 768x768x4096`: **`35.92 TFLOP/s`**, `max_err=0.00260` (`PASS`).
  - `VK WMMA FlashAttn S=16 hd=32`: **`dQ_e=0.00000 dK_e=0.00008 dV_e=0.00001` (`PASS`)**.
  - `VK WMMA FlashAttn S=64 hd=64`: **`dQ_e=0.00000 dK_e=0.00014 dV_e=0.00001` (`PASS`)**.
  - `VK WMMA FlashAttn S=64 hd=128`: **`dQ_e=0.00002 dK_e=0.00019 dV_e=0.00002` (`PASS`)**.
  - `VK PolarExpress WMMA 64x128`: **`||OO^T-I||_F/sqrt(M)=0.1774` (`PASS`)**.
  - `VK WMMA 1-Batch Overfit`: AdamW+QAT `4.1845 -> 1.8347 @ 42,380.4 tok/s` (`PASS`); NorMuon+RelaxQAT+QKNorm/VRes/Softcap `4.1747 -> 1.1307 @ 11,844.6 tok/s` (`PASS`, `1.94x` W4).
- **Exported `Shale-125M T158` (`--verify`):** **`max_logit_err=0.000000` (`100% EXACT`)** on both `RX 7900 XTX` and `Intel UHD 770`; `0.000001` (`100% EXACT`) on `AVX2 FMA3/F16C` and `Scalar`.
- **WSL2 (`ssh rofael@localhost`):** `build/wsl/shale` (`0` warnings, `70 DXIL`), `--self-test` & `--train-check` (`SGEMM 2048^2 TN 18.84 TF/s`, `FlashAttn dQ 0.000024`, `1-Batch QAT Overfit 4.1730 -> 1.4237 @ 7,367.7 tok/s`) **PASS**.
- **Portable:** `make clean && make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` **PASS**.
