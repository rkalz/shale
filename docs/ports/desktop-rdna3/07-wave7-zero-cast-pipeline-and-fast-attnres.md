# Wave 7 — Zero-Cast FP16 Activation Pipeline, Per-Mode WMMA/Split-K Tuning & Register-Cached Fused Block `AttnRes`

> **Branch**: `desktop-rdna3` (not merged to `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6`), Intel Core i7-13700K, Intel UHD Graphics 770  
> **Peak Observed Wave 7 Performance**: **`78.28 TFLOP/s` (`NT`) / `70.29 TFLOP/s` (`TN`) / `66.77 TFLOP/s` (`NN`)** (`4096^2` WMMA VRAM), **`77,110.4 tok/s`** (`Shale-85M QAT` `B=16, S=256`, **`7.35x`** W2 / **`~278M tok/hr`**), **`65,441.1 tok/s`** (`Shale-125M QAT` `B=32, S=256`, **`~236M tok/hr`**), **`61,346.1 tok/s`** (`Shale-125M QAT` `B=16, S=256`, **`65.33 ms` GPU step** / **`~221M tok/hr`**), **`59,066.0 tok/s`** (`Shale-125M QAT` `B=16, S=512`, **`~213M tok/hr`**), **`43,366.3 tok/s`** (`Shale-125M B=32` exact Polar Express `NorMuon`, **`~156M tok/hr`**), **`28,278.9 tok/s`** (`Shale-125M B=16` Block `AttnRes`, **`+15.4%`** vs W6)

---

## 1. Summary of Changes

1. **Per-Mode `128x128` WMMA Prefetch & Smart Split-K Routing (`kernels/rdna3_wmma.comp`, `vk_wmma_train.cpp`)**
   - Kept software-pipelined register prefetch (`na0, na1, nb0, nb1`) strictly for **`WMMA_MODE == 1` (`NT`)** where it delivered **`78.28 TFLOP/s`** on `4096^2`.
   - Restored the lean lower-VGPR direct load-to-LDS K-loop for **`WMMA_MODE == 0` (`NN`)** and **`WMMA_MODE == 2` (`TN` / Split-K)**, recovering `4096^2 NN` (`63.80 -> 66.77 TFLOP/s`, `+4.7%`), `4096^2 TN` (`67.49 -> 70.29 TFLOP/s`, `+4.1%`), `2048^2 NN` (`59.47 -> 62.02 TFLOP/s`, `+4.3%`), and `wmma_bwd_dx` (`13.92 -> 9.90 ms`, **`-28.9%`**).
   - Replaced the blanket `BS >= 2048 && t128 < 192` Split-K rule with `pick_sk(M, N)` (`BS >= 4096u`, `SK=4` if `t128 <= 16`, `SK=2` if `t128 <= 40`, else `1`), stopping redundant partial traffic on `96`-tile `w2`/`w1`/`w3` shapes that already saturate all `96 CUs`.
2. **Zero-Cast FP16 Activation Pipeline (`kernels/rdna3_vk_flashattn_wmma.comp`, `kernels/rdna3_vk_train_ops.comp`, `vk_wmma_train.cpp`)**
   - Added direct FP16 `O_f16` output (`b5`) to `FA_MODE == 0` WMMA FlashAttention-2 (keeping `BC_P = 40` `16 B`-aligned untouched).
   - Added FP16-only output mode (`write_f16 == 2`) to `OP_RMS_FWD`, `OP_ADD_RMS_FWD`, and `OP_GLU_FWD`, dropping FP32 `ly.xn_att`, `ly.xn_ffn`, and `ly.ffn_act` in favor of FP16 buffers (`ly.xn_att_f16`, `ly.xn_ffn_f16`, `ly.ffn_act_f16`, `ly.ao_f16`) and sharing a single `attn_out` buffer across all layers.
   - Added `vec2`-paired direct FP16 `dX` output (`b5`) to `OP_RMS_BWD_DX` and uniform `subgroupShuffleXor` direct FP16 output (`write_f16 == 2`) to `OP_ROPE` (requiring Wave32), overlapping `rope(dQ)`, `rope(dK)`, and `cast_f16(dV)` concurrently behind one barrier.
   - Upgraded `OP_RMS_BWD_DW` and `OP_ATTNRES_BWD_DW` from `[32, 8]` to **`[32, 16]`** (`512` threads/WG, `2 KB` LDS, zero atomics).
   - Slashed `cast_act` on `Shale-125M B=16` from **`2.92 ms` to `0.05 ms` (`-98.3%`)**.
3. **Register-Cached Single-Pass Fused Block `AttnRes` (`kernels/rdna3_vk_train_ops.comp`, `vk_wmma_train.cpp`)**
   - Added `d <= 1024` register-cached single-pass fast paths to `OP_ATTNRES_FWD` and `OP_ATTNRES_BWD_DX` using compile-time unrolled `k = 0..7` loads and `g_ar[16][16]` (`2` barriers total instead of `4*K` / `2*K`).
   - Added optional **fused RMSNorm + direct FP16 output** (`pc.p5 = fuse_rms`) directly inside `OP_ATTNRES_FWD`, eliminating all 37 separate `rms_fwd` launches.
   - Removed redundant `copy_buf(&d_p, &d_in)` in backward and overlapped `ar_bwd_dw` with `cast_f16(&d_p, &ctx.f16_A)` (FFN) and the next layer prologue (Attn).
   - Cut `Shale-125M` `--attnres` `rms` bucket from **`40.76 ms` to `27.97 ms` (`-31.4%`)** and step 2 GPU total from **`110.44 ms` to `91.95 ms` (`-16.7%`)**.

---

## 2. Observed Wave 7 Results (RX 7900 XTX, Windows)

### 2.1 `Shale-125M` (`B=16, S=256`, QAT, AdamW) GPU Timestamp Profile (`--profile`, step 2)

| Bucket | Wave 3 | Wave 4 | Wave 5 | Wave 6 | **Wave 7** | W6 → W7 | W3 → W7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zero_ste`** | `1.80 ms` | `1.51 ms` | `1.50 ms` | `1.49 ms` | `1.49 ms` (`2.3%`) | `0.0%` | `-17.2%` |
| **`cast_act`** | `10.85 ms` | `5.62 ms` | `2.91 ms` | `2.92 ms` | **`0.05 ms`** (`0.1%`) | **`-98.3%`** | **`-99.5%`** |
| **`wmma_fwd`** | `18.63 ms` | `13.92 ms` | `14.07 ms` | `11.23 ms` | `11.74 ms` (`18.0%`) | `+4.5%` | `-37.0%` |
| **`wmma_bwd_dw`** | `33.38 ms` | `18.56 ms` | `18.19 ms` | `16.34 ms` | `16.97 ms` (`26.0%`) | `+3.9%` | `-49.2%` |
| **`wmma_bwd_dx`** | `15.99 ms` | `9.30 ms` | `10.56 ms` | `13.92 ms` | **`9.90 ms`** (`15.1%`) | **`-28.9%`** | `-38.1%` |
| **`attn_fwd`** | `25.78 ms` | `10.50 ms` | `5.26 ms` | `5.28 ms` | `5.43 ms` (`8.3%`) | `+2.8%` | `-78.9%` |
| **`attn_bwd`** | `44.73 ms` | `25.45 ms` | `6.94 ms` | `6.92 ms` | `7.27 ms` (`11.1%`) | `+5.1%` | **`-83.7%`** |
| **`rms`** | `8.01 ms` | `6.13 ms` | `6.38 ms` | `6.35 ms` | **`4.33 ms`** (`6.6%`) | **`-31.8%`** | `-45.9%` |
| **`misc_ops`** | `5.70 ms` | `5.74 ms` | `4.89 ms` | `4.50 ms` | **`3.82 ms`** (`5.8%`) | **`-15.1%`** | `-33.0%` |
| **`opt`** | `11.66 ms` | `9.11 ms` | `4.35 ms` | `4.35 ms` | `4.35 ms` (`6.7%`) | `0.0%` | `-62.7%` |
| **GPU Total** | `176.51 ms` | `105.83 ms` | `75.07 ms` | `73.30 ms` | **`65.33 ms`** (`62.7K tok/s`) | **`-10.9%`** | **`-63.0%` (`2.70x`)** |

*Additional Wave 7 `--profile` step 2 GPU totals:*
- **`Shale-125M` (`B=32, S=256`, AdamW, QAT):** **`119.66 ms`** (`68,463.5 tok/s` theoretical; `cast_act: 0.12 ms`, `wmma_bwd_dx: 16.54 ms`, `misc_ops: 12.16 ms`).
- **`Shale-125M` (`B=32, S=256`, `NorMuon(PE)+RelaxQAT(w=5)+QKNorm/VRes/Softcap`):** **`131.48 ms`** (`62,307.7 tok/s` theoretical; down from `148.11 ms` W6, `-11.2%`; `cast_act: 0.67 ms`, `opt: 6.06 ms`).
- **`Shale-125M` (`B=16, S=256`, `NorMuon(PE)+RelaxQAT(w=5)+QKNorm/VRes/Softcap+AttnRes`):** **`91.95 ms`** (`44,545.1 tok/s` theoretical; down from `110.44 ms` W6, `-16.7%`; **`rms: 27.97 ms`**, down from `40.76 ms` W6, **`-31.4%`**).

### 2.2 End-to-End 10-Step QAT Training Throughput (`smoke_corpus.txt`, Windows)

| Model / Batch / Seq | Optimizer / Flags | Wave 6 VK | **Wave 7 VK-WMMA** | W6 → W7 | Loss (`1 -> 10`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Shale-85M` (`B=16, S=256`)** | AdamW, QAT | `68,928.3` | **`77,110.4 tok/s`** (`7.35x` W2 / **`~278M tok/hr`**) | **`+11.9%`** | `6.2372 -> 4.1060` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, QAT | `54,067.1` | **`61,346.1 tok/s`** (`5.27x` W2 / **`~221M tok/hr`**) | **`+13.5%`** | `6.2019 -> 3.8494` |
| **`Shale-125M` (`B=32, S=256`)** | AdamW, QAT | `57,662.0` | **`65,441.1 tok/s`** (**`~236M tok/hr`**) | **`+13.5%`** | `6.2041 -> 3.9850` |
| **`Shale-125M` (`B=32, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `flags=0x7` | `39,441.5` | **`43,366.3 tok/s`** (**`~156M tok/hr`**) | **`+10.0%`** | `6.2441 -> 0.9662` |
| **`Shale-125M` (`B=16, S=512`)** | AdamW, QAT | `49,973.6` | **`59,066.0 tok/s`** (**`~213M tok/hr`**) | **`+18.2%`** | `6.2120 -> 3.9314` |
| **`Shale-125M` (`B=16, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `flags=0x17 (+AttnRes)` | `24,501.5` | **`28,278.9 tok/s`** (**`~102M tok/hr`**) | **`+15.4%`** | `6.2262 -> 1.9456` |

*Note: Wave 6 Block `AttnRes` throughput (`24,501.5 tok/s`) was measured over a 30-step `w=10` run; Wave 7 (`28,278.9 tok/s`) is 10 steps `w=5` on the same model/batch/seq, and GPU step 2 profile improved directly from `110.44 ms` to **`91.95 ms` (`-16.7%`)**.*

```mermaid
xychart-beta
    title "Wave 7 Training Throughput Progression (RX 7900 XTX, tok/s)"
    x-axis ["W2 85M", "W6 85M", "W7 85M", "W6 125M B16", "W7 125M B16", "W7 125M B32", "W6 NM32", "W7 NM32"]
    y-axis "Training Throughput (tok/s)" 0 --> 80000
    bar [10488.3, 68928.3, 77110.4, 54067.1, 61346.1, 65441.1, 39441.5, 43366.3]
```
*Observed 10-step QAT training throughput on AMD Radeon RX 7900 XTX (`smoke_corpus.txt`; `NM32` = `B=32` exact Polar Express `NorMuon` + `RelaxQAT` + `QKNorm/VRes/Softcap`).*

### 2.3 Verification & Cross-OS Parity
- **Build & PE imports:** `build\win\shale.exe` (`0` warnings `-Werror`, `dxc -WX`, `glslang`, `72 DXIL + 45 SPV`); `llvm-readobj --coff-imports` shows **ONLY `KERNEL32.dll` + UCRT**.
- **`--self-test` (Windows & WSL2):** ALL PASS, including Block `AttnRes` `T158` save/load round-trip + parity: `AVX1` **`0.000000`**, `AVX2` **`0.000000`**, `RDNA3 D3D12` **`0.000001`**, `Intel Xe D3D12` **`0.000003` Win / `0.000004` WSL2** (`match=6/6`).
- **`--wmma-check`:**
  - `WMMA 2048x2048`: **`62.02 NN / 57.83 NT / 51.74 TN TFLOP/s`**, `TN accum=1 max_err=0.000027` (`PASS`).
  - `WMMA 4096x4096`: **`66.77 NN / 78.28 NT / 70.29 TN TFLOP/s`** (`PASS`).
  - `VK WMMA 64x64 TN accum=1 768x768x4096`: `35.48 TFLOP/s`, `max_err=0.00260` (`PASS`).
  - `VK WMMA 128x128 Split-K=4 TN accum=1 768x768x4096`: `23.12 TFLOP/s`, `max_err=0.00251` (`PASS`).
  - `VK WMMA FlashAttn hd=32/64/128`: `0.00000–0.00019` (`PASS`).
  - `VK PolarExpress WMMA 64x128`: `||OO^T-I||_F/sqrt(M)=0.1774` (`PASS`).
  - `VK Block AttnRes Fwd+Bwd FD`: **`dS_e=0.00000 dP_e=0.00000 dW_e=0.00000` (`PASS`)**.
  - `VK Block AttnRes Fused+RMS+FP16`: **`y_e=0.00000 inv_e=0.00000 f16_e=0.00192` (`PASS`)**.
  - All 3 1-batch overfits PASS:
    - `AdamW+QAT`: `4.1845 -> 1.8228 @` **`56,445.7 tok/s`** (`+18.4%` vs W6 `47,679.4 tok/s`).
    - `NorMuon+RelaxQAT+flags=0x7`: `4.1747 -> 1.1213 @` **`12,421.2 tok/s`**.
    - `NorMuon+RelaxQAT+flags=0x17 (+AttnRes)`: `4.1733 -> 1.1241 @` **`9,783.6 tok/s`** (`+10.0%` vs W6 `8,890.4 tok/s`).
- **Exported 18-layer `Shale-125M T158` Block `AttnRes` (`--verify`):** **`max_logit_err=0.000000` (`100% EXACT`)** on `AVX2 FMA3/F16C`, **`0.000001` (`100% EXACT`)** on `Scalar` and `RX 7900 XTX`, **`0.000004` (`100% EXACT`)** on `Intel UHD 770`.
- **WSL2 (`ssh rofael@localhost`):** `build/wsl/shale` (`0` warnings, `72 DXIL`), `--self-test` **PASS**.
- **Portable:** `make clean && make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` **PASS**.
