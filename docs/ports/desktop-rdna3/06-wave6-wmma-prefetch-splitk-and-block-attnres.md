# Wave 6 — Software-Pipelined WMMA Prefetch (`78.05 TFLOP/s`), Split-K `dW` & End-to-End Block `AttnRes` (`arXiv:2603.15031`)

> **Branch**: `desktop-rdna3` (not merged to `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6`), Intel Core i7-13700K, Intel UHD Graphics 770  
> **Peak Observed Wave 6 Performance**: **`78.05 TFLOP/s`** (`4096^2 NT` WMMA VRAM, **`+15.5%`** vs W5), **`68,928.3 tok/s`** (`Shale-85M QAT` `B=16, S=256`, **`6.57x`** W2 / **`~248M tok/hr`**), **`57,662.0 tok/s`** (`Shale-125M QAT` `B=32, S=256`, **`~208M tok/hr`**), **`54,067.1 tok/s`** (`Shale-125M QAT` `B=16, S=256`, **`73.30 ms` GPU step**), **`39,441.5 tok/s`** (`Shale-125M B=32` exact Polar Express `NorMuon`, **`~142M tok/hr`**), **`49,973.6 tok/s`** (`Shale-125M S=512`)

---

## 1. Summary of Changes

### Part A — WMMA GEMM Rocket
1. **Software-Pipelined Register Prefetch (`kernels/rdna3_wmma.comp`)**
   - In the `128×128` path, hoisted next-K-tile `uvec4` global loads into registers (`na0, na1, nb0, nb1`) **before** the `16` `coopMatMulAdd` instructions so GDDR6 latency overlaps Tensor Core compute.
   - Lifted **`4096×4096 NT`** from `67.56` to **`78.05 TFLOP/s` (`+15.5%`)** and **`2048×2048 NT`** from `51.06` to **`57.25 TFLOP/s` (`+12.1%`)**.
2. **Deterministic Split-K `128×128` TN `dW` + Barrier-Hidden `OP_SPLITK_ACCUM`**
   - Added `#ifdef WMMA_SPLITK` (`rdna3_wmma_tn_sk.spv`) splitting the `K` dimension across `gl_WorkGroupID.z` with zero atomics and writing partial FP32 products to `sk_buf[0..2]`.
   - Added coalesced 4-float/thread `OP_SPLITK_ACCUM` (`tr_splitk_accum.spv`, charged honestly to `wmma_bwd_dw`), overlapped concurrently with `p_glu_b`, `d_tmp += d_u*W3`, `attn_pre_d`, and `d_tmp += d_k*Wk` when `BS >= 2048`.
3. **Tighter `p_wmma64` Routing (`src/backends/vulkan_wmma/vk_wmma_train.cpp`)**
   - Changed auto-routing threshold from `tiles128 < 192u` to **`tiles128 < 24u`** so larger `dX` / `dW` shapes stay on the higher-throughput `128×128` kernel.

### Part B — End-to-End Block `AttnRes` (`arXiv:2603.15031`)
1. **Opt-In `.sil` Format & Shared Helper (`src/core/silicon_format.{h,c}`, `src/layers/attnres.h`, `src/cli/main.c`)**
   - Added `SIL_FLAG_ATTNRES = 1u << 4`, `SIL_ATTNRES_MAX_SRC = 8`, `sil_attnres_block_size(n_layers)`, and zero-initialized `attnres_att`/`attnres_ffn`/`attnres_final` pseudo-query weights (100% backward-compatible `.sil` layout when flag is `0`).
   - Added `--attnres` CLI flag and self-contained single-token `sil_layer_attnres_forward` helper.
2. **Full Cross-Backend Inference (`cpu_scalar.c`, `cpu_avx1.c`, `cpu_avx2.c`, `kernels/rdna3_infer.hlsl`, `d3d12_pc_engine.cpp`)**
   - Implemented exact Block `AttnRes` in Scalar, AVX1, AVX2, and D3D12 SM 6.6 (`attnres_rdna3`, `72` DXIL objects total), passing `--self-test` save/load round-trip and parity across all backends.
3. **Exact Vulkan WMMA Training (`kernels/rdna3_vk_train_ops.comp`, `vk_wmma_train.cpp`)**
   - Added `OP_ATTNRES_FWD`, `OP_ATTNRES_BWD_DX`, and coalesced `[32,8]` zero-atomic `OP_ATTNRES_BWD_DW` (`45` SPIR-V objects total), verified via CPU finite-difference (**`dS_e=0.00000 dP_e=0.00000 dW_e=0.00000`**).

---

## 2. Observed Wave 6 Results (RX 7900 XTX, Windows)

### 2.1 `Shale-125M` (`B=16, S=256`, QAT, AdamW) GPU Timestamp Profile (`--profile`, step 2)

| Bucket | Wave 3 | Wave 4 | Wave 5 | **Wave 6** | W5 → W6 | W3 → W6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zero_ste`** | `1.80 ms` | `1.51 ms` | `1.50 ms` | `1.49 ms` (`2.0%`) | `-0.7%` | `-17.2%` |
| **`cast_act`** | `10.85 ms` | `5.62 ms` | `2.91 ms` | `2.92 ms` (`4.0%`) | `+0.3%` | `-73.1%` |
| **`wmma_fwd`** | `18.63 ms` | `13.92 ms` | `14.07 ms` | **`11.23 ms`** (`15.3%`) | **`-20.2%`** | **`-39.7%`** |
| **`wmma_bwd_dw`** | `33.38 ms` | `18.56 ms` | `18.19 ms` | **`16.34 ms`** (`22.3%`) | **`-10.2%`** | **`-51.0%`** |
| **`wmma_bwd_dx`** | `15.99 ms` | `9.30 ms` | `10.56 ms` | `13.92 ms` (`19.0%`) | `+31.8%` | `-12.9%` |
| **`attn_fwd`** | `25.78 ms` | `10.50 ms` | `5.26 ms` | `5.28 ms` (`7.2%`) | `+0.4%` | `-79.5%` |
| **`attn_bwd`** | `44.73 ms` | `25.45 ms` | `6.94 ms` | `6.92 ms` (`9.4%`) | `-0.3%` | **`-84.5%`** |
| **`rms`** | `8.01 ms` | `6.13 ms` | `6.38 ms` | `6.35 ms` (`8.7%`) | `-0.5%` | `-20.7%` |
| **`misc_ops`** | `5.70 ms` | `5.74 ms` | `4.89 ms` | **`4.50 ms`** (`6.1%`) | **`-8.0%`** | `-21.1%` |
| **`opt`** | `11.66 ms` | `9.11 ms` | `4.35 ms` | `4.35 ms` (`5.9%`) | `0.0%` | `-62.7%` |
| **GPU Total** | `176.51 ms` | `105.83 ms` | `75.07 ms` | **`73.30 ms`** (`55.9K tok/s`) | **`-2.4%`** | **`-58.5%` (`2.41x`)** |

*Note: On `Shale-125M` (`B=32, S=256`, `NorMuon(PE)` + `RelaxQAT(w=5)` + `QKNorm/VRes/Softcap`), step 2 GPU total dropped from `151.25 ms` (W5) to **`148.11 ms` (`55,309.1 tok/s` theoretical)**, with `wmma_bwd_dw` falling **`35.27 -> 29.27 ms` (`-17.0%`)**!*

### 2.2 End-to-End 10-Step QAT Training Throughput (`smoke_corpus.txt`, Windows)

| Model / Batch / Seq | Optimizer / Flags | Wave 5 VK | **Wave 6 VK-WMMA** | W5 → W6 | Loss (`1 -> 10`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Shale-85M` (`B=16, S=256`)** | AdamW, QAT | `67,780.4` | **`68,928.3 tok/s`** (`6.57x` W2 / **`~248M tok/hr`**) | **`+1.7%`** | `6.2372 -> 4.1108` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, QAT | `53,632.5` | **`54,067.1 tok/s`** (`4.64x` W2 / **`~195M tok/hr`**) | **`+0.8%`** | `6.2019 -> 3.8558` |
| **`Shale-125M` (`B=32, S=256`)** | AdamW, QAT | `52,873.3` | **`57,662.0 tok/s`** (**`~208M tok/hr`**) | **`+9.1%`** | `6.2041 -> 3.9872` |
| **`Shale-125M` (`B=32, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | `38,700.6` | **`39,441.5 tok/s`** (**`~142M tok/hr`**) | **`+1.9%`** | `6.2441 -> 0.9636` |
| **`Shale-125M` (`B=16, S=512`)** | AdamW, QAT | `49,770.1` | **`49,973.6 tok/s`** (**`~180M tok/hr`**) | **`+0.4%`** | `6.2120 -> 3.9443` |

### 2.3 Block `AttnRes` Controlled 30-Step A/B (`Shale-125M`, `B=16, S=256`, `NorMuon+RelaxQAT(w=10)+QKNorm/VRes/Softcap`, `--seed 42`)

| Variant | Step 1 Loss | Step 10 | Step 20 | Step 30 | Val Loss / PPL | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`flags=0x7`)** | `6.1625` | `1.1085` | `0.2144` | `0.1597` | `0.1556` / `1.17` | **`30,835.9 tok/s`** |
| **+ Block `AttnRes` (`flags=0x17`, `s_blk=3`)** | `6.1582` | `1.9199` | `0.2469` | `0.1608` | `0.1591` / `1.17` | `24,501.5 tok/s` (`110.44 ms` step 2) |

*Note: On the tiny `151 KB` `smoke_corpus.txt` both models saturate to `val_ppl=1.17` by step 30; true generalization delta should be evaluated during Phase C organic pretraining (`FineWeb-Edu` + `WikiText-103`). In Block `AttnRes` `--profile`, `rms` was `40.76 ms` (`36.9%`) due to multi-pass `OP_ATTNRES_FWD`/`BWD_DX` reads over `ar_pool` — a clear optimization target if `--attnres` wins on organic data.*

```mermaid
xychart-beta
    title "Wave 6 Peak WMMA & Training Progression (RX 7900 XTX)"
    x-axis ["W2 85M", "W5 85M", "W6 85M", "W2 125M", "W5 125M B32", "W6 125M B32", "W5 NM32", "W6 NM32"]
    y-axis "Training Throughput (tok/s)" 0 --> 72000
    bar [10488.3, 67780.4, 68928.3, 11641.3, 52873.3, 57662.0, 38700.6, 39441.5]
```
*Observed 10-step QAT training throughput on AMD Radeon RX 7900 XTX (`smoke_corpus.txt`; `NM32` = `B=32` exact Polar Express `NorMuon` + `RelaxQAT` + `QKNorm/VRes/Softcap`).*

### 2.4 Verification & Cross-OS Parity
- **Build & PE imports:** `build\win\shale.exe` (`0` warnings `-Werror`, `dxc -WX`, `glslang`, `72 DXIL + 45 SPV`); `llvm-readobj --coff-imports` shows **ONLY `KERNEL32.dll` + UCRT**.
- **`--self-test` (Windows & WSL2):** ALL PASS, including 4-layer `T158` Block `AttnRes` `.sil` save/load round-trip + parity: `AVX1` **`0.000000`**, `AVX2` **`0.000000`**, `RDNA3 D3D12` **`0.000001`**, `Intel Xe D3D12` **`0.000003` Win / `0.000004` WSL2** (`match=6/6`).
- **`--wmma-check`:**
  - `WMMA 4096x4096`: `63.80 NN / 78.05 NT / 67.49 TN TFLOP/s` (`PASS`).
  - `WMMA 2048x2048`: `59.47 NN / 57.25 NT / 50.11 TN TFLOP/s`, `TN accum=1 max_err=0.000027` (`PASS`).
  - `VK WMMA 64x64 TN accum=1 768x768x4096`: `35.64 TFLOP/s`, `max_err=0.00260` (`PASS`).
  - `VK WMMA 128x128 Split-K=4 TN accum=1 768x768x4096`: `23.87 TFLOP/s` (standalone w/ serialized barrier), `max_err=0.00251` (`PASS`).
  - `VK WMMA FlashAttn hd=32/64/128`: `0.00000–0.00019` (`PASS`).
  - `VK PolarExpress WMMA 64x128`: `||OO^T-I||_F/sqrt(M)=0.1774` (`PASS`).
  - `VK Block AttnRes Fwd+Bwd FD`: **`dS_e=0.00000 dP_e=0.00000 dW_e=0.00000` (`PASS`)**.
  - All 3 1-batch overfits PASS (`AdamW+QAT`: `47,679.4 tok/s`; `NorMuon+RelaxQAT+flags=0x7`: `11,911.4 tok/s`; **`NorMuon+RelaxQAT+flags=0x17 (+AttnRes)`: `4.1733 -> 1.1411 @ 8,890.4 tok/s`**).
- **Exported 18-layer `Shale-125M T158` Block `AttnRes` (`--verify`):** **`max_logit_err=0.000001` (`100% EXACT`)** on `Scalar`, `AVX2 FMA3/F16C`, and `RX 7900 XTX`; **`0.000004` (`100% EXACT`)** on `Intel UHD 770`.
- **WSL2 (`ssh rofael@localhost`):** `build/wsl/shale` (`0` warnings, `72 DXIL`), `--self-test` & `--train-check` (`SGEMM 2048^2 TN 19.91 TF/s`, `FlashAttn dQ 0.000024`, `1-Batch QAT Overfit 4.1730 -> 1.4237 @ 6,590.5 tok/s`) **PASS**.
- **Portable:** `make clean && make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` **PASS**.
