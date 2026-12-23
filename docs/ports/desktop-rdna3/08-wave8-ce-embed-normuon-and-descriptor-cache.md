# Wave 8 — Zero-Spill Single-Pass `OP_CE`, Chunked CSR `OP_EMBED_BWD`, `24`-Way Fused Polar Express `NorMuon` & Descriptor Set Cache

> **Branch**: `desktop-rdna3` (not merged to `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6`), Intel Core i7-13700K, Intel UHD Graphics 770  
> **Peak Observed Wave 8 Performance**: **`77,395.9 tok/s`** (`Shale-85M QAT` `B=16, S=256`, **`7.38x`** W2 / **`~279M tok/hr`**), **`65,532.3 tok/s`** (`Shale-125M QAT` `B=32, S=256`, **`~236M tok/hr`**), **`61,750.2 tok/s`** (`Shale-125M QAT` `B=16, S=256`, **`65.16 ms`** step / **`~222M tok/hr`**), **`59,534.9 tok/s`** (`Shale-125M QAT` `B=16, S=512`, **`~214M tok/hr`**), **`44,824.6 tok/s`** (`Shale-125M B=32` exact Polar Express `NorMuon` `ga=1`, **`+3.4%`** vs W7), **`52,526.3 tok/s`** (`Shale-125M B=32 ga=2` exact Polar Express `NorMuon`, **`~189M tok/hr`** Phase-C rate!)

---

## 1. Summary of Changes (Phase-C Ready)

1. **Zero-Spill Single-Pass `OP_CE` (`<= 4K`) + 2-Pass Online Softmax (`> 4K`) (`kernels/rdna3_vk_train_ops.comp`)**
   - Added a compile-time unrolled zero-array VGPR fast path (`z0..z7`, `e0..e7`) for `V_st <= 4096u`: `1` VRAM read of `logits`, `1` `exp` per element, and `0` `tanh` calls in backward.
   - Added an array-free **2-pass online softmax** path for `V_st > 4096u` (`8K` / `16K+` Phase-C vocabs, cutting `logits` VRAM traffic from `3` passes to `2`).
   - *Finding during Wave 8:* An initial `vec2 zr[16]` (`V_st <= 8192u`) array spilled to private scratch VRAM on AMD LLVM (`misc_ops` regressed `3.82 -> 4.35 ms` `B=16` / `12.16 -> 14.08 ms` `B=32`). Replacing it with unrolled scalar `vec2` registers fixed the regression and beat Wave 7 (`3.78 ms` `B=16` / `12.01 ms` `B=32`).
2. **Chunked CSR `OP_EMBED_BWD` (`MAX_CSR_CHUNK = 64`, `kernels/rdna3_vk_train_ops.comp`, `vk_wmma_train.cpp`)**
   - Replaced per-token `atomicCompSwap` storms with host-built CSR (`O(BS + n_uniq)` with `O(n_uniq)` reset) using zero-atomic writes when a token appears `<= 64` times and parallel `64`-row atomic chunks (bit 31 set) for hot tokens (`" "`, `"\n"`).
3. **Fast `24`-Way Lockstep Polar Express `NorMuon` & Fused FP16 Outputs (`kernels/rdna3_vk_train_ops.comp`, `vk_wmma_train.cpp`)**
   - Added direct packed FP16 output modes to `OP_AXPBY` (`p3 = 0/1/2`) and `OP_MUON_SCALE` (`p3 = 0/1`).
   - Raised `pe_slots` from `12` to **`24`** (all `18` layers of `Shale-125M` in `1` batch per weight family instead of `2`), dropped `pe_B`, and eliminated iter-0 `cast_f16` + per-iteration `cast_f16(B)` (`8 -> 6` barriers/iter).
4. **Persistent Vulkan Descriptor Set Cache & `16,384`-Timestamp `--profile` Pool (`vk_wmma_train.cpp`)**
   - Added an open-addressed `16,384`-slot descriptor set cache (`dpool_cache`, `DS_MAX_ALLOC = 7500`, auto-invalidated on `free_buf`).
   - Expanded the `--profile` query pool from `4,096` to **`16,384`** timestamps (heap-allocated harvest buffer) and honestly bucketed Polar Express `axpby`/`cast_f16` under `opt` (`cur_wmma_bkt == 9`), revealing the true `NorMuon` `B=32` optimizer cost (`opt: 44.13 ms`).

---

## 2. Observed Wave 8 Results (RX 7900 XTX, Windows)

### 2.1 `Shale-125M` (`B=16, S=256`, QAT, AdamW) GPU Timestamp Profile (`--profile`, step 2)

| Bucket | Wave 6 | Wave 7 | Wave 8 (initial `zr[16]`) | **Wave 8 (final)** | W7 → W8 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`zero_ste`** | `1.49 ms` | `1.49 ms` | `1.51 ms` | `1.49 ms` (`2.3%`) | `0.0%` |
| **`cast_act`** | `2.92 ms` | `0.05 ms` | `0.05 ms` | **`0.05 ms`** (`0.1%`) | `0.0%` |
| **`wmma_fwd`** | `11.23 ms` | `11.74 ms` | `11.22 ms` | `11.73 ms` (`18.0%`) | `-0.1%` |
| **`wmma_bwd_dw`** | `16.34 ms` | `16.97 ms` | `16.74 ms` | `16.85 ms` (`25.9%`) | `-0.7%` |
| **`wmma_bwd_dx`** | `13.92 ms` | `9.90 ms` | `9.75 ms` | `9.85 ms` (`15.1%`) | `-0.5%` |
| **`attn_fwd`** | `5.28 ms` | `5.43 ms` | `5.38 ms` | `5.47 ms` (`8.4%`) | `+0.7%` |
| **`attn_bwd`** | `6.92 ms` | `7.27 ms` | `7.21 ms` | `7.26 ms` (`11.1%`) | `-0.1%` |
| **`rms`** | `6.35 ms` | `4.33 ms` | `4.33 ms` | `4.34 ms` (`6.7%`) | `+0.2%` |
| **`misc_ops`** | `4.50 ms` | `3.82 ms` | `4.35 ms` *(spill)* | **`3.78 ms`** (`5.8%`) | **`-1.0%`** |
| **`opt`** | `4.35 ms` | `4.35 ms` | `4.34 ms` | `4.33 ms` (`6.6%`) | `-0.5%` |
| **GPU Total** | `73.30 ms` | `65.33 ms` | `64.87 ms` | **`65.16 ms`** (`62.9K tok/s`) | **`-0.3%`** |

*Additional Wave 8 `--profile` step 2 GPU totals (uncapped `16,384`-timestamp pool):*
- **`Shale-125M` (`B=32, S=256`, AdamW, QAT):** **`120.20 ms`** (`68,154.1 tok/s` theoretical; `misc_ops: 12.01 ms`, down from `12.16 ms` W7 / `14.08 ms` spilled `zr[16]`).
- **`Shale-125M` (`B=32, S=256`, `NorMuon(PE)+RelaxQAT(w=5)+QKNorm/VRes/Softcap`):** **`165.73 ms`** (`49,430.8 tok/s` theoretical; uncapped pool honestly reports **`opt: 44.13 ms`** / `26.6%` including Polar Express `axpby` & `cast_f16`, with **`misc_ops: 12.60 ms`**). *(Note: Wave 7's `131.48 ms` silently truncated timestamps past `2,048` dispatches.)*

### 2.2 End-to-End 10-Step QAT Training Throughput (`smoke_corpus.txt`, Windows)

| Model / Batch / Seq | Optimizer / Flags | Wave 7 VK | **Wave 8 VK-WMMA** | W7 → W8 | Loss (`1 -> 10`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Shale-85M` (`B=16, S=256`)** | AdamW, QAT | `77,110.4` | **`77,395.9 tok/s`** (`7.38x` W2 / **`~279M tok/hr`**) | `+0.4%` | `6.2372 -> 4.1053` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, QAT | `61,346.1` | **`61,750.2 tok/s`** (`5.30x` W2 / **`~222M tok/hr`**) | `+0.7%` | `6.2019 -> 3.8638` |
| **`Shale-125M` (`B=32, S=256`)** | AdamW, QAT | `65,441.1` | **`65,532.3 tok/s`** (**`~236M tok/hr`**) | `+0.1%` | `6.2041 -> 3.9778` |
| **`Shale-125M` (`B=32, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `flags=0x7` | `43,366.3` | **`44,824.6 tok/s`** (**`~161M tok/hr`**) | **`+3.4%`** | `6.2441 -> 0.9650` |
| **`Shale-125M` (`B=32, S=256`, `ga=2`)** | NorMuon(PE), RelaxQAT(w=5), `flags=0x7` | — | **`52,526.3 tok/s`** (**`~189M tok/hr` Phase-C!**) | *new* | `6.2514 -> 0.9011` |
| **`Shale-125M` (`B=16, S=512`)** | AdamW, QAT | `59,066.0` | **`59,534.9 tok/s`** (**`~214M tok/hr`**) | `+0.8%` | `6.2120 -> 3.9356` |

```mermaid
xychart-beta
    title "Wave 8 Peak Training Throughput (RX 7900 XTX, tok/s)"
    x-axis ["W2 85M", "W7 85M", "W8 85M", "W7 125M B32", "W8 125M B32", "W7 NM32", "W8 NM32", "W8 NM32 ga2"]
    y-axis "Training Throughput (tok/s)" 0 --> 80000
    bar [10488.3, 77110.4, 77395.9, 65441.1, 65532.3, 43366.3, 44824.6, 52526.3]
```
*Observed 10-step QAT training throughput on AMD Radeon RX 7900 XTX (`smoke_corpus.txt`; `NM32` = `B=32` exact Polar Express `NorMuon` + `RelaxQAT` + `QKNorm/VRes/Softcap`).*

### 2.3 Verification & Cross-OS Parity
- **Build & PE imports:** `build\win\shale.exe` (`0` warnings `-Werror`, `dxc -WX`, `glslang`, `72 DXIL + 45 SPV`); `llvm-readobj --coff-imports` shows **ONLY `KERNEL32.dll` + UCRT**.
- **`--self-test` (Windows & WSL2):** ALL PASS, including Block `AttnRes` `T158` save/load + parity (`AVX1`/`AVX2` **`0.000000`**, `RDNA3 D3D12` **`0.000001`**, `Intel Xe D3D12` **`0.000003` Win / `0.000004` WSL2**).
- **`--wmma-check`:**
  - `WMMA 2048x2048`: **`62.50 NN / 57.29 NT / 51.70 TN TFLOP/s`**, `TN accum=1 max_err=0.000027` (`PASS`).
  - `WMMA 4096x4096`: **`69.03 NN / 77.68 NT / 69.60 TN TFLOP/s`** (`PASS`).
  - `VK WMMA 64x64 TN accum=1 768x768x4096`: **`36.07 TFLOP/s`**, `max_err=0.00260` (`PASS`).
  - `VK WMMA 128x128 Split-K=4 TN accum=1 768x768x4096`: `23.91 TFLOP/s`, `max_err=0.00251` (`PASS`).
  - `VK WMMA FlashAttn hd=32/64/128`: `0.00000–0.00019` (`PASS`).
  - `VK PolarExpress WMMA 64x128`: `||OO^T-I||_F/sqrt(M)=0.1774` (`PASS`).
  - `VK Block AttnRes Fwd+Bwd FD`: `dS_e=0.00000 dP_e=0.00000 dW_e=0.00000` (`PASS`); `Fused+RMS+FP16`: `y_e=0.00000 inv_e=0.00000 f16_e=0.00192` (`PASS`).
  - **`VK 1-Pass Online OP_CE V=4093 (pad=4096, cap, mask)`:** **`loss_e=0.000003 dg16_e=0.00016` (`PASS`)**.
  - **`VK 1-Pass Online OP_CE V=8189 (pad=8192, cap, mask)`:** **`loss_e=0.000004 dg16_e=0.00017` (`PASS`)**.
  - **`VK Chunked CSR OP_EMBED_BWD (BS=160 uniq=16 chunks=17)`:** **`max_err=0.000003` (`PASS`)**.
  - All 3 1-batch overfits PASS:
    - `AdamW+QAT`: `4.1845 -> 1.8228 @` **`60,482.0 tok/s`** (`+7.1%` vs W7 `56,445.7 tok/s`).
    - `NorMuon+RelaxQAT+flags=0x7`: `4.1747 -> 1.1213 @` **`13,006.7 tok/s`** (`+4.7%` vs W7).
    - `NorMuon+RelaxQAT+flags=0x17 (+AttnRes)`: `4.1733 -> 1.1241 @` **`12,403.6 tok/s`** (**`+26.8%`** vs W7 `9,783.6 tok/s`).
- **WSL2 (`ssh rofael@localhost`):** `build/wsl/shale` (`0` warnings, `72 DXIL`), `--self-test` **PASS**.
- **Portable:** `make clean && make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` **PASS**.
