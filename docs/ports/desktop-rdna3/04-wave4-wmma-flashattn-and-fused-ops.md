# Wave 4 — Hardware RDNA 3 WMMA FlashAttention-2, Fused `Add+RMSNorm`, Coalesced Vector Ops & Exact Atomic CAS

> **Branch**: `desktop-rdna3` (not merged to `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6`), Intel Core i7-13700K, Intel UHD Graphics 770  
> **Peak Observed Wave 4 Performance**: **`53,614.2 tok/s`** (`Shale-85M QAT` `B=16, S=256`, **`5.11x`** Wave 2 / **`~193M tok/hr`**), **`39,357.1 tok/s`** (`Shale-125M QAT` `B=16, S=256`, **`3.38x`** Wave 2 / **`~142M tok/hr`**), **`32,549.8 tok/s`** (`Shale-125M QAT` `B=16, S=512`), **`24,008.7 tok/s`** (`Shale-125M B=32` Polar Express `NorMuon`, **`loss 6.2441 -> 0.9646`** in 10 steps!)

---

## 1. Summary of Changes

1. **Hardware RDNA 3 WMMA FlashAttention-2 (`kernels/rdna3_vk_flashattn_wmma.comp`)**
   - 9 specialized SPIR-V variants (`fwd`/`bwd_dq`/`bwd_dkv` × `hd=32/64/128`) compiled cleanly via `glslang -V --target-env vulkan1.3` using `VK_KHR_cooperative_matrix` (`16x16x16` FP16->FP32) for **all** attention matrix multiplications (`S=Q*K^T`, `O+=P*V`, `dP=dO*V^T`, `dQ+=dS*K`, `S^T=K*Q^T`, `dP^T=V*dO^T`, `dV+=P^T*dO`, `dK+=dS^T*Q`).
   - 2×`Wave32` subgroups (`64` threads/WG), `BR=32`, `BC=32`, `+8` FP16 LDS padding, `<= 31 KB` LDS for `bwd` even at `hd=128` (`2 WGs/CU`), spec-compliant `coopMatStore`/`coopMatLoad` staging bridge with single-cycle `subgroupShuffleXor(val, 1u)` online softmax, zero-LDS `dQ`/`dK`/`dV` register accumulators, and `fa_grad_scale = clamp(B*S, 1, 64)` (safe FP16 dynamic range).
   - Shared unified 8-SSBO + 16-uint push-constant layout (`dsl_op`/`pl_op`); zero new Vulkan extensions and zero hard PE import on `vulkan-1.dll`.
2. **Fused `OP_ADD_RMS_FWD` & Coalesced 4-Float/Thread Ops (`kernels/rdna3_vk_train_ops.comp`)**
   - Added fused `OP_ADD_RMS_FWD` replacing `axpby/add_scaled + barrier + rms_fwd` in every transformer layer (eliminates 36 barriers & 36 full-tensor round-trips on `Shale-125M`).
   - Upgraded `OP_CAST_F16`, `OP_ZERO`, `OP_ADD`, `OP_AXPBY`, `OP_GLU_FWD`, `OP_GLU_BWD`, `OP_ADAMW`, and `OP_GNORM` to **coalesced stride-256/WG multi-element loops** (128 B cache-line bursts per Wave32).
3. **Cached Polar Express FP16 Casts & Safe Exact Atomic CAS**
   - Cached `X -> f16_{A,D}` and `A -> f16_{B,C}` inside `polar_express_wmma` (`src/backends/vulkan_wmma/vk_wmma_train.cpp`), avoiding redundant FP16 casts across the 5 quintic steps and eliminating read-alias hazards.
   - **Critical correctness fix in `atomic_add_f_b1`/`b2`**: replaced the 64-iteration CAS retry cap with an unbounded `for (;;)` CAS loop + zero-skip fast path.

---

## 2. Bugs Found & Fixed During Wave 4

1. **Stride-4 scalar uncoalescing (`misc_ops: 5.85 -> 21.58 ms`):** Initial 4-float/thread loops used `gid << 2` (stride-4 per lane), splitting Wave32 memory transactions 4-way. Switching to coalesced `wbase + k * 256u` (stride-256/WG) immediately restored `misc_ops` to **`5.74 ms`**.
2. **`fa_grad_scale = 4096/8192` FP16 overflow risk:** Capped `fa_grad_scale` to **`64.0f`**, keeping gradients `~1,000x` above FP16 subnormal and `~4,000x` below FP16 max (`65,504`).
3. **64-iter CAS cap caused `Shale-125M` `NorMuon` `NaN` (`w_max = 9.5255e9`):** On `Shale-125M` (`n = 2048*768 = 1.57M`, `1,536` WGs in `OP_GNORM`), colliding atomics exhausted `iter < 64u` and dropped `buf_frob[0]` updates — collapsing `||X||_F` so Polar Express exploded to FP16 max on step 1! Fixing `for (;;)` eliminated the `NaN` **and** slashed `NorMuon` 10-step loss by **4.02 nats** (`5.0757 -> 1.0587` at `B=16`, **`0.9646`** at `B=32`!).
4. **Missing `ctx.ensure_f16(&ctx.f16_D, ...)` in standalone Polar Express check:** Caught by reading `--train-check` output (`||OO^T-I||_F/sqrt(M)=18129.8` -> fixed immediately to allocate `f16_D` alongside `f16_{A,B,C}`).

---

## 3. Observed Wave 4 Results (RX 7900 XTX, Windows)

### 3.1 `Shale-125M` (`B=16, S=256`, QAT, AdamW) GPU Timestamp Profile (`--profile`)

| Bucket | Wave 3 (Barrier/op) | Wave 3.5 (Tiled LDS FA) | Wave 4 (WMMA FA-2 + Fused) | W3 -> W4 Change |
| :--- | :---: | :---: | :---: | :---: |
| **`zero_ste`** | `1.80 ms` | `1.48 ms` | `1.51 ms` | `-16.1%` |
| **`cast_act`** | `10.85 ms` | `6.04 ms` | **`5.62 ms`** | **`-48.2%`** |
| **`wmma_fwd`** | `18.63 ms` | `13.94 ms` | **`13.92 ms`** | **`-25.3%`** |
| **`wmma_bwd_dw`** | `33.38 ms` | `19.80 ms` | **`18.56 ms`** | **`-44.4%`** |
| **`wmma_bwd_dx`** | `15.99 ms` | `9.59 ms` | **`9.30 ms`** | **`-41.8%`** |
| **`attn_fwd`** | `25.78 ms` | `19.05 ms` | **`10.50 ms`** (`9.9%`) | **`-59.3%` (`2.46x`)** |
| **`attn_bwd`** | `44.73 ms` | `46.94 ms` | **`25.45 ms`** (`24.0%`) | **`-43.1%` (`1.76x`)** |
| **`rms`** | `8.01 ms` | `5.52 ms` | `6.13 ms` *(incl. fused add)* | `-23.5%` |
| **`misc_ops`** | `5.70 ms` | `5.85 ms` | **`5.74 ms`** *(down from `21.58`)* | `+0.7%` |
| **`opt`** | `11.66 ms` | `10.23 ms` | `9.11 ms` *(exact CAS)* | `-21.9%` |
| **GPU Total (step 2)** | `176.51 ms` (`23.2K tok/s`) | `138.43 ms` (`29.6K tok/s`) | **`105.83 ms` (`38.7K tok/s`)** | **`-40.0%` (`+66.8%`)** |

### 3.2 End-to-End 10-Step QAT Training Throughput (`smoke_corpus.txt`, Windows)

| Model / Batch / Seq | Optimizer / Flags | Wave 2 D3D12 | Wave 3.5 VK-WMMA | Wave 4 VK-WMMA | Loss (`step 1 -> 10`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Shale-85M` (`B=16, S=256`)** | AdamW, QAT | `10,488.3` | `29,653.8` | **`53,614.2 tok/s` (`5.11x`)** | `6.2372 -> 4.1058` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, QAT | `11,641.3` | `29,148.5` | **`39,357.1 tok/s` (`3.38x`)** | `6.2019 -> 3.8641` |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | `27,199.2` | **`36,211.5 tok/s`** | `6.2507 -> 0.6749` |
| **`Shale-125M` (`B=16, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | `16,056.5` | **`16,934.5 tok/s`** | **`6.2507 -> 1.0587`** |
| **`Shale-125M` (`B=32, S=256`)** | AdamW, QAT | — | `29,779.1` | **`39,140.4 tok/s`** | `6.2041 -> 3.9831` |
| **`Shale-125M` (`B=32, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | `21,075.3` | **`24,008.7 tok/s`** | **`6.2441 -> 0.9646`** |
| **`Shale-125M` (`B=16, S=512`)** | AdamW, QAT | — | — | **`32,549.8 tok/s` (`~117M tok/hr`)** | `6.2120 -> 3.9428` |

```mermaid
xychart-beta
    title "Shale-85M & Shale-125M QAT Training Progression (tok/s, RX 7900 XTX)"
    x-axis ["W2 D3D12 85M", "W3.5 VK 85M", "W4 VK 85M", "W2 D3D12 125M", "W3.5 VK 125M", "W4 VK 125M"]
    y-axis "Training Throughput (tok/s)" 0 --> 56000
    bar [10488.3, 29653.8, 53614.2, 11641.3, 29148.5, 39357.1]
```
*Observed 10-step QAT training throughput on AMD Radeon RX 7900 XTX (`B=16, S=256`, `smoke_corpus.txt`).*

### 3.3 Verification & Parity
- **WMMA & Polar Express sanity checks (`--wmma-check`, final binary):**
  - `WMMA 2048x2048`: `59.08 NN / 50.33 NT / 49.89 TN TFLOP/s`, `TN accum=1` `max_err=0.000027` (`PASS`).
  - `WMMA 4096x4096`: `65.29 NN / 67.43 NT / 65.84 TN TFLOP/s` (`max_err=0.000044-0.000048`, `PASS`).
  - `VK PolarExpress WMMA 64x128`: **`||OO^T-I||_F/sqrt(M)=0.1762` (`PASS`)**.
  - `VK WMMA FlashAttn S=16, hd=32`: **`dQ_e=0.00004 dK_e=0.00003 dV_e=0.00004` (`PASS`)**.
  - `VK WMMA FlashAttn S=64, hd=64`: **`dQ_e=0.00001 dK_e=0.00003 dV_e=0.00000` (`PASS`)**.
  - `VK WMMA 1-Batch Overfit`: AdamW+QAT `4.1845 -> 1.8337 @ 40,460.2 tok/s` (`PASS`); NorMuon+RelaxQAT+QKNorm/VRes/Softcap `4.1747 -> 1.1208 @ 6,096.2 tok/s` (`PASS`).
- **Exported `Shale-125M T158` (`--verify`):** **`max_logit_err=0.000000` (`100% EXACT`)** on both `RX 7900 XTX` and `Intel UHD 770`; `0.000001` (`100% EXACT`) on `AVX2 FMA3/F16C` and `Scalar`.
- **WSL2 (`ssh rofael@localhost`):** `build/wsl/shale` (`0` warnings, `70 DXIL`), `--self-test` & `--train-check` (`SGEMM 2048^2 TN 19.87 TF/s`, `FlashAttn dQ 0.000024`) **PASS**.
- **Portable:** `make clean && make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` **PASS**.
