# Wave 12b: 3D Batched Expert WMMA, Persistent `exp_w16` & Packed BF16 Momentum

> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`24 GB GDDR6`, `VK_KHR_cooperative_matrix`), Intel Core i7-13700K (`8P+8E` / `24T`), `5 TB` USB3 HDD (`F:\shale-data\v7\`)  
> **Shaders**: `76 DXIL + 55 SPIR-V` (zero new shader files; 3D `gl_WorkGroupID.z` batching added to `rdna3_wmma.comp`, `gl_WorkGroupID.y` batching + BF16 `OP_MUON_PREP` + optimized MoE router/assign/dW added to `rdna3_vk_train_ops.comp`)  
> **Peak Observed `moe1.5b` Throughput (`S=1024, V=32,768`)**: **`10,494.9 tok/s`** (`ga=16, pe=3`, **`+38.7%` vs Wave 12**) / **`9,745.4 tok/s`** (`ga=16, pe=5`, **`+28.8%` vs Wave 12**) — **`96.1%` of dense `Shale-300M` (`10,918.8 tok/s`) with `4.8x` more parameters**

---

## 1. Optimizations Delivered

1. **3D Batched WMMA (`kernels/rdna3_wmma.comp`, `vk_wmma_train.cpp`):**
   - Added `gl_WorkGroupID.z` batch indexing (`a_base`, `b_base`, `c_base`) to both `64x64` and `128x128` (`NN`, `NT`, `TN`, `accum=0/1`) non-Split-K kernels.
   - Replaced per-expert `VkParam ew1[E]/ew3[E]/ew2[E]` arrays with contiguous stacked `ew1_all`, `ew3_all`, `ew2_all` parameters, collapsing `16` separate `dispatch_wmma` launches per projection into **1 batched 3D dispatch** (`batch_z = E`).
   - Added `gl_WorkGroupID.y` batching to `OP_GNORM`, `OP_MUON_SCALE`, and `OP_NORMUON_APPLY`, and implemented `polar_express_wmma_stacked` sharing contiguous `pe_blk_*` scratch buffers.

2. **Faster Deterministic MoE Kernels (`kernels/rdna3_vk_train_ops.comp`):**
   - **`OP_MOE_GATE_FWD`:** Added register-cached fast path (`d <= 1024`) loading `xn_f16` once per thread across all `E` experts and cutting `32` barriers down to `1`.
   - **`OP_MOE_ASSIGN_SLOTS`:** Parallelized from 1 Wave32 (32T) to **`E` workgroups × 256T** using `subgroupExclusiveAdd` prefix sums for **bit-identical `t`-ascending deterministic slot assignment** (zero atomics, `max_diff=0.0000000`).
   - **`OP_MOE_GATE_BWD_DW`:** Added 64-token chunk compaction via `subgroupExclusiveAdd` so threads iterate only over matching tokens (`~8` vs `64`).

3. **Persistent `exp_w16`, Packed BF16 Expert Momentum & `g==0` Zero-Skip (`vk_wmma_train.cpp`):**
   - **Persistent `w16`:** With `NorMuon`/`Muon` (`persist_w16+m_bf16`), keeps `ly.ew{1,3,2}_all.w16` resident per layer and runs `ste_f16` **once per step at `g==0`** instead of `16×/step` (cutting `zero_ste` from `28.06 -> 12.12 ms`, **`-56.8%`**).
   - **Packed BF16 expert momentum `m` (`OP_MUON_PREP` `pc.p3 = m_bf16`):** Round-to-nearest-even BF16 packing halves expert momentum VRAM and shrinks `moe15b.silckpt` **`11,458.7 -> 8,974.7 MB` (`-2,484.0 MB`, `-21.7%`)** with matching loss (`9.5643` vs `9.5640`).
   - **`g==0` zero-skip:** Eliminates `ctx.zero` on `ew{1,3,2}_all.g` at `g==0` by running MoE `dW` WMMA with `accum=0` on `g==0` (`accum=1` on `g>0`).
   - **New CLI knobs (`src/train/train.h`, `src/cli/main.c`):** `--moe-cap-factor` (default reduced `1.5 -> 1.25`, `C_cap: 768 -> 640`, exact `5` WMMA 128-tiles) and `--moe-pe-steps <3..5>` (default `5` Polar Express; `3`/`4` uses fixed-point Newton-Schulz `{3.4445, -4.7750, 2.0315}`).
   - **Profiler fix (`dispatch_op`):** Checked `cur_wmma_bkt == 9` before `pipe == p_cast_f16` so optimizer `cast_f16` is billed to `opt` rather than `cast_act` (`18.96 -> 0.99 ms`).

---

## 2. Observed Real `v7` Throughput & Profile Results (`F:\shale-data\v7\`)

All runs use `S=1024, batch=4, --grad-ckpt --rho-keep 0.70 --mtp --opt normuon --qknorm --vres --softcap --attnres --qat` on `shale_32k_v7.silbpe` (`V=32,768`, `u16` zero-copy `mmap` in `0.0002–0.0003s`).

### 2.1 Throughput Progression vs Dense `Shale-300M`

| Run | `ga` / `C_cap` / `pe` | Layout / Opt State | Final Loss / MTP | Throughput | vs Wave 12 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense `Shale-300M` ref** | `ga=8` | FP32 `m` | `10.0238 / 9.8295` (`step 3`) | `10,918.8 tok/s` (`est 12,406.4`) | — |
| **Wave 12 `moe1.5b` (baseline)** | `ga=8 / 768 / 5` | Per-expert, FP32 `m` | `9.5640 / 9.1411` (`step 6`) | `7,568.1 tok/s` | `1.00×` |
| **Wave 12 `moe1.5b` `--resume`** | `ga=8 / 768 / 5` | Per-expert, FP32 `m` | `9.2499 / 8.7996` (`step 8`) | `7,688.3 tok/s` | `1.00×` |
| **Wave 12b int. `moe1.5b`** | `ga=8 / 640 / 5` | 3D batched, FP32 `m` | `8.8053 / 8.3851` (`step 10`) | `8,018.4 tok/s` | `+5.9%` |
| **Wave 12b `moe1.5b` (A)** | `ga=8 / 640 / 5` | `persist_w16+m_bf16` | `9.5643 / 9.1400` (`step 6`) | `8,438.1 tok/s` | **`+11.5%`** |
| **Wave 12b `moe1.5b` `--resume` (B)** | `ga=8 / 640 / 5` | `persist_w16+m_bf16` | `9.2491 / 8.8003` (`step 8`) | `8,639.7 tok/s` (`8,776.7` step 7) | **`+12.4%`** |
| **Wave 12b `moe1.5b` (C1)** | `ga=16 / 640 / 5` | `persist_w16+m_bf16` | `10.0689 / 9.8796` (`step 3`) | **`9,745.4 tok/s`** (`9,906.3` step 1) | **`+28.8%`** |
| **Wave 12b `moe1.5b` (C2)** | `ga=16 / 640 / 3` | `persist_w16+m_bf16` | `10.0618 / 9.8762` (`step 3`) | **`10,494.9 tok/s`** (`10,548.8` step 1) | **`+38.7%`** |
| **Wave 12 `moe1.3b` (baseline)** | `ga=8 / 768 / 5` | Per-expert, FP32 `m` | `10.1150 / 9.9148` (`step 3`) | `7,554.0 tok/s` | `1.00×` |
| **Wave 12b int. `moe1.3b`** | `ga=8 / 640 / 5` | 3D batched, FP32 `m` | `9.5522 / 9.0485` (`step 6`) | `8,218.2 tok/s` | `+8.8%` |
| **Wave 12b `moe1.3b` (D)** | `ga=8 / 640 / 5` | `persist_w16+m_bf16` | `10.1158 / 9.9156` (`step 3`) | **`8,721.1 tok/s`** (`9,033.9` step 1) | **`+15.4%`** |

### 2.2 GPU Profile Comparison (`step 2`, `g==0` + `opt`)

| Bucket | Dense `300m` (`ga=8`) | `moe1.5b` int. (`ga=8, pe=5`) | `moe1.5b` (A) (`ga=8, pe=5`) | `moe1.5b` (C1) (`ga=16, pe=5`) | `moe1.5b` (C2) (`ga=16, pe=3`) | `moe1.3b` (D) (`ga=8, pe=5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`zero_ste`** | `3.91 ms` | `28.06 ms` | **`12.12 ms`** | `12.17 ms` | `12.03 ms` | `11.07 ms` |
| **`cast_act`** | `5.93 ms` | `18.96 ms`* | **`0.99 ms`** | `0.99 ms` | `1.05 ms` | `0.98 ms` |
| **`wmma_fwd`** | `38.53 ms` | `40.11 ms` | `39.76 ms` | `39.72 ms` | `38.05 ms` | `39.51 ms` |
| **`wmma_bwd_dw`** | `44.60 ms` | `73.22 ms` | **`68.37 ms`** | `68.75 ms` | `69.98 ms` | `64.65 ms` |
| **`wmma_bwd_dx`** | `63.07 ms` | `60.28 ms` | `60.51 ms` | `60.65 ms` | `61.09 ms` | `61.84 ms` |
| **`attn_fwd`** | `52.03 ms` | `50.70 ms` | `50.43 ms` | `50.89 ms` | `49.81 ms` | `50.74 ms` |
| **`attn_bwd`** | `32.60 ms` | `33.29 ms` | `33.15 ms` | `33.22 ms` | `34.27 ms` | `32.71 ms` |
| **`rms`** | `50.97 ms` | `51.05 ms` | `50.86 ms` | `51.67 ms` | `51.59 ms` | `51.00 ms` |
| **`misc_ops`** | `20.77 ms` | `36.04 ms` | `35.86 ms` | `36.32 ms` | `36.44 ms` | `34.21 ms` |
| **`opt`** | `141.86 ms` | `837.02 ms` | `850.57 ms` | `847.23 ms` | **`577.88 ms`** | `796.22 ms` |
| **`est_step`** | `2,641.22 ms` | `3,970.66 ms` | `3,666.97 ms` | `6,517.36 ms` | **`6,247.06 ms`** | `3,569.86 ms` |
| **Theo. `tok/s`** | `12,406.4` | `8,252.5` | `8,936.0` | `10,055.6` | **`10,490.7`** | `9,179.1` |

*\*In the intermediate build, optimizer `cast_f16` was mis-billed to `cast_act` prior to the `dispatch_op` bucket-order fix.*

---

## 3. Parity, Checkpoint & Cross-Backend Verification

- **Windows Build (`build_desktop.ps1`):** `0` warnings (`76 DXIL + 55 SPIR-V`). PE imports clean (`KERNEL32.dll` + UCRT on `shale.exe`).
- **`--wmma-check` (all 9 tests PASS):**
  - `VK MoE --grad-ckpt Exact Parity (6 steps, AttnRes+VRes+QKNorm+NorMuon)`: **`max_diff=0.0000000`**
  - `VK Wave 12 MoE Overfit + CPU Export Parity`: **`PASS | bias_moved=1`** (`34,543.5 tok/s`, `moe_load 21.9..27.3%`)
  - `VK 3D Batched WMMA (bz=4 NN/NT/TN accum=0/1 64+128)`: **`max_err=0.000396`**
- **`--self-test` (Windows / WSL2 / Portable ISO C99):** **ALL CHECKS PASSED**.
- **BF16 `m` `.silckpt` v3 & `--verify` (`moe15b_r_t158.sil`, `350.9 MB`):**
  - Checkpoint size: **`8,974.7 MB`** (`-2,484.0 MB` / `-21.7%` vs Wave 12 `11,458.7 MB`).
  - Exported sizes unchanged: `moe15b_fp32.sil` `5,777.8 MB`, `moe15b_q4.sil` `842.1 MB`, **`moe15b_t158.sil` `350.9 MB`**.
  - `--verify`: **100% EXACT greedy match** across every backend (Scalar `0.000002`, SSSE3 INT8 `0.031734`, AVX1 KV-FP16 `0.000301`, AVX1 KV-INT8 `0.014126`, AVX2 `0.000001`, AVX2/VNNI `0.046213`, RDNA3 `0.000002`, Intel UHD 770 `0.000004`).

---

## 4. Recommended `v7` Stage 1 Launch Recipe

```powershell
.\build\win\shale.exe --train F:\shale-data\v7\pretrain_v7_base.txt F:\shale-data\v7\shale_32k_v7.silbpe F:\shale-data\models\shale_moe15b_v7_s1 --tok-cache F:\shale-data\v7\pretrain_v7_base_32k.siltok --size moe1.5b --batch 4 --seq-len 1024 --max-seq 2048 --grad-accum 16 --grad-ckpt --rho-keep 0.70 --mtp --opt normuon --qknorm --vres --softcap --attnres --qat --qat-warmup 200 --moe-bias-lr 0.005 --moe-pe-steps 3 --lr 2.5e-4 --lr-sched constant --ckpt-every 500 --eval-every 250 --steps 12000 --data-offset 0 --data-len 1000000000
```

At **`~10.5k tok/s`** (`65,536 tok/step`), **`12,000` steps = `~786M` tokens in `~20.8h`** (inside the `12–24h` iterative cadence); swap `--moe-pe-steps 5` for exact 5-step Polar Express at **`~9.75k tok/s`**.
