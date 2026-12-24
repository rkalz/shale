# Wave 12: Fine-Grained Sparse Mixture-of-Experts (`SIL_FLAG_MOE`)

> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`24 GB GDDR6`, `VK_KHR_cooperative_matrix`), Intel Core i7-13700K (`8P+8E` / `24T`), Intel UHD Graphics 770 (`Xe-LP`, `32 EUs`), `5 TB` USB3 HDD (`F:\shale-data\v7\`)  
> **Shaders**: `76 DXIL + 55 SPIR-V` (`moe_route_rdna3` added for D3D12 SM 6.6; 7 MoE compute shaders added for Vulkan WMMA training)  
> **Checkpoint Format**: `VK_CKPT_VERSION = 3` (backward-compatible reader for `v1`/`v2`; stores `SilMoeConfig` + per-layer aux-loss-free `b_gate` biases)

---

## 1. Architecture & Implementation

```mermaid
flowchart LR
    X["Hidden State x (d=1024)"] --> L0["Layer 0: Dense FFN (d_ff=3072)"]
    X --> LN["Layers 1..23: Sparse MoE"]
    LN --> SH["1 Shared Expert (d_ff_s=1024)"]
    LN --> RT["Sigmoid Top-2 Router + Bias (E=16, L1 norm)"]
    RT --> E["2 Routed Experts / Token (d_ff_e=1024 or 1152)"]
    SH --> SUM["Sum + Residual / Block AttnRes"]
    E --> SUM
```

1. **`.sil` Format & ISO C99 Router (`src/layers/moe.h`, `src/core/silicon_format.{h,c}`):**
   - Added `SIL_FLAG_MOE (1u << 7)` and a 32-byte `SilMoeConfig` header (`n_experts`, `top_k`, `d_ff_expert`, `d_ff_shared`, `first_moe_layer`), plus `sil_model_create_moe` / `sil_model_create_synthetic_moe` and save/load/quantize/active-byte accounting.
   - Added CLI presets `--size moe1.3b` (`d=1024, L=24, nh=16, n_kv=4, hd=64, E=16, top_k=2, d_ff_e=1024, d_ff_s=1024`) and `--size moe1.5b` (`d_ff_e=1152, d_ff_s=1024`), plus overrides `--moe-{experts,top-k,dff,shared-dff,first-layer,bias-lr}`.
   - Routing uses sigmoid scores plus aux-loss-free bias (`score = sigmoid(w_gate * x) + b_gate`) for top-`k` selection, with L1-normalized gating weights computed from the unbiased sigmoid scores.

2. **CPU Backends (`cpu_scalar.c`, `cpu_avx1.c`, `cpu_avx2.c`):**
   - Added MoE FFN dispatch across Scalar, AVX1/F16C, and AVX2/FMA3/F16C (including pre-packed `ew1`/`ew3`/`ew2` buffers for the `fast_vnni` `vpshufb` INT8 path).

3. **D3D12 SM 6.6 Zero-CPU-Sync Inference (`kernels/rdna3_infer.hlsl`, `src/backends/d3d12_pc/d3d12_pc_engine.cpp`):**
   - Added `moe_route_rdna3` (`t0=xb, t1=router_w, t2=router_bias, u0=moe_route_buf`) and extended `gemv_{fp32,q4_0,t158}_rdna3` and `gemv_glu_{q4_0,t158}_rdna3` (both `SIL_WAVE32` and `#else` Wave16 variants) to index stacked expert weights directly from GPU-resident routing metadata.
   - Enables zero-CPU-sync multi-step **Burst decode** (`d3d12_pc_forward_burst`) on MoE models for both RX 7900 XTX and Intel UHD 770 across Windows and WSL2.

4. **Vulkan WMMA MoE Trainer (`kernels/rdna3_vk_train_ops.comp`, `src/backends/vulkan_wmma/vk_wmma_train.cpp`):**
   - Added 7 MoE compute ops: `OP_MOE_GATE_FWD`, `OP_MOE_ASSIGN_SLOTS`, `OP_MOE_GATHER_F16`, `OP_MOE_SCATTER_ADD`, `OP_MOE_BWD_PREP`, `OP_MOE_BWD_SCATTER`, and `OP_MOE_GATE_BWD_DW`.
   - Replaced parallel atomic slot assignment with **deterministic single-Wave32 `OP_MOE_ASSIGN_SLOTS`** (1 thread per expert, ascending token order, zero atomics/barriers), achieving **bit-exact `--grad-ckpt` parity (`max_diff=0.0000000`)**.
   - Added `VkTBuf::sub()` sub-buffer offsets (`DS_CAP=32768`, `DS_MAX_ALLOC=15000`), 1-layer shared `exp_w16_{1,3,2}` FP16 STE buffers, shape-grouped `NorMuon` Polar Express (`pe_slots=8`), aux-loss-free `b_gate` balancing (automatically frozen during `--lr-sched decay` cooldown), `moe_load` logging, and `VK_CKPT_VERSION=3` save/resume.

---

## 2. Observed Verification Results

### 2.1 Builds & PE Import Audit
- **Windows (`build_desktop.ps1`):** `0` warnings (`76 DXIL + 55 SPIR-V`), `shale.exe` and `shale_monitor.exe`.
- **PE Imports (`llvm-mingw-20261215-ucrt-x86_64/bin/llvm-objdump.exe -p`):**
  - `shale.exe`: only `KERNEL32.dll` + UCRT (`api-ms-win-crt-*`).
  - `shale_monitor.exe`: only `WS2_32.dll` + `KERNEL32.dll` + UCRT.
  - Zero forbidden hard imports (`d3d12.dll`, `dxcore.dll`, `vulkan-1.dll`, `dxgi.dll`, `pdh.dll`, `atiadlxx.dll`, `psapi.dll`, `libc++.dll`, `libunwind.dll`).
- **WSL2 (`build_desktop.sh`):** `0` warnings (`76 DXIL`), `build/wsl/shale`.
- **Portable ISO C99 (`make PORTABLE=1 WERROR=1`):** `0` warnings.

### 2.2 Self-Test & `--wmma-check` Parity

| Suite / Check | Result | Observed Details |
| :--- | :---: | :--- |
| **`VK MoE --grad-ckpt Exact Parity` (`6 steps`, `AttnRes+VRes+QKNorm+NorMuon`)** | **PASS** | **`max_diff=0.0000000`** (`loss 4.1828 -> 2.3945`, `grad_ckpt=0`: `25961.4 -> 30485.1 tok/s`, `grad_ckpt=1`: `21846.7 -> 29572.4 tok/s`) |
| **`VK Wave 12 MoE Overfit + CPU Export Parity`** | **PASS** | **`bias_moved=1`**, `loss 4.1931 -> 0.8871`, `mtp 4.1733 -> 0.8627` (`24368.0 -> 32051.6 tok/s`, `moe_load 21.9..31.2%`) |
| **`SIL MoE save/load round-trip` (Win / WSL2 / Portable)** | **PASS** | `max_err=0.000000` \| `match=8/8` |
| **`CPU AVX1 MoE T158+FP16H+AttnRes` (Win / WSL2)** | **PASS** | `max_err=0.000000` \| `match=8/8` |
| **`CPU AVX2 MoE T158+FP16H+AttnRes` (Win / WSL2)** | **PASS** | `max_err=0.000000` \| `match=8/8` |
| **`CPU AVX2 VNNI MoE T158+FP16H` (Win / WSL2)** | **PASS** | `max_err=0.018789` \| `match=7/8` |
| **`RDNA3 RX7900XTX MoE T158` (Win / WSL2)** | **PASS** | `max_err=0.000001` \| `match=8/8` |
| **`RDNA3 MoE Burst Decode (8 steps)` (Win / WSL2)** | **PASS** | `match=8/8` |
| **`Intel UHD 770 MoE T158` (Win / WSL2)** | **PASS** | `max_err=0.000004` \| `match=8/8` |

> [!NOTE]
> All 8 `--wmma-check` tests (dense + MoE) and all `--self-test` checks passed cleanly on Windows, WSL2, and Portable ISO C99. During bring-up, two bugs were identified and fixed: (1) a use-after-free in `src/bench/bench.c` where the MoE self-test reused freed `ref_logits`/`test_logits` buffers, and (2) non-deterministic atomic slot assignment in Vulkan MoE routing (fixed by `OP_MOE_ASSIGN_SLOTS`).

---

## 3. Real `v7` `6,998,753,444`-Token Corpus Smoke Tests (`F:\shale-data\v7\`)

All runs used `S=1024, batch=4, grad_accum=8, --grad-ckpt --rho-keep 0.70 --mtp --opt normuon --qknorm --vres --softcap --attnres --qat` on `shale_32k_v7.silbpe` (`V=32,768`, `u16` zero-copy `mmap` in `0.0002s`).

### 3.1 Training & `--resume` (`VK_CKPT_VERSION=3`)

| Run | Config | Window (`offset` / `len`) | Loss | MTP | `moe_load` | LR | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`moe1.5b` Stage 1 (`1..6`)** | `23/24` routed, `E=16, k=2, C=768, d_ff_e=1152, d_ff_s=1024` | `0 / 1B` | `10.4263 -> 9.5640` (`val=9.3533`, `ppl=11537.11`) | `10.4695 -> 9.1411` | `0.3..26.0% -> 0.0..47.1%` | `0.00025 -> 0.00010` | `7,805.3 -> 7,568.1 tok/s` |
| **`moe1.5b` Stage 2 (`7..8`, `--resume`)** | Resumed `moe15b.silckpt` (`best_val=9.3533`, `prior=27.7s`), `--lr-sched decay` | `1B / 1B` | `9.4375 -> 9.2499` | `8.9894 -> 8.7996` | `0.0..48.5% -> 0.0..49.5%` | `0.00025 -> 0.00010` | `7,852.3 -> 7,688.3 tok/s` |
| **`moe1.3b` Profile (`1..3`, `--profile`)** | `23/24` routed, `E=16, k=2, C=768, d_ff_e=1024, d_ff_s=1024` | `0 / 1B` | `10.4075 -> 10.1150` | `10.5078 -> 9.9148` | `0.3..19.7% -> 0.2..26.8%` | `0.00025 -> 0.00010` | `7,770.0 -> 7,554.0 tok/s` |

### 3.2 `moe1.3b` GPU Profile Breakdown (`step 2`, `g==0` + `opt`)

Total profiled GPU time: **`442.52 ms`** (`74,048.0 tok/s` theoretical for the single profiled micro-batch + optimizer step):

| Bucket | GPU Time | Share |
| :--- | :---: | :---: |
| **`opt`** (`NorMuon` across dense + `1,104` expert matrices) | `118.09 ms` | `26.7%` |
| **`misc_ops`** (MoE gather/scatter/route/gate + GLU/RoPE/CE/CSR) | `60.38 ms` | `13.6%` |
| **`wmma_bwd_dw`** | `48.02 ms` | `10.9%` |
| **`wmma_bwd_dx`** | `46.14 ms` | `10.4%` |
| **`rms`** | `41.32 ms` | `9.3%` |
| **`wmma_fwd`** | `41.18 ms` | `9.3%` |
| **`attn_fwd`** | `41.07 ms` | `9.3%` |
| **`zero_ste`** | `22.22 ms` | `5.0%` |
| **`attn_bwd`** | `21.00 ms` | `4.7%` |
| **`cast_act`** | `3.11 ms` | `0.7%` |

### 3.3 Exported Artifact Sizes (`moe1.5b`, tied `FP16` `lm_head`)

| File | Size |
| :--- | :---: |
| `moe15b.silckpt` (`VK_CKPT_VERSION=3` params + opt + biases) | `11,458.7 MB` |
| `moe15b_fp32.sil` (`moe15b_ckpt_fp32.sil`) | `5,777.8 MB` |
| `moe15b_q4.sil` | `842.1 MB` |
| **`moe15b_t158.sil`** | **`350.9 MB`** |

### 3.4 `--verify` & `--bench` on Real Exported `moe15b_r_t158.sil` (`active=126.22 MB/tok`)

| Backend | `--verify` Max Logit Err | Greedy Match | `--bench` Throughput | Latency / BW |
| :--- | :---: | :---: | :---: | :---: |
| **RX 7900 XTX (`D3D12 Burst`)** | — | — | **`320.22 tok/s`** | `3.12 ms/tok` \| `42.38 GB/s` (`4.4%` BW) |
| **RX 7900 XTX (`D3D12 Wave32`)** | `0.000002` | `100% EXACT` | **`302.54 tok/s`** | `3.31 ms/tok` \| `40.04 GB/s` (`4.2%` BW) |
| **AVX-VNNI / `vpshufb` INT8 (`8P`)** | `0.044300` | `12/12 (100% EXACT)` | **`190.04 tok/s`** | `5.26 ms/tok` \| `25.15 GB/s` |
| **AVX-VNNI / `vpshufb` INT8 (`16T` / `4P`)** | — | — | `176.63` / `163.58 tok/s` | `5.66` / `6.11 ms/tok` |
| **CPU SSSE3 INT8 (`4T HT` / `2T` / `1T`)** | `0.033383` | `12/12 (100% EXACT)` | `112.00` / `98.01` / `63.82 tok/s` | `8.93` / `10.20` / `15.67 ms/tok` (`FFN_sparsity=50.2%`) |
| **AVX2 FMA3/F16C (`16T` / `8P`)** | `0.000001` (`8T`) | `100% EXACT` | `108.72` / `107.19 tok/s` | `9.20` / `9.33 ms/tok` |
| **CPU AVX1 (`4T HT` / `2T` / `1T`)** | `KV-FP16: 0.000341` / `KV-INT8: 0.009943` | `12/12 (100% EXACT)` | `97.27` / `85.43` / `55.02 tok/s` | `10.28` / `11.71` / `18.18 ms/tok` (`FFN_sparsity=50.2%`) |
| **Intel UHD 770 (`D3D12 Wave16`)** | `0.000004` | `100% EXACT` | `45.80 tok/s` | `21.83 ms/tok` \| `6.06 GB/s` |
| **Portable C99 Scalar** | `0.000002` | `100% EXACT` | — | — |

---

## 4. Known Bottleneck & Wave 12b Roadmap

Compared to Wave 11 dense `Shale-300M` (`12,608.0 tok/s`, `2.60 s/step` at `V=32K, S=1024`), `moe1.5b` (`~4.8x` total parameters) runs at **`7,568–7,852 tok/s`** (`~4.2–4.3 s/step`), and `moe1.3b` matches it closely (`7,554–7,770 tok/s`), indicating per-expert dispatch and optimizer overhead dominate over pure FLOPs:

- **Per-expert WMMA loop overhead:** `16` separate `dispatch_wmma` launches per projection (`w1`, `w3`, `w2` fwd + bwd) per routed layer. Moving to **3D batched expert WMMA** (dispatching `E` experts in one grid via `gl_WorkGroupID.z`) will collapse `16x` dispatch & barrier overhead.
- **`ste_f16` recomputation & `C_cap=768` padding:** `16` experts are re-quantized on every layer during both fwd and `--grad-ckpt` recompute, and `C_cap=768` pads each expert `1.5x` above average top-2 load (`512`).
- **`NorMuon` Polar Express (`118.09 ms/step`, `26.7%`):** Runs across `1,104` separate expert matrices with `pe_slots=8`; wider batching or fused 3D expert updates can recover significant step time.
- **Router bias tuning:** In the first `6–8` steps on real `v7` data, `moe_load` spread to `0.0..49.5%` (with `bias_lr=0.001`). Monitor load balance over longer runs (`100+` steps) and tune `moe_bias_lr` / `C_cap` before a full 12–24h `v7` Stage 1 run.
