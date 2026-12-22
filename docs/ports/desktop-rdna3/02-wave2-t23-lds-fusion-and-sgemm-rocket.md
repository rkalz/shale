# Wave 2 — `T2+T3` Split-Byte LDS, `Wqkv`/GLU Fusion, Hybrid P+E Pinning, `float4` SGEMM & `128x128` WMMA

> **Date**: 2026-12-22  
> **Branch**: `desktop-rdna3` (Windows + WSL2 shared codebase, zero warnings under `-Werror`, `dxc -WX`, `glslang`)  
> **Headline Observed Peaks**:
> - **Vulkan `128x128` WMMA Tensor Cores (RX 7900 XTX, Win VRAM)**: **`59.62 TFLOP/s` (`NT`) / `50.46 TFLOP/s` (`NN`)** @ `4096x4096` (`max_err=0.000045`)
> - **D3D12 `float4` `BK=16` SGEMM (RX 7900 XTX)**: **`19.23 TFLOP/s` (`TN`) / `14.48 TFLOP/s` (`NN`)** @ `2048x2048` Win (`14.43` / `14.33` WSL2)
> - **Production QAT Training (RX 7900 XTX, `B=16, S=256`, `--qat`)**: **`11,641.3 tok/s`** (`Shale-125M`!) / **`10,488.3 tok/s`** (`Shale-85M`)
> - **`TinyLlama-1.1B Q4_0` RX 7900 XTX Burst**: **`696.14 tok/s` (`405.32 GB/s`, `42.2%` BW)** WSL2 / **`560.83 tok/s` (`326.53 GB/s`)** Win
> - **`Qwen2.5-0.5B Q4_0` RX 7900 XTX Burst**: **`1,097.57 tok/s` (`305.16 GB/s`, `+34.2%`)** Win / **`896.87 tok/s`** WSL2
> - **`T158` RX 7900 XTX Burst (`T2+T3` LDS)**: **`2,939.25 tok/s` (`1.97x`)** `13M`, **`2,272.57 tok/s` (`1.93x`)** `110M`, **`994.95 tok/s` (`2.08x`)** `135M`, **`738.57 tok/s` (`3.16x`)** `0.5B`, **`500.02 tok/s` (`1.84x`)** `1.1B`
> - **Intel UHD 770 `Wave16` (`sX[512]` LDS + `T2+T3`)**: **`704.71 tok/s` (`11.7x`!)** `13M T158`, **`150.63 tok/s` (`2.33x`)** `135M Q4_0`, **`93.66 tok/s` (`3.27x`)** `360M Q4_0`, **`73.32 tok/s` (`3.42x`)** `0.5B Q4_0`, **`47.59 tok/s` (`4.36x`)** `1.1B Q4_0`
> - **WSL2 `AVX2` / `AVX-VNNI` Pinning Recovery**: `Stress-110M Q4_0` jumped **`414.50 -> 1,082.48 tok/s` (`2.61x`!)** on WSL2; Win `AVX-VNNI 16T (8P+8SMT)` reached **`1,389.40 tok/s` (`55.61 GB/s`)** `Q4_0` and **`1,814.57 tok/s`** `T158`

---

## 1. Key Engineering Changes (Wave 2A / 2B / 2C)

### 1.1 Inference Rocket (`kernels/rdna3_infer.hlsl`, `src/backends/d3d12_pc/d3d12_pc_engine.cpp`)
- **`T2+T3` Split-Byte `groupshared` LUT for `T158` (`gemv_t158_rdna3`, `gemv_glu_t158_rdna3`)**:
  - Splits every base-3 weight byte `b in [0..242]` via exact division-free `hi3 = (b * 228u) >> 11, lo2 = b - hi3 * 9u` into `s_lut2[64][9]` (`2.25 KB`) + `s_lut3[64][27]` (`6.75 KB`) = `9 KB` LDS per 320-col tile, `16 rows/WG` (`[numthreads(256, 1, 1)]`).
  - `SIL_WAVE32` reduces 16 lanes in registers via `WaveReadLaneAt(sum, wl ^ {8,4,2,1})` (zero reduction LDS/barrier); `!SIL_WAVE32` (Intel UHD 770 `Wave16`) uses `s_red[256]`.
- **Architecture-Matched `Q4_0` (`gemv_q4_0_rdna3`, `gemv_glu_q4_0_rdna3`)**:
  - **Empirical Finding**: An initial Wave-2 attempt using `sX[512]` LDS + 2 barriers per tile regressed `TinyLlama-1.1B Q4_0` on RX 7900 XTX (`615.89 -> 473.34 tok/s`, `-23%`) because `x` stays hot in RDNA 3 L0/L1/L2/Infinity Cache while cutting WGs 4x hurt latency hiding. Conversely, Intel UHD 770 (`Wave16`) gained **2.7x–4.36x** from `sX[512]` LDS.
  - **Final Design**: Zero-barrier, zero-LDS 4-row/WG Wave32 under `#ifdef SIL_WAVE32`, and 16-row/WG `sX[512]` LDS under `#else` (`Wave16`).
- **Dispatch Fusion (`wqkv` + `gemv_glu_*` + `rope_qk_kv_rdna3` Offsets)**:
  - Concatenates `wq, wk, wv` into a single contiguous `GpuMatPc wqkv` using **exact unpadded row byte counts** (fixed an initial alignment-padding bug from `sil_matrix_alloc`'s `align_up(..., 128/64)` that shifted `wk`/`wv` offsets on small shapes).
  - Fuses `W1 + W3 + Activation` into 1 dispatch (`gemv_glu_{t158,q4_0}_rdna3`). Cuts per-layer dispatches from `12 -> 7` (DXIL objects: `66 -> 70`).

### 1.2 Heterogeneous P+E Core CPU Optimization (`src/core/platform.h`, `src/backends/cpu/cpu_avx2.c`)
- **Topology Discovery (`sil_cpu_build_pin_order`)**:
  - **Windows**: Queries `GetLogicalProcessorInformationEx(RelationProcessorCore)` `EfficiencyClass` to order **(1) 8 physical P-cores (`0,2,4,6,8,10,12,14`), (2) 8 P-core SMT siblings (`1,3,5,7,9,11,13,15`), (3) 8 E-cores (`16..23`)**.
  - **WSL2/Linux**: Scans `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` (plus `/sys/devices/cpu_core/cpus` when exposed on bare metal) and pins via `pthread_setaffinity_np` (`-D_GNU_SOURCE`).
  - **Empirical Finding**: Placing E-cores ahead of P-core SMT siblings regressed Windows `16T` `Q4_0` by `-24%` to `-36%` (`Stress-110M`: `1,321 -> 1,008 tok/s`; `135M`: `722 -> 464 tok/s`). Restoring `P -> P-SMT -> E` order with static contiguous slicing on homogeneous P-cores (`num_threads <= 2 * n_pcores`) and atomic `task_next` work-stealing on Linux/WSL2 & Windows `> 2 * n_pcores` beat Wave 1 across the board (`110M Q4_0`: **`1,389.40 tok/s`**, `110M T158`: **`1,814.57 tok/s`**, WSL2 `110M Q4_0`: `414.50 ->` **`1,082.48 tok/s`**!).
- **`vpshufb` Group Widening & Prefetching**:
  - Widened `AVX2_VPSHUFB_GRP_PB` from `16 -> 64` pbytes (`256` cols/group; max `int16` = `64 * 250 = 16000 < 32767`), verified `max_err=0.017060` (`8/8`). Added `_mm_prefetch` ahead by 4 blocks and register-clean `q4_0_vnni_block` helper.
  - Auto-sizes default threads by `active_bytes` (`2T < 4 MB`, `4T < 25 MB`, `n_pcores` otherwise).

### 1.3 Training Rocket & Production Trainer (`kernels/rdna3_train.hlsl`, `d3d12_pc_train.cpp`, `kernels/rdna3_wmma.comp`, `vk_wmma_engine.cpp`, `main.c`)
- **D3D12 `float4` `128x128` (`BK=16`) SGEMM**: Vectorized `Load4` / `Store4` fast path with scalar fallback for partial/unaligned edges (`16.9 KB` bank-conflict-free LDS).
- **Vulkan `128x128` WMMA (`rdna3_wmma.comp`)**: Upgraded from `64x64` (4 Wave32 subgroups) to `128x128` (8 Wave32 subgroups, `2x4` accumulators/subgroup, `20 KB` LDS, `uvec4` loads). Added `vkResetDescriptorPool` and `2048^2` + `4096^2` checks.
- **Production Trainer Upgrades**:
  - Tied embeddings (`cfg->tied_embeddings`), masked `--sft` training, `--init-from` FP32 resume, coalesced single-CL microbatch submission with explicit `D3D12_RESOURCE_BARRIER` transitions (`COPY_DEST -> NON_PIXEL_SHADER_RESOURCE`, `UAV -> COPY_SOURCE`), periodic atomic `--ckpt-every`, periodic GPU held-out `--eval-every` (`cross_entropy_rdna3` `write_grad=0`).
  - Added `--size 125m` preset (`d=768, L=18, H=12, H_kv=4, hd=64, d_ff=2048`). Because `768`, `2048`, and `256` divide evenly by `128`, `125M QAT` (`11,641.3 tok/s`) actually outruns `85M QAT` (`10,488.3 tok/s`)!

---

## 2. Wave 1 vs Wave 2 Observed Benchmarks

### 2.1 Compute, Training & WMMA Tensor Cores

| Workload | Wave 1 Win | **Wave 2 Win** | **Wave 2 WSL2** | Max Err / Status |
| :--- | :---: | :---: | :---: | :---: |
| **`SGEMM 1024x1024 NN`** | `4.30 TF/s` | **`7.60 TF/s`** (`1.77x`) | **`7.44 TF/s`** | `0.000001` (`PASS`) |
| **`SGEMM 1024x1024 NT`** | `4.67 TF/s` | **`7.21 TF/s`** (`1.54x`) | `6.39 TF/s` | `0.000001` (`PASS`) |
| **`SGEMM 1024x1024 TN`** | `3.74 TF/s` | **`7.29 TF/s`** (`1.95x`) | **`7.41 TF/s`** | `0.000001` (`PASS`) |
| **`SGEMM 2048x2048 NN`** | — | **`14.48 TF/s`** (`1.19 ms`) | **`14.33 TF/s`** (`1.20 ms`) | `0.000003` (`PASS`) |
| **`SGEMM 2048x2048 NT`** | — | **`14.39 TF/s`** (`1.19 ms`) | **`14.09 TF/s`** (`1.22 ms`) | `0.000003` (`PASS`) |
| **`SGEMM 2048x2048 TN`** | — | **`19.23 TF/s`** (`0.89 ms`) | **`14.43 TF/s`** (`1.19 ms`) | `0.000003` (`PASS`) |
| **`1-Batch QAT Overfit` (`12 steps`)** | `6,519.5 tok/s` | **`8,390.5 tok/s`** (`+28.7%`) | **`7,729.8 tok/s`** (`+36.2%`) | `4.1730 -> 1.4237` (exact) |
| **`Shale-85M QAT` (`B=16, S=256`, `10 steps`)** | — | **`10,488.3 tok/s`** | — | `6.2373 -> 4.0362` (`PASS`) |
| **`Shale-125M QAT` (`B=16, S=256`, `10 steps`)** | — | **`11,641.3 tok/s`** | — | `6.2019 -> 3.6308` (`PASS`) |
| **`13M SFT + --init-from` (`B=2, S=64`, `5 steps`)** | — | **`5,884.8 tok/s`** | — | `6.1219 -> 4.8986` (`PASS`) |
| **`WMMA 2048x2048 NN / NT` (VRAM)** | `49.22 / 45.97` | `48.88 / 46.37 TF/s` | *Win-only* | `0.000017 / 0.000013` |
| **`WMMA 4096x4096 NN / NT` (VRAM)** | — | **`50.46 / 59.62 TF/s`** | *Win-only* | `0.000042 / 0.000045` |

### 2.2 Inference Progression (`--bench` & `--bench-shapes`, RX 7900 XTX Burst & Intel UHD 770)

| Model (Quant) | W1 RX Burst (Win / WSL2) | **W2 RX Burst Win** | **W2 RX Burst WSL2** | W1 UHD 770 | **W2 UHD 770 (Win / WSL2)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`13M` (`T158`)** | `1,495.55` / `1,483.36` | **`2,939.25`** (`1.97x`) | **`2,895.54`** (`1.95x`) | `60.17` | **`704.71` (`11.7x`)** / `685.60` |
| **`Stress-110M` (`T158`)** | `1,177.18` / `1,146.84` | **`2,272.57`** (`1.93x`) | **`1,946.75`** (`1.70x`) | — | **`227.35`** / `221.29` |
| **`Stress-110M` (`Q4_0`)** | `2,265.60` / `1,906.43` | **`2,540.23`** (`101.68 GB/s`) | **`1,985.28`** | `135.59` | **`264.35`** / **`295.25`** (`2.24x`) |
| **`SmolLM2-135M` (`T158`)** | `478.03` / `475.46` | **`994.95`** (`2.08x`) | **`889.63`** | — | **`109.19`** / `109.08` |
| **`SmolLM2-135M` (`Q4_0`)** | `747.23` / `738.28` | **`901.60`** (`+20.7%`) | **`954.62`** (`+29.3%`) | `64.76` | **`150.63`** / **`161.11`** (`2.50x`) |
| **`SmolLM2-360M` (`T158`)** | `361.25` / `354.88` | **`774.40`** (`2.14x`) | **`728.17`** | — | **`51.27`** / `50.71` |
| **`SmolLM2-360M` (`Q4_0`)** | `795.49` / `792.82` | **`895.34`** (`182.42 GB/s`) | **`877.71`** | `28.66` | **`93.66`** / **`98.64`** (`3.46x`) |
| **`Qwen2.5-0.5B` (`T158`)** | `233.43` / `230.85` | **`738.57`** (`3.16x`) | **`749.00`** (`3.24x`) | — | **`38.87`** / `38.63` |
| **`Qwen2.5-0.5B` (`Q4_0`)** | `817.57` / `954.40` | **`1,097.57`** (`305.16 GB/s`) | `896.87` | `21.46` | **`73.32`** (`3.42x`) / `72.73` |
| **`TinyLlama-1.1B` (`T158`)** | `271.79` / `270.65` | **`500.02`** (`1.84x`) | **`494.61`** | — | **`20.83`** / `20.73` |
| **`TinyLlama-1.1B` (`Q4_0`)** | `615.89` / `615.00` | `560.83` (`326.53 GB/s`) | **`696.14`** (`405.32 GB/s`, `42.2%`) | `10.92` | **`47.59`** (`4.36x`) / `47.06` |

### 2.3 CPU `AVX2` / `AVX-VNNI` (`8P` vs `16T = 8P+8SMT` Win / WSL2)

| Model (Quant) | Win `AVX2 8P` / `16T` | Win `VNNI 8P` / `16T` | WSL2 `AVX2 8P` / `16T` | WSL2 `VNNI 8P` / `16T` |
| :--- | :---: | :---: | :---: | :---: |
| **`13M` (`T158`)** | `1,736.11` / `1,584.15` | **`4,946.54`** (`5,124.09 @ 4P`) / `4,312.45` | `998.35` / `1,263.27` | **`3,251.05`** / `2,702.96` |
| **`Stress-110M` (`T158`)** | `691.42` / `621.06` | `1,475.02` / **`1,814.57`** | `391.67` / `508.21` | **`1,099.27`** / `1,054.11` |
| **`Stress-110M` (`Q4_0`)** | `1,075.41` / `1,154.51` | `1,350.76` / **`1,389.40`** (`55.61 GB/s`) | `958.71` / `816.35` | `1,020.83` / **`1,082.48`** |
| **`SmolLM2-135M` (`T158`)** | `309.08` / `285.64` | **`777.64`** / `707.74` | `189.16` / `225.41` | **`425.36`** / `405.40` |
| **`SmolLM2-135M` (`Q4_0`)** | `576.96` / **`645.75`** | `639.62` / `617.25` | `490.91` / `428.02` | `531.06` / **`535.57`** |
| **`SmolLM2-360M` (`T158`)** | `153.65` / `149.81` | `243.68` / **`278.86`** | `115.67` / `120.45` | **`229.51`** / `214.07` |
| **`SmolLM2-360M` (`Q4_0`)** | `203.15` / **`241.87`** | `223.00` / `214.39` | `216.33` / `222.41` | **`229.15`** / `199.09` |
| **`Qwen2.5-0.5B` (`T158`)** | `124.94` / `128.31` | `204.58` / **`216.78`** | `101.65` / `102.88` | `153.72` / **`167.53`** |
| **`Qwen2.5-0.5B` (`Q4_0`)** | `161.32` / **`174.95`** | `153.79` / `174.42` | `153.33` / **`165.13`** | `158.58` / `156.43` |
| **`TinyLlama-1.1B` (`T158`)** | `64.77` / `78.35` | `117.17` / **`120.71`** | `64.90` / `69.43` | **`97.51`** / `90.21` |
| **`TinyLlama-1.1B` (`Q4_0`)** | `59.00` / **`69.96`** | `64.06` / `65.47` | `61.46` / **`66.05`** | `62.75` / `63.51` |

```mermaid
xychart-beta
    title "RX 7900 XTX Burst T158 Decode: Wave 1 vs Wave 2 Win (tok/s)"
    x-axis ["13M", "110M", "135M", "360M", "0.5B", "1.1B"]
    y-axis "Decode Throughput (tok/s)" 0 --> 3200
    bar [1495.55, 1177.18, 478.03, 361.25, 233.43, 271.79]
    bar [2939.25, 2272.57, 994.95, 774.40, 738.57, 500.02]
```
*Bars (left to right): Wave 1 (inline base-3 unpack) vs Wave 2 (`T2+T3` split-byte LDS + `Wqkv`/GLU fusion) on Native Windows.*

```mermaid
xychart-beta
    title "RX 7900 XTX D3D12 SGEMM & Vulkan WMMA Compute (TFLOP/s)"
    x-axis ["D12 1024 NN", "D12 1024 TN", "D12 2048 NN", "D12 2048 TN", "WMMA 4096 NN", "WMMA 4096 NT"]
    y-axis "TFLOP/s" 0 --> 65
    bar [7.60, 7.29, 14.48, 19.23, 50.46, 59.62]
```
*Native Windows observed compute throughput (`max_err <= 0.000045`).*

---

## 3. Verification & Portability Summary
- **Standalone Windows PE audit**: `llvm-readobj --coff-imports build\win\shale.exe` confirmed **only `KERNEL32.dll` + UCRT** (zero hard imports on `d3d12.dll`, `dxcore.dll`, `vulkan-1.dll`, `libc++.dll`, `libunwind.dll`).
- **Cross-OS parity (`--self-test` + `--verify`)**: `100% PASS` on both Native Windows and WSL2 (`max_logit_err=0.000000` on both RX 7900 XTX and Intel UHD 770!).
- **Portable ISO C99**: `make clean && make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` -> `ALL CHECKS PASSED`.
- **Corpus Storage Note**: Physical disk check verified `F:\` is a `WD Elements 2621` `5 TB` USB3 HDD (`4,657.2 GB` free) — Phase C organic corpus downloads will target **`F:\shale-data\`** (`/mnt/f/shale-data/`).
