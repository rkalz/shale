# Porting Shale to Desktop PC (i7-13700K AVX2/AVX-VNNI + RX 7900 XTX RDNA 3 + Intel UHD 770 Xe-LP)

> **Target**: Desktop PC running **both Native Windows (`WDDM`) and WSL2 (`Ubuntu 26.04 / /dev/dxg`)** identically from one shared codebase  
> **Hardware**: **Intel Core i7-13700K** (`8P+8E` / `24T`, `AVX2` + `FMA3` + `F16C` + `AVX-VNNI` `vpdpbusd`), **AMD Radeon RX 7900 XTX** (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6 @ 960 GB/s`, `Wave32`/`Wave64`, hardware `WMMA 16x16x16`), and **Intel UHD Graphics 770** (`Xe-LP`, `32 EUs` / `512` lanes, `Wave16`)  
> **Code Overlap**: `~93%` shared C/C++/HLSL/DXIL across Native Windows & WSL2 (only `vulkan_wmma/` is Windows-only for hardware `VK_KHR_cooperative_matrix` WMMA Tensor Cores)  
> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Peak Observed Performance (Wave 8)**: **`77.68–78.28 TFLOP/s` (`NT`) / `69.60–70.29 TFLOP/s` (`TN`) / `69.03 TFLOP/s` (`NN`)** (`4096x4096` Vulkan `uvec4`-LDS WMMA), **`22.87 TFLOP/s` (`TN`)** Win / **`21.62 TFLOP/s` (`TN`)** WSL2 (`2048x2048` D3D12 `float4` SGEMM), **`77,395.9 tok/s` (`~279M tok/hr`)** (`Shale-85M QAT` **`7.38x`** Wave 2) / **`65,532.3 tok/s` (`~236M tok/hr`)** (`Shale-125M QAT` `B=32, S=256`) / **`61,750.2 tok/s` (`~222M tok/hr`)** (`Shale-125M QAT` `B=16, S=256`, **`65.16 ms`** step) / **`59,534.9 tok/s` (`~214M tok/hr`)** (`Shale-125M S=512`) / **`44,824.6 tok/s`** (`ga=1`) & **`52,526.3 tok/s` (`~189M tok/hr`)** (`ga=2`, `Shale-125M B=32` exact Polar Express `NorMuon`), **`1,097.57 tok/s` (`305.16 GB/s`)** (`Qwen2.5-0.5B Q4_0` Win Burst), **`696.14 tok/s` (`405.32 GB/s`, `42.2%` BW)** (`TinyLlama-1.1B Q4_0` WSL2 Burst), **`100% EXACT` cross-OS parity incl. Block `AttnRes`** (`0.000000–0.000004` max logit error)

---

## 1. Architecture & Windows/WSL2 Code Overlap

```mermaid
flowchart LR
    SIL[".sil Split-SoA Model"] --> REG["src/backends/backend.c (Shared Registry)"]
    REG --> CPU["cpu_avx2.c (100% Shared C99)<br/>AVX2 + FMA3 + F16C + AVX-VNNI"]
    REG --> D12["d3d12_pc_{engine,train}.cpp<br/>(~95% Shared C++17 + DXCore)"]
    D12 --> HAL["d3d12_pc_hal.h<br/>Win d3d12.dll | WSL2 libd3d12.so"]
    HAL --> DXIL["kernels/rdna3_{infer,train}.hlsl<br/>(70 SM 6.6 DXIL: w32 & wave)"]
    DXIL --> RX["AMD RX 7900 XTX (Wave32, 6144 lanes)"]
    DXIL --> XE["Intel UHD 770 (Wave16, 512 lanes)"]
    REG --> VK["vk_wmma_engine.cpp (Windows-Only)<br/>Dynamic vulkan-1.dll + rdna3_wmma.comp"]
    VK --> WMMA["RX 7900 XTX WMMA 16x16x16 Tensor Cores"]
```

| Subsystem | Files | Win / WSL2 Overlap | Key Hardware Feature |
| :--- | :--- | :---: | :--- |
| **CPU `avx2` / `avx2_vnni`** | `src/backends/cpu/cpu_avx2.{h,c}`, `src/core/platform.h` | **100% Shared** | `P -> P-SMT -> E` topology pinning (`EfficiencyClass` Win / `thread_siblings_list` Linux), static slicing on P-cores / atomic work-stealing on WSL2 & P+E, `64`-pbyte 256-bit `vpshufb` INT8 LUT, hardware **`AVX-VNNI vpdpbusd`** `Q4_0` |
| **D3D12 SM 6.6 Inference (`rdna3`, `rdna3_burst`, `xe`)** | `src/backends/d3d12_pc/d3d12_pc_{hal.h,engine.h,engine.cpp,guids.cpp}`, `kernels/rdna3_infer.hlsl` | **~95% Shared C++ / 100% Shared HLSL+DXIL** | Dynamic DXCore (`0x1002` / `0x8086`), raw GPU VA root sig, **`T2+T3` split-byte LDS `T158`**, arch-matched `Q4_0` (zero-barrier Wave32 on RDNA 3 / `sX[512]` LDS on Xe-LP), fused `Wqkv` + `gemv_glu_*` (`12 -> 7` dispatches/layer), `KV-FP32`/`FP16`/`INT8`, GPU burst, `B=16` prefill |
| **D3D12 SM 6.6 Trainer** | `src/backends/d3d12_pc/d3d12_pc_train.cpp`, `kernels/rdna3_train.hlsl` | **~95% Shared C++ / 100% Shared HLSL+DXIL** | **`float4` `128x128` (`BK=16`) SGEMM (`19.23 TFLOP/s`)**, FlashAttn Fwd+Bwd, tied embeddings, `--sft`, `--init-from`, coalesced CL submits, `--ckpt-every`, GPU `--eval-every`, `--size 125m` preset |
| **Vulkan `VK_KHR_cooperative_matrix` (`vk_wmma`)** | `src/backends/vulkan_wmma/vk_wmma_{engine.h,engine.cpp,train.cpp}`, `kernels/rdna3_{wmma,vk_train_ops,vk_flashattn_wmma}.comp` | **Windows-Only** *(WSL2 lacks hardware `dzn` Vulkan ICD)* | Dynamic `vulkan-1.dll`, persistent descriptor cache, per-mode prefetched `128x128` (`78.28 NT / 69.03 NN TF/s`) + smart Split-K `dW` + `64x64` WMMA (`36.07 TF/s`), zero-cast FP16 pipeline, zero-spill `OP_CE` (`<=4K` / 2-pass `>4K`), chunked CSR `OP_EMBED_BWD`, `24`-way fused Polar Express `NorMuon`, **fused Block `AttnRes`**, **`77.4K` `85M` / `65.5K` `125M` / `52.5K` `NorMuon ga=2`** |

> [!NOTE]
> Standalone Windows linking (`-static` on `llvm-mingw` UCRT): `llvm-readobj --coff-imports build\win\shale.exe` shows **only `KERNEL32.dll` + UCRT** — zero hard imports on `d3d12.dll`, `dxcore.dll`, `vulkan-1.dll`, `libc++.dll`, or `libunwind.dll`.

---

## 2. Side-by-Side Observed Benchmarks: Native Windows vs WSL2

All GPU runs were executed sequentially (never concurrently across OSes) with exact parity verified first.

### 2.1 Compute & Training (`--train-check`, `--wmma-check`, & 13M QAT Smoke Test)

| Check / Workload | Native Windows (`d3d12.dll` / `vulkan-1.dll`) | WSL2 (`libd3d12.so` / `/dev/dxg`) | Parity / Max Error |
| :--- | :---: | :---: | :---: |
| **`SGEMM 1024x1024 NN`** | `4.30 TFLOP/s` (`0.50 ms`) | `4.28 TFLOP/s` (`0.50 ms`) | `0.000001` (`PASS`) |
| **`SGEMM 1024x1024 NT`** | **`4.67 TFLOP/s`** (`0.46 ms`) | `4.66 TFLOP/s` (`0.46 ms`) | `0.000001` (`PASS`) |
| **`SGEMM 1024x1024 TN`** | `3.74 TFLOP/s` (`0.57 ms`) | `3.69 TFLOP/s` (`0.58 ms`) | `0.000001` (`PASS`) |
| **`FlashAttn Fwd+Bwd dQ`** | `PASS` | `PASS` | `0.000009` |
| **`1-Batch QAT Overfit` (`12 steps`)** | **`6,519.5 tok/s`** (`4.1730 -> 1.4237`) | `5,676.5 tok/s` (`4.1730 -> 1.4237`) | Bit-identical loss |
| **`Shale-13M QAT` (`25 steps`, `B=8, S=128`)** | **`19,685.9` peak / `18,232.8` end tok/s** (`6.1814 -> 0.8204`) | — *(verified exported `.sil`)* | `100% EXACT` |
| **`WMMA 2048x2048 NN` (VRAM)** | **`49.22 TFLOP/s`** (`0.349 ms`) | *Windows-only* | `0.000017` (`PASS`) |
| **`WMMA 2048x2048 NT` (VRAM)** | **`45.97 TFLOP/s`** (`0.374 ms`) | *Windows-only* | `0.000013` (`PASS`) |

### 2.2 Exported `Shale-13M T158` & `Stress-110M` (`--bench` / `--verify`)

| Model / Backend | Native Windows `tok/s` | WSL2 `tok/s` | Cross-OS Parity (`--verify`) |
| :--- | :---: | :---: | :---: |
| **`13M T158` `CPU SSSE3 INT8` (`2T` / `4T`)** | **`5,532.86`** / `4,999.08` | `4,813.38` / **`5,797.94`** | `tokens[0..3]: 47 47 47 47` (`12/12`) |
| **`13M T158` `AVX2/VNNI INT8` (`8T`)** | **`4,238.10`** (`0.24 ms`) | `3,113.57` (`0.32 ms`) | `12/12 EXACT` (`0.008263` / `0.008262`) |
| **`13M T158` `RX 7900 XTX` (`Wave32` / `Burst`)** | `1,023.36` / **`1,495.55`** | `884.28` / **`1,483.36`** | **`0.000000` (`100% EXACT`)** |
| **`13M T158` `Intel UHD 770` (`Wave16`)** | `60.17` | `58.50` | **`0.000000` (`100% EXACT`)** |
| **`Stress-110M T158` `AVX2/VNNI INT8` (`8T`)** | **`1,436.61`** (`20.39 GB/s`) | `1,196.04` (`16.97 GB/s`) | — |
| **`Stress-110M T158` `RX 7900 XTX Burst`** | **`1,177.18`** (`16.70 GB/s`) | `1,146.84` (`16.27 GB/s`) | — |
| **`Stress-110M Q4_0` `AVX2 FMA3` (`16T`)** | **`1,321.42`** (`52.89 GB/s`) | `414.50` (`16.59 GB/s`) | — |
| **`Stress-110M Q4_0` `RX 7900 XTX Burst`** | **`2,265.60`** (`90.69 GB/s`) | `1,906.43` (`76.31 GB/s`) | — |
| **`Stress-110M Q4_0` `Intel UHD 770`** | **`135.59`** (`5.43 GB/s`) | `131.59` (`5.27 GB/s`) | — |

### 2.3 Industry Shape Sweep (`--bench-shapes`, `Q4_0` & `T158`)

| Model (Quant) | Win `AVX2 16T` / `VNNI 8T` | WSL2 `AVX2 8T` / `VNNI 8T` | Win `UHD 770` | WSL2 `UHD 770` | Win `RX 7900 XTX Burst` | WSL2 `RX 7900 XTX Burst` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SmolLM2-135M` (`Q4_0`)** | **`722.13`** (`54.73 GB/s`) / `664.48` | `638.56` (`48.40 GB/s`) / `535.33` | `64.76` | `64.37` | **`747.23`** (`56.63 GB/s`) | `738.28` (`55.95 GB/s`) |
| **`SmolLM2-360M` (`Q4_0`)** | **`265.15`** (`54.02 GB/s`) / `255.59` | `214.89` (`43.78 GB/s`) / `214.53` | `28.66` | `28.50` | **`795.49`** (`162.08 GB/s`) | `792.82` (`161.53 GB/s`) |
| **`Qwen2.5-0.5B` (`Q4_0`)** | **`184.38`** (`51.26 GB/s`) / `177.78` | `163.87` (`45.56 GB/s`) / `143.47` | `21.46` | `21.42` | `817.57` (`227.31 GB/s`) | **`954.40`** (`265.35 GB/s`) |
| **`TinyLlama-1.1B` (`Q4_0`)** | **`72.24`** (`42.06 GB/s`) / `69.52` | `62.20` (`36.21 GB/s`) / `63.69` | `10.92` | `10.89` | **`615.89`** (`358.59 GB/s`, `37.4%`) | `615.00` (`358.08 GB/s`, `37.3%`) |
| **`SmolLM2-135M` (`T158`)** | `309.57` / **`687.54`** | `255.99` / `545.94` | `9.29` | `9.28` | **`478.03`** | `475.46` |
| **`SmolLM2-360M` (`T158`)** | `163.73` / **`276.46`** | `130.02` / `233.74` | `5.30` | `5.29` | **`361.25`** | `354.88` |
| **`Qwen2.5-0.5B` (`T158`)** | `135.59` / **`195.46`** | `101.93` / `174.96` | `3.74` | `3.74` | **`233.43`** | `230.85` |
| **`TinyLlama-1.1B` (`T158`)** | `79.53` / **`103.28`** | `62.21` / `99.87` | `2.27` | `2.27` | **`271.79`** | `270.65` |

```mermaid
xychart-beta
    title "RX 7900 XTX Burst Q4_0 Decode: Native Windows vs WSL2 (tok/s)"
    x-axis ["SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B", "TinyLlama-1.1B"]
    y-axis "Decode Throughput (tok/s)" 0 --> 1000
    bar [747.23, 795.49, 817.57, 615.89]
    bar [738.28, 792.82, 954.40, 615.00]
```
*Bars (left to right): Native Windows (`d3d12.dll`) vs WSL2 (`libd3d12.so` over `/dev/dxg`) RX 7900 XTX Wave32 Burst `Q4_0` decode throughput (`tok/s`).*

---

## 3. Build & Verification Commands

### Native Windows (Standalone, Zero Admin)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\setup_toolchain.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --backends
.\build\win\shale.exe --self-test
.\build\win\shale.exe --train-check
.\build\win\shale.exe --bench-shapes
```

### WSL2 (`Ubuntu 26.04`, Zero `sudo`)
```bash
bash scripts/desktop/setup_toolchain.sh
bash scripts/desktop/build_desktop.sh
./build/wsl/shale --backends
./build/wsl/shale --self-test
./build/wsl/shale --train-check
./build/wsl/shale --bench-shapes
```

---

## 4. Per-Wave Porting Logs
- [01 — Bring-Up, Wave-1 RDNA 3 / WMMA Tuning & Baselines](desktop-rdna3/01-bringup-and-baselines.md)
- [02 — Wave 2: `T2+T3` Split-Byte LDS, `Wqkv`/GLU Fusion, Hybrid P+E Pinning, `float4` SGEMM & `128x128` WMMA](desktop-rdna3/02-wave2-t23-lds-fusion-and-sgemm-rocket.md)
- [10 — Wave 9 & Overnight `Shale-125M` v6 (`16K`, `1.18B` Tok) & `SIL_FLAG_FP32_HEAD` Fix](desktop-rdna3/10-wave9-and-shale-125m-v6-overnight.md)
- [11 — Wave 10: `FP16` Tied `lm_head`, Batched `AttnRes` Prefill, Vulkan `ORPO`, `S=1024` & Web Chat UI](desktop-rdna3/11-wave10-fp16-head-batched-attnres-orpo-and-web-chat.md)
- [12 — Phase D: `Shale-300M` v1 (`88.89 MB`, `28.12 PPL / 1.043 BPB`, `Rep4=7.4%`), ORPO Leak Fix & Staged `v7` `7.00B`-Tok Corpus](desktop-rdna3/12-phase-d-shale-300m.md)
- [13 — Wave 11: Zero-Copy `>2B` `mmap`, `--grad-ckpt` (`max_diff=0.0000000`), Rho-1 & Curriculum `t+2` MTP (`S=1024`/`S=2048` on `7.00B` `v7`)](desktop-rdna3/13-wave11-tier1-mmap-gradckpt-rho1-mtp.md)
- [14 — Wave 12: Fine-Grained Sparse MoE (`SIL_FLAG_MOE`, `moe1.3b`/`moe1.5b`, `350.9 MB` `T158`, `320.22 tok/s` RX Burst)](desktop-rdna3/14-wave12-fine-grained-sparse-moe.md)
- [15 — Wave 12b: 3D Batched Expert WMMA, Persistent `exp_w16` & BF16 Momentum (`10,494.9 tok/s` `moe1.5b`, `-21.7%` `.silckpt`)](desktop-rdna3/15-wave12b-batched-3d-moe-speedup.md)
- [16 — Generalist Eval Suite (`ARC-Easy`, `PIQA`, `HellaSwag`, `GSM8K`, `MBPP`) & RLVR/GRPO Pipeline](desktop-rdna3/16-generalist-evals-and-rlvr-grpo.md)
- [17 — Wave 13 Between-Runs Engineering Specification](desktop-rdna3/17-wave13-between-runs-plan.md) — **Stage 1 (`step 11K`, `350.89 MB` `T158`, `100% EXACT` all 8 backends, `v1.2.0-moe1.5b-v7-s1`) audited:** `PIQA 59.6%`, `ARC-Easy 54.4% raw`, `30.61 PPL / 1.198 BPB`, `24/24 BLiMP/Cloze`, `58/64 Gen64`, `27/32 RealUse+RAG`, `--inspect-moe` (`0` redundant pairs, Code PPL `3.33–7.11`) + queued Phase 2/3 upgrades & WSM/annealing addendum
- [09 — Phase C: `Shale-125M` Organic v5 Pretraining, AMP Loss-Scaling Fix, Desktop Monitor & Replay SFT](desktop-rdna3/09-phase-c-shale-125m-organic-v5.md)
- [10 — Wave 9 & Overnight `Shale-125M` v6 (`16K`, `1.18B` Tok, `NorMuon + Block AttnRes`) & `SIL_FLAG_FP32_HEAD` Fix (`1.056` Org BPB, `24/24` BLiMP, `24/24` Cloze, `60/64` Gen64, `28/32` RealUse)](desktop-rdna3/10-wave9-and-shale-125m-v6-overnight.md)
- [11 — Wave 10: `FP16` Tied `lm_head` (`46.81 MB`, `+33%` CPU), Batched `AttnRes` Prefill (`+28.8%`), Vulkan `ORPO` (`29/32` RealUse / `16/16` RC) & Web Chat UI](desktop-rdna3/11-wave10-fp16-head-batched-attnres-orpo-and-web-chat.md)
- [03 — Wave 3: Zero-Conversion `uvec4` WMMA (`67.7 TF/s`), Wave32 FlashAttn, Vulkan WMMA Trainer (`29.8K tok/s` `125M`), Polar Express `NorMuon` & `RelaxQAT`](desktop-rdna3/03-wave3-vulkan-wmma-trainer-and-wave32-flashattn.md)
- [04 — Wave 4: Hardware WMMA FlashAttention-2 (`53.6K tok/s` `85M` / `39.4K tok/s` `125M`), Fused `Add+RMSNorm`, Coalesced Vector Ops & Exact Atomic CAS](desktop-rdna3/04-wave4-wmma-flashattn-and-fused-ops.md)
- [05 — Wave 5: `64x64` WMMA, 12-Way Batched Polar Express, Zero-Atomic GNorm, `BR=64` FlashAttn-2 & Direct-FP16 Fused Ops (`67.8K` `85M` / `53.6K` `125M` / `38.7K` `NorMuon`)](desktop-rdna3/05-wave5-wmma64-batched-pe-and-fused-fp16.md)
- [06 — Wave 6: Prefetched WMMA (`78.05 TF/s`), Split-K `dW` & End-to-End Block `AttnRes` (`68.9K` `85M` / `57.7K` `125M` / `39.4K` `NorMuon`)](desktop-rdna3/06-wave6-wmma-prefetch-splitk-and-block-attnres.md)
- [07 — Wave 7: Zero-Cast FP16 Pipeline, Per-Mode WMMA/Split-K & Fused Block `AttnRes` (`77.1K` `85M` / `65.4K` `125M` / `43.4K` `NorMuon`)](desktop-rdna3/07-wave7-zero-cast-pipeline-and-fast-attnres.md)
- [08 — Wave 8: Zero-Spill `OP_CE`, Chunked CSR `OP_EMBED_BWD`, `24`-Way Polar Express & Descriptor Cache (`77.4K` `85M` / `65.5K` `125M` / `52.5K` `NorMuon ga=2`)](desktop-rdna3/08-wave8-ce-embed-normuon-and-descriptor-cache.md)
- [Handoff & Next Steps (Phase C: Mildly Viable Model)](desktop-rdna3/HANDOFF.md)
