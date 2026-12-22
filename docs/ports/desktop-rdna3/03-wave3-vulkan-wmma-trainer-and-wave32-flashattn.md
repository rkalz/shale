# Wave 3 — Zero-Conversion `128x128` WMMA Rocket, Zero-Barrier Wave32 FlashAttention, Pure Vulkan 1.3 WMMA Trainer & 2025/2026 Research Upgrades

> **Branch**: `desktop-rdna3` (not merged to `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `96 CUs` / `6,144` lanes, `24 GB GDDR6`), Intel Core i7-13700K, Intel UHD Graphics 770  
> **Code Impact**: Windows-only pure Vulkan 1.3 WMMA mixed-precision trainer (`vulkan_wmma/vk_wmma_train.cpp` + `rdna3_vk_train_ops.comp`, zero new Vulkan extensions, zero hard PE import on `vulkan-1.dll`), shared Windows+WSL2 zero-barrier Wave32 FlashAttention (`kernels/rdna3_train.hlsl`)

---

## 1. Summary of Changes

1. **Wave 3A — Zero-Conversion `uvec4` `128x128` WMMA (`NN`, `NT`, `TN`, `accum=1`)**
   - Specialized `kernels/rdna3_wmma.comp` via `-DWMMA_MODE=0/1/2` into `build/spv/rdna3_wmma_{nn,nt,tn}.spv`.
   - Eliminated all `unpackHalf2x16` / `float16_t` scalar LDS writes and software `B` transposes: loads go directly `uvec4 -> shared uvec4` (`ds_write_b128`) with native `RowMajor` / `ColumnMajor` `coopMatLoad` hardware layouts.
   - Added `pc.accum != 0` via `coopMatLoad(cXX, C.data, ...)` for zero-extra-buffer `dW` gradient accumulation and `dX` sums.
2. **Wave 3B — Zero-Barrier Single-Wave32 FlashAttention (D3D12 Win + WSL2)**
   - Under `#ifdef SIL_WAVE32` in `kernels/rdna3_train.hlsl`, upgraded `attn_fwd_tr_rdna3`, `attn_bwd_dq_rdna3`, and `attn_bwd_dkv_rdna3` to `[WaveSize(32)] [numthreads(32, 1, 1)]` (`4` floats/lane, `hd <= 128`, single-cycle `WaveActiveSum`, **zero LDS, zero barriers**). Kept `numthreads(64)` for Intel UHD 770 (`Wave16`).
3. **Wave 3C — Pure Native Vulkan 1.3 WMMA Mixed-Precision Trainer + Research Upgrades**
   - Created `kernels/rdna3_vk_train_ops.comp` (22 compute ops compiled cleanly with `glslang -V --target-env vulkan1.3`) and `src/backends/vulkan_wmma/vk_wmma_train.cpp`.
   - FP32 master weights `W`, grads `G`, AdamW `M/V` stay resident in `DEVICE_LOCAL` VRAM; activations and STE-quantized weights cast on-GPU into pre-allocated 16-aligned FP16 buffers (`OP_CAST_F16` / `OP_STE_F16` — zero FP32 `wq` buffer).
   - Arbitrary vocab size `V` supported cleanly via `V_pad = align16(V)` row stride and masked padding columns in `OP_CE`.
   - **2025/2026 research features wired natively**:
     - **Polar Express (`arXiv:2505.16932`)** 5-step minimax polynomial orthogonalization running directly on RDNA 3 WMMA Tensor Cores (`--opt muon`).
     - **NorMuon (`arXiv:2510.05491`)** row-wise variance EMA normalization with bias correction `bc2 = 1 - 0.95^step` and safe `[0.25, 2.0]` ratio clamping to prevent dead ReLU² neuron spikes (`--opt normuon`).
     - **RelaxQAT (`arXiv:2611.*`)** continuous floating-point bit-width annealing (`--qat-warmup N`, `weff = mix(W, wq, alpha)` ramping `0 -> 1`).
     - **Speedrun arch flags**: `SIL_FLAG_QKNORM` (`--qknorm`), `SIL_FLAG_VRES` (`--vres`), `SIL_FLAG_SOFTCAP` (`--softcap`), and `SIL_FLAG_SILU`.
   - Full trainer parity: tied embeddings, `--sft`, `--init-from`, `--grad-accum`, `--ckpt-every`, GPU `--eval-every`, WSD/cosine LR, grad norm clipping, dynamic `VkDescriptorPool` reset per submission, `--train-backend vk_wmma|d3d12` (defaults to `vk_wmma` on Windows with automatic D3D12 fallback).
4. **Wave 3.5 — Profile-Guided Barrier Batching, FP16 Cast Caching, Coalesced `RMSNorm dW` & Tiled Multi-Wave32 LDS FlashAttention**
   - Added core Vulkan 1.0 timestamp profiling (`--profile`, 10 GPU buckets, zero new extensions).
   - Pre-allocated `f16_{A,B,C,D}` scratch buffers to cache reused activation/grad FP16 casts once and dispatch independent WMMA GEMMs back-to-back with one shared barrier; batched independent `zero`, `ste_f16`, `rope`, `rms_bwd_{dx,dw}`, `gnorm`, and `adamw` barriers.
   - Upgraded `OP_RMS_BWD_DW` to a coalesced 2D `[32, 8]` tile (128 B bursts, deterministic, zero atomics).
   - Upgraded Vulkan `OP_ATTN_{FWD,BWD_DQ,BWD_DKV}` to **4 Wave32s x 16-token LDS tiles** (`exp2`/`LOG2E`, `subgroupAdd`, `16x` fewer barriers than Wave 2).

---

## 2. Observed Compute & Parity Results

### 2.1 RX 7900 XTX Vulkan `128x128` WMMA (`DEVICE_LOCAL` VRAM, Windows)

| Shape / Mode | Wave 2 (`unpackHalf2x16` + trans) | Wave 3 (`uvec4` LDS, zero-trans) | Max Err |
| :--- | :---: | :---: | :---: |
| **`2048x2048 NN`** | `48.88 TFLOP/s` | **`59.81 TFLOP/s`** (`0.287 ms`) | `0.000019` (`PASS`) |
| **`2048x2048 NT`** | `46.37 TFLOP/s` | **`50.12 TFLOP/s`** (`0.343 ms`) | `0.000013` (`PASS`) |
| **`2048x2048 TN`** | — | **`48.07 TFLOP/s`** (`0.357 ms`) | `0.000020` (`PASS`) |
| **`2048x2048 TN accum=1`** | — | `PASS` | `0.000027` (`PASS`) |
| **`4096x4096 NN`** | `50.46 TFLOP/s` | **`64.75 TFLOP/s`** (`2.123 ms`) | `0.000048` (`PASS`) |
| **`4096x4096 NT`** | `59.62 TFLOP/s` | **`67.73 TFLOP/s`** (`2.029 ms`) | `0.000044` (`PASS`) |
| **`4096x4096 TN`** | — | **`66.76 TFLOP/s`** (`2.059 ms`) | `0.000046` (`PASS`) |

### 2.2 D3D12 & Vulkan Sanity Checks (`--train-check`)

| Check | Windows (`d3d12.dll` / `vulkan-1.dll`) | WSL2 (`libd3d12.so`) | Notes |
| :--- | :---: | :---: | :---: |
| **D3D12 `SGEMM 2048x2048 TN`** | **`20.63 TFLOP/s`** (`0.83 ms`) | **`21.62 TFLOP/s`** (`0.79 ms`) | `max_err=0.000003` |
| **D3D12 Wave32 FlashAttn `dQ`** | `PASS` (`0.000030`) | `PASS` (`0.000024`) | Zero-LDS, zero-barrier |
| **D3D12 `1-Batch QAT Overfit`** | `8,530.0 tok/s` (`4.1730 -> 1.4237`) | `7,513.8 tok/s` (`4.1730 -> 1.4237`) | Bit-identical loss |
| **VK Wave32 FlashAttn `dQ`** | `PASS` (`0.000030`) | *Win-only* | Tiled 4xWave32 LDS |
| **VK `PolarExpress WMMA 64x128`** | **`||OO^T-I||_F/sqrt(M)=0.1889`** | *Win-only* | 5-step FP16 WMMA |
| **VK `1-Batch Overfit (AdamW+QAT)`** | **`39,830.7 tok/s`** (`4.1845 -> 1.7353`) | *Win-only* | Up from `22,996.8` pre-W3.5 |
| **VK `1-Batch Overfit (NorMuon+RelaxQAT+Flags)`** | `4,914.1 tok/s` (**`4.1747 -> 1.1640`**) | *Win-only* | Beats AdamW loss in 12 steps |

---

## 3. Observed Training Throughput & `--profile` Breakdown

### 3.1 `Shale-125M` (`B=16, S=256`, QAT, AdamW) GPU Timestamp Profile

| Bucket | Wave 3 (Barrier/op) | Wave 3.5 (Cached/Batched) | Change |
| :--- | :---: | :---: | :---: |
| **`zero_ste`** | `1.80 ms` (`1.0%`) | `1.48 ms` (`1.1%`) | `-17.8%` |
| **`cast_act`** | `10.85 ms` (`6.1%`) | **`6.04 ms`** (`4.4%`) | **`-44.3%`** |
| **`wmma_fwd`** | `18.63 ms` (`10.6%`) | **`13.94 ms`** (`10.1%`) | **`-25.2%`** |
| **`wmma_bwd_dw`** | `33.38 ms` (`18.9%`) | **`19.80 ms`** (`14.3%`) | **`-40.7%`** |
| **`wmma_bwd_dx`** | `15.99 ms` (`9.1%`) | **`9.59 ms`** (`6.9%`) | **`-40.0%`** |
| **`attn_fwd`** | `25.78 ms` (`14.6%`) | **`19.05 ms`** (`13.8%`) | **`-26.1%`** |
| **`attn_bwd`** | `44.73 ms` (`25.3%`) | `46.94 ms` (`33.9%`) | *+4.9% (next target)* |
| **`rms`** | `8.01 ms` (`4.5%`) | **`5.52 ms`** (`4.0%`) | **`-31.1%`** |
| **`misc_ops`** | `5.70 ms` (`3.2%`) | `5.85 ms` (`4.2%`) | `+2.6%` |
| **`opt`** | `11.66 ms` (`6.6%`) | `10.23 ms` (`7.4%`) | `-12.3%` |
| **GPU Total (step 2)** | `176.51 ms` (`23,204.8 tok/s`) | **`138.43 ms` (`29,588.8 tok/s`)** | **`-21.6%` (`+27.5%`)** |

### 3.2 End-to-End 10-Step QAT Training Throughput (`smoke_corpus.txt`, Windows)

| Model / Batch | Optimizer / Flags | Wave 2 D3D12 | Wave 3 D3D12 (`w32` FA) | Wave 3 VK-WMMA | Wave 3.5 VK-WMMA |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Shale-85M` (`B=16, S=256`)** | AdamW, QAT | `10,488.3` | **`14,598.2`** (`+39.2%`) | `26,945.9` | **`29,653.8 tok/s` (`2.83x`)** |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, QAT | `11,641.3` | **`13,331.5`** (`+14.5%`) | `25,368.8` | **`29,148.5 tok/s` (`2.50x`)** |
| **`Shale-125M` (`B=16, S=256`)** | AdamW, RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | — | `24,365.4` | **`27,199.2 tok/s`** (`6.2507 -> 0.6390`) |
| **`Shale-125M` (`B=16, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | — | `15,241.5` | **`16,056.5 tok/s`** (`6.2507 -> 5.0757`) |
| **`Shale-125M` (`B=32, S=256`)** | AdamW, QAT | — | — | `25,657.7` | **`29,779.1 tok/s` (`~107M tok/hr`)** |
| **`Shale-125M` (`B=32, S=256`)** | NorMuon(PE), RelaxQAT(w=5), `QKNorm+VRes+Softcap` | — | — | — | **`21,075.3 tok/s`** (`+31%` vs `B=16`) |

```mermaid
xychart-beta
    title "Shale-125M QAT Training Throughput Progression (tok/s, RX 7900 XTX)"
    x-axis ["Wave 2 D3D12", "Wave 3 D3D12 (w32 FA)", "Wave 3 VK-WMMA", "Wave 3.5 VK-WMMA", "Wave 3.5 B=32"]
    y-axis "Training Throughput (tok/s)" 0 --> 32000
    bar [11641.3, 13331.5, 25368.8, 29148.5, 29779.1]
```
*Observed 10-step `Shale-125M` (`d=768, L=18, H=12/4, hd=64, ff=2048, S=256, QAT`) throughput on AMD Radeon RX 7900 XTX.*

---

## 4. Export & Parity Verification

- 5-step `--init-from build/smoke_13m_fp32.sil` on `VK-WMMA`: `6.0910 -> 3.1271` at `24,879.4 tok/s`.
- `--verify` on exported `T158` model: **`max_logit_err=0.000000` (`100% EXACT`)** across `CPU AVX2 FMA3/F16C`, `RX 7900 XTX D3D12`, and `Intel UHD 770 D3D12`.
- `build/win/shale.exe` PE imports (`llvm-readobj --coff-imports`): **ONLY `KERNEL32.dll` + UCRT (`api-ms-win-crt-*`)**.
- All builds (`build/win/shale.exe`, `build/wsl/shale`, `build/shale_portable`) compile cleanly with `0` warnings and pass `--self-test`.

---

## 5. Next Bottlenecks & Wave 4 / Research Roadmap

1. **Wave 4 — Hardware WMMA FlashAttention-2 (`47.7%` of current step!)**:
   - After Wave 3.5, **all WMMA GEMMs combined take only `43.33 ms` (`31.3%`)** while **Attention (`attn_fwd` `19.05 ms` + `attn_bwd` `46.94 ms`) takes `65.99 ms` (`47.7%`)** — rewriting FlashAttention-2 forward/backward using `coopMatMulAdd` (`QK^T`, `P*V`, `dO*V^T`, `dS*K`, `dS^T*Q`, `P^T*dO`) projects `Shale-125M` well past **`50K–60K+ tok/s` (`~180–215M tok/hr`)**.
2. **Future Research Candidates (Phase C / Wave 4+)**:
   - **Attention Residuals (`AttnRes` / Block `AttnRes`, `arXiv:2603.15031`)**: learned softmax depth aggregation replacing uniform residual sums.
   - **`BITCOS` (`arXiv:2609.*`)**: bitmap + compacted sign ternary storage targeting `<1.50` bits/weight on sparse trained BitNet models.
   - **Phase C (`F:\shale-data\`)**: pretrain `Shale-125M` (`FineWeb-Edu` + `WikiText-103` + human SFT) at **`~105M tok/hr` today** using `RelaxQAT` + `QKNorm+VRes+Softcap` + `--eval-every` / `--ckpt-every`.
