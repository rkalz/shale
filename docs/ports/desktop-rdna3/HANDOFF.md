# Desktop PC (`desktop-rdna3`) Port Handoff & Next Steps

## 1. Current State
- **Branch**: `desktop-rdna3` (pushed to `origin/desktop-rdna3` over SSH, **NOT merged to `main`**).
- **Verified Wave 8 Builds**: `build/win/shale.exe` (standalone `-static`, only `KERNEL32.dll` + UCRT; `72 DXIL + 45 SPV`), `build/wsl/shale` (`72 DXIL`), and `build/shale_portable` all compile with `0` warnings (`-Werror`, `dxc -WX`, `glslang`) and pass all checks (`--self-test`, `--wmma-check`, `--verify`) including **Phase-C-ready `OP_CE` (`4K` & `8K`), chunked CSR `OP_EMBED_BWD`, `24`-way fused Polar Express `NorMuon`, persistent descriptor cache, and fused Block `AttnRes`**.
- **Peak Wave 8 Numbers**:
  - `Vulkan 128x128 uvec4-LDS WMMA` (`4096^2`, Win VRAM): **`77.68–78.28 TFLOP/s` (`NT`) / `69.60–70.29 TFLOP/s` (`TN`) / `69.03 TFLOP/s` (`NN`)**
  - `Vulkan 64x64 uvec4-LDS WMMA` (`768x768x4096 TN`, Win VRAM): **`36.07 TFLOP/s`**
  - `D3D12 float4 SGEMM` (`2048^2 TN`): **`22.87 TFLOP/s`** Win / **`19.91–21.62 TFLOP/s`** WSL2
  - `Shale-85M QAT` (`B=16, S=256`, Win): **`77,395.9 tok/s` (`~279M tok/hr`, `7.38x` Wave 2)**
  - `Shale-125M QAT` (`B=16, S=256`, Win): **`61,750.2 tok/s` (`~222M tok/hr`, `65.16 ms` step, `cast_act 0.05 ms`, `misc_ops 3.78 ms`)**
  - `Shale-125M QAT` (`B=32, S=256`, Win): **`65,532.3 tok/s` (`~236M tok/hr`)** AdamW / **`44,824.6 tok/s`** (`ga=1`) & **`52,526.3 tok/s` (`~189M tok/hr`)** (`ga=2`) exact `24`-way batched Polar Express `NorMuon` (`6.25 -> 0.90`!)
  - `Shale-125M QAT` (`B=16, S=512`, Win): **`59,534.9 tok/s` (`~214M tok/hr`)**
  - `Block AttnRes` (`--attnres`, `SIL_FLAG_ATTNRES`, `arXiv:2603.15031`): FD **`0.00000`**, fused `ar_fwd+RMS+FP16` **`y_e=0.00000 / inv_e=0.00000 / f16_e=0.00192`**, `1-batch overfit` **`12,403.6 tok/s`** (`+26.8%` vs W7), exported 18L `T158` `--verify` **`0.000000`** (`AVX2`) / **`0.000001`** (`Scalar`/`RX 7900 XTX`) / **`0.000004`** (`UHD 770`)
  - `Qwen2.5-0.5B Q4_0` RX Burst: **`1,097.57 tok/s` (`305.16 GB/s`)** Win
  - `TinyLlama-1.1B Q4_0` RX Burst: **`696.14 tok/s` (`405.32 GB/s`, `42.2%` BW)** WSL2
- **Workflow Notes**:
  - SSH works passwordlessly (`ssh rofael@localhost` for WSL2, `git@github.com:rkalz/shale.git` for GitHub).
  - Never run Windows and WSL2 GPU benchmarks concurrently.
  - **Storage preference**: `F:\` is a `5 TB` `WD Elements 2621` USB3 HDD (`4,657.2 GB` free). Stage all large corpus downloads at **`F:\shale-data\`** (`/mnt/f/shale-data/`).

## 2. Quick-Start Commands
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --self-test
.\build\win\shale.exe --wmma-check
.\build\win\shale.exe --train <corpus> <bpe> <prefix> --size 125m --batch 32 --grad-accum 2 --seq-len 256 --qat --qat-warmup 200 --opt normuon --qknorm --vres --softcap --ckpt-every 500 --eval-every 250 --train-backend vk_wmma
```
```bash
ssh rofael@localhost "cd /mnt/c/Users/aleez/.gemini/antigravity/scratch/shale && bash scripts/desktop/build_desktop.sh && ./build/wsl/shale --self-test && ./build/wsl/shale --train-check"
```

## 3. Phase C Complete — `Shale-125M` Organic v5 (`F:\shale-data\models\`)
- **AMP Loss-Scaling Fix (`vk_wmma_train.cpp`):** Unscaled `ce_scale = 1.0f` / `fa_grad_scale = 1.0f` + FP32 `1/total_valid_toks` unscale before clip/opt eliminates FP16 cross-entropy non-target underflow on `V=8192`.
- **Desktop Monitor (`src/ui/desktop/`):** Live Task Manager & training dashboard (`build/win/shale_monitor.exe`, `http://localhost:8138`), ADL2 RDNA 3 board power sensor `73`, DXGI/PDH GPU+VRAM+Disk, 24-thread P/E CPU grid, loss curve, models list, and log tail.
- **3-Way Pilot (`150` steps, `B=16, ga=2, S=512`):** `NorMuon (0x7)` `4.8338` (`125.69` PPL, `46.6k tok/s`) vs `NorMuon+AttnRes (0x17)` `4.6821` (`108.00` PPL, `36.5k tok/s`) vs `AdamW (0x7)` `5.6557` (`285.92` PPL, `54.0k tok/s`).
- **`Shale-125M-v5-Base` (`6,000` steps = `196.6M` tok, `1h 03m 56s`, `51.4k tok/s`, `47.97 MB` `T158`):** `organic_valid` **`1.376` BPB (`57.10` PPL)**, `WT-103 Test` **`31.52` PPL (`1.480` BPB)**, `BLiMP 22/24`, `Cloze 23/24`, `Gen64 53/64`.
- **`Shale-125M-v5-SFT` (`400` steps, `17,558` pairs, `2m 2s`, `58.6k tok/s`, `47.97 MB` `T158`):** `organic_valid` **`1.408` BPB (`62.64` PPL)**, **`BLiMP 23/24 (95.8%)`**, **`Cloze 23/24 (95.8%)`**, **`Gen64 55/64 (85.9%)`**, **`RealUse 24/32 (75.0%)`**, **`Rep4 8.9%`**, `Noise 0/12`, `100% EXACT` `--verify`, **`1,157.81 tok/s`** `RX Burst` / **`1,155.15 tok/s`** `AVX-VNNI INT8`.
## 4. Wave 9 & Overnight `Shale-125M` v6 Complete (`F:\shale-data\models\`)
- **Wave 9 Optimizations:** 64-bit streaming `bpe.c`, `64x64 Split-K=4` TN WMMA (`31.26 TF/s` `768x768x8192`), zero-spill `OP_ATTNRES_BWD_DX` (`+10.5%`), 2-slot ping-pong submission, async bit-exact `.silckpt` resume (`VKCK`), and RX 7900 XTX Infinity Cache `B=8 ga=12` sweet spot (`41,649.1` `8K` / `39,434.1 tok/s` `16K`).
- **Overnight Pretrain & SFT:** `16K` BPE, `1.51B`-tok corpus (`6.373 GB`), `24,000` steps (`1.18B` unique tok, `8h 34m 39s` @ `38.2k tok/s`, best `val_loss=2.8864 / 17.93 PPL`, final `2.9272 / 18.67 PPL`); SFT `800` steps (`48,400` pairs, `5m 34s` @ `40.7k tok/s`).
- **`SIL_FLAG_FP32_HEAD` Export Fix:** Keeps tied `lm_head` in FP32 (omitted on disk when `tied_embeddings != 0`, shrinking `v6` `t158` `73.34 -> 70.81 MB` and `v5` `t158` `47.97 -> 46.71 MB`).
  - **`Shale-125M-v6-Base` (`70.81 MB`):** `Organic` **`29.29 PPL / 1.056 BPB`** (was `102.77 / 1.449`), `WT-103 Test` **`21.83 PPL / 1.156 BPB`**, **`24/24` BLiMP**, **`24/24` Cloze**, **`59/64` Gen64**, `ECE=0.0317`.
  - **`Shale-125M-v6-SFT` (`70.81 MB`):** `Organic` **`35.87 PPL / 1.119 BPB`**, **`24/24` BLiMP**, **`24/24` Cloze**, **`60/64 (93.8%)` Gen64**, **`28/32 (87.5%)` RealUse**, `Rep4=23.2%` (`13.3%` `--rag`), `Noise=0/12`, **`858.62 tok/s`** `RX Burst` (`63.76 GB/s`), **`100% EXACT`** `--verify` (`Q4_0` `KV-INT8` also fixed to `12/12`!).
  - See [10 — Wave 9 & Overnight v6 Report](10-wave9-and-shale-125m-v6-overnight.md).
## 5. Wave 10 Complete — `FP16` Head, Batched `AttnRes` Prefill, Vulkan `ORPO`, `S=1024` & Web Chat UI
- **`SIL_QUANT_FP16` + `SIL_FLAG_FP16_HEAD`:** Tied FP16 `lm_head` shrinks `v6` `t158` **`70.81 -> 46.81 MB` (`-33.9%`)** with zero quality loss (`v6_base` `29.29 PPL / 1.056 BPB`), boosting `AVX-VNNI INT8` **`+33.0%`** (`529.51 tok/s`), `SSSE3 INT8` **`+32.7%`** (`494.35 tok/s`), `AVX2` **`+23.2%`**, and `RX 7900 XTX Burst` **`892.95` (`906.65` on `v6_orpo`) tok/s**.
- **Batched `B=16` `AttnRes`/`VRes` Prefill:** Enabled on both `d3d12_pc_engine.cpp` and `cpu_avx2.c` (`160`-tok RAG prefill `615.30 -> 792.63 tok/s`, **`+28.8%`**).
- **Vulkan WMMA `--orpo` + `S=1024` Post-Training (`F:\shale-data\models\`):**
  - `shale_125m_v6_sft2` (`S=1024`, `1,000` steps, `29,079` pairs from `sft_v6_rich.txt`, `16m 03s` @ `34.4k tok/s`).
  - `shale_125m_v6_orpo` (`S=1024`, `400` steps, `20,000` UltraFeedback pairs, `lambda=0.15`, `7m 12s` @ `32.7k tok/s`): **`29/32 (90.6%)` RealUse (`16/16` RC, ties `SmolLM2-135M`!)**, **`24/24` BLiMP**, **`24/24` Cloze**, `D3=78.7%`, `Rep4=17.0%`, `Noise=0/12`, `100% EXACT` `--verify`.
- **Interactive Web Chat & RAG UI (`http://localhost:8138`):** `POST /api/chat` via direct `CreateProcessA` pipe (zero shell, zero forbidden PE imports; `469–922 ms` end-to-end).
- See [11 — Wave 10 Report](11-wave10-fp16-head-batched-attnres-orpo-and-web-chat.md).
- **Note:** Windows AC standby sleep is disabled (`powercfg /change standby-timeout-ac 0`). Desktop monitor daemon runs at `http://localhost:8138`.
