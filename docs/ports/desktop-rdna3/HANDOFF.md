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

## 3. Ready for Phase C — Mildly Viable Model (`Shale-125M` Organic + SFT)
- Download large organic corpus (`FineWeb-Edu` + `WikiText-103` + human SFT) onto **`F:\shale-data\`**.
- Train `8K` or `16K` BPE (`OP_CE` handles `>4K` via 2-pass online softmax), pretrain `Shale-125M` on Windows `VK-WMMA` at **`~236M tok/hr` (AdamW `B=32`) / `~189M tok/hr` (exact Polar Express `NorMuon` `B=32, ga=2`)** with `RelaxQAT + QKNorm/VRes/Softcap`, and run an organic A/B with `--attnres`!
