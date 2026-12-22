# Desktop PC (`desktop-rdna3`) Port Handoff & Next Steps

## 1. Current State
- **Branch**: `desktop-rdna3` (pushed to `origin/desktop-rdna3` over SSH, **NOT merged to `main`**).
- **Verified Wave 5 Builds**: `build/win/shale.exe` (standalone `-static`, only `KERNEL32.dll` + UCRT; `70 DXIL + 40 SPV`), `build/wsl/shale` (`70 DXIL`), and `build/shale_portable` all compile with `0` warnings (`-Werror`, `dxc -WX`, `glslang`) and pass all checks (`--self-test`, `--train-check`, `--wmma-check`, `--verify`).
- **Peak Wave 5 Numbers**:
  - `Vulkan 128x128 uvec4-LDS WMMA` (`4096^2`, Win VRAM): **`67.69 TFLOP/s` (`TN`) / `67.56 TFLOP/s` (`NT`) / `65.06 TFLOP/s` (`NN`)**
  - `Vulkan 64x64 uvec4-LDS WMMA` (`768x768x4096 TN`, Win VRAM): **`35.92 TFLOP/s`**
  - `D3D12 float4 SGEMM` (`2048^2 TN`): **`22.87 TFLOP/s`** Win / **`18.84–21.62 TFLOP/s`** WSL2
  - `Shale-85M QAT` (`B=16, S=256`, Win): **`67,780.4 tok/s` (`~244M tok/hr`, `6.46x` Wave 2)**
  - `Shale-125M QAT` (`B=16, S=256`, Win): **`53,632.5 tok/s` (`~193M tok/hr`, `4.61x` Wave 2)** / **`51,359.8 tok/s`** (`RelaxQAT+QKNorm/VRes/Softcap`, `6.25 -> 0.67`)
  - `Shale-125M QAT` (`B=32, S=256`, Win): **`52,873.3 tok/s`** AdamW / **`38,700.6 tok/s` (`~139M tok/hr`)** exact 12-way batched Polar Express `NorMuon` (`opt: 5.63 ms`, `6.24 -> 0.97` in 10 steps!)
  - `Shale-125M QAT` (`B=16, S=512`, Win): **`49,770.1 tok/s` (`~179M tok/hr`)**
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
.\build\win\shale.exe --train <corpus> <bpe> <prefix> --size 125m --batch 32 --seq-len 256 --qat --qat-warmup 200 --opt normuon --qknorm --vres --softcap --ckpt-every 500 --eval-every 250 --train-backend vk_wmma
```
```bash
ssh rofael@localhost "cd /mnt/c/Users/aleez/.gemini/antigravity/scratch/shale && bash scripts/desktop/build_desktop.sh && ./build/wsl/shale --self-test && ./build/wsl/shale --train-check"
```

## 3. Next Phase Candidates
1. **Phase C — Mildly Viable Model (`Shale-125M` Organic + SFT)**:
   - Download large organic corpus (`FineWeb-Edu` + `WikiText-103` + human SFT) onto **`F:\shale-data\`**.
   - Train `8K` or `16K` BPE, pretrain `Shale-125M` on Windows `VK-WMMA` at **`~193M tok/hr` (AdamW) / `~139M tok/hr` (exact Polar Express `NorMuon`)** with `RelaxQAT + QKNorm/VRes/Softcap`, then run `--sft --init-from`!
2. **Optional Wave 6 Micro-Wins**:
   - All WMMA GEMMs are now **`57.0%`** of the `75.07 ms` `Shale-125M` step (`42.82 ms`). Tune `p_wmma64` routing (`wmma_bwd_dx` was `10.56 ms` vs `9.30 ms` in W4), explore double-buffered `128×128` WMMA / split-K `dW`, and evaluate **Block `AttnRes`** (`arXiv:2603.15031`) and **`BITCOS`** (`arXiv:2609.*`).
