# Desktop PC (`desktop-rdna3`) Port Handoff & Next Steps

## 1. Current State
- **Branch**: `desktop-rdna3` (pushed to `origin/desktop-rdna3` over SSH, **NOT merged to `main`**).
- **Verified Wave 4 Builds**: `build/win/shale.exe` (standalone `-static`, only `KERNEL32.dll` + UCRT; `70 DXIL + 35 SPV`), `build/wsl/shale` (`70 DXIL`), and `build/shale_portable` all compile with `0` warnings (`-Werror`, `dxc -WX`, `glslang`) and pass all checks (`--self-test`, `--train-check`, `--wmma-check`, `--verify`).
- **Peak Wave 4 Numbers**:
  - `Vulkan 128x128 uvec4-LDS WMMA` (`4096^2`, Win VRAM): **`67.73 TFLOP/s` (`NT`) / `66.76 TFLOP/s` (`TN`) / `64.75 TFLOP/s` (`NN`)**
  - `D3D12 float4 SGEMM` (`2048^2 TN`): **`22.87 TFLOP/s`** Win / **`21.62 TFLOP/s`** WSL2
  - `Shale-85M QAT` (`B=16, S=256`, Win): **`53,614.2 tok/s` (`~193M tok/hr`, `5.11x` Wave 2)**
  - `Shale-125M QAT` (`B=16, S=256`, Win): **`39,357.1 tok/s` (`~142M tok/hr`, `3.38x` Wave 2)** / **`36,211.5 tok/s`** (`RelaxQAT+QKNorm/VRes/Softcap`, `6.25 -> 0.67`)
  - `Shale-125M QAT` (`B=32, S=256`, Win): **`39,140.4 tok/s`** AdamW / **`24,008.7 tok/s`** exact Polar Express `NorMuon` (`6.24 -> 0.96` in 10 steps!)
  - `Shale-125M QAT` (`B=16, S=512`, Win): **`32,549.8 tok/s` (`~117M tok/hr`)**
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
.\build\win\shale.exe --train-check
.\build\win\shale.exe --train <corpus> <bpe> <prefix> --size 125m --batch 32 --seq-len 256 --qat --qat-warmup 200 --opt normuon --qknorm --vres --softcap --ckpt-every 500 --eval-every 250
```
```bash
ssh rofael@localhost "cd /mnt/c/Users/aleez/.gemini/antigravity/scratch/shale && bash scripts/desktop/build_desktop.sh && ./build/wsl/shale --self-test && ./build/wsl/shale --train-check"
```

## 3. Next Phase Candidates
1. **Phase C — Mildly Viable Model (`Shale-125M` Organic + SFT)**:
   - Download large organic corpus (`FineWeb-Edu` + `WikiText-103` + human SFT) onto **`F:\shale-data\`**.
   - Train `8K` or `16K` BPE, pretrain `Shale-125M` on Windows `VK-WMMA` at **`~142M tok/hr` (AdamW) / `~86M tok/hr` (exact Polar Express `NorMuon`)** with `RelaxQAT + QKNorm/VRes/Softcap`, then run `--sft --init-from`!
2. **Optional Wave 5 Micro-Wins**:
   - Deterministic 2-stage `OP_GNORM` reduction (eliminates `for (;;)` CAS contention -> drops `opt` from `9.11 ms` back to `< 3 ms`).
   - `BR=64, BC=32` WMMA FlashAttention-2 (`attn_bwd` is `25.45 ms` / `105.83 ms`, `24.0%`).
   - **Block `AttnRes`** (`arXiv:2603.15031`) and **`BITCOS`** (`arXiv:2609.*`).
