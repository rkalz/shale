# Desktop PC (`desktop-rdna3`) Port Handoff & Next Steps

## 1. Current State
- **Branch**: `desktop-rdna3` (pushed to `origin/desktop-rdna3` over SSH, **NOT merged to `main`**).
- **Verified Wave 3.5 Builds**: `build/win/shale.exe` (standalone `-static`, only `KERNEL32.dll` + UCRT; `70 DXIL + 25 SPV`), `build/wsl/shale` (`70 DXIL`), and `build/shale_portable` all compile with `0` warnings (`-Werror`, `dxc -WX`, `glslang`) and pass all checks (`--self-test`, `--train-check`, `--wmma-check`, `--verify`).
- **Peak Wave 3.5 Numbers**:
  - `Vulkan 128x128 uvec4-LDS WMMA` (`4096^2`, Win VRAM): **`67.73 TFLOP/s` (`NT`) / `66.76 TFLOP/s` (`TN`) / `64.75 TFLOP/s` (`NN`)** (`accum=1` verified)
  - `D3D12 float4 SGEMM` (`2048^2`): **`21.62 TFLOP/s` (`TN`)** WSL2 / **`20.63 TFLOP/s` (`TN`)** Win
  - `Shale-85M QAT` (`B=16, S=256`, Win): **`29,653.8 tok/s`** VK-WMMA (`2.83x` Wave 2) / **`14,598.2 tok/s`** D3D12 (`w32` FA)
  - `Shale-125M QAT` (`B=16, S=256`, Win): **`29,148.5 tok/s`** VK-WMMA (`2.50x` Wave 2) / **`27,199.2 tok/s`** (`RelaxQAT+QKNorm/VRes/Softcap`, `6.2507 -> 0.6390`)
  - `Shale-125M QAT` (`B=32, S=256`, Win): **`29,779.1 tok/s` (`~107M tok/hr`)** AdamW / **`21,075.3 tok/s`** Polar Express `NorMuon`
  - `Qwen2.5-0.5B Q4_0` RX Burst: **`1,097.57 tok/s` (`305.16 GB/s`)** Win
  - `TinyLlama-1.1B Q4_0` RX Burst: **`696.14 tok/s` (`405.32 GB/s`, `42.2%` BW)** WSL2
  - `13M T158` RX Burst / UHD 770: **`2,939.25`** / **`704.71 tok/s`** Win
- **Workflow Notes**:
  - SSH works passwordlessly (`ssh rofael@localhost` for WSL2, `git@github.com:rkalz/shale.git` for GitHub).
  - Never run Windows and WSL2 GPU benchmarks concurrently.
  - **Storage preference**: `F:\` is a `5 TB` `WD Elements 2621` USB3 HDD (`4,657.2 GB` free). Stage all large corpus downloads at **`F:\shale-data\`** (`/mnt/f/shale-data/`).

## 2. Quick-Start Commands
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --self-test
.\build\win\shale.exe --train-check
.\build\win\shale.exe --train <corpus> <bpe> <prefix> --size 125m --batch 32 --seq-len 256 --qat --qat-warmup 200 --qknorm --vres --softcap --ckpt-every 500 --eval-every 250
```
```bash
ssh rofael@localhost "cd /mnt/c/Users/aleez/.gemini/antigravity/scratch/shale && bash scripts/desktop/build_desktop.sh && ./build/wsl/shale --self-test && ./build/wsl/shale --train-check"
```

## 3. Next Phase Candidates
1. **Phase C — Mildly Viable Model (`Shale-125M` Organic + SFT)**:
   - Download large organic corpus (`FineWeb-Edu` + `WikiText-103` + human SFT) onto **`F:\shale-data\`**.
   - Train `8K` or `16K` BPE, pretrain `Shale-125M` on Windows `VK-WMMA` at **`~105M–107M tok/hr`** (`--qat --qat-warmup --qknorm --vres --softcap --ckpt-every 500 --eval-every 250`), then run `--sft --init-from`!
2. **Optional Wave 4 — Hardware WMMA FlashAttention-2**:
   - `--profile` shows Attention is now **`47.7%`** (`65.99 ms` / `138.43 ms`) vs all WMMA GEMMs combined at **`31.3%`** (`43.33 ms`). Porting FlashAttention-2 forward/backward to `coopMatMulAdd` targets **`50K–60K+ tok/s`** (`~180–215M tok/hr`) on `Shale-125M`.
   - Additional research targets: **Block `AttnRes`** (`arXiv:2603.15031`) and **`BITCOS`** (`<1.50` bits/weight sparse ternary storage, `arXiv:2609.*`).
