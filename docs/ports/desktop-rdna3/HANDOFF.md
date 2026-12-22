# Desktop PC (`desktop-rdna3`) Port Handoff & Next Steps

## 1. Current State
- **Branch**: `desktop-rdna3` (pushed to `origin/desktop-rdna3` over SSH, **NOT merged to `main`**).
- **Verified Wave 2 Builds**: `build/win/shale.exe` (standalone `-static`, only `KERNEL32.dll` + UCRT), `build/wsl/shale`, and `build/shale_portable` all compile with `0` warnings (`-Werror`, `dxc -WX`, `glslang`) and pass all checks (`--self-test`, `--train-check`, `--verify`, `--bench`, `--bench-shapes`, `--sft --init-from`).
- **Peak Wave 2 Numbers**:
  - `Vulkan 128x128 WMMA` (`4096^2`, Win VRAM): **`59.62 TFLOP/s` (`NT`) / `50.46 TFLOP/s` (`NN`)**
  - `D3D12 float4 SGEMM` (`2048^2`, Win): **`19.23 TFLOP/s` (`TN`) / `14.48 TFLOP/s` (`NN`)**
  - `Shale-125M QAT` (`B=16, S=256`, Win): **`11,641.3 tok/s`** (`~42M tok/hr`!)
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
.\build\win\shale.exe --bench-shapes
```
```bash
ssh rofael@localhost "cd /mnt/c/Users/aleez/.gemini/antigravity/scratch/shale && bash scripts/desktop/build_desktop.sh && ./build/wsl/shale --self-test"
```

## 3. Next Phase Candidates
1. **Phase C — Mildly Viable Model (`Shale-125M` Organic + SFT)**:
   - Download large organic corpus (`FineWeb-Edu` + `WikiText-103` + human SFT) onto **`F:\shale-data\`**.
   - Train `8K` or `16K` BPE, pretrain `Shale-125M` (`--size 125m --batch 16 --seq-len 256 --qat --ckpt-every 500 --eval-every 250`) at **`~11.6K tok/s` (`~42M tok/hr`)**, then run `--sft --init-from`!
2. **Optional Wave 3 — WMMA FP16/BF16 Mixed-Precision Trainer (`Windows`)**:
   - Wire the verified **`59.62 TFLOP/s`** Vulkan `128x128` WMMA kernel into forward/backward matmuls for `~3x–5x` faster `125M–360M` training (`~125M–200M tok/hr`).
