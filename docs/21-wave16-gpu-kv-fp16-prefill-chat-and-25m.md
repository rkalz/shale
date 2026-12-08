# Wave 16: GPU `KV-FP16`, `128`-Tok Prefill (`934 tok/s`), Persistent Multi-Turn `--chat`, `Shale-13M-SFT5K`, & `Shale-25M` Validation

> **Goal**: Push 2013 silicon across long-context serving, prompt ingestion, interactive multi-turn chat, disk hygiene, and `25M` model scaling: (1) green 4-job GitHub Actions CI, (2) GPU packed FP16 KV cache (`--kv fp16`) across GT 740M & Intel HD 4000, (3) unified batched & megakernel prompt prefill (`sil_engine_prefill`), (4) persistent multi-turn `--chat` + `5,072`-pair single-/multi-turn QAT SFT (`Shale-13M-SFT5K`), (5) `Shale-25M` (`13.39 MB` T158) training calibration & cross-backend inference validation, and (6) automated model checkpoint pruning (`scripts/prune_models.ps1`, freeing **`2,136.98 MB`**).

---

## 1. Live Cross-Platform GitHub Actions CI (`14ebc85`)

- After enabling `.github/workflows/ci.yml` (`711aa8e`), the Windows MinGW job caught PowerShell (`pwsh`) tokenizing `-msse4.2` as `-msse4` + `.2` (`ld.exe: cannot find .2`).
- Quoting `"-march=ivybridge"` and `"-msse4.2"` inside [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`scripts/github-actions-ci.yml`](../scripts/github-actions-ci.yml) (`14ebc85`) turned all **4 CI workflows green** (run `48152305055`, **`completed success` in `39s`**):
  - `Linux Portable C99` (`gcc`, `clang` — `-std=c99 -Wall -Wextra -Werror`)
  - `Linux x86-64 AVX1` (`gcc`, `clang` — `-Werror`)
  - `Windows MinGW` (`Portable + AVX1 -Werror`)
  - `Mermaid Chart Syntax Lint` (`0` violations)

---

## 2. GPU Packed FP16 KV Cache (`-DSIL_GPU_KV_FP16`, `6b03f20` / `22ca861`)

- Implemented GPU-side `--kv fp16` (`kv_t = ushort`, OpenCL cache keys separated via `build/gk208_infer_kv16.ptx`) in [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl), [`kernels/hd4000_infer.cl`](../kernels/hd4000_infer.cl), and [`src/backends/opencl/gpu_engine.c`](../src/backends/opencl/gpu_engine.c) (mapping GPU `--kv int8` requests cleanly to GPU `KV-FP16`):
  - **NVIDIA GT 740M (`sm_35`)**: Inline Kepler PTX `cvt.rn.f16.f32` / `cvt.f32.f16` executes single-instruction half conversions inside `gk208_megakernel_t158`. At `ctx = 512` (`pos = 384`), burst decode both **halves KV VRAM (`2.50 MB -> 1.25 MB`)** AND speeds up slightly (`311.60 -> 316.65 tok/s`), passing `--verify` at `max_logit_err = 0.000755` (`12/12 100% EXACT`).
  - **Intel HD 4000 (`Gen7`)**: Switched from initial software bit-packing to OpenCL 1.2 core `vload_half` / `vstore_half` (`KV_LOAD_AT` / `KV_STORE_AT`), cutting UMA RAM `2.0x` (`2.50 MB -> 1.25 MB`) with tight accuracy (`max_logit_err = 0.000681`, `12/12 100% EXACT`). **Important hardware trade-off**: 2013 Gen7's OpenCL compiler lowers `vload_half` to scalar ALU unpacking instructions, dropping `ctx=512` burst decode from **`86.64 tok/s` (`KV-FP32`) -> `26.33 tok/s` (`KV-FP16`)** (logged in [`DEAD-ENDS.md`](DEAD-ENDS.md)). Leave `--kv fp32` default on HD 4000 unless UMA capacity matters more than speed.

| Backend (`13M T158`, `ctx = 512`, `pos = 384`) | `KV-FP32` Burst (`2.50 MB`) | `KV-FP16` Burst (`1.25 MB`) | `--verify` Max Error | Trade-Off |
| :--- | :---: | :---: | :---: | :--- |
| **GT 740M (`2-SMX Mega`)** | `311.60 tok/s` | **`316.65 tok/s`** | `0.000755` (`12/12 EXACT`) | **`2.0x` smaller + faster** (native PTX `cvt`) |
| **Intel HD 4000 (`1-WG Mega`)** | **`86.64 tok/s`** | `26.33 tok/s` *(also `26.36` SW)* | `0.000681` (`12/12 EXACT`) | **`2.0x` smaller**, `3.29x` slower (Gen7 scalar lowering) |

---

## 3. Unified Batched & Megakernel Prompt Prefill (`sil_engine_prefill`)

Added unified prompt ingestion `sil_engine_prefill()` across all engines ([`src/backends/backend.c`](../src/backends/backend.c), [`src/backends/cpu/cpu_avx1.c`](../src/backends/cpu/cpu_avx1.c), [`src/backends/cpu/cpu_scalar.c`](../src/backends/cpu/cpu_scalar.c), [`src/backends/opencl/gpu_engine.c`](../src/backends/opencl/gpu_engine.c)):
- **CPU (`cpu_prefill_tokens`)**: L1-resident prompt loop across all `K` tokens with exact `100%` greedy parity (`max_logit_err = 0.000001–0.000002` at `11+1`).
- **GT 740M `Vec-LUT` Batched (`gpu_prefill_tokens`, `K = 8`)**: Reuses `gemm_batch_t158_sm35` LUT construction across `8` prompt tokens in a single launch, **skipping `lm_head`** on intermediate prompt positions and computing `lm_head` only on the final token (`890.39–902.41 tok/s` on `128` tokens).
- **Megakernel Native Prefill (`n_steps < 0` on GT 740M & HD 4000)**: Negative `n_steps` instructs `gk208_megakernel_t158` / `hd4000_megakernel_t158` to loop `0 .. (-n_steps - 1)` consuming prompt tokens directly from `d_ptoks` and skipping intermediate `lm_head` passes.
- **WDDM 2-Second TDR Protection**: Early `256`-token HD 4000 megakernel prefill launches tripped Windows WDDM's 2-second GPU watchdog (`TDR`). Capping chunk sizes to **`16` tokens on HD 4000** and **`64` tokens on GT 740M** with blocking writes + `clFinish` per chunk keeps prefill rock-solid while hitting **`934.05 tok/s` (`137.04 ms`)** on `128` tokens.

| `128`-Tok Prompt Prefill (`13M T158`, `--bench`) | Prefill Speed | Elapsed (`128` tok) | `--verify (11+1)` Parity |
| :--- | :---: | :---: | :--- |
| **GT 740M (`2-SMX Mega Prefill`)** | **`934.05 tok/s`** | **`137.04 ms`** | `0.000003` (`100% EXACT`) |
| **GT 740M (`Vec-LUT Prefill K=8`)** | **`890.39–902.41 tok/s`** | `141.84–143.76 ms` | `0.000003` (`100% EXACT`) |
| **CPU `SSSE3 INT8` (`2T`)** | **`743.09–813.48 tok/s`** | `157.35–172.25 ms` | `0.000002` (`AVX1` exact ref) |
| **Intel HD 4000 (`1-WG Mega Prefill`)** | **`286.93–293.64 tok/s`** | `435.90–446.10 ms` | `0.000004` (`100% EXACT`) |

Zero decode regression on `13M T158`: GT 740M `2-SMX Mega Burst` hit **`1,081.02 tok/s`** and `CPU SSSE3 INT8 2T` hit **`1,191.72 tok/s`**.

```mermaid
xychart-beta
    title "13M T158 128-Token Prompt Prefill Speed Across 2013 Silicon (tok/s)"
    x-axis ["GT 740M Mega", "GT 740M Vec-LUT K8", "CPU INT8 2T", "HD 4000 1-WG"]
    y-axis "Prefill Tokens / Sec" 0 --> 1050
    bar [934.1, 902.4, 813.5, 293.6]
    line [934.1, 902.4, 813.5, 293.6]
```
*Series: **Bar 1 / Line 1** = `128`-token prompt prefill throughput (`tok/s`) using `sil_engine_prefill` (`lm_head` skipped until last token).*

---

## 4. Persistent Multi-Turn `--chat` & `Shale-13M-SFT5K` (`5,072` Pairs)

- **Persistent `--chat` REPL (`run_chat_session()` in [`src/cli/main.c`](../src/cli/main.c))**: Keeps the KV cache alive across user turns (defaulting `--ctx 512`), incrementally calls `sil_engine_prefill()` for each new turn formatted as `"\nUser: <msg>\nAssistant: "` (override with `--no-chat-fmt`), auto-resets gracefully when nearing capacity, and supports `/reset`, `/stats`, and `/quit`.
- **Multi-Turn SFT Prompt Masking**: Updated `load_sft_dataset()` in [`src/cli/main.c`](../src/cli/main.c) to locate the **last** `"Assistant:"` marker in a blank-line-separated block (`strstr` loop), masking every prior user & assistant turn with `tgt = -1` and training strictly on the final turn response + `BPE_EOS_ID`.
- **`5,072`-Pair SFT Corpus ([`scripts/build_sft_dataset.ps1`](../scripts/build_sft_dataset.ps1))**: Built `data/shale_sft_5k.txt` deterministically (`seed=42`, avg `208.8` chars, max `412` chars, fitting cleanly in `S=128`):
  - `372` curated identity/math/Q&A pairs (`93` base pairs × `4`)
  - `1,600` TinyStories story-generation prompts
  - `1,500` story-continuation prompts (`"Continue this story: ..."`)
  - `800` story-ending prompts (`"Write an ending for this story: ..."`)
  - `800` native 2-turn chat dialogues (`User: ... Assistant: ... User: What happened next? Assistant: ...`)
- **Fine-Tuning & Eval (`Shale-13M-SFT5K`, `--init-from models\shale_13m_15k_best_fp32.sil`)**:
  - Trained `600` QAT cosine steps (`lr 1.5e-4 -> 1e-5`, `516.0s` @ **`1,191 tok/s`**).
  - `--verify`: **`17/17` `100% EXACT`** across Scalar, `CPU INT8`, `F16C KV-FP16`, `KV-INT8`, `GT 740M` (`FP32` & `KV-FP16`), `HD 4000` (`FP32` & `KV-FP16`), and all 4 prefill paths.
  - Held-out `--eval`: **`ValLoss = 2.5103 | PPL = 12.31 | Top1 = 47.2% | Top5 = 73.0% | BLiMP = 21/24 (87.5%) | Cloze = 23/24 (95.8%)`** (and identical `ValLoss = 2.5103 | PPL = 12.31` on `CPU-INT8` `--fast-int8`), recovering `+2` BLiMP pairs over `Shale-13M-15K` (`19/24 -> 21/24`) and beating Wave 15's 93-pair PoC (`PPL 15.52 -> 12.31`).

### Live Multi-Turn `--chat` Transcript (`cpu_int8 --kv fp16 --ctx 512 --temp 0.0` vs `mega --kv fp16`)
Unlike the 93-pair Wave 15 PoC (which lost coherence on Turn 2), `Shale-13M-SFT5K` maintains entities across turns in live `KV-FP16`:

- **CPU `SSSE3 INT8` (`--kv fp16 1.25 MB`, `ctx=512`)**:
  - `Turn 2 User:` `Tell me a story about a dog.` -> *"Once upon a time, there was a little dog named Max. Max loved to play with his ball. One day, Max saw a big red ball in the park."* (**`807.89 tok/s`**, `prefill 1,076.35 tok/s`, `pos=83/512`)
  - `Turn 3 User:` `What happened next?` -> *"Max wanted to play with the ball, but he was too small. He asked his friend, a small dog named Max, for help."* (**`586.39 tok/s`**, `pos=126/512`)
- **GT 740M `Mega` (`--kv fp16 1.25 MB`, `ctx=512`)**:
  - `Turn 2 User:` `Tell me a story about a cat.` -> *"Once upon a time, there was a little cat named Tom. Tom was a very happy cat."* (`300.65 tok/s`, `pos=69/512`)
  - `Turn 3 User:` `What happened next?` -> *"Tom liked to play with his ball and run around the house. One day, Tom saw a big red ball in the yard."* (`246.77 tok/s`, `pos=110/512`)
- *(Limitation noted)*: Mixing `4,700` TinyStories pairs against `372` repeated identity/math pairs pulled general `"Who are you?"` prompts toward story style — weighting curated Q&A higher (or separating identity weight) is needed when combining small `13M` models with general stories.

---

## 5. `Shale-25M` Validation & Model Storage Pruner

- **Automated Model Cleanup ([`scripts/prune_models.ps1`](../scripts/prune_models.ps1))**: Compressed `19` historical `T158` models into `models/archive/historical_t158_models.zip` (`82.33 MB`, gitignored) and deleted `91` redundant `.silckpt`/`_fp32`/`_q4` files (`$ProgressPreference = "SilentlyContinue"`), cutting `models/` from **`2,462.01 MB -> 242.71 MB active + 82.33 MB archive`** (**`2,136.98 MB` net freed**).
- **`Shale-25M` (`--size 25m`: `d=448, L=12, H=14/2, hd=32, ff=1280`) GT 740M Calibration**:
  - `100`-step BitNet QAT calibration fit cleanly inside GT 740M `2 GB` VRAM at **`597–616 tok/s`** (`171.4s` = **`~1.71 s/step`**), taking `loss 8.3717 -> 4.5906` (`ValLoss 5.0391 | PPL 154.33 | Top1 21.5% | Cloze 13/24`) and exporting **`13.39 MB`** ternary weights (`119.32 MB` FP32 = **`8.9x`** compression, `5.77 MB/tok` active).
  - Resumable checkpoint preserved locally at `models/shale_25m_cal.silckpt` for multi-thousand-step scaling.
- **`Shale-25M` Inference (`--verify` `17/17` `100% EXACT` & `--bench`)**:

| Backend (`Shale-25M T158`, `13.39 MB`, `5.77 MB/tok`) | Throughput | Latency | Bandwidth / Sparsity | `--verify` |
| :--- | :---: | :---: | :---: | :--- |
| **GT 740M (`2-SMX Mega Burst`)** | **`609.62 tok/s`** | **`1.64 ms/tok`** | `3.69 GB/s` (`28.7%` HW BW) | `100% EXACT` |
| **CPU `SSSE3 INT8` (`4T HT`)** | **`602.98 tok/s`** | `1.66 ms/tok` | `3.65 GB/s` | `12/12 EXACT` (`0.028462`) |
| **CPU `SSSE3 INT8` (`2T Pinned`)** | **`575.44 tok/s`** | `1.74 ms/tok` | `3.48 GB/s` | `12/12 EXACT` |
| **GT 740M (`2-SMX Megakernel`)** | **`478.16 tok/s`** | `2.09 ms/tok` | `2.89 GB/s` (`22.5%` HW BW) | `0.000001` (`EXACT`) |
| **CPU `SSSE3 INT8` (`1T`)** | **`449.13 tok/s`** | `2.23 ms/tok` | `2.72 GB/s` (`54.4%` sparse) | `12/12 EXACT` |
| **CPU `AVX1 Exact` (`4T` / `2T` / `1T`)** | `297.09` / `246.22` / `164.90` | `3.37–6.06 ms/tok` | `1.00–1.80 GB/s` (`54.5%` sparse) | Reference |
| **GT 740M (`Fused sm_35 PTX`)** | **`273.83 tok/s`** | `3.65 ms/tok` | `1.66 GB/s` (`12.9%` HW BW) | `0.000001` (`EXACT`) |
| **Intel HD 4000 (`1-WG Mega Burst`)** | **`209.24 tok/s`** | `4.78 ms/tok` | `1.27 GB/s` (`10.1%` HW BW) | `100% EXACT` |
| **Intel HD 4000 (`1-WG Megakernel`)** | **`143.83 tok/s`** | `6.95 ms/tok` | `0.87 GB/s` (`6.9%` HW BW) | `0.000002` (`EXACT`) |

```mermaid
xychart-beta
    title "Shale-25M (13.39 MB T158) Inference Throughput Across 2013 Silicon (tok/s)"
    x-axis ["740M Burst", "CPU INT8 4T", "CPU INT8 2T", "740M Mega", "CPU AVX1 4T", "HD4K Burst", "HD4K Mega"]
    y-axis "Tokens / Sec" 0 --> 650
    bar [609.6, 603.0, 575.4, 478.2, 297.1, 209.2, 143.8]
    line [609.6, 603.0, 575.4, 478.2, 297.1, 209.2, 143.8]
```
*Series: **Bar 1 / Line 1** = `Shale-25M` (`d=448, L=12`, `13.39 MB`) T158 decode speed (`tok/s`); fits natively inside GT 740M, CPU, and HD 4000 `1-WG` SLM.*
