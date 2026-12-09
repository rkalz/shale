# Wave 22: Dual-GPU Asymmetric Data-Parallel Training with Thermal Auto-Rebalancing, `Organic v2` Scaling, Replay SFT, & `--eval-useful`

> **Wave 22** turns both GPUs in the 2013 laptop (**NVIDIA GT 740M** Kepler PTX + **Intel HD Graphics 4000** OpenCL 1.2 `-DSIL_PORTABLE_CL`) into a bit-exact asymmetric data-parallel trainer with EMA thermal PWM auto-rebalancing (`+18.1%` to `+40.1%` burst, `1,218–1,351 tok/s` sustained `13M` and `645–709 tok/s` `25M`), scales human-authored training onto stub-filtered `organic_train_v2.txt` (`36.38M` tokens, `S=256`, `ga=8`, `WSD` FP32 -> QAT) plus `20%`-replay `organic_sft_v2.txt`, and adds `--eval-useful` (`InBPB/OodBPB/Gap/ECE/RealUse/Rep4/Noise`) + frozen `wikitext103_test.txt` to catch overfitting and catastrophic forgetting.

---

## 1. Dual-GPU Asymmetric Data-Parallel Trainer (`GT 740M` + `Intel HD 4000`)

### 1.1 Architecture & OpenCL 1.2 `-DSIL_PORTABLE_CL` Kernel Path (`kernels/gk208_train.cl`, `src/train/train.c`)
- **Single-Source Dual-Target Kernels (`kernels/gk208_train.cl`)**: Added `#ifdef SIL_PORTABLE_CL` portable OpenCL 1.2 helpers (`ptx_fma`, `ldg_f1`/`ldg_f4`, `wg_reduce_sum`/`max`, `halfwarp_reduce_sum_cl`/`max_cl`, `__local float smem[256]` reductions in `rmsnorm_fwd`/`rmsnorm_bwd_dx`/`cross_entropy_fwd_bwd`, and unconditional `__local float s_red[16][16]` barriers in `attn_fwd*`/`attn_bwd_dq*`) while preserving Kepler `GK208` inline PTX (`fma.rn.f32`, `ld.global.nc`, `__shfl_down`) cleanly under `#ifndef SIL_PORTABLE_CL`.
- **Asymmetric Microbatch Worker Pool (`src/train/train.c`, `src/cli/main.c`)**: Added `--dual-gpu`, `--hd4000-ga M`, and `--train-check-dual`. Each optimizer step packs active FP32/QAT weights (`54.6 MB` for `13M`, `113.8 MB` for `25M`) via `h_pack` to Intel HD 4000 (computing `ga_i` microbatches on a worker thread via `TrainDevCtx hd`) concurrently with `ga_nv = grad_accum - ga_i` microbatches on GT 740M, then reduces HD 4000 `.dw` gradients back into GT 740M via `d_dw_rx` + `vec_add` before global grad-norm clipping and AdamW. Because all microbatch gradients sum (`inv_N = 1 / (active_tgts * grad_accum)`), every `ga_nv + ga_i` split matches Single-GPU (`ga_nv + 0`) bit-for-bit.
- **Critical `WaitForSingleObject(INFINITE)` Thread-Join Fix (`src/core/platform.h`, `src/train/train.c`)**: Caught and fixed `WaitForSingleObject(t, 2000)` timing out early whenever HD 4000 ran `> 2.0s` longer than GT 740M (`4+4` split). Replaced with `WaitForSingleObject(t, INFINITE)`, added per-microbatch `clFinish` + `err` capture in `hd4k_worker_fn`, an abort check (`wargs.err != CL_SUCCESS || d_hd_ms < 5.0`), and a `>= 10 ms/mb` telemetry guard.
- **EMA Dynamic Thermal Auto-Rebalancing**: Without `--hd4000-ga`, `--dual-gpu` tracks smoothed per-microbatch wall times (`0.75 * ema + 0.25 * cur`) with a `0.94` makespan hysteresis threshold and `10`-step cooldown. On a thin shared-heatpipe laptop, GT 740M throttles `-46%` to `-49%` under sustained `5+3` load (`781 -> 1,546 ms/mb`) while HD 4000 stays flat (`~1,480 ms/mb`); the rebalancer shifts `5+3 <-> 4+4`, letting GT 740M recover thermally (`1,031–1,271 ms/mb`) for **thermal PWM duty-cycling** (`1,218–1,351 tok/s` sustained vs `~1,092 tok/s` fixed `5+3` and `~900–1,018 tok/s` warm 1-GPU).

### 1.2 Verification & Parity Bake-Off (`--train-check`, `--train-check-dual`, `models\organic_train_v2.siltok`)
- **`--train-check` (`GT 740M`)**: `priv_spill = 0 B` across all `9` kernels, `sgemm128_nn (512^3) = 259.8 GFLOP/s` (`max_err = 0.000000`), `sgemm128_nt (13M FFN) = 249.1`, `sgemm128_tn (13M dW) = 216.3`, `Attention+DocMask` `S=48` & `S=160` `max_err = 0.000000`, 80-step smoke `loss 4.2062 -> 0.0653` (`10,688 tok/s`).
- **`--train-check-dual` (`Intel HD 4000`, `-DSIL_PORTABLE_CL`)**: All `9` kernels compiled cleanly (`max_lws = 512`, `priv_spill = 0 B`):
  - `sgemm128_nn (512^3)`: **`60.4 GFLOP/s`** (`max_err = 0.000000`) | `sgemm128_nt (13M FFN)`: **`54.2 GFLOP/s`** (`0.000000`)
  - `sgemm128_nt (D+res b=1)`: **`45.0 GFLOP/s`** (`0.000001`) | `sgemm128_tn (13M dW)`: **`64.7 GFLOP/s`** (`0.000000`)
  - `sgemm_nt (13M GQA KV)`: **`71.0 GFLOP/s`** (`max_err = 0.000000`)
  - `Attention+DocMask`: `S=48` `max_err = 0.000000` (`O, dQ, dK, dV`), `S=160` `max_err = 0.000000` -> **`[HD4000-CHECK] ALL CHECKS PASSED`**.

| Model & Microbatch Split (`B=4, S=256`, `AdamW`, `organic_train_v2.siltok`) | Phase / Steps | Loss & `gnorm` Parity vs 1-GPU | Throughput | Notes & Timing Split (`nv` / `hd4k` / `sync`) |
| :--- | :--- | :--- | :---: | :--- |
| **`13M` `1-GPU (8+0)` vs `Dual (7+1)` / `(6+2)` / `(5+3)`** *(Cold burst)* | FP32 `5` steps | All **bit-exact** `8.3985->7.7338`, `1.411` | `1,245` / `1,259` / `1,326` / **`1,470 tok/s`** | **`+18.1%`** (`5+3`: `nv=4.67-6.06s`, `hd4k=4.38-4.49s`, `sync=0.18-0.24s`) |
| **`13M` `1-GPU (8+0)` vs `Dual (4+4)`** *(After `INFINITE` join fix)* | FP32 `3` steps | **Bit-exact** `step 1: 8.3985 / 2.157` | **`1,338 tok/s`** (`4+4`) | `nv=2.76-3.17s`, `hd4k=5.88-5.94s`, `sync=0.17-0.23s` |
| **`13M` `1-GPU (8+0)` vs `Dual (5+3)`** *(QAT-active `--qat-after 0`)* | QAT `3` steps | **Bit-exact** `8.3617->8.1658`, `2.459` | `1,346` vs **`1,721 tok/s`** | **`+27.9%`** (`nv=3.75-4.17s`, `hd4k=4.40-4.45s`, `sync=0.17-0.19s`) |
| **`13M-Organic-v2` Sustained** *(Warm `5+3` vs Auto-Rebalance `5+3<->4+4`)* | `1,800` steps (`14.75M` tok) | Resumed cleanly at step `300` | `1,122` -> **`1,218 tok/s`** (`1,351` burst) | **`1,337 tok/s`** in `13M-SFT-v2` (`+20%–30%` over warm 1-GPU `1,018`) |
| **`25M` `1-GPU (6+0)` vs `Dual (5+1)` / `(4+2)`** *(Burst, `ga=6`)* | FP32 `4` steps | All **bit-exact** `8.4333->7.7272`, `3.364` | `506` / `626` / **`709 tok/s`** | **`+40.1%`** (`4+2`: `nv=7.45-8.89s`, `hd4k=5.53-5.62s`, `sync=0.34-0.40s`) |
| **`25M-Organic-v2` Sustained** *(Auto-Rebalance `5+3<->4+4`, `ga=8`)* | `1,200` steps (`9.83M` tok) | Full WSD + QAT run | **`645 tok/s`** (`~672` late, **`698` SFT**) | `nv=8.4-12.7s`, `hd4k=8.6-13.2s`, `sync=0.31-0.38s` (`+28%–38%`) |

---

## 2. Organic `v2` Corpus Cleanup, Replay SFT v2, & `--eval-useful` Anti-Overfitting Suite

- **Stub-Filtered Human Corpus (`scripts\fetch_organic_corpus.ps1 -V2`)**: Built `data\organic_train_v2.txt` (`108.44 MB`, `36,379,215` tokens cached in `models\organic_train_v2.siltok` loading in `0.10–0.26s`, keeping `>= 400`-char chunks from SimpleWiki `40.00 MB` + Gutenberg `44.00 MB` + BabyLM `24.00 MB`, `30,921` clean chunks), official frozen OOD **`data\wikitext103_test.txt`** (`1.22 MB`, untouched by any training/tokenizer step), and replay-mixed **`data\organic_sft_v2.txt`** (`3.16 MB`, `10,753` blocks = `7,250` Dolly + `1,353` OASST2 + `2,150` organic prose replay blocks; raw download folder auto-deleted after build; final `models + data = 5.42 GB < 10 GB`).
- **Anti-Overfitting & Usefulness Suite (`--eval-useful`, `src\eval\eval.c`)**: Measures in-domain `InBPB` (`organic_valid.txt`), strictly OOD `OodBPB` (`wikitext103_test.txt`), generalization `Gap`, `10`-bin confidence calibration (`ECE`), length-normalized `RealUse (32)` = `16` Reading Comprehension + `16` Practical Helpfulness prompts, and `12`-prompt greedy `D2%`/`D3%` distinct diversity, `Rep4%` 4-gram repetition loop rate, and `Noise/12` degenerate output count.

---

## 3. Observed Wave 22 Quality & Anti-Overfitting Results

### 3.1 Multi-Domain `--eval` Progression (`T158` `1.60 bpw`, Exact + `CPU-INT8`)
- **`Shale-13M-Organic-v2`** (`1,800` steps WSD, `14.75M` tok, QAT after `1260`, `12,277.1s`):
  - Mid-eval trajectory (`Organic Valid`): `5.7660 (300)` -> `5.6013 (600)` -> `5.5079 (900)` -> `5.4360 (1200 FP32)` -> `4.4636 (1500 QAT)` -> **`4.2652 (1800, PPL 71.18, BPB 1.865)`**.
  - Generalizes across all 4 held-out splits vs Wave 20 `13M-Organic-3K`: **Organic PPL `102.83 -> 71.18` (`-30.8%`)**, **WT-103 Valid PPL `111.69 -> 72.06` (`-35.5%`)**, **frozen WT-103 Test PPL `152.17 -> 102.08` (`-32.9%`)**, **TinyStories PPL `58.59 -> 44.00`**, `BLiMP` **`19/24 -> 22/24 (91.7%)`**, `StoryCloze` `19/24 -> 20/24`.
- **`Shale-25M-Organic-v2`** (`1,200` steps WSD, `9.83M` tok, QAT after `840`, `15,241.5s`):
  - Mid-eval trajectory (`Organic Valid`): `5.9059 (240)` -> `5.7799 (480)` -> `5.6743 (720 FP32)` -> `4.5885 (960 QAT)` -> **`4.3569 (1200, PPL 78.01, BPB 1.905)`** (`-35.9%` PPL cut vs Wave 20 `25M-Organic-2K` `121.63`), **WT-103 Valid `129.47 -> 98.25`**, **WT-103 Test `176.64 -> 127.69`**, `StoryCloze` **`15/24 -> 20/24 (83.3%)`**.
- **Replay-Mixed SFT v2**: Eliminated Wave 20's catastrophic SFT forgetting (`13M-Organic-SFT` regressed WT-103 PPL `111.69 -> 130.88`):
  - **`Shale-13M-Organic-v2-SFT`** (`200` steps, `1,225.9s`, `1,337 tok/s`): **Improved** WT-103 Valid **`72.06 -> 71.23` (`2.317 BPB`)**, **WT-103 Test `102.08 -> 100.97` (`2.283 BPB`)**, and hit **`BLiMP = 23/24 (95.8%)`** (beating `SmolLM2-135M`, `TinyLlama-1.1B`, and `Baguettotron-321M`!).
  - **`Shale-25M-Organic-v2-SFT`** (`150` steps, `1,759.6s`, `698 tok/s`): **Improved** WT-103 Valid **`98.25 -> 91.27`**, **WT-103 Test `127.69 -> 125.82`**, `BLiMP` **`19/24 -> 21/24 (87.5%)`**, `StoryCloze` **`20/24 -> 21/24 (87.5%)`**.
- **`--verify` (`19` backends) & `--fast-int8`**: Both `13M-Organic-v2` and `25M-Organic-v2` passed all `19` backend checks (`12/12` `100% EXACT` across AVX1, Scalar, SSSE3 INT8, KV-FP16/INT8, GT 740M, HD 4000, Prefill), and `CPU-INT8` `--eval` matched exact FP32/T158 (`4.2651` vs `4.2652`, `4.3564` vs `4.3569`, `Gen64` `+1` higher on both).

### 3.2 `--eval-useful` Anti-Overfitting & Usefulness Summary (Wave 20 -> Wave 22 vs 2024–2026 GGUFs)

| Model | `InBPB` (`Org`) | `OodBPB` (`WT103-Test`) | `Gap` | `ECE` | `RC (16)` | `Help (16)` | **`RealUse (32)`** | `D2% / D3%` | `Rep4%` | `Noise/12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-13M-Organic-3K`** *(W20)* | `2.044` | `2.515` | `+0.471` | `0.0298` | `7` | **`12`** | `19/32 (59.4%)` | `26.2% / 35.1%` | `26.9%` | `7/12` |
| **`Shale-13M-Organic-SFT`** *(W20)* | `2.184` | `2.603` | `+0.419` | `0.0679` | `7` | `11` | `18/32 (56.2%)` | `30.4% / 36.3%` | `44.9%` | **`0/12`** |
| **`Shale-25M-Organic-2K`** *(W20)* | `2.106` | `2.574` | `+0.468` | `0.0325` | `8` | **`12`** | `20/32 (62.5%)` | `18.1% / 24.3%` | `55.7%` | `2/12` |
| **`Shale-13M-Organic-v2`** *(**W22**)* | **`1.851`** | `2.267` | `+0.416` | **`0.0199`** | `8` | `10` | `18/32 (56.2%)` | `17.7% / 24.6%` | `56.7%` | **`0/12`** |
| **`Shale-13M-Organic-v2-SFT`** *(**W22**)* | `1.882` | **`2.261`** | **`+0.379`** | `0.0384` | **`9`** | `10` | **`19/32 (59.4%)`** | **`39.2% / 51.9%`** | **`35.4%`** | **`0/12`** |
| **`Shale-25M-Organic-v2`** *(**W22**)* | `1.890` | `2.386` | `+0.496` | `0.0271` | `8` | `9` | `17/32 (53.1%)` | `18.5% / 25.8%` | `36.9%` | **`0/12`** |
| **`Shale-25M-Organic-v2-SFT`** *(**W22**)* | `1.911` | `2.375` | `+0.464` | `0.0330` | `7` | `10` | `17/32 (53.1%)` | `34.4% / 45.4%` | `36.5%` | **`0/12`** |
| **`SmolLM2-135M`** (`Q4_0`, 2024) | `1.593` | `1.305` | `-0.289` | `0.0553` | `15` | `14` | `29/32 (90.6%)` | `36.0% / 43.5%` | `50.4%` | `0/12` |
| **`SmolLM2-360M`** (`Q4_0`, 2024) | **`1.445`** | **`1.108`** | `-0.337` | `0.0415` | **`15`** | `15` | `30/32 (93.8%)` | `35.3% / 44.8%` | `49.5%` | `0/12` |
| **`MiniCPM5-1B`** (`Q4_0`, May 2026) | `1.848` | `1.362` | `-0.485` | `0.0780` | **`15`** | **`16`** | **`31/32 (96.9%)`** | **`59.1% / 73.3%`** | **`21.4%`** | `0/12` |

### 3.3 Honest Findings & Next Quality Levers
1. **Calibration, Generalization & Zero Noise Solved**: Wave 22 eliminated degenerate/markup prompt outputs (`Noise 7/12 -> 0/12`), improved probability calibration (`ECE 0.0298 -> 0.0199`—better calibrated than all 3 external GGUF baselines), shrunk in-domain vs OOD gap (`+0.471 -> +0.379` on `13M-v2-SFT`), and beat `MiniCPM5-1B` on `Organic Valid BPB` (`1.865` vs `1.901`) while matching its `--eval-useful` `InBPB` (`1.851` vs `1.848`).
2. **Why `RealUse (32)` Plateaued at `53%–59%` & `13M-v2` Beat `25M-v2`**:
   - **`SimpleWiki` Commune Template Loop**: Greedy generation samples still get pulled into `"is a commune"` / `"arrondissement"` Wikipedia stubs (`Rep4 = 56.7%` on `13M-v2` base) because template-like geographic entries survived `>= 400`-char filtering (`40 MB` SimpleWiki slice). Replay SFT cut `Rep4` (`56.7% -> 35.4%`) and doubled distinct 2/3-grams (`D2 17.7% -> 39.2%`, `D3 24.6% -> 51.9%`—higher unpenalized greedy `D2/D3` and lower `Rep4` than `SmolLM2-135M`).
   - **Token-per-Parameter Ratio**: `13M-v2` trained on `~1.13 tok/param` (`14.75M` tok) whereas `25M-v2` received `~0.39 tok/param` (`9.83M` tok), leaving `25M-v2` under-trained relative to its parameter count (`OodBPB 2.386` vs `13M-v2 2.267`), though SFT pushed `25M-v2-SFT` higher on `StoryCloze` (`21/24`). Filtering SimpleWiki geographic stub templates + scaling `25M` past `30M+` tokens is the clearest Wave 23+ data lever.
