# Wave 21: Fast Kepler (`GK208`) On-Silicon Trainer, Document-Masked Attention & Binary Token Cache

> **Wave 21** turns Shale's GT 740M OpenCL trainer into a throughput-tuned pretraining engine for Wave 22's multi-hour scaled organic run: vectorized `LDS.128`/`STS.128`/`STG.128` `sgemm128`/`sgemm` kernels with zero register spill (`257.2 GFLOP/s` at `512^3`), zero-copy residual `D` fusion (eliminating `20` `clEnqueueCopyBuffer` calls/step), `dw_beta=0` first-microbatch elimination, split `S<=128` (`15 KB` SLM, `3` WGs/SMX) vs `S<=256` (`23 KB` SLM) `<|endoftext|>` document-boundary masked attention, `--grad-accum K`, `--qat-after N`, `--batch`, `--seq-len`, `--tok-cache`, and an honest `--profile` wall-clock timer fix.

---

## 1. Engineering Changes Implemented

### 1.1 Vectorized `LDS.128` / `STS.128` / `STG.128` Kepler SGEMM & Zero-Copy Residual `D` (`kernels/gk208_train.cl`)
- **Explicit `float4` Shared-Memory Alignment**: Declared `__local float4 As[BK][33], Bs[BK][17]` (`sgemm_*`) and `__local float4 As[2][8][33], Bs[2][8][33]` (`sgemm128_*`), avoiding OpenCL `__local float*` -> `__local float4*` upcast misalignment faults (`CL_INVALID_COMMAND_QUEUE` on NVIDIA Kepler), then cast down to `(__local float*)` only for scalar/transposed stores.
- **`ld.global.nc.v4.f32` Loads & `vstore4` Epilogue**: Contiguous `4x4` sub-blocks per thread (`sgemm_store_4x4`) with vectorized `ldg_f4` loads (falling back cleanly to scalar `ldg_f1` when tail/stride is not 4-aligned), `k+1` SLM preload in `sgemm128_{nn,nt,tn}`, and **zero private register spills** (`priv_spill = 0 B` across all 6 SGEMM kernels).
- **Zero-Copy `D` Pointer Fusion**: Added separate `__global const float* D` and `__global float* C` arguments (`C = beta * D + A_op * B_op`), eliminating all `20` per-microbatch `clEnqueueCopyBuffer` calls (`wo` + `w2` residuals across `10`–`12` layers).
- **First-Microbatch `dw_beta = 0.0f` (`src/train/train.c`)**: Since `adamw_step*` and `muon_nesterov_prep` already zero `.dw` at the end of every step, microbatch `ga == 0` passes `beta = 0.0f` to all `8` weight-gradient `SGEMM_TN` calls (`p_emb.dw`, `w2.dw`, `w1.dw`, `w3.dw`, `wo.dw`, `wq.dw`, `wk.dw`, `wv.dw`), skipping `~52 MB` (`13M`) to `~100 MB` (`25M`) of redundant DDR3 reads per step.

### 1.2 Split `S<=128` / `S<=256` Document-Boundary Masked Attention (`<|endoftext|>`)
- **Root Cause Fixed During Profiling**: A naive shared `S<=256` kernel (`s_p[16][257]` + `s_doc[256]`) expanded SLM from `14.25 KB` (`3` WGs / 48 KB SMX) to `23.25 KB` (`2` WGs/SMX — cutting occupancy by `33%` and adding `+23.4%` (`13M`) / `+30.2%` (`25M`) attention time even at `S=128`).
- **Two-Tier Dispatch**:
  - `attn_fwd` & `attn_bwd_dq`: Dedicated `head_dim <= 32 && S <= 128` fast path (`__local int s_doc[128]`, **`15,108 B`** SLM -> retains `3` WGs/SMX).
  - `attn_fwd_s256` & `attn_bwd_dq_s256`: Dedicated `head_dim <= 32 && S <= 256` fast path plus general fallback (`S > 256` / `head_dim > 32`).
  - `attn_bwd_dkv`: Zero document-masking overhead (`doc_ids` arg removed cleanly) because `attn_fwd` and `attn_bwd_dq` already write exact `0.0f` to cross-document entries in `P_probs` and `dS_buf`.
- **Host Sequence Builder (`src/train/train.c`)**: Tracks monotonically incrementing `doc_ids` across `<|endoftext|>` tokens (`opts->eot_id`) and masks target token prediction to `-1` at document boundaries.

### 1.3 Trainer CLI Options, `.siltok` Binary Cache, and `--profile` Timer Fix (`src/cli/main.c`, `src/train/train.c`)
- **New CLI Flags**: `--grad-accum K`, `--qat-after N`, `--batch N`, `--seq-len N`, `--tok-cache <file.siltok>`, plus `--max-train-mb 0` uncapped streaming for large Wave 22 corpora.
- **Atomic `.siltok` Cache (`"SLTK"` v1)**: Stores `[header: magic, version, vocab_size, eot_id, n_tokens]` + `int32_t[]` tokens via `.tmp` write + atomic rename, auto-invalidating on vocab/EoT mismatch.
- **`--profile` Wall-Clock Bug Fix (`src/train/train.c`)**: Moved `g_ocl.clFinish(ocl.queue)` *before* `double p0 = t_now()` around `prof_finish_and_print()`. Previously `prof_finish_and_print` blocked on Step 2 inside the `overhead_sec` timer, subtracting Step 2's GPU runtime from `train_elapsed` (`~1.25x` inflation on `5`-step runs and `~1.5x` on `3`-step runs). All Wave 21 `tok/s` below reflect unskewed wall-clock time.

---

## 2. Verification Gate (`build\shale.exe --train-check` & `--self-test`)

- **Native & Portable Builds**: `scripts\build.ps1` and ISO C99 `-Wall -Wextra -Werror -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD` compiled with **0 warnings**.
- **Self-Tests**: Both `build\shale_portable.exe --self-test` and `build\shale.exe --self-test` printed `ALL CHECKS PASSED`.
- **Kernel Occupancy & Spill (`[TRAIN-WG]`)**: `priv_spill = 0 B` across all `6` SGEMMs (`sgemm_*` `12,816 B` local, `sgemm128_*` `16,912 B` local) and all `3` primary attention kernels (`attn_fwd` `15,108 B`, `attn_bwd_dq` `15,108 B`, `attn_bwd_dkv` `6,404 B`).
- **Kernel Precision & GFLOP/s (`--train-check`)**:
  - `sgemm128_nn (512^3)`: **`257.2 GFLOP/s`** (`+21.4%` vs Wave 20 `211.9 GFLOP/s`, `max_err = 0.000000`)
  - `sgemm128_nt (13M FFN, 1024x960x320)`: **`248.5 GFLOP/s`** (`max_err = 0.000000`)
  - `sgemm128_nt (D+res b=1, 1024x320x960)`: **`222.3 GFLOP/s`** (`max_err = 0.000001`)
  - `sgemm128_tn (13M dW, 960x320x1024)`: **`209.5 GFLOP/s`** (`max_err = 0.000000`)
  - `sgemm_nt (13M GQA KV, 1024x64x320)`: **`126.3 GFLOP/s`** (`max_err = 0.000000`)
  - `Attention+DocMask (B=2,S=48,H=6/2,D=32)` (`S<=128` path): **`max_err O=0.000000 dQ=0.000000 dK=0.000000 dV=0.000000`**
  - `Attention+DocMask (B=1,S=160,H=4/2,D=32)` (`S<=256` path): **`max_err O=0.000000 dQ=0.000000 dK=0.000000 dV=0.000000`**
  - `Muon NS5`: `max_err_wide = 0.000000`, `max_err_tall = 0.000000`
  - `Arch Ops (QKNorm, VRes, Softcap)`: `max_err <= 0.000004`
  - Toy Overfit (`B=2, S=16, d=80, L=2`, `80` steps): `loss 4.2062 -> 0.0653` (`7,030 tok/s | 0.4s`)

---

## 3. End-to-End GT 740M Training & Caching Benchmarks (`data\organic_valid.txt`, `1,340,416` Tokens)

### 3.1 Binary Token Cache (`--tok-cache`)
- **Cold BPE encode + write `.siltok`**: `0.32s` (`1,340,416` tokens).
- **Warm binary load (`--tok-cache`)**: **`0.004s–0.007s`** (**`45x–80x` faster startup**, critical once scaling to tens of millions of organic tokens).

### 3.2 `GT 740M` Kernel Breakdown & Throughput (`--profile`, QAT)

| Configuration (`data\organic_valid.txt`) | Honest Wall `tok/s` | Step-2 `kernel_sum` | `SGEMM` Total | `Attention` Total | `Opt + QAT` Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`13M` `AdamW` `ga=1` `B=8, S=128`** *(Wave 20 profile)* | *(timer-skewed `1,175`)* | `594.69 ms` | `426.88 ms` (`71.8%`) | `69.64 ms` (`11.7%`) | `46.91 ms` (`7.9%`) |
| **`13M` `AdamW` `ga=1` `B=8, S=128`** *(Wave 21, `5` steps)* | **`1,276 tok/s`** (`4.0s`) | **`561.51 ms` (`-5.6%`)** | **`397.13 ms` (`-7.0%`)** | **`66.24 ms` (`-4.9%`, w/ DocMask)** | `46.92 ms` (`8.3%`) |
| **`13M` `AdamW` `ga=8` `B=8, S=128`** *(Wave 21, `3` steps)* | **`1,246 tok/s`** (`19.7s`) | `6,042.53 ms` | `4,785.27 ms` (`79.2%`) | `784.93 ms` (`13.0%`) | **`48.45 ms` (`0.8%`)** |
| **`13M` `AdamW` `ga=8 --qat-after 10`** *(FP32 phase, `3` steps)* | `1,093 tok/s` (`22.5s`) | `7,258.06 ms` | `5,829.80 ms` (`80.3%`) | `954.61 ms` (`13.2%`) | `38.98 ms` (`0.5%`) |
| **`13M` `Muon` `ga=1` `B=8, S=128`** *(Wave 21, `5` steps)* | `566 tok/s` (`9.1s`) | `1,783.95 ms` | `528.76 ms` (`29.6%`) | `86.07 ms` (`4.8%`) | `1,116.96 ms` (`62.6%`) |
| **`13M` `Muon` `ga=8` `B=8, S=128`** *(Wave 21, `3` steps)* | **`954 tok/s` (`1.69x`)** | `8,116.51 ms` | `5,576.92 ms` (`68.7%`) | `911.42 ms` (`11.2%`) | **`1,195.84 ms` (`14.7%`)** |
| **`25M` `AdamW` `ga=1` `B=8, S=128`** *(Wave 20 profile)* | *(timer-skewed `681`)* | `1,590.38 ms` | `1,243.08 ms` (`78.2%`) | `166.10 ms` (`10.4%`) | `~100 ms` |
| **`25M` `AdamW` `ga=1` `B=8, S=128`** *(Wave 21, `5` steps)* | **`600 tok/s`** (`8.5s`) | **`1,511.47 ms` (`-5.0%`)** | **`1,169.69 ms` (`-5.9%`)** | **`159.51 ms` (`-4.0%`, w/ DocMask)** | `100.34 ms` (`6.6%`) |
| **`25M` `AdamW` `ga=8` `B=8, S=128`** *(Wave 21, `3` steps)* | `549 tok/s` (`44.8s`) | `13,970.58 ms` | `11,592.96 ms` (`83.0%`) | `1,600.44 ms` (`11.5%`) | **`103.39 ms` (`0.8%`)** |
| **`25M` `Muon` `ga=8` `B=8, S=128`** *(Wave 21, `3` steps)* | `451 tok/s` (`54.5s`) | `19,309.17 ms` | `13,576.59 ms` (`70.3%`) | `1,869.02 ms` (`9.7%`) | **`3,169.92 ms` (`16.4%`)** |
| **`25M` `AdamW` `S=256, B=4, ga=4`** *(2 GB VRAM verified)* | **`531 tok/s`** (`23.2s`) | `7,072.47 ms` | `5,116.21 ms` (`72.3%`) | `1,521.02 ms` (`21.5%`) | `102.88 ms` (`1.5%`) |
| **`25M` `Muon` `S=256, B=4, ga=4`** *(2 GB VRAM verified)* | `354 tok/s` (`34.7s`) | `11,558.26 ms` | `6,218.62 ms` (`53.8%`) | `1,835.97 ms` (`15.9%`) | `3,162.70 ms` (`27.4%`) |

*Note on sustained runs: Under continuous back-to-back laptop GPU saturation, the 2013 GT 740M dynamically scales boost clocks down by ~`10%–15%` thermally; `grad_accum=8` keeps optimizer + STE quantization amortized to `<1%` (AdamW) / `14.6%–16.3%` (Muon, **`1.69x`** throughput uplift on `13M`), and `25M S=256 B=4 ga=4` runs comfortably inside 2 GB VRAM.*

```mermaid
xychart-beta
    title "Wave 1 -> Wave 21 On-Silicon Training Speed & Muon Amortization (tok/s)"
    x-axis ["13M W1", "13M AdamW", "13M GA8", "13M Muon1", "13M Muon8", "25M AdamW", "25M S256"]
    y-axis "Tokens / Sec" 0 --> 1400
    bar [542, 1276, 1246, 566, 954, 600, 531]
```
*Bars show honest wall-clock `GT 740M` QAT training throughput across Wave 1 baseline (`542 tok/s`) and Wave 21 vectorized `LDS.128`/`STG.128` + `grad-accum` configurations (`tok/s`).*
