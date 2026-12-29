# Dead Ends, Reverted Attempts & Non-Default Experiments

> **Living negative-results log for Shale.**
> Not every optimization hypothesis, kernel refactor, format idea, or training tweak improves end-to-end throughput or quality on constrained 2013 silicon. This file tracks what we tested, **measured**, and either **rejected**, **reverted**, or **kept opt-in rather than default** — including experiments never promoted to an official Wave.
>
> For hardware rules distilled from these measurements, see [`PORTING-PLAYBOOK.md`](PORTING-PLAYBOOK.md).

---

## Summary Matrix

| Experiment / Idea | Area | Measured Outcome | Hardware / Math Root Cause | Disposition |
| :--- | :--- | :--- | :--- | :--- |
| **Intel OpenCL CPU Runtime** | CPU Compute | `1.88 GB/s`, `0.1 GFLOP/s` | Poor OpenCL runtime/vectorization on Ivy Bridge CPU | **Rejected** (native C + `AVX1`/`SSSE3`) |
| **Monolithic Multi-Quant Megakernel** | GT 740M Inference | `707.39 -> 585.73–697.05 tok/s` (`13M`) | Kepler `lws = 1024` caps at `64` regs/thread -> local register spills | **Reverted -> Split** into 3 specialized kernels (`754.44` / `1,056.94`) |
| **GPU Scattered 2-Bit Sparse `W2^T`** | GT 740M FFN | `754 -> 621 tok/s` (`13M`), `287 -> 155` (`110M`) | Coalesced `uint4` `T2+T3` LUT reads beat scattered `ldg_u32` across `160–360` rows | **Reverted on GPU**; kept CPU `int8_t W2^T` (`>= 60%` sparse) |
| **`BITCOS` Bitmap Ternary Packing** | Weight Format | `1.685 bpw` vs `1.600 bpw` `T158` (`+5.3%` larger) | `Shale-13M-3K` has `31.48%` weight zeros; `BITCOS` needs `z > 40%` | **Rejected** before altering `.sil` |
| **SLM `sx` + Reduction in Fused `Q4_0`** | GT 740M Fused | `362.59 -> 244.41 tok/s` (`-32.6%` on `13M`) | Small workgroups paid barrier/reduction tax on every launch | **Reverted** to zero-barrier `ldg_f4` (`350.53 -> 391.48 tok/s`) |
| **Half-LUT Tiles & `T158_TRITS[243]`** | GT 740M / HD 4000 | `5.0%–8.2%` HW BW; `70.85 tok/s` (`110M`) | Integer divs + barriers (Wave 1); constant-cache serialization + `I2F` (Wave 2) | **Replaced** by Split-Byte `T2+T3` SLM LUT (`278.19 tok/s`) |
| **`ld.global.nc` on Dynamic Activations** | GT 740M Megakernel | `max_logit_err = 0.703` divergence | GK208 read-only texture cache is non-coherent with in-kernel global writes | **Fixed / Restricted** strictly to immutable weights (`qs`) |
| **Default `SubLN` (`--subln`) or `Muon` (`--opt muon`)** | GPU Training | `SubLN` `PPL 60.59` vs `48.89` (`400` steps) & `24.05` vs `21.91` (`2K` steps); `Muon` `21.03` vs `21.91` (`1.48x` slower) | Extra RMSNorm gates still lag at `2,000` steps (`+0.0932` ValLoss); `Muon NS5` wins quality (`-0.88` PPL) at `~420` SGEMM tax | **Kept Opt-In** (`AdamW` Pre-Norm default; `--opt muon` wins `2K` quality) |
| **Unaligned Draft + PCIe Logit Copy** | Speculative Decode | `220.58–231.35 tok/s` (`44.0%` accept) | `400`-step `2M-v2` (`PPL 48.89`) mismatch + `80 KB`/step logit PCIe readback | **Replaced** by `Shale-2M-3K` / `2M-6K` + `argmax_batch_sm35` (`322.63`) |
| **Wave 13 `SSSE3 INT8` Port-5 Split (Exp A/A2/B/B2)** | CPU `--fast-int8` | Exp A: `110M` regressed `407.99 -> 392.76 tok/s`; Exp B (`4`-block `bias=63`): `110M 446.71` vs `13M 1138.32` | Port-5 even/odd split added `8` vs `6` uops; `4`-block hurts `13M` small rows, helps `110M` wide rows | **Reverted Exp A** -> **Hybrid (`n_blocks >= 9`)** (`110M 1T 289.98`, `4T 435.38`, `13M 2T 1112.93`) |
| **Wave 13A `QKNorm` / `VRes` / `Softcap` Flags** | `Shale-2M` `1K` QAT | `--softcap 3.3929`, `--vres 3.3956`, `--qknorm 3.4078` vs `base 3.3892` | `--vres`/`--softcap` warm up faster at step `500` (`3.7788`/`3.7965`), slightly trail after `1K` WSD decay at `2M` scale | **Kept Opt-In** (`--qknorm`, `--vres`, `--softcap` flags in `arch_flags`) |
| **Wave 14 3-Way Whole-Silicon Speculative** | `CPU+HD4000+740M` Decode | `175.39` (`2M-6K`) / `154.48 tok/s` (`2M-8K-Muon`) vs 2-way `280.59` / `259.91 tok/s` | Beats HD4000-only (`133.56`), catches `alt=1`, but HD 4000 sync latency & shared DDR3 stall 2-way CPU+740M speed | **Kept Opt-In** (`--backend spec_3way`; 2-way `spec_cpu` & `INT8` remain faster) |
| **Wave 14 Cold-Restart `13M-14K-Muon` Polish** | `13M-12K -> 14K` QAT | `ValLoss 2.2881 / PPL 9.86` (`3,731.4s`) vs `13M-12K 2.2729 / PPL 9.71` | Boosted `BLiMP` (`20/24 -> 22/24`) & `2M-8K-Muon` set record (`2.7156`), but fresh optimizer states @ `3e-4` for `2K` lagged `13M-12K` `ValLoss` | **`13M-12K` Kept Flagship** (`2M-8K-Muon` promoted for `2M`) |
| **Wave 16–17 HD 4000 `KV-FP16` / `KV-INT8`** | HD 4000 Long-Ctx | W16: `ctx=512` burst `86.64 -> 26.33 tok/s`; **W17 Tiled**: **`133.72 tok/s` (`5.08x`)**, `KV-INT8`: `109.60` (`0.70 MB`) vs `FP32` `172.40` | Gen7 OpenCL lowers `vload_half` to scalar ALU, but GQA-shared SLM tiling cut reads `5x`; `KV-INT8` pays scale/`I2F` ALU to hit `3.6x` UMA cut | **Both Opt-In (`--kv fp16\|int8`)** (`fp32` fastest; `int8` smallest) |
| **Wave 23 `--dual-fp16` Dual-GPU Sync** | Dual-GPU Training | `13M`: `1,659` vs `1,693 tok/s`; `25M`: `894` vs `940 tok/s` (`--dual-fp16` vs FP32 sync) | Bit-exact, but FP16 pack/unpack/add kernel dispatch + buffer overhead outweighs halved PCIe transfer on `13M`/`25M` | **Kept Opt-In (`--dual-fp16`)** (FP32 DMA sync stays default) |
| **Wave 24 `--size 85m` On-Device Training** | GT 740M `2 GB` VRAM | `err=-4` (`CL_MEM_OBJECT_ALLOCATION_FAILURE`) even at `B=1, S=256, --grad-ckpt` | `85M` FP32 weights + AdamW states + workspace exceed WDDM `2 GB` Kepler allocation limit; `85M T158` inference runs at `262.87` / `249.93 tok/s` | **`50M` (`d=576, L=14`) Confirmed True `2 GB` Training Ceiling** |

---

## Detailed Postmortems

### 1. Intel OpenCL CPU Runtime vs. Native C + AVX1 ([`01-hardware-profile.md`](01-hardware-profile.md))
- **Hypothesis**: Reuse one OpenCL host path across Intel CPU, Intel HD 4000, and NVIDIA GT 740M.
- **Result**: Microbenchmarking Intel's OpenCL CPU runtime on the Core i5-3337U measured only **`1.88 GB/s`** memory bandwidth and **`0.1 GFLOP/s`** compute.
- **Outcome**: Bypassed immediately in Wave 1 in favor of native Win32 threads + `AVX1` / `F16C` / `SSSE3` C intrinsics (`src/backends/cpu/cpu_avx1.c`).

### 2. Monolithic Multi-Quant Persistent Megakernel ([`12-wave7-2026-research.md`](12-wave7-2026-research.md))
- **Hypothesis**: Combine `T158`, `Q4_0`, and `FP32` paths inside a single `gk208_megakernel` function to simplify host dispatch.
- **Result**: `13M T158` regressed from **`707.39 -> 585.73–697.05 tok/s`**. At `lws = 1024`, NVIDIA Kepler hard-caps register allocation at **`64` registers/thread**, causing the compiler to silently spill live accumulators to off-chip local memory.
- **Outcome**: Reverted the monolithic switch and split into three specialized zero-spill kernels (`gk208_megakernel_t158`, `gk208_megakernel_q4`, `gk208_megakernel_fp32`), cutting barriers `83 -> 52` and hitting `754.44 tok/s` single-step (`1,056.94 tok/s` burst).

### 3. GPU Scattered 2-Bit Sparse `W2^T` (`mega_gemv_w2_sparse_t158`) ([`13-wave8-sparse-w2-and-burst-megakernel.md`](13-wave8-sparse-w2-and-burst-megakernel.md))
- **Hypothesis**: Apply Wave 8's sparsity-gated column-major `W2^T` gather (`79.6%` exact FFN sparsity on `13M-3K`) on both CPU `AVX1` and GT 740M `sm_35`.
- **Result**: On CPU `AVX1` at `>= 60%` sparsity (`na * 5 <= d_ff * 2`), `int8_t W2^T` lifted `13M T158` (`1T: 408.68 -> 458.25`, `2T: 515.39 -> 605.25 tok/s`). On GT 740M, however, `mega_gemv_w2_sparse_t158` (`atomic_inc` + scattered scalar `ldg_u32`) **regressed `13M` `754 -> 621 tok/s` and `110M` `287 -> 155 tok/s`**.
- **Outcome**: Coalesced 128-bit `uint4` sequential `T2+T3` reads across all `1024` threads saturate the 64-bit DDR3 bus far better than scattered column loads over `160–360` rows. Reverted `W2^T` on GT 740M while keeping adaptive `int8_t W2^T` on CPU.

### 4. `BITCOS` Distribution-Adaptive Ternary Packing (`arXiv:2609.16338`) ([`12-wave7-2026-research.md`](12-wave7-2026-research.md))
- **Hypothesis**: Replace `5`-trits/byte `T158` (`1.600 bpw`) with `BITCOS` bitmap + compacted non-zero signs (`2 - z` bpw) to shrink model DRAM traffic.
- **Result**: Auditing all `11,673,600` packed layer weights inside `models/shale_13m_3k_best_t158.sil` measured `3,674,913` zeros (**`31.48%`**). At `z = 0.3148`, `BITCOS` takes **`1.685 bpw`** (`+5.3%` larger than `T158`, since `2 - z < 1.600` requires `z > 40%`).
- **Outcome**: Rejected before changing the `.sil` wire format (`T158` stays denser at small-model training densities).

### 5. Shared-Memory `sx[2048]` + Bias Reduction Inside Fused `Q4_0` ([`06-wave2-optimizations.md`](06-wave2-optimizations.md), [`07-wave3-sparsity-checkpoints-and-profile.md`](07-wave3-sparsity-checkpoints-and-profile.md))
- **Hypothesis**: Stage `x` into shared memory `sx[2048] + sx_bias[64]` inside standalone `gemv_q4_0_sm35` so `T158` and `Q4_0` share one reduction helper.
- **Result**: Standalone `13M Q4_0` Fused dropped **`362.59 -> 244.41 tok/s`** (`-32.6%`) because every small independent `Q4_0` launch paid shared-memory staging and barrier/reduction overhead.
- **Outcome**: Reverted `gemv_q4_0_sm35` in Wave 3 back to zero-barrier branchless `ldg_f4` loads (`350.53` -> `391.48 tok/s`).

### 6. Per-Tile GPU `T158` Half-LUTs (Wave 1) & Constant-Cache `T158_TRITS[243]` (Wave 2) ([`06-wave2-optimizations.md`](06-wave2-optimizations.md), [`11-wave6-t23-gpu-tmac-and-l1-blocking.md`](11-wave6-t23-gpu-tmac-and-l1-blocking.md))
- **Hypothesis**: Decode `5` trits/byte on GPU either with per-tile Half-LUTs (`6` integer divs + `2` barriers per tile) or a `__constant uint T158_TRITS[243]` unpack table + `x_sum` bias folding.
- **Result**: Per-tile Half-LUTs burned up to `50` barriers on `110M` (`61.04 tok/s` GT 740M Fused, `3.08 tok/s` HD 4000). Switching to `T158_TRITS[243]` removed barriers but hit **constant-cache serialization stalls** whenever warp lanes read distinct weight bytes plus slow `uint -> float` (`I2F`) conversions, stalling GT 740M at **`5.0%–8.2%` HW DRAM bandwidth** (`70.85 tok/s` on `110M`).
- **Outcome**: Both paths were superseded in Wave 6 by the zero-multiply Split-Byte **`T2+T3` SLM LUT** (`(b * 228u) >> 11`, jumping `110M` to `278.19 tok/s`).

### 7. Read-Only Texture Cache (`ld.global.nc`) on Dynamic Activations ([`04-wave1-bugfixes-and-baselines.md`](04-wave1-bugfixes-and-baselines.md))
- **Hypothesis**: Use `ld.global.nc` everywhere inside `gk208_megakernel` to maximize cache hit rates.
- **Result**: While standalone Fused kernels passed (`max_logit_err = 0.000002`), the persistent megakernel diverged with **`max_logit_err = 0.703`**. On Kepler GK208, the texture cache is **not coherent** with global stores emitted earlier in the same persistent kernel launch.
- **Outcome**: Restricted `ld.global.nc` strictly to immutable quantized weight arrays (`qs`) and read layer-to-layer activations through standard coherent global loads.

### 8. Making `SubLN` (`--subln`) or `Muon NS5` (`--opt muon`) the Default Training Mode ([`09-wave5-tiled-attention-and-subln.md`](09-wave5-tiled-attention-and-subln.md), [`15-wave10-muon-and-porting-playbook.md`](15-wave10-muon-and-porting-playbook.md), [`18-wave13-ablations-cpu-int8-and-13m-12k.md`](18-wave13-ablations-cpu-int8-and-13m-12k.md))
- **`SubLN` (`--subln`)**: On a short `400`-step `2M` QAT run from random init, `SubLN` converged cleanly (`PPL 259.33 -> 60.59`) but lagged the Pre-Norm baseline (`ValLoss 4.1041 / PPL 60.59` vs `3.8896 / PPL 48.89`) because two additional RMSNorm layers initially damp early gradient flow before `wo` and `w2`. In Wave 13's `2,000`-step crossover follow-up (`seed=1337`), `--subln` narrowed its gap vs `AdamW` from `+0.2083` (`4.0088` vs `3.8005` at step `500`) down to **`+0.0932` (`3.1802 / PPL 24.05` vs `3.0870 / PPL 21.91` at step `2000`)**, hitting `BLiMP = 20/24` vs `17/24`, yet still trailed on held-out `ValLoss`. Kept backwards-compatible and **opt-in** via `--subln`.
- **Hybrid `Muon NS5` (`--opt muon`)**: In Wave 10's `200`-step `2M` QAT A/B test, `Muon NS5` beat `AdamW` on per-step sample efficiency (**`PPL 80.57` vs `81.26`**, `-0.30` lower loss at step `100`), **but** running `5` quintic Newton-Schulz steps issues `15` extra small SGEMMs per 2D matrix (`~420` small GEMMs/step on `2M`), reducing GT 740M training throughput (`7,763 -> 4,929 tok/s`). In Wave 13's full **`2,000`-step crossover run (`seed=1337`)**, `--opt muon` **beat `AdamW` at every evaluation (`500`, `1000`, `1500`, `2000`)**, finishing at **`ValLoss 3.0458 | PPL 21.03 | Top1 39.47%` vs `AdamW 3.0870 | PPL 21.91 | Top1 38.14%`** (`-0.88` PPL) in `466.47s` vs `314.39s` (`1.48x` wall-clock time). Kept **opt-in** via `--opt muon` for maximum sample efficiency when wall-clock time allows.

### 9. Unaligned Draft + PCIe Logit Readback in Speculative Decoding ([`12-wave7-2026-research.md`](12-wave7-2026-research.md), [`16-wave11-aligned-speculative-decoding.md`](16-wave11-aligned-speculative-decoding.md))
- **Result**: Drafting `Shale-13M-3K` (`PPL 15.27`) with `400`-step `SiliconLM-2M-v2` (`PPL 48.89`, `44.0% (51/116)` accept) while downloading `[K+1, vocab]` logits (`80 KB`/step) over PCIe capped `CPU + GT 740M` at `220.58–231.35 tok/s`.
- **Outcome**: Replaced host logit downloads with GPU `argmax_batch_sm35` (`20 B`/step) and trained QAT-aligned `Shale-2M-3K` (`PPL 18.79`), raising acceptance to **`63.3% (57/90)`** and throughput to **`322.63 tok/s`**.

### 10. Wave 13 CPU `SSSE3 INT8` Microkernel Sprint (`Exp A`, `A2`, `B`, `B2` -> Hybrid) ([`18-wave13-ablations-cpu-int8-and-13m-12k.md`](18-wave13-ablations-cpu-int8-and-13m-12k.md))
- **Experiment A (Port-5 even/odd split, `bias=127`)**: Attempted to relieve Ivy Bridge Port-5 `pshufb` saturation by splitting even/odd quads. Result: `13M INT8 1T/2T/4T = 823.02 / 1011.53 / 1166.73 tok/s`, but `Stress-110M INT8 4T` **regressed `407.99 -> 392.76 tok/s`** because the split emitted `8` uops per quad pair instead of `6`. **Reverted.**
- **Experiment A2 (`4`-block `maddubs`, `bias=127`)**: Unrolled `4` row-blocks (`64` rows) sharing each `lut_u8` load. Lifted `13M 2T` to `1222.70 tok/s` and `110M 4T` to `418.21 tok/s`, with `max_logit_err = 0.072734`.
- **Experiment B (`4`-block `bias=63`, `2`-quad `paddb`)**: Halved `_mm_maddubs_epi16` instructions by unsigned-adding two LUT bytes (`[2..250]`, zero overflow) before `maddubs`. Pushed **`Stress-110M INT8 4T` to `446.71 tok/s` (`6.34 GB/s`)** and `--eval --fast-int8` parity (`ValLoss 2.5028` on `13M-6K`), **but** slowed `13M` (`817.26 / 1091.36 / 1138.32`) because `64`-row inner tiles under-fill small `d=160/320` matrices with few row blocks per thread.
- **Experiment B2 (`2`-block `bias=63`, `2`-quad `paddb`)**: Recovered `13M` (`869.48 / 1141.81 / 1216.89`) and `Speculative CPU+GT740M = 288.09 tok/s`, while `110M 4T` dipped slightly to `428.94 tok/s`.
- **Final Outcome (Hybrid `n_blocks >= 9`)**: Selected `bias=63` 2-quad `paddb` gating `4`-block on wide matrices (`cols >= 720` / `n_blocks >= 9`) and `2`-block on smaller layers, achieving **`110M INT8 1T = 289.98 / 4T = 435.38 tok/s`** and **`13M INT8 1T = 876.84 / 2T = 1112.93 tok/s`** (`max_logit_err = 0.104724`, `12/12` `100% EXACT` on `13M-6K`).

### 11. Wave 13A `1,000`-Step `Shale-2M` Architectural Ablations (`--qknorm`, `--vres`, `--softcap`) ([`18-wave13-ablations-cpu-int8-and-13m-12k.md`](18-wave13-ablations-cpu-int8-and-13m-12k.md))
- **Hypothesis**: Adding `QKNorm` (`arXiv:2302.05442`), `Value Residual` (`arXiv:2410.17897`), or Gemma-2 `30.0` `Logit Softcap` (`arXiv:2408.00118`) could improve QAT ternary convergence over Pre-Norm baseline at `1,000` steps (`--seed 1337`, `WSD` schedule).
- **Measured Result (`step 500 -> step 1000`)**:
  - `ab_2m_base`: `ValLoss 3.8005 -> 3.3892` (`PPL 29.64`, `Top1 34.55%`, `BLiMP 18/24`, `Cloze 21/24`)
  - `ab_2m_softcap`: `ValLoss 3.7965 -> 3.3929` (`PPL 29.75`, `Top1 34.60%`, `BLiMP 19/24`, `Cloze 20/24`)
  - `ab_2m_vres`: `ValLoss 3.7788 -> 3.3956` (`PPL 29.83`, `Top1 35.73%`, `BLiMP 15/24`, `Cloze 20/24`)
  - `ab_2m_qknorm`: `ValLoss 3.7970 -> 3.4078` (`PPL 30.20`, `Top1 34.84%`, `BLiMP 16/24`, `Cloze 19/24`)
- **Disposition**: While `--vres` (`3.7788`) and `--softcap` (`3.7965`) improved early step-`500` warmup over baseline (`3.8005`), none beat `ab_2m_base` after WSD cooldown at `2M` scale. Kept **opt-in** in `arch_flags` (`0x3C`) rather than enabled by default.

### 12. Wave 14 `3-Way` Whole-Silicon Speculative & Cold-Restart `13M-14K-Muon` Polish ([`19-wave14-platform-modularity-3way-and-muon-polish.md`](19-wave14-platform-modularity-3way-and-muon-polish.md))
- **3-Way Whole-Silicon Speculative (`CPU INT8 + Intel HD 4000 + GT 740M`, `--backend spec_3way`)**:
  - **Measured Result**: Passed `9/9` `--verify` with **`100% EXACT`** greedy parity (`alt=1` secondary lookahead hit verified live) and reached **`175.39 tok/s`** (`51.5%` accept, `ssd=4/25 alt=1`) with `2M-6K` (`+31.3%` over HD 4000-only `133.56 tok/s`) and **`154.48 tok/s`** (`44.3%`) with `2M-8K-Muon`. However, synchronizing `HD 4000`'s secondary lookahead across shared DDR3 and WDDM locks slows 2-way `CPU INT8 + GT 740M` (`280.59 tok/s` / `259.91 tok/s`). Kept opt-in via `--backend spec_3way`.
- **Cold-Restart `Muon NS5` Polish on `13M-12K` (`Shale-13M-14K-Muon`)**:
  - **Measured Result**: While `2,000` steps of `--opt muon` polished `Shale-2M-6K -> 2M-8K-Muon` to a new `2M` record (**`ValLoss 2.7156 / PPL 15.11`**, `BLiMP 21/24`), cold-restarting `Shale-13M-12K` into `Muon NS5` (`--lr 3e-4 --min-lr 2e-5`, fresh optimizer buffers, `3,731.4s` @ `549 tok/s`) raised `BLiMP` (`20/24 -> 22/24`) yet finished at **`ValLoss 2.2881 / PPL 9.86`** (`2.2876 / 9.85` INT8) vs. `Shale-13M-12K`'s **`2.2729 / PPL 9.71`**. `Shale-13M-12K` therefore stays the flagship `13M` checkpoint.

### 13. Wave 16 Intel HD 4000 `KV-FP16` (`vload_half` / `vstore_half` vs Software FP16) ([`21-wave16-gpu-kv-fp16-prefill-chat-and-25m.md`](21-wave16-gpu-kv-fp16-prefill-chat-and-25m.md))
- **Hypothesis**: Packing the GPU KV cache into IEEE FP16 (`-DSIL_GPU_KV_FP16`) would cut bandwidth and speed up long-context (`ctx = 512`) decode on both GT 740M and Intel HD Graphics 4000.
- **Measured Result (`13M T158`, `--ctx 512`, `pos = 384` Burst)**:
  - **GT 740M (`sm_35` inline PTX `cvt.rn.f16.f32` / `cvt.f32.f16`)**: Halved VRAM (`2.50 -> 1.25 MB`) **and** gained throughput (`311.60 -> 316.65 tok/s`, `max_logit_err = 0.000755`, `12/12 100% EXACT`).
  - **Intel HD 4000 (`OpenCL 1.2` `vload_half` / `vstore_half` vs SW bit-pack)**: Halved UMA memory (`2.50 -> 1.25 MB`, `max_logit_err = 0.000681` vs SW `0.000693`, `12/12 100% EXACT`), **but** throughput dropped **`86.64 tok/s` (`KV-FP32`) -> `26.33 tok/s` (`vload_half`)** — virtually identical to software bit-unpacking (`26.36 tok/s`).
- **Hardware Root Cause**: Unlike Ivy Bridge CPU (`F16C` `vcvtph2ps` / `vcvtps2ph`) and Kepler (`cvt` PTX), the 2013 Gen7 HD 4000 OpenCL compiler lowers `vload_half` / `vstore_half` inside scalar-like megakernel inner loops to scalar ALU integer bit shifts/masks.
- **Wave 17 Follow-Up (`hd4k_rope_attn_tiled`, [`22-wave17-flashdecoding-hd4k-kv-int8-and-cpu-batch-prefill.md`](22-wave17-flashdecoding-hd4k-kv-int8-and-cpu-batch-prefill.md))**: GQA-shared SLM tiling (`t_tile = 16`) cut `vload_half` calls `5x` across the `5:1` query heads and recovered HD 4000 `ctx=512` `KV-FP16` by **`5.08x`** (`26.33 -> 133.72 tok/s`), while native `char` `KV-INT8` hit **`109.60 tok/s`** (`0.70 MB` = `3.6x` UMA cut, `54.15 tok/s` at `ctx=1024`).
- **Disposition**: Both `--kv fp16` (`2.0x` UMA cut, faster on Gen7 once tiled) and `--kv int8` (`3.6x` UMA cut) remain opt-in; `--kv fp32` (`172.40 tok/s` at `ctx=512`) stays default when maximum decode speed on HD 4000 matters.

### 14. Wave 23 `--dual-fp16` Dual-GPU Pack Sync (`kernels/gk208_train.cl`, [`28-wave23-organic-v3-8k-grad-ckpt-and-50m.md`](28-wave23-organic-v3-8k-grad-ckpt-and-50m.md))
- **Hypothesis**: Packing weight and gradient sync buffers to IEEE FP16 (`pack_f32_to_f16`, `unpack_f16_to_f32`, `vec_add_f16`) would cut PCIe synchronization volume `2x` and accelerate Dual-GPU training.
- **Measured Result**: Bit-exact (`--train-check-dual` passed), **but end-to-end training slowed down**: `13M` dropped **`1,693 -> 1,659 tok/s`** and `25M` dropped **`940 -> 894 tok/s`**.
- **Hardware Root Cause**: At `113.8 MB` (`25M`), FP32 host-pinned PCIe sync already took only `~330–360 ms` per step (`~3%` of a `12s` step); launching extra FP16 pack/unpack/add kernels cost more time than halving the sync bytes saved.
- **Disposition**: **Kept Opt-In (`--dual-fp16`)**; FP32 DMA sync remains the default for all dual-GPU runs.

### 15. Wave 16 Mid-Run `--muon-asm --muon-asm-scale 10.0` on `Shale-MoE-1.5B` ([`19-wave16-scaling-and-rag-v2.md`](ports/desktop-rdna3/19-wave16-scaling-and-rag-v2.md))
- **Hypothesis**: Enabling Angle-Scheduled Muon (`--muon-asm --muon-asm-scale 10.0`) when resuming Leg 2 pretraining at step `35,000` would accelerate convergence versus Baseline NorMuon.
- **Baseline vs. Variant** (`val_v7_balanced.txt`, 16 batches, resuming `shale_moe15b_v7_w15_p1.silckpt` at `S=2048`):
  - Start (`35,000`): `val_loss=2.6300 / val_ppl=13.87`
  - Step `35,250`: Baseline NorMuon **`2.5748 / 13.13`** vs. `--muon-asm --muon-asm-scale 10.0` `2.6994 / 14.87` (`+0.125` loss / `+1.74` PPL overshoot; Arm B early-stopped).
  - Arm A finished `36,000` at **`2.5709 / 13.08`**. Logs retained at `F:\shale-data\logs\v7_moe15b_w16_ab_{base,asm}.log`.
- **Why It Failed / Was Dropped**: Weight Frobenius norms `‖W‖_F` have already grown substantially by step `35,000`, causing an uncalibrated `asm_scale=10.0` to overshoot effective update magnitude mid-run.
- **Disposition**: **Kept Opt-In (`--muon-asm`)**; Baseline NorMuon runs Wave 16 Leg 2 (`35K → 55K`). Only revisit ASM from step `0` or with norm-calibrated scaling.

---

## Template for Future Unshipped Experiments (Wave 13+)

```markdown
### <Experiment Title> (Date / Target Model)
- **Hypothesis**: <What we expected to gain>
- **Baseline vs. Variant**: <Exact CLI command, model, held-out PPL / tok/s / kernel profile delta>
- **Why It Failed / Was Dropped**: <Root cause measured on CPU AVX1 / GT 740M / HD 4000>
- **Disposition**: Rejected / Reverted / Kept Opt-In (`--flag`)
```
