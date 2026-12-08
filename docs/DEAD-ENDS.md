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
| **Default `SubLN` (`--subln`) or `Muon` (`--opt muon`)** | GPU Training | `SubLN` `PPL 60.59` vs `48.89` (`400` steps); `Muon` `4,929` vs `7,763 tok/s` | Extra RMSNorm gates slow short runs; `Muon NS5` launches `~420` small SGEMMs/step | **Kept Opt-In** (`AdamW` Pre-Norm remains default) |
| **Unaligned Draft + PCIe Logit Copy** | Speculative Decode | `220.58–231.35 tok/s` (`44.0%` accept) | `400`-step `2M-v2` (`PPL 48.89`) mismatch + `80 KB`/step logit PCIe readback | **Replaced** by `Shale-2M-3K` (`63.3%`) + `argmax_batch_sm35` (`322.63`) |

---

## Detailed Postmortems

### 1. Intel OpenCL CPU Runtime vs. Native C + AVX1 ([`01-hardware-profile.md`](01-hardware-profile.md))
- **Hypothesis**: Reuse one OpenCL host path across Intel CPU, Intel HD 4000, and NVIDIA GT 740M.
- **Result**: Microbenchmarking Intel's OpenCL CPU runtime on the Core i5-3337U measured only **`1.88 GB/s`** memory bandwidth and **`0.1 GFLOP/s`** compute.
- **Outcome**: Bypassed immediately in Wave 1 in favor of native Win32 threads + `AVX1` / `F16C` / `SSSE3` C intrinsics (`src/cpu_avx1.c`).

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

### 8. Making `SubLN` (`--subln`) or `Muon NS5` (`--opt muon`) the Default Training Mode ([`09-wave5-tiled-attention-and-subln.md`](09-wave5-tiled-attention-and-subln.md), [`15-wave10-muon-and-porting-playbook.md`](15-wave10-muon-and-porting-playbook.md))
- **`SubLN` (`--subln`)**: On a short `400`-step `2M` QAT run from random init, `SubLN` converged cleanly (`PPL 259.33 -> 60.59`) but lagged the Pre-Norm baseline (`ValLoss 4.1041 / PPL 60.59` vs `3.8896 / PPL 48.89`) because two additional RMSNorm layers initially damp early gradient flow before `wo` and `w2`. Kept backwards-compatible and **opt-in** via `--subln`.
- **Hybrid `Muon NS5` (`--opt muon`)**: In a controlled `200`-step `2M` QAT A/B test, `Muon NS5` beat `AdamW` on per-step sample efficiency (**`PPL 80.57` vs `81.26`**, `-0.30` lower loss at step `100`), **but** running `5` quintic Newton-Schulz steps issues `15` extra small SGEMMs per 2D matrix (`~420` small GEMMs/step on `2M`), reducing GT 740M training throughput from **`7,763 -> 4,929 tok/s` (`-36.5%`)**. Kept **opt-in** via `--opt muon`.

### 9. Unaligned Draft + PCIe Logit Readback in Speculative Decoding ([`12-wave7-2026-research.md`](12-wave7-2026-research.md), [`16-wave11-aligned-speculative-decoding.md`](16-wave11-aligned-speculative-decoding.md))
- **Result**: Drafting `Shale-13M-3K` (`PPL 15.27`) with `400`-step `SiliconLM-2M-v2` (`PPL 48.89`, `44.0% (51/116)` accept) while downloading `[K+1, vocab]` logits (`80 KB`/step) over PCIe capped `CPU + GT 740M` at `220.58–231.35 tok/s`.
- **Outcome**: Replaced host logit downloads with GPU `argmax_batch_sm35` (`20 B`/step) and trained QAT-aligned `Shale-2M-3K` (`PPL 18.79`), raising acceptance to **`63.3% (57/90)`** and throughput to **`322.63 tok/s`**.

---

## Template for Future Unshipped Experiments (Wave 13+)

```markdown
### <Experiment Title> (Date / Target Model)
- **Hypothesis**: <What we expected to gain>
- **Baseline vs. Variant**: <Exact CLI command, model, held-out PPL / tok/s / kernel profile delta>
- **Why It Failed / Was Dropped**: <Root cause measured on CPU AVX1 / GT 740M / HD 4000>
- **Disposition**: Rejected / Reverted / Kept Opt-In (`--flag`)
```
