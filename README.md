# Shale

> *Squeezing liquid fuel out of 2013 silicon.*

**Shale** is a zero-dependency C + AVX1 + OpenCL/Kepler PTX language model training and inference engine built from scratch for constrained 2013 laptop hardware:

- **CPU**: Intel Core i5-3337U (Ivy Bridge, 2C/4T, AVX1 + F16C + SSE4.2, no AVX2/FMA3)
- **dGPU**: NVIDIA GeForce GT 740M (Kepler GK208, `sm_35`, 2 SMX / 384 cores, 2 GB 64-bit DDR3, `12.83 GB/s`)
- **iGPU**: Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64 KB SLM, `12.59 GB/s` 4 KB zero-copy)

Despite running on decade-old mobile DDR3 hardware (`12.83 GB/s` GPU bandwidth), Shale hits **`553.58 tok/s`** (`1.81 ms/tok`) on `13M T158` CPU inference, **`391.48 tok/s`** on `13M Q4_0` GT 740M GPU inference, and **`1,625 tok/s`** on-silicon `13M` BitNet QAT training (`211.8 GFLOP/s` Kepler SGEMM, `68.94 ms` tiled Attention).

> For wave-by-wave progression, charts, and historical baselines across Waves 1–5, see [`BENCHMARKS.md`](BENCHMARKS.md).
> For the byte-level `.sil`, `.silckpt`, and `.silbpe` binary specification, see [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md).

## Latest Model Layout & Current Snapshot

```mermaid
flowchart TD
    IN["Byte-Level BPE Token ID (V=4096) -> token_emb [d=160 or 320]"] --> BLK["L x Block (2M: L=4, H=5/1, ff=480 | 13M: L=10, H=10/2, ff=960)"]
    BLK --> ATTN["RMSNorm -> GQA Q/K/V (5:1, hd=32) -> RoPE -> Causal Attn -> Optional SubLN -> Wo + Residual"]
    ATTN --> FFN["RMSNorm -> Gate W1 / Up W3 -> ReLU^2 Sparse Zero-Skip (50-69%) -> Optional SubLN -> W2 + Residual"]
    FFN --> OUT["Final RMSNorm -> Tied lm_head [4096 x d] -> CPU AVX1 | GT 740M Fused & Megakernel | HD 4000"]
```

| Workload / Model | Current Peak Result (Wave 5) |
| :--- | :--- |
| **`13M` BitNet QAT Training (`GT 740M`)** | **`1,625 tok/s`** (`587.15 ms` step kernel sum; `211.3 GFLOP/s` SGEMM; `68.94 ms` Attn) |
| **Toy `--train-check` (`GT 740M`)** | **`10,285 tok/s`** (`loss=0.0984`, `max_err=0.000000` SGEMM & Attention) |
| **`13M T158` CPU AVX1 (`4T` / `2T`)** | **`553.58 tok/s`** (`1.81 ms/tok`) / **`383.93 tok/s`** (`79.6%` FFN sparsity on `13M-3K`) |
| **`13M Q4_0` GT 740M (`Fused` / `2-SMX Megakernel`)** | **`391.48 tok/s`** (`2.55 ms/tok`) / **`380.50 tok/s`** |
| **`13M T158` GT 740M (`Megakernel` / `Fused` / `HD 4000`)** | **`269.36 tok/s`** / **`242.31 tok/s`** / **`77.46 tok/s`** |
| **`13M FP32` (`GT 740M Megakernel` / `HD 4000`)** | **`211.79 tok/s`** (`85.8%` HW BW) / **`84.61 tok/s`** |
| **`Stress-110M` (`GT 740M Q4_0` / `CPU T158 4T`)** | **`178.55 tok/s`** (`55.7%` HW BW) / **`115.96 tok/s`** |
| **Speculative (`CPU+GT740M` / `HD4000+GT740M`)** | **`179.99 tok/s`** / **`91.50 tok/s`** (`100% EXACT` parity) |
| **Latest `13M T158` Quality (`Shale-13M-3K`, `3000` steps)** | **`ValLoss = 2.7256`**, **`PPL = 15.27`**, **`Top-1 = 43.4%`**, **`Top-5 = 68.2%`**, **`Cloze = 23/24 (95.8%)`** |

---

## Highlights & Applied Techniques

- **Split-SoA Quantized Format (`SIL1`)**: 128-byte aligned `FP32`, `Q4_0` (`4.5 bpw`), and BitNet `T158` (`1.60 bpw`, 5 trits/byte = 80 weights/`uint4`).
- **T-MAC LUT-GEMM & Zero-Barrier GPU Ternary**: Eliminates weight-activation multiplies via 256-stride branchless CPU LUTs and `__constant uint T158_TRITS[243]` + shared-memory `x_sum` bias folding on GPU.
- **Persistent 2-SMX Kepler Megakernel**: Dispatches `2048` threads once per token using an L2 atomic global barrier (`global_sync`) and inline `sm_35` PTX (`ld.global.nc.v4.u32`, `shfl.down.b32`, `fma.rn.f32`, `cvt.f32.f16`).
- **PowerInfer / TurboSparse Exact `ReLU^2` Activation Sparsity**: Gate-driven FFN `W3` zero-skipping skips `50%–69%` of `W3` rows with **`100% EXACT` greedy match** (`max_logit_err <= 0.000004`).
- **On-Silicon Kepler Trainer**: `128x128` (`8x8` double-buffered register-tiled) SGEMM (`211.8 GFLOP/s`), zero-shuffle 16-query / coalesced 16-column tiled Attention (`68.94 ms` `13M` fwd+bwd), zero-sync vectorized GPU gradient-norm clipping & `float4` AdamW/ReLU²-GLU, optional BitNet `SubLN` (`--subln`), WSD / Cosine LR schedules, atomic `.silckpt` resume, CPU-AVX1 intermediate validation + CSV logging, and split OpenCL GPU profiling.

---

## Build & Quick Start

Compile cleanly with portable `w64devkit` GCC (`-O3 -march=ivybridge -mavx -mf16c -msse4.2`, zero warnings):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

Common commands:

```powershell
# 1. Verify SGEMM + toy transformer gradients
.\build\shale.exe --train-check

# 2. Verify CPU AVX1, HD 4000, GT 740M Fused, GT 740M Megakernel, & Speculative parity
.\build\shale.exe --verify models\silicon_13m_v2_t158.sil models\silicon_2m_t158.sil

# 3. Benchmark all backends + live ReLU^2 FFN sparsity
.\build\shale.exe --bench models\silicon_13m_v2_fp32.sil models\silicon_2m_t158.sil

# 4. Train / resume with checkpoints, WSD LR, intermediate CPU eval, optional SubLN, & GPU profiling
.\build\shale.exe --train data\corpus.txt models\tokenizer.silbpe models\shale_2m --size 2m --steps 400 --qat --subln --lr-sched wsd --ckpt-every 100 --eval-every 100 --profile

# 5. Evaluate quality (held-out PPL + 24 BLiMP + 24 StoryCloze) or generate text (with top-p + repetition penalty)
.\build\shale.exe --eval models\shale_13m_3k_best_t158.sil models\tokenizer.silbpe data\corpus.txt
.\build\shale.exe --generate models\shale_13m_3k_best_t158.sil models\tokenizer.silbpe --backend cpu --prompt "Once upon a time, there was a little " --tokens 100 --temp 0.7 --top-p 0.9 --rep-pen 1.15
```

*(Optionally run `scripts\tune_silicon.ps1 -Apply` / `-Restore` to toggle High Performance power plan and PCIe ASPM safely and reversibly.)*

---

## Table of Contents

- **Overview & Quick Reference**
  - [Latest Model Layout & Current Snapshot](#latest-model-layout--current-snapshot)
  - [Highlights & Applied Techniques](#highlights--applied-techniques)
  - [Build & Quick Start](#build--quick-start)
- **Standalone Specifications & Logs**
  - [`BENCHMARKS.md`](BENCHMARKS.md) — Historical training, kernel-profile, inference, and quality benchmarks across Waves 1–5
  - [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md) — Binary `.sil`, `.silckpt`, and `.silbpe` file format specification
- **Design & Optimization Docs**
  - [01 — Hardware Profile](docs/01-hardware-profile.md) — Platform characterization & OpenCL + inline PTX rationale
  - [02 — Format & Tokenizer](docs/02-format-and-tokenizer.md) — Split-SoA `.sil` overview (`Q4_0`, `T158`) & 4096-vocab byte-level BPE
  - [03 — Wave-1 Inference](docs/03-wave1-inference.md) — CPU AVX1 T-MAC, GT 740M PTX & Megakernel, HD 4000, & Speculative Decoding
  - [04 — Wave-1 Bugfixes & Baselines](docs/04-wave1-bugfixes-and-baselines.md) — Non-volatile `shfl`, non-coherent `ld.global.nc`, WDDM queues, & baselines
  - [05 — Eval Suite & Wave-1 Results](docs/05-eval-suite-and-wave1-results.md) — Held-out PPL / BLiMP / StoryCloze & scaling math
  - [06 — Wave-2 Optimizations](docs/06-wave2-optimizations.md) — Zero-barrier `T158_TRITS`, parallel CPU LUT, `128x64` SGEMM, & zero-sync clipping
  - [07 — Wave-3 Sparsity, Checkpoints & Profiler](docs/07-wave3-sparsity-checkpoints-and-profile.md) — Exact `ReLU^2` zero-skipping, 4-warp SLM attention, `.silckpt`/WSD, & GPU profiling
  - [08 — Wave-4 SGEMM128 & Fused Sparsity](docs/08-wave4-sgemm128-and-fused-sparsity.md) — Double-buffered `128x128` SGEMM (`211.8 GFLOP/s`), `float4` AdamW, & fused sparse FFN
  - [09 — Wave-5 Tiled Attention & SubLN](docs/09-wave5-tiled-attention-and-subln.md) — Zero-shuffle 16-query & coalesced `dK/dV` Attention (**3.82x** Attention speedup) & BitNet `SubLN`
  - [10 — 3,000-Step `13M` QAT Run](docs/10-13m-3k-epoch-training.md) — Full ~1-epoch `13M` training curve (`PPL=15.27`, `Cloze=23/24`) & generation samples
