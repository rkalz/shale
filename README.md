# Shale

> *Squeezing liquid fuel out of 2013 silicon.*

**Shale** is a zero-dependency C + AVX1 + OpenCL/Kepler PTX language model training and inference engine built from scratch for constrained 2013 laptop hardware:

- **CPU**: Intel Core i5-3337U (Ivy Bridge, 2C/4T, AVX1 + F16C + SSE4.2, no AVX2/FMA3)
- **dGPU**: NVIDIA GeForce GT 740M (Kepler GK208, `sm_35`, 2 SMX / 384 cores, 2 GB 64-bit DDR3, `12.83 GB/s`)
- **iGPU**: Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64 KB SLM, `12.59 GB/s` 4 KB zero-copy)

Despite running on decade-old mobile DDR3 hardware (`12.83 GB/s` GPU bandwidth), Shale hits **`1,224.86 tok/s`** (`0.82 ms/tok`, `2T`) on `13M T158` `CPU SSSE3 INT8` (`--fast-int8`, **`1,216.89`** `4T` peak), **`1,060.42 tok/s`** (`0.94 ms/tok`) on `13M T158` GT 740M `Mega Burst`, **`447.87 tok/s`** on `110M T158` `CPU SSSE3 INT8`, **`322.63 tok/s`** heterogeneous speculative decoding (`63.3%` accept), **`1,625 tok/s`** on-silicon `13M` BitNet QAT training (`211.8 GFLOP/s` Kepler SGEMM, `68.94 ms` tiled Attention), **`PPL = 9.71`** (**`9.70` CPU INT8**) on **`Shale-13M-12K`**, and **`PPL = 15.11`** on **`Shale-2M-8K-Muon`** — now built atop a **platform-modular `src/` tree** (`src/core/`, `src/backends/`, `src/runtime/`, `src/train/`, `src/eval/`, `src/cli/`) with a zero-intrinsic **ISO C99 portable engine (`PORTABLE=1`)** and **0%** native slowdown.

> New to the repo? Start with [`AGENTS.md`](AGENTS.md) for reading order and contributor guidelines.
> For model layers and tensor shapes see [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md), for wave-by-wave hardware speed & kernel profiling across Waves 1–14 see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md), and for held-out perplexity, BLiMP, and StoryCloze quality results see [`MODEL-QUALITY.md`](MODEL-QUALITY.md).
> For the byte-level `.sil`, `.silckpt`, and `.silbpe` binary specification, see [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md), for cross-architecture porting notes see [`docs/PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md), for rejected/reverted experiments see [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md), and for papers, vendor docs & public write-ups see [`docs/REFERENCES.md`](docs/REFERENCES.md).

## Latest Model Layout & Current Snapshot

```mermaid
flowchart TD
    IN["Byte-Level BPE Token ID (V=4096) -> token_emb [d=160 or 320]"] --> BLK["L x Block (2M: L=4, H=5/1, ff=480 | 13M: L=10, H=10/2, ff=960)"]
    BLK --> ATTN["RMSNorm -> GQA Q/K/V (5:1, hd=32) -> RoPE -> Causal Attn -> Optional SubLN -> Wo + Residual"]
    ATTN --> FFN["RMSNorm -> Gate W1 / Up W3 -> ReLU^2 Sparse Zero-Skip (50-69%) -> Optional SubLN -> W2 + Residual"]
    FFN --> OUT["Final RMSNorm -> Tied lm_head [4096 x d] -> CPU AVX1 | GT 740M Fused & Megakernel | HD 4000"]
```

| Workload / Model | Current Peak Result (Waves 13–14) |
| :--- | :--- |
| **`13M` BitNet QAT Training (`GT 740M`)** | **`1,625 tok/s`** (`587.15 ms` step kernel sum; `211.3 GFLOP/s` SGEMM; `68.94 ms` Attn; `1,228 tok/s` `12K` run) |
| **Toy `--train-check` (`GT 740M`)** | **`10,865 tok/s`** (`loss=0.0984`, `max_err=0.000000` SGEMM/Attn/Muon NS5, `<=0.000004` QKNorm/VRes/Softcap) |
| **`13M T158` CPU `SSSE3` INT8 (`2T` / `4T` / `1T`)** | **`1,224.86 tok/s`** (`0.82 ms`) / **`1,216.89 tok/s`** *(12K `1,184.81`)* / **`899.40 tok/s`** (`--fast-int8`, **`13M-12K PPL=9.70`**) |
| **`13M T158` GT 740M (`Mega Burst` / `1-Step` / `Fused` / `HD 4000`)** | **`1,060.42 tok/s`** (`0.94 ms/tok`) / **`754.44 tok/s`** / **`405.75 tok/s`** / **`120.84 tok/s`** *(Wave 13)* |
| **`13M T158` CPU AVX1 Exact (`4T` / `2T` / `1T`)** | **`717.43 tok/s`** / **`622.78 tok/s`** / **`473.26 tok/s`** *(Wave 13)* (`78.1%–79.6%` FFN sparsity, gated `W2^T`) |
| **`13M Q4_0` GT 740M (`Mega Burst` / `1-Step` / `Fused`)** | **`509.20 tok/s`** (`1.96 ms/tok`) / **`453.94 tok/s`** / **`391.48 tok/s`** |
| **`13M FP32` (`GT 740M Megakernel` / `HD 4000`)** | **`211.79 tok/s`** (`85.8%` HW BW) / **`84.61 tok/s`** |
| **`Stress-110M` (`CPU INT8 4T` / `2T` / `740M T158 Burst` / `740M Q4_0`)** | **`447.87 tok/s`** *(Wave 14 `4T`)* / **`401.94 tok/s`** *(Hybrid `2T`)* / **`352.25 tok/s`** / **`185.90 tok/s`** |
| **Speculative (`CPU+GT740M` / `3-Way` / `HD4000+GT740M`)** | **`322.63 tok/s`** (`63.3%` accept on `13M-3K`) / **`175.39`** (`3-Way`) / **`146.39`** (`280.59` / `175.39` / `133.56` on `13M-12K`) |
| **Latest Quality (`Shale-13M-12K` / `Shale-2M-8K-Muon`)** | **`13M-12K`: `PPL = 9.71` (`INT8 9.70`), `Cloze = 23/24`** (`13M-14K-Muon`: `BLiMP 22/24`, `PPL 9.86`) \| **`2M-8K-Muon`: `PPL = 15.11`, `BLiMP = 21/24`, `Cloze = 23/24`** |

---

## Highlights & Applied Techniques

- **Split-SoA Quantized Format (`SIL1`)**: 128-byte aligned `FP32`, `Q4_0` (`4.5 bpw`), and BitNet `T158` (`1.60 bpw`, 5 trits/byte = 80 weights/`uint4`).
- **T-MAC LUT-GEMM & `T2+T3` Split-Byte GPU Ternary**: Eliminates weight-activation multiplies via `16 KB` L1d-blocked `256`-stride CPU LUTs and a shared-memory `9 + 27` float Split-Byte SLM LUT (`(b * 228u) >> 11` base-9 split) on GT 740M & HD 4000 (`0` FMAs, `0` constant-cache stalls, `0` divisions).
- **Specialized 2-SMX Kepler Megakernels & `Vec-LUT` / `SSD`**: Quant-specialized zero-spill persistent megakernels (`gk208_megakernel_{t158,q4,fp32}`) with dual-SMX single-read `RMSNorm -> SLM LUT`, 50/50 row balance + parallel `Wk || Wv`, and zero-global-barrier `RoPE -> SLM Attention`, paired with `Vec-LUT` batched verification and async `SSD` CPU+GT740M overlap.
- **PowerInfer / TurboSparse Exact `ReLU^2` Activation Sparsity**: Gate-driven FFN `W3` zero-skipping skips `50%–69%` of `W3` rows with **`100% EXACT` greedy match** (`max_logit_err <= 0.000004`).
- **Platform-Modular `src/` Tree + Portable C99 Engine (`PORTABLE=1`)**: Cleanly separated [`src/core/`](src/core/) (`platform.h`, `silicon_format.c`, `bpe.c`), [`src/backends/`](src/backends/) (`backend.c`, `cpu_scalar.c`, `cpu_avx1.c`, `gpu_engine.c`), [`src/runtime/`](src/runtime/), [`src/eval/`](src/eval/), [`src/train/`](src/train/), and [`src/cli/`](src/cli/) — plus `-std=c99 -Werror` portable fallback (`100% EXACT`) alongside zero-slowdown native intrinsics (`--backends`, `--backend scalar`, `--backend spec_3way`).
- **On-Silicon Kepler Trainer**: `128x128` (`8x8` double-buffered register-tiled) SGEMM (`211.8 GFLOP/s`), zero-shuffle 16-query / coalesced 16-column tiled Attention (`68.94 ms` `13M` fwd+bwd), zero-sync vectorized GPU gradient-norm clipping & `float4` AdamW/ReLU²-GLU, optional BitNet `SubLN` (`--subln`), WSD / Cosine LR schedules, atomic `.silckpt` resume, CPU-AVX1 intermediate validation + CSV logging, and split OpenCL GPU profiling.

---

## Build & Quick Start

Compile cleanly with portable `w64devkit` GCC (`-O3 -march=ivybridge -mavx -mf16c -msse4.2`, zero warnings), or build the zero-SIMD/zero-OpenCL **portable ISO C99** binary via [`Makefile`](Makefile):

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
# Portable C99 reference build (POSIX/cross-arch, zero intrinsics):
# make PORTABLE=1
```

Common commands:

```powershell
# 0. List compiled backends (native or portable)
.\build\shale.exe --backends

# 1. Verify SGEMM + toy transformer gradients
.\build\shale.exe --train-check

# 2. Verify CPU AVX1, Portable C99 Scalar, INT8, HD 4000, GT 740M, & 2-Way/3-Way Speculative parity
.\build\shale.exe --verify models\shale_13m_12k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil

# 3. Benchmark all backends + live ReLU^2 FFN sparsity
.\build\shale.exe --bench models\shale_13m_12k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil

# 4. Train / resume with checkpoints, WSD LR, optional Muon NS5 (--opt muon), SubLN, decoupled --eval-corpus & --lr/--min-lr
.\build\shale.exe --train data\tinystories_train_60m.txt models\tokenizer.silbpe models\shale_13m_6k --size 13m --steps 3000 --qat --lr-sched wsd --lr 6e-4 --min-lr 5e-5 --max-train-mb 60 --eval-corpus data\corpus.txt --init-from models\shale_13m_3k_best_fp32.sil --ckpt-every 1000 --eval-every 500

# 5. Evaluate quality (held-out PPL + 24 BLiMP + 24 StoryCloze) or generate text (mega, cpu --fast-int8, scalar, or spec_3way)
.\build\shale.exe --eval models\shale_13m_12k_best_t158.sil models\tokenizer.silbpe data\corpus.txt --fast-int8
.\build\shale.exe --generate models\shale_13m_12k_best_t158.sil models\tokenizer.silbpe --backend cpu --fast-int8 --prompt "Once upon a time, there was a little " --tokens 120 --temp 0.7 --top-p 0.9 --rep-pen 1.15
```

*(Optionally run `scripts\tune_silicon.ps1 -Apply` / `-Restore` to toggle High Performance power plan and PCIe ASPM safely and reversibly.)*

---

## Table of Contents

- **Overview & Quick Reference**
  - [Latest Model Layout & Current Snapshot](#latest-model-layout--current-snapshot)
  - [Highlights & Applied Techniques](#highlights--applied-techniques)
  - [Build & Quick Start](#build--quick-start)
- **Standalone Specifications, Benchmarks & Citations**
  - [`AGENTS.md`](AGENTS.md) — Guide for humans and coding agents on repo structure, reading order, doc rules, and contribution workflow
  - [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) — Historical training, kernel-profile, inference, and speculative speed benchmarks across Waves 1–14
  - [`MODEL-QUALITY.md`](MODEL-QUALITY.md) — Held-out validation loss/perplexity, INT8 fidelity, optimizer A/B, BLiMP, and StoryCloze quality benchmarks across Waves 1–14
  - [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) — Human-readable layer definitions, presets (`2M`, `13M`, `110M`), math, and code map
  - [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md) — Binary `.sil`, `.silckpt`, and `.silbpe` file format specification
  - [`docs/PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md) — Hardware-first lessons from implemented backends + hypothetical future target notes (whole-silicon legacy/console/3D-API GPUs, modern NPU/ANE, PowerPC, ARM64, RDNA, RVV)
  - [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) — Rejected, reverted, and non-default experiments with measured root causes
  - [`docs/REFERENCES.md`](docs/REFERENCES.md) — Citations, papers, and technical sources mapped to Shale implementations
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
  - [10 — 13M 1-Epoch Training & Sampling](docs/10-13m-3k-epoch-training.md) — `Shale-13M-3K` 3,000-step QAT (`PPL = 15.27`), `--top-p`, & `--rep-pen`
  - [11 — Wave-6 `T2+T3` GPU T-MAC & L1d Blocking](docs/11-wave6-t23-gpu-tmac-and-l1-blocking.md) — `T2+T3` Split-Byte SLM LUT (`707.39 tok/s` `13M` / `278.19 tok/s` `110M`) & `16 KB` CPU L1d blocking
  - [12 — Wave-7 Specialized Megakernels, `Vec-LUT`, & `SSD`](docs/12-wave7-2026-research.md) — 2026 research optimizations (`754.44 tok/s` `13M`, `453.94 tok/s` `Q4_0`, `220.58 tok/s` `SSD` Speculative, & `BITCOS` measurement)
  - [13 — Wave-8 Adaptive Sparse `W2^T` & `Mega Burst`](docs/13-wave8-sparse-w2-and-burst-megakernel.md) — **`1,056.94 tok/s`** multi-step persistent megakernel burst (`509.20` `Q4_0`, `340.22` `110M`) & sparsity-gated CPU `W2^T` (`605.25` `2T` / `458.25` `1T`)
  - [14 — Wave-9 `SSSE3` `pshufb` 16-Way INT8 LUT](docs/14-wave9-ssse3-pshufb-int8-lut.md) — **`1,160.60 tok/s`** `13M` / **`409.85 tok/s`** `110M` (`2.68x–3.28x` CPU speedup, lossless `PPL = 15.26`) via `--fast-int8`
  - [15 — Wave-10 Hybrid GPU `Muon` (`NS5`) & Porting Playbook](docs/15-wave10-muon-and-porting-playbook.md) — `--opt muon` (`max_err=0.000000`, `PPL 80.57` vs `81.26` A/B) & [`PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md)
  - [16 — Wave-11 Aligned Speculative Decoding](docs/16-wave11-aligned-speculative-decoding.md) — **`322.63 tok/s`** `CPU+GT740M` / **`146.39 tok/s`** `HD4000+GT740M` (`63.3%` accept, `argmax_batch_sm35`, & `Shale-2M-3K` `PPL=18.79`)
  - [17 — Wave-12 `Shale-13M-6K` Scaling (`PPL = 12.22`)](docs/17-wave12-shale-13m-6k-scaling.md) — `60 MB` TinyStoriesV2 scaling (`ValLoss=2.5032`, `PPL=12.22`, `BLiMP 21/24`, `Cloze 23/24`), `--eval-corpus`, `--lr`/`--min-lr`
  - [18 — Wave-13 `INT8` Microkernels, `arch_flags`, `Muon` Crossover & `13M-12K` (`PPL = 9.71`)](docs/18-wave13-ablations-cpu-int8-and-13m-12k.md) — Hybrid `bias = 63` `SSSE3 INT8`, opt-in `--qknorm`/`--vres`/`--softcap`, `2,000`-step `Muon` crossover (`PPL = 21.03`), `Shale-2M-6K` (`PPL = 15.29`), and single-digit perplexity `Shale-13M-12K` (`PPL = 9.71`)
  - [19 — Wave-14 Platform Modularity, `src/` Refactor, `3-Way` Speculative & `Muon NS5` Polish](docs/19-wave14-platform-modularity-3way-and-muon-polish.md) — Cross-platform C99 scalar engine (`PORTABLE=1`, `0%` native slowdown), modular `src/` subdirectories, `CPU+HD4000+740M` 3-way decode (`175.39 tok/s`), `Shale-2M-8K-Muon` (`PPL = 15.11`), and `13M-14K-Muon` (`BLiMP = 22/24`)

---

## License

Released under the [MIT License](LICENSE).
