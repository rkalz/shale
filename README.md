# Shale

> *Squeezing liquid fuel out of 2013 silicon.*

**Shale** is a zero-dependency C + AVX1 + OpenCL/Kepler PTX language model training and inference engine built from scratch for constrained 2013 laptop hardware — supporting both **native BitNet `T158` + `ReLU^2` sparse training/inference** and **direct `--import-gguf` execution of real pretrained open-weight LLMs** (`SmolLM2-135M-Instruct` @ `60.38 tok/s`, `TinyLlama-1.1B-Chat-v1.0` @ `15.79 tok/s` on GT 740M):

- **CPU**: Intel Core i5-3337U (Ivy Bridge, 2C/4T, AVX1 + F16C + SSE4.2, no AVX2/FMA3)
- **dGPU**: NVIDIA GeForce GT 740M (Kepler GK208, `sm_35`, 2 SMX / 384 cores, 2 GB 64-bit DDR3, `12.83 GB/s`)
- **iGPU**: Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64 KB SLM, `12.59 GB/s` 4 KB zero-copy)

Despite running on decade-old mobile DDR3 hardware (`12.83 GB/s` GPU bandwidth), Shale hits **`1,226.83 tok/s`** (`0.82 ms/tok`, **all-time record!**) on `13M T158` GT 740M Dual-SMX FlashDecoding `Mega Burst` (**`687.06 tok/s`** at `ctx=512` `KV-FP16` & **`381.84 tok/s`** at `ctx=1024`), **`1,224.86 tok/s`** (`2T`) / **`1,141.07 tok/s` `K=4` prefill** on `CPU SSSE3 INT8` (`--fast-int8`), **`389.55 tok/s`** (`172.40 tok/s` `ctx=512`, `400.52 tok/s` prefill, native `KV-INT8`, **`2.2%` CPU `dGPU=NO`** telemetry) on **Intel HD 4000 `1-WG` Tiled FlashAttention**, **`609.62 tok/s`** (`GT 740M`) / **`605.88 tok/s`** (`CPU INT8`) / **`234.16 tok/s`** (`HD 4000`) on **`Shale-25M`** (`13.39 MB` T158), **`447.87 tok/s`** on `110M T158` `CPU SSSE3 INT8` (`349.17` `740M Burst`, `110.99` `HD 4000 Burst`), **`322.63 tok/s`** heterogeneous speculative decoding (`63.3%` accept), **`1,625 tok/s`** on-silicon `13M` BitNet QAT training (`211.9 GFLOP/s` Kepler SGEMM, `68.94 ms` tiled Attention), **`PPL = 9.34`** (**`9.35` CPU INT8**, `ValLoss = 2.2347`) on **`Shale-13M-15K`** (`PPL = 12.31, BLiMP = 21/24` on multi-turn **`Shale-13M-SFT5K`**), and **`PPL = 15.11`** on **`Shale-2M-8K-Muon`** — built atop a **platform-modular `src/` tree** with CPU & GPU **KV quantization** (`--kv fp16|int8`, `--ctx 4096`), `sil_engine_prefill`, persistent multi-turn **`--chat`**, `--bench-power`, self-contained **`--self-test`**, and a **green 4-job GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

> New to the repo? Start with [`AGENTS.md`](AGENTS.md) for reading order, architecture rules, and contributor guidelines, or [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) to fetch and run pretrained Hugging Face GGUF models (`SmolLM2-135M`, `TinyLlama-1.1B`).
> For model layers and tensor shapes see [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md), for latest wave speed & parity benchmarks see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) (with historical Waves 1–16 archived in [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md)), and for held-out perplexity, BLiMP, and StoryCloze quality results see [`MODEL-QUALITY.md`](MODEL-QUALITY.md) (historical checkpoints in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md)).
> For the byte-level `.sil`, `.silckpt`, and `.silbpe` binary specification, see [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md), for cross-architecture porting notes see [`docs/PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md), for rejected/reverted experiments see [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md), and for papers, vendor docs & public write-ups see [`docs/REFERENCES.md`](docs/REFERENCES.md).

## Latest Model Layout & Current Snapshot

```mermaid
flowchart TD
    IN["Byte-Level BPE Token ID (V=4096) -> token_emb [d=160 or 320]"] --> BLK["L x Block (2M: L=4, H=5/1, ff=480 | 13M: L=10, H=10/2, ff=960)"]
    BLK --> ATTN["RMSNorm -> GQA Q/K/V (5:1, hd=32) -> RoPE -> Causal Attn -> Optional SubLN -> Wo + Residual"]
    ATTN --> FFN["RMSNorm -> Gate W1 / Up W3 -> ReLU^2 Sparse Zero-Skip (50-69%) -> Optional SubLN -> W2 + Residual"]
    FFN --> OUT["Final RMSNorm -> Tied lm_head [4096 x d] -> CPU AVX1 | GT 740M Fused & Megakernel | HD 4000"]
```

| Workload / Model | Current Peak Result (Waves 13–17) |
| :--- | :--- |
| **`13M` BitNet QAT Training (`GT 740M`)** | **`1,625 tok/s`** (`587.15 ms` step kernel sum; `211.3 GFLOP/s` SGEMM; `68.94 ms` Attn; `1,167–1,228 tok/s` `12K–15K`) |
| **Toy `--train-check` (`GT 740M`)** | **`10,865 tok/s`** *(W15 `10,694`, `sgemm128_nn 211.9 GFLOP/s`, `max_err=0.000000` SGEMM/Attn/Muon NS5, `<=0.000004` Arch)* |
| **`13M T158` GT 740M (`Mega Burst` / `Prefill` / `1-Step` / `ctx=512`)** | **`1,226.83 tok/s`** (`0.82 ms`) / **`1,215.95`** (`128`-tok) / **`813.96`** / **`687.06 tok/s`** (`KV-FP16`, `381.84` @ `ctx=1024`) |
| **`13M T158` CPU `SSSE3` INT8 (`2T` / `4T` / `Prefill` / `1T`)** | **`1,224.86 tok/s`** (`0.82 ms`) / **`1,216.89`** / **`1,141.07 tok/s`** (`K=4` `2T`) / **`899.40`** (`--fast-int8`, **`13M-15K PPL=9.35`**) |
| **`13M T158` Intel HD 4000 (`1-WG Burst` / `Mega` / `Prefill`)** | **`389.55 tok/s`** (`172.40` `ctx=512 FP32`, `133.72` `KV-FP16`, `109.60` `KV-INT8`) / **`302.98`** / **`400.52 tok/s`** (`128`-tok) |
| **`Shale-25M T158` (`13.39 MB`, `d=448, L=12`)** | **`609.62 tok/s`** (`GT 740M Burst`, **`518.62`** `Mega`) / **`605.88`** (`CPU INT8 4T`) / **`234.16`** (`HD 4000 Burst`) |
| **Real Pretrained GGUFs (`--import-gguf`)** | **`SmolLM2-135M`: `60.38 tok/s`** (`157.79` prefill, **`17/17 EXACT`**) \| **`TinyLlama-1.1B` `Q4_0`: `15.79 tok/s`** (`4.07x` CPU) |
| **Industry Shapes (`--bench-shapes`, `T158` / `Q4_0`)** | **`SmolLM2-135M`: `212.09`** (`167.79` 740M) \| **`Qwen2.5-0.5B`: `83.18`** (`71.98` 740M) \| **`TinyLlama-1.1B`: `47.88 tok/s`** (`99.6%` BW on `Q4_0`) |
| **`13M T158` CPU AVX1 Exact (`4T` / `2T` / `1T`)** | **`717.43 tok/s`** / **`622.78 tok/s`** / **`473.26 tok/s`** *(Wave 13)* (`78.1%–79.6%` FFN sparsity, gated `W2^T`) |
| **`13M Q4_0` GT 740M (`Mega Burst` / `1-Step` / `Fused`)** | **`509.20 tok/s`** (`1.96 ms/tok`) / **`453.94 tok/s`** / **`391.48 tok/s`** |
| **`13M FP32` (`GT 740M Megakernel` / `HD 4000 1-WG Mega`)** | **`211.79 tok/s`** (`85.8%` HW BW) / **`100% EXACT`** (`max_err=0.000080`; `84.61` SLM) |
| **`Stress-110M` (`CPU INT8 4T` / `740M T158 Burst` / `HD 4000 Burst`)** | **`447.87 tok/s`** *(4T)* / **`352.25 tok/s`** / **`110.54 tok/s`** *(`HD4K 1-WG Burst`, `185.90` Q4 740M, `41.99` Q4 HD4K)* |
| **Speculative (`CPU+GT740M` / `3-Way` / `HD4000+GT740M`)** | **`322.63 tok/s`** (`63.3%` accept) / **`185.70`** *(W16 `3-Way`)* / **`171.83`** *(W16 `HD4000+740M`)* |
| **Latest Quality (`Shale-13M-15K` / `13M-SFT5K` / `2M-8K-Muon`)** | **`13M-15K`: `PPL=9.34` (`INT8 9.35`), `Top1=49.6%`** \| **`13M-SFT5K`: `PPL=12.31`, `BLiMP=21/24`** \| **`2M-8K`: `PPL=15.11`** |

---

## Highlights & Applied Techniques

- **Split-SoA Quantized Format (`SIL1`)**: 128-byte aligned `FP32`, `Q4_0` (`4.5 bpw`), and BitNet `T158` (`1.60 bpw`, 5 trits/byte = 80 weights/`uint4`).
- **T-MAC LUT-GEMM & `T2+T3` Split-Byte GPU Ternary**: Eliminates weight-activation multiplies via `16 KB` L1d-blocked `256`-stride CPU LUTs and a shared-memory `9 + 27` float Split-Byte SLM LUT (`(b * 228u) >> 11` base-9 split) on GT 740M & HD 4000 (`0` FMAs, `0` constant-cache stalls, `0` divisions).
- **Specialized 2-SMX Kepler Megakernels & `Vec-LUT` / `SSD`**: Quant-specialized zero-spill persistent megakernels (`gk208_megakernel_{t158,q4,fp32}`) with dual-SMX single-read `RMSNorm -> SLM LUT`, 50/50 row balance + parallel `Wk || Wv`, and zero-global-barrier `RoPE -> SLM Attention`, paired with `Vec-LUT` batched verification and async `SSD` CPU+GT740M overlap.
- **PowerInfer / TurboSparse Exact `ReLU^2` Activation Sparsity**: Gate-driven FFN `W3` zero-skipping skips `50%–69%` of `W3` rows with **`100% EXACT` greedy match** (`max_logit_err <= 0.000004`).
- **1-WG Persistent Intel HD 4000 Megakernel & Battery Telemetry**: Compresses `9.22 KB` multi-WG SLM tiles + launches a single `256`-thread resident workgroup across all layers (`hd4000_megakernel_{t158,q4,fp32}` with online-softmax GQA, `0` global `d_att`), lifting HD 4000 **`3.68x`** to **`380–384 tok/s`** (`13M`) / **`109.77 tok/s`** (`110M`) while using only **`2.2%` CPU (`17,749 tok/CPU-s`, `dGPU=NO`)** measured by `--bench-power`.
- **GPU Packed `KV-FP16` (`--kv fp16`) & Unified Prompt Prefill (`sil_engine_prefill`)**: GT 740M Kepler PTX `cvt.rn.f16.f32` halves KV VRAM (`2.50 -> 1.25 MB` @ `ctx=512`) while speeding up decode (`311.60 -> 316.65 tok/s`); HD 4000 OpenCL `vload_half` halves UMA RAM at `0.000681` err (`--kv fp32` default for HD 4000 speed). Batched `Vec-LUT` (`K=8`) & negative-`n_steps` megakernel prefill hit **`934.05 tok/s`** (`137.04 ms` for `128` tok) with WDDM TDR-safe chunks (`16` / `64`).
- **Persistent Multi-Turn `--chat` & SFT / Model Pruning Scripts**: Live KV-cached REPL (`/reset`, `/stats`, `/quit`, `--ctx 512` default), multi-turn last-`Assistant:` SFT masking, [`scripts/build_sft_dataset.ps1`](scripts/build_sft_dataset.ps1) (`5,072`-pair SFT -> **`Shale-13M-SFT5K` `PPL = 12.31`, `BLiMP = 21/24`**), and [`scripts/prune_models.ps1`](scripts/prune_models.ps1) (reclaimed **`2,136.98 MB`** locally).
- **External Pretrained GGUF Models (`--import-gguf`, `BPE2`, `SIL_FLAG_SILU`)**: Zero-dependency GGUF v2/v3 importer (`F32, F16, BF16, Q4_0` lossless repack, `Q5_0, Q8_0, Q4_K, Q5_K, Q6_K`, `llama` RoPE unpermutation) + GPT-2/SentencePiece `BPE2` + `ChatML`/`Zephyr` templates, verified **`100% EXACT`** across CPU, GT 740M, and HD 4000 on `SmolLM2-135M-Instruct` (`60.38 tok/s`) and `TinyLlama-1.1B-Chat-v1.0` (`15.79 tok/s`); see [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md).
- **Platform-Modular `src/` Tree + Portable C99 + Live Green CI**: Cleanly separated **Shale-bespoke** [`src/core/`](src/core/), **shared intrinsic-overridable** [`src/layers/`](src/layers/), **external compat** [`src/compat/`](src/compat/), **benchmark harness** [`src/bench/`](src/bench/), [`src/backends/`](src/backends/), [`src/runtime/`](src/runtime/), [`src/eval/`](src/eval/), [`src/train/`](src/train/), and [`src/cli/`](src/cli/) — plus `-std=c99 -Werror` portable fallback (`PORTABLE=1`), self-contained `--self-test`, and a live **green** 4-job GitHub Actions workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
- **On-Silicon Kepler Trainer + Prompt-Masked `--sft`**: `128x128` SGEMM (`211.9 GFLOP/s`), tiled Attention (`68.94 ms`), `AdamW` / hybrid `Muon NS5`, `--size 25m` preset, prompt-masked `--sft` (`tgt < 0` mask in `cross_entropy_fwd_bwd`) + `--chat-fmt`, `.silckpt` resume (`Shale-13M-15K` **`PPL = 9.34`**), and split OpenCL profiling.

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
# 0. List compiled backends and run self-contained parity checks (no model files needed!)
.\build\shale.exe --backends
.\build\shale.exe --self-test

# 1. Verify SGEMM + toy transformer gradients
.\build\shale.exe --train-check

# 2. Verify CPU AVX1, Portable C99 Scalar, INT8, F16C/INT8 KV, HD 4000 1-WG Mega, GT 740M, & Speculative parity
.\build\shale.exe --verify models\shale_13m_15k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil

# 3. Benchmark throughput (`--bench`), efficiency (`--bench-power`), or industry 135M-1.1B shapes (`--bench-shapes`)
.\build\shale.exe --bench models\shale_13m_15k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil
.\build\shale.exe --bench-power models\shale_13m_15k_best_t158.sil 2
.\build\shale.exe --bench-shapes

# 4. Pretrain / resume / SFT with checkpoints, WSD/Cosine LR, --sft prompt masking, and decoupled --eval-corpus
.\build\shale.exe --train data\tinystories_train_60m.txt models\tokenizer.silbpe models\shale_13m_15k --size 13m --steps 9000 --qat --lr-sched wsd --lr 2.5e-4 --min-lr 2e-5 --max-train-mb 60 --eval-corpus data\corpus.txt --resume models\shale_13m_12k.silckpt --ckpt-every 1000 --eval-every 500
.\build\shale.exe --train data\shale_sft.txt models\tokenizer.silbpe models\shale_13m_sft --size 13m --steps 300 --sft --qat --lr 3e-4 --min-lr 3e-5 --eval-corpus data\corpus.txt --init-from models\shale_13m_15k_best_fp32.sil --ckpt-every 300 --eval-every 150

# 5. Evaluate quality, generate, or start persistent multi-turn --chat
.\build\shale.exe --eval models\shale_13m_15k_best_t158.sil models\tokenizer.silbpe data\corpus.txt --fast-int8
.\build\shale.exe --generate models\shale_13m_15k_best_t158.sil models\tokenizer.silbpe --backend cpu_int8 --kv fp16 --ctx 512 --prompt "Once upon a time, there was a little " --tokens 120 --temp 0.7 --top-p 0.9 --rep-pen 1.15 --seed 42
.\build\shale.exe --chat models\shale_13m_sft5k_t158.sil models\tokenizer.silbpe --backend cpu_int8 --kv fp16 --ctx 512 --tokens 80 --temp 0.0

# 6. Import & run external Hugging Face GGUF models (full steps in EXTERNAL-MODELS.md)
.\build\shale.exe --import-gguf models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf models\tinyllama_1b_q4.sil models\tinyllama_1b.silbpe --quant q4_0 --ctx 512
.\build\shale.exe --chat models\tinyllama_1b_q4.sil models\tinyllama_1b.silbpe --backend gt740m --kv fp16 --ctx 512 --tokens 120 --temp 0.0
```

*(Optionally run `scripts\tune_silicon.ps1 -Apply` / `-Restore` to toggle High Performance power plan and PCIe ASPM safely and reversibly.)*

---

## Table of Contents

- **Overview & Quick Reference**
  - [Latest Model Layout & Current Snapshot](#latest-model-layout--current-snapshot)
  - [Highlights & Applied Techniques](#highlights--applied-techniques)
  - [Build & Quick Start](#build--quick-start)
- **Standalone Specifications, Benchmarks & Citations**
  - [`AGENTS.md`](AGENTS.md) — Guide for humans and coding agents on repo structure, reading order, doc/intrinsic/archival rules, and contribution workflow
  - [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) — Copy-pasteable fetch, `--import-gguf`, `--verify`, `--generate`, & `--chat` workflow for pretrained Hugging Face GGUF models, observed results, code/kernel split, and Wave 20+ optimizations
  - [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) — **Latest active-wave (`Waves 17–19`)** speed & parity benchmarks (historical Waves 1–16 archived in [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md))
  - [`MODEL-QUALITY.md`](MODEL-QUALITY.md) — **Latest active (`Waves 14–16`)** held-out validation loss/perplexity, INT8 fidelity, BLiMP, and StoryCloze quality benchmarks (Waves 1–13 & `2M` ablations archived in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md))
  - [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) — Historical training throughput, `--profile`, speculative decoding, `--bench-power`, & Waves 1–16 benchmark archive
  - [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md) — Historical quality checkpoints (`Waves 1–13`) & controlled `2M` ablations archive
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
  - [20 — Wave-15 `HD 4000` `1-WG` Megakernel (`380 tok/s`), `KV-FP16/INT8`, `--bench-power`, `13M-15K` (`PPL = 9.34`), `--sft`, & CI](docs/20-wave15-hd4000-mega-kv-power-sft-and-ci.md) — **3.68x** `HD 4000` unlock (**`380–384 tok/s`** `13M` / **`109.77`** `110M` at **`2.2%` CPU**, `dGPU=NO`), `F16C`/`SSE4.1` KV quant, `Shale-13M-15K` (**`PPL = 9.34`**), prompt-masked `--sft` + `--chat-fmt`, and self-contained `--self-test` CI
  - [21 — Wave-16 GPU `KV-FP16`, `128`-Tok Prefill (`934 tok/s`), Multi-Turn `--chat`, `13M-SFT5K`, & `Shale-25M`](docs/21-wave16-gpu-kv-fp16-prefill-chat-and-25m.md) — Live green CI (`14ebc85`), GPU `KV-FP16` (`316.65` GT 740M vs `26.33` HD 4000 Gen7 scalar lowering), `934 tok/s` prefill, persistent `--chat` + `Shale-13M-SFT5K` (`PPL=12.31, BLiMP=21/24`), **`Shale-25M`** (`609.62` GT 740M / `602.98` CPU INT8 / `209.24` HD 4000), & `scripts/prune_models.ps1` (`2.14 GB` freed)
  - [22 — Wave-17 Dual-SMX FlashDecoding (`1,226.83 tok/s`), HD 4000 Tiled FlashAttn & `KV-INT8`, & CPU `K=4` Prefill](docs/22-wave17-flashdecoding-hd4k-kv-int8-and-cpu-batch-prefill.md) — **All-time `13M T158` record (`1,226.83 tok/s` GT 740M)**, **`2.17x`** `ctx=512` (`687.06 tok/s`, `381.84` @ `ctx=1024`), **`5.08x`** HD 4000 `KV-FP16` recovery (`133.72 tok/s`) + native `KV-INT8` (`109.60`, `0.70 MB`), **`400.52 tok/s`** HD 4000 prefill, **`+40.3%`** CPU `SSSE3 INT8 K=4` prefill (`1,141.07 tok/s`), and **`+30.6%`** HD 4000 `Shale-25M` (`187.81` Mega / `234.16` Burst)
  - [23 — Wave-18 Industry Small-LLM Shape Benchmarks (`SmolLM2-135M` to `TinyLlama-1.1B`)](docs/23-wave18-industry-llm-shape-benchmarks.md) — Live `--bench-shapes` (`T158` & `Q4_0`) across `SmolLM2-135M` (`212.09 tok/s`), `SmolLM2-360M` (`109.60 tok/s`), `Qwen2.5-0.5B` (`83.18 tok/s`), & **`TinyLlama-1.1B`** (**`47.88 tok/s` CPU INT8 `T158`**, `28.93` 740M `T158`, `21.96` 740M `Q4_0` @ **`99.6%` HW BW**)
  - [24 — Wave-19 Real Pretrained GGUF Inference, Code Split & Intrinsic Layers](docs/24-wave19-gguf-pretrained-llm-inference.md) — Zero-dependency `--import-gguf` (`F32..Q6_K`), `BPE2` (`GPT-2`/`SPM`), `SIL_FLAG_SILU` SwiGLU (**`SmolLM2-135M` @ `60.38 tok/s`**, **`TinyLlama-1.1B` @ `15.79 tok/s`**), `src/{compat,bench,layers}/` split with hardware-intrinsic deferral, benchmark archival, & Wave 20+ optimizations

---

## License

Released under the [MIT License](LICENSE).
