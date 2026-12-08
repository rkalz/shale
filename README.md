# Shale

> *Squeezing liquid fuel out of 2013 silicon.*

**Shale** is a zero-dependency C + AVX1 + OpenCL/Kepler PTX language model training and inference engine built from scratch for constrained 2013 laptop hardware:

- **CPU**: Intel Core i5-3337U (Ivy Bridge, 2C/4T, AVX1 + F16C + SSE4.2, no AVX2/FMA3)
- **dGPU**: NVIDIA GeForce GT 740M (Kepler GK208, `sm_35`, 2 SMX / 384 cores, 2 GB 64-bit DDR3, `12.83 GB/s`)
- **iGPU**: Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64 KB SLM, `12.59 GB/s` 4 KB zero-copy)

Despite running on decade-old mobile DDR3 hardware (`12.83 GB/s` GPU bandwidth), Shale hits **`515.07 tok/s`** (`1.94 ms/tok`) on `13M T158-TMAC` CPU inference (`483–515 tok/s` AVX1 4T, `381.90 tok/s` 1T), **`391.48 tok/s`** on `13M Q4_0` GT 740M Fused (`380.50 tok/s` 2-SMX Megakernel), **`178.55 tok/s`** (`55.7% HW BW`) on `110M Q4_0`, and **`1,625 tok/s`** GPU on-silicon `13M` BitNet QAT training (**3.00x** over Wave-1, `211.3–211.8 GFLOP/s` double-buffered `128x128` Kepler SGEMM, **`68.94 ms`** zero-shuffle tiled Attention).

### Architecture & Wave 1 -> Wave 5 Progress

```mermaid
flowchart TD
    TOK["Byte-Level BPE (V=4096) -> token_emb [d]"] --> BLK["L x Block (2M: d=160 L=4 | 13M: d=320 L=10)"]
    BLK --> ATTN["RMSNorm -> GQA Q/K/V (5:1) -> RoPE -> Causal Attn -> Optional SubLN -> Wo + Res"]
    ATTN --> FFN["RMSNorm -> ReLU^2-GLU Sparse Zero-Skip (W1/W3) -> Optional SubLN -> W2 + Res"]
    FFN --> BACK["Execution Backends: CPU AVX1+F16C T-MAC | GT 740M Fused & 2-SMX Mega | HD 4000 | Speculative"]
```

```mermaid
xychart-beta
    title "13M BitNet QAT Training Speedup Across Waves (tok/s)"
    x-axis ["Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 5"]
    y-axis "Tokens / Sec" 0 --> 1800
    bar [542, 599, 890, 1227, 1625]
```

| Workload / Metric | Wave 1 Baseline | Wave 5 Peak | Gain |
| :--- | :---: | :---: | :---: |
| **`13M` QAT Training** | `542 tok/s` | **`1,625 tok/s`** (`587.15 ms` kernel sum) | **3.00x** |
| **Toy `--train-check`** | `3,235 tok/s` | **`10,285–10,379 tok/s`** | **3.18x–3.21x** |
| **`13M T158` CPU AVX1 (1T / 4T)** | `75.83 / 197.19 tok/s` | **`381.90 / 515.07 tok/s`** | **5.04x / 2.61x** |
| **`13M T158` Intel HD 4000 / GT 740M Mega** | `14.35 / 212.92 tok/s` | **`70.21 / 255.40 tok/s`** | **4.89x / 1.20x** |
| **`13M Q4_0` GT 740M Fused / Mega** | `362.59 / 309.12 tok/s` | **`391.48 / 380.50 tok/s`** | **1.08x / 1.23x** |
| **`Stress-110M Q4_0` GT 740M Fused** | `148.68 tok/s` | **`178.55 tok/s` (`55.7%` HW BW)** | **1.20x** |
| **Speculative `HD 4000 + GT 740M`** | `33.77 tok/s` | **`91.50 tok/s`** | **2.71x** |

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

# 5. Evaluate quality (held-out PPL + 24 BLiMP + 24 StoryCloze) or generate text
.\build\shale.exe --eval models\silicon_13m_v2_t158.sil models\tokenizer.silbpe data\corpus.txt
.\build\shale.exe --generate models\silicon_13m_v2_t158.sil models\tokenizer.silbpe --backend cpu --prompt "Once upon a time, there was a little " --tokens 80 --temp 0
```

*(Optionally run `scripts\tune_silicon.ps1 -Apply` / `-Restore` to toggle High Performance power plan and PCIe ASPM safely and reversibly.)*

---

## Educational Git History & Design Docs

Every stage of this project — including hardware characterization, failed assumptions, bugfixes, and measured before/after benchmarks — is preserved as a clean chronological commit history:

```bash
git log --oneline
```

1. [`docs/01-hardware-profile.md`](docs/01-hardware-profile.md) — Hardware characterization & why OpenCL + inline PTX beat CUDA Driver API
2. [`docs/02-format-and-tokenizer.md`](docs/02-format-and-tokenizer.md) — Split-SoA `.sil` format (`Q4_0`, `T158`) & 4096-vocab byte-level BPE
3. [`docs/03-wave1-inference.md`](docs/03-wave1-inference.md) — Wave-1 CPU AVX1 T-MAC, GT 740M PTX & Megakernel, HD 4000, & Speculative Decoding
4. [`docs/04-wave1-bugfixes-and-baselines.md`](docs/04-wave1-bugfixes-and-baselines.md) — Non-volatile `shfl` bug, non-coherent `ld.global.nc` megakernel bug, Task Manager `Compute 0` vs `Compute 1`, & baselines
5. [`docs/05-eval-suite-and-wave1-results.md`](docs/05-eval-suite-and-wave1-results.md) — Held-out PPL/BLiMP/StoryCloze evaluation & 4-epoch diminishing-returns math
6. [`docs/06-wave2-optimizations.md`](docs/06-wave2-optimizations.md) — Zero-barrier `T158_TRITS`, 4-row CPU LUT, `128x64` SGEMM, & zero-sync gradient clipping
7. [`docs/07-wave3-sparsity-checkpoints-and-profile.md`](docs/07-wave3-sparsity-checkpoints-and-profile.md) — Exact `ReLU^2` zero-skipping, 4-warp SLM attention, checkpoints/WSD, & per-kernel GPU profiles
8. [`docs/08-wave4-sgemm128-and-fused-sparsity.md`](docs/08-wave4-sgemm128-and-fused-sparsity.md) — `128x128` double-buffered Kepler SGEMM (`211.8 GFLOP/s`), cooperative tiled attention, `float4` AdamW, & fused sparse FFN across all GPUs (`1,227 tok/s` train, `391.48 tok/s` `13M Q4_0`)
9. [`docs/09-wave5-tiled-attention-and-subln.md`](docs/09-wave5-tiled-attention-and-subln.md) — Zero-shuffle 16-query & coalesced `dK/dV` Attention (**3.82x** Attention speedup, **`1,625 tok/s`** `13M` QAT = `3.00x` vs Wave-1), split GPU profiler, & BitNet b1.58 `SubLN` (`--subln`)
