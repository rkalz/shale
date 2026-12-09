# Shale Hardware Performance Benchmarks

> **Latest active-wave benchmarks alongside Initial / Wave 1 baselines** on 2013 Toshiba laptop silicon (**Intel Core i5-3337U** Ivy Bridge 2C/4T AVX1+F16C, **NVIDIA GeForce GT 740M** Kepler GK208 `sm_35` 64-bit DDR3 `12.83 GB/s`, and **Intel HD Graphics 4000** 16 EUs `12.59 GB/s` 4 KB zero-copy).
> - **Retired/intermediate suites** (`Waves 1–16` training/kernel profiles, speculative decoding progressions, `--bench-power`, and per-wave intermediate columns) are preserved verbatim in [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md).
> - For model quality (`ValLoss`, `PPL`, `BPB`, `BLiMP`, `StoryCloze`), see [`MODEL-QUALITY.md`](MODEL-QUALITY.md) ([`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md) for historical checkpoints).
> - For external GGUF model instructions (`SmolLM2-135M`, `TinyLlama-1.1B`), see [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md).

---

## 1. Native Shale Ongoing Benchmarks: Initial Baseline -> Latest Peak (Wave 17)

Ongoing native **Shale** (`T158` + `ReLU^2`) benchmarks tracked from Wave 1 (or initial introduction) through **Wave 17**, keeping initial baselines visible alongside latest peaks to show end-to-end engineering progress:

| Benchmark (`Shale-13M` / `25M` / `110M` `T158`) | Initial Baseline | **Latest Measured (`Wave 17`)** | Latency / Memory | Total Gain |
| :--- | :---: | :---: | :---: | :---: |
| **`13M` GT 740M (`Mega Burst` / `1-Step`)** | `212.92 tok/s` *(W1 Mega)* | **`1,226.83` / `813.96 tok/s`** | **`0.82`** / `1.23 ms/tok` (`25.8%` BW) | **`5.76x` / `3.82x`** |
| **`13M` CPU (`SSSE3 INT8 2T` / `AVX1 4T`)** | `197.19 tok/s` *(W1 AVX1 4T)* | **`1,224.86` / `717.43 tok/s`** *(W11)* | **`0.82`** / `1.39 ms/tok` | **`6.21x` / `3.64x`** |
| **`13M` Intel HD 4000 (`1-WG Burst` / `Mega`)** | `14.35 tok/s` *(W1 SLM)* | **`389.55` / `302.98 tok/s`** | `2.57` / `3.30 ms/tok` | **`27.15x` / `21.11x`** |
| **`13M` `128`-Tok Prefill (`740M` / `CPU` / `HD4K`)** | `934.05` / `813.48` / `293.64` *(W16)* | **`1,215.95` / `1,141.07` / `400.52 tok/s`** | `105.27` / `112.18` / `319.58 ms` | **`+30.2%` / `+40.3%` / `+36.4%`** |
| **`13M` `ctx=512` (`740M FP16` / `HD4K FP32/FP16/INT8`)** | `316.65` / `86.64` / `26.33` / — *(W16)* | **`687.06` / `172.40` / `133.72` / `109.60 tok/s`** | `1.25` / `2.50` / `1.25` / **`0.70 MB`** | **`2.17x` / `1.99x` / `5.08x`** |
| **`13M` `ctx=1024` (`740M FP32/FP16` \| `HD4K FP32/INT8`)** | *new ceiling (W17)* | **`381.84 / 377.34`** \| **`93.49 / 54.15 tok/s`** | `2.50 MB` \| **`1.41 MB`** | Verified `1024` ceiling |
| **`Shale-25M` (`740M Burst` / `Mega` / `HD4K Burst`)** | `609.62` / `478.16` / `209.24` *(W16)* | **`609.62` / `518.62` / `234.16 tok/s`** | `1.64` / `1.93` / `4.27 ms/tok` | **`+8.5%` Mega / `+11.9%` HD4K** |
| **`Stress-110M` CPU (`SSSE3 INT8 4T`)** | `41.39 tok/s` *(W1 AVX1 4T)* | **`447.87 tok/s`** *(W14 peak)* | `2.23 ms/tok` | **`10.82x`** |
| **`Stress-110M` GT 740M (`Mega Burst` / `1-Step`)** | `61.04 tok/s` *(W1 Fused)* | **`349.17` / `300.80 tok/s`** *(W14 `352.25`)* | **`38.6%` HW BW** (`4.95 GB/s`) | **`5.72x` (`5.77x` peak)** |
| **`Stress-110M` Intel HD 4000 (`1-WG Burst`)** | `3.08 tok/s` *(W1 SLM)* | **`110.99 tok/s`** | `9.01 ms/tok` | **`36.04x`** |
| **`13M` QAT Training (`GT 740M`, `AdamW` / `Muon ga=8`)** | `542 tok/s` *(W1)* | **`1,276` / `954 tok/s`** *(W21 honest)* | **`561.51 ms`** (`257.2 GFLOP/s`) | **`2.35x` (`1.69x` Muon)** |
| **`25M` QAT Training (`GT 740M`, `S=128` / `S=256 ga=4`)** | *new in W20/W21* | **`600` / `531 tok/s`** *(W21)* | **`1,511.47 ms`** (`S=256` fits `2 GB`) | `211.9 -> 257.2 GFLOP/s` |

```mermaid
xychart-beta
    title "How Far We Came: Wave 1 Baseline vs Latest Peak Inference (tok/s)"
    x-axis ["13M 740M", "13M CPU", "13M HD4K", "110M CPU", "110M 740M", "110M HD4K"]
    y-axis "Tokens / Sec" 0 --> 1250
    bar [212.9, 197.2, 14.4, 41.4, 61.0, 3.1]
    bar [1226.8, 1224.9, 389.6, 447.9, 349.2, 111.0]
```
*Bars (left to right): **Bar 1** = Wave 1 initial baseline, **Bar 2** = Latest measured peak (`Shale T158`).*

> **Wave 21 Kepler Trainer Speedup (`docs/26`)**: Vectorized `LDS.128`/`STG.128` `sgemm128` (`257.2 GFLOP/s` at `512^3`, `+21.4%` vs `211.9`, `0 B` spill), zero-copy `D` residual fusion (`-20` copies/step), `dw_beta=0` (`ga=0`), and split `S<=128` (`15 KB` SLM) / `S<=256` `<|endoftext|>` document-masked attention cut `13M` GPU step kernels `-5.6%` (`594.69 -> 561.51 ms`, `Attn 69.64 -> 66.24 ms`) and `25M` `-5.0%` (`1590.38 -> 1511.47 ms`), reaching **`1,276 tok/s`** (`13M AdamW`), **`954 tok/s`** (`13M Muon ga=8`, `1.69x` vs `566`), **`600 tok/s`** (`25M`), **`531 tok/s`** (`25M S=256 B=4 ga=4` in `2 GB` VRAM), and **`0.006s`** warm `.siltok` loads (`45x–80x` vs BPE encode) under honest unskewed `--profile` wall timing.

---

## 2. Wave 19: Real Pretrained External GGUF Inference (`--import-gguf`)

Zero-dependency `--import-gguf` + `BPE2` (`GPT-2` / `SentencePiece`) + `SIL_FLAG_SILU` SwiGLU verified `100% EXACT` across CPU Scalar, CPU AVX1, GT 740M (`Fused` / `2-SMX Megakernel` / `Burst`), and Intel HD 4000 (`SLM` / `1-WG Mega` / `KV-FP16` / `KV-INT8`) on real Hugging Face weights (`ctx = 512`, `temp = 0.0`):

| Model & Quant (`--import-gguf`) | `CPU AVX1` (`2T/4T`) | `HD 4000` (`SLM`) | `GT 740M Fused` | `GT 740M 2-SMX Mega` | Prefill Peak | `--verify` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M-Instruct`** (`Q8_0 -> Q4_0`, `72.28 MB` active) | `27.43 tok/s` | `17.50 tok/s` | `59.64 tok/s` | **`60.38 tok/s`** | **`157.79 tok/s`** (`gt740m`, `42` tok) | **`17/17` (`100% EXACT`**, `<= 0.000059`) |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0` lossless, `555.27 MB` active) | `3.88 tok/s` | — | **`15.79 tok/s`** | *(fallback -> `gt740m`)* | **`20.97 tok/s`** (`gt740m`, `43` tok) | Identical greedy text `gt740m` vs `cpu` |

*(Unlike `T158` (`1.60 bpw`), where `SSSE3 pshufb` INT8 LUT reads `3.47x` fewer bytes than `Q4_0` so CPU outruns the GT 740M's `64`-bit DDR3 bus, real `Q4_0` (`4.50 bpw`) pretrained weights invert the ranking back to the discrete GPU, beating CPU AVX1 by **`2.20x`** on `SmolLM2-135M` and **`4.07x`** (`4.82x` prefill) on `TinyLlama-1.1B`. Native Shale models remain Priority #1; see [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) for optional external-model tuning notes.)*

---

## 3. Wave 18: Industry Small-LLM Shape Benchmarks (`--bench-shapes`, `135M` to `1.1B`)

Direct low-RAM synthetic benchmarks (`sil_model_create_synthetic_direct()`, `ctx = 128`) measuring hardware memory/compute throughput across four modern small-LLM architectures:

| Shape & Quant | Total RAM (`Active/tok`) | `CPU AVX1` (`4T`) | `CPU SSSE3 INT8` (`1T` / `2T` / `4T`) | `HD 4000` (`SLM` / `Burst`) | `GT 740M` (`Fused` / `Mega` / `Burst`) | Peak Hardware Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M` `T158`** | `142.30 MB` (`28.68 MB`) | `68.50` | `137.17` / `203.79` / **`212.09`** | `22.94` / **`51.26`** | `93.70` / `158.52` / **`167.79`** | `CPU INT8 4T`: `4.72 ms/tok` |
| **`SmolLM2-135M` `Q4_0`** | `185.90 MB` (`72.28 MB`) | `43.55` | — | `17.80` / `25.20` | **`94.71`** / `80.90` / `85.64` | `740M Fused`: `7.18 GB/s` (`55.9%` BW) |
| **`SmolLM2-360M` `T158`** | `259.86 MB` (`69.86 MB`) | `28.51` | `67.30` / `104.17` / **`109.60`** | `15.81` (`SLM`) | `41.28` / `88.68` / **`94.13`** | `CPU INT8 4T`: `8.03 GB/s` |
| **`SmolLM2-360M` `Q4_0`** | `384.30 MB` (`194.30 MB`) | `16.52` | — | — | **`51.81`** (`Fused`) | `10.56 GB/s` (`82.3%` HW BW) |
| **`Qwen2.5-0.5B` `T158`** | `622.94 MB` (`100.63 MB`) | `21.48` | `43.71` / `79.60` / **`83.18`** | *SKIP (`544.5 MB` emb > `512 MB`)* | `30.64` / `69.77` / **`71.98`** | `CPU INT8 4T`: `8.78 GB/s` |
| **`Qwen2.5-0.5B` `Q4_0`** | `787.46 MB` (`265.15 MB`) | `11.22` | — | — | **`37.18`** (`Fused`) | `10.34 GB/s` (`80.6%` HW BW) |
| **`TinyLlama-1.1B` `T158`** | `456.71 MB` (`201.21 MB`) | `10.04` | `26.44` / `41.57` / **`47.88`** | `6.90` (`SLM`) | `17.59` / `28.75` / **`28.93`** | **`1.1B` @ `47.88 tok/s`** (`10.10 GB/s`) |
| **`TinyLlama-1.1B` `Q4_0`** | `810.77 MB` (`555.27 MB`) | `5.72` | — | — | **`21.96`** (`Fused`) | **`12.78 GB/s = 99.6%` HW BW Roof!** |

---

## 4. Hardware Benchmarking & Profiling Citations

| Metric / Methodology | Reference & Source | How Shale Applies It (`src/bench/bench.c`, `src/train/train.c`) |
| :--- | :--- | :--- |
| **Roofline Bandwidth & `% HW BW`** (`active_bytes * tok/s`) | **Williams, Waterman & Patterson (2009)**, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"*, Communications of the ACM, [`doi:10.1145/1498765.1498785`](https://doi.org/10.1145/1498765.1498785) | Measures effective DDR3 bandwidth (`active_bytes * tok/s`) against hardware ceilings (`GT 740M = 12.83 GB/s`, `HD 4000 = 12.59 GB/s`). |
| **OpenCL Hardware Event Profiling** (`--profile`, `clGetEventProfilingInfo`) | **Khronos Group**, [*OpenCL Registry & Specification*](https://registry.khronos.org/OpenCL/) | Nanosecond GPU command-queue timestamps (`CL_QUEUE_PROFILING_ENABLE`) attributing Step-2 training time across `SGEMM`, `Attention`, `GradNorm+AdamW`, `Norm+RoPE+GLU+Emb`, and `QAT+CE`. |
| **Autoregressive Decode Benchmarking** (`tok/s`, `ms/tok`, `Q4_0` Baseline) | **Georgi Gerganov / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** | Standardized single-stream token generation throughput reporting (`tok/s`, `ms/tok`), `GGUF` format import, and block-32 `Q4_0` baseline. |
| **Speculative Decoding & `SSD` Metrics** | **Leviathan, Kalman & Matias (2022)**, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192); **Stanford / Princeton / Together AI (2026)**, [`arXiv:2603.03251`](https://arxiv.org/abs/2603.03251); **Hugging Face Blog**, [*"Assisted Generation"*](https://huggingface.co/blog/assisted-generation) | Reports draft acceptance rate (`accept`), async `SSD` lookahead bonus hits (`ssd`), and end-to-end heterogeneous `tok/s` with `100% EXACT` greedy verification. |
| **Exact Activation-Sparsity Metric** (`FFN_sparsity`) | **Song et al. (2023/2024)**, *PowerInfer* ([`arXiv:2312.12456`](https://arxiv.org/abs/2312.12456)) & *Turbo Sparse* ([`arXiv:2406.05955`](https://arxiv.org/abs/2406.05955)) | Measures live fraction of inactive (`ReLU^2 <= 0`) FFN channels skipped during inference (`--bench`). |

For complete citations across all algorithms, kernels, and benchmarks, see [`docs/REFERENCES.md`](docs/REFERENCES.md).
