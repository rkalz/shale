# Shale Hardware Performance Benchmarks

> **Latest active-wave hardware benchmarks (`Waves 17–19`)** on 2013 Toshiba laptop silicon (**Intel Core i5-3337U** Ivy Bridge 2C/4T AVX1+F16C, **NVIDIA GeForce GT 740M** Kepler GK208 `sm_35` 64-bit DDR3 `12.83 GB/s`, and **Intel HD Graphics 4000** 16 EUs `12.59 GB/s` 4 KB zero-copy).
> - **Historical waves (`Waves 1–16`: training throughput, `--profile` kernel breakdowns, Waves 1–14 inference progressions, speculative decoding, `--bench-power`, and `Shale-25M` scaling)** are preserved verbatim in [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md).
> - For model loss, perplexity, BLiMP, and StoryCloze quality results, see [`MODEL-QUALITY.md`](MODEL-QUALITY.md) ([`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md) for Waves 1–13).
> - For step-by-step fetch/import/benchmark commands on real external pretrained GGUF models, see [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md).

---

## 1. Wave 19: Real Pretrained External GGUF Inference (`--import-gguf`)

Zero-dependency `--import-gguf` + `BPE2` (`GPT-2` / `SentencePiece`) + `SIL_FLAG_SILU` SwiGLU verified `100% EXACT` across CPU Scalar, CPU AVX1, GT 740M (`Fused` / `2-SMX Megakernel` / `Burst`), and Intel HD 4000 (`SLM` / `1-WG Mega` / `KV-FP16` / `KV-INT8`) on real Hugging Face weights (`ctx = 512`, `temp = 0.0`):

| Model & Quant (`--import-gguf`) | `CPU AVX1` (`2T/4T`) | `HD 4000` (`SLM`) | `GT 740M Fused` | `GT 740M 2-SMX Mega` | Prefill Peak | `--verify` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M-Instruct`** (`Q8_0 -> Q4_0`, `72.28 MB` active) | `27.43 tok/s` | `17.50 tok/s` | `59.64 tok/s` | **`60.38 tok/s`** | **`157.79 tok/s`** (`gt740m`, `42` tok) | **`17/17` (`100% EXACT`**, `<= 0.000059`) |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0` lossless, `555.27 MB` active) | `3.88 tok/s` | — | **`15.79 tok/s`** | *(fallback -> `gt740m`)* | **`20.97 tok/s`** (`gt740m`, `43` tok) | Identical greedy text `gt740m` vs `cpu` |

*(Unlike `T158` (`1.60 bpw`), where `SSSE3 pshufb` INT8 LUT reads `3.47x` fewer bytes than `Q4_0` so CPU outruns the GT 740M's `64`-bit DDR3 bus, real `Q4_0` (`4.50 bpw`) pretrained weights invert the ranking back to the discrete GPU, which beats CPU AVX1 by **`2.20x`** on `SmolLM2-135M` and **`4.07x`** (`4.82x` prefill) on `TinyLlama-1.1B`. See [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) for optimization findings.)*

---

## 2. Wave 18: Industry Small-LLM Shape Benchmarks (`--bench-shapes`, `135M` to `1.1B`)

Direct low-RAM synthetic benchmarks (`sil_model_create_synthetic_direct()`, `ctx = 128`) measuring hardware memory/compute throughput across four modern small-LLM architectures (with `SmolLM2-135M` cross-backend parity verified `EXACT` on GT 740M `0.000005`, HD 4000 `0.000007`, CPU INT8 `0.354644`):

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

## 3. Wave 17: Dual-SMX FlashDecoding, HD 4000 Tiled FlashAttn & `KV-INT8`, and CPU `K=4` Prefill

Wave 17 holds the all-time native **`13M T158`** record (**`1,226.83 tok/s`**, `0.82 ms/tok` on `GT 740M Burst`), **`2.17x`** longer-context `GT 740M` FlashDecoding, **`5.08x`** `HD 4000` `KV-FP16` recovery (`133.72 tok/s`) + native `KV-INT8` (`3.6x` UMA compression), and **`1,141.07 tok/s`** CPU `SSSE3 INT8` `K=4` prompt prefill (`--verify` **`21/21` `13M` / `19/19` `25M` `100% EXACT`**):

| Benchmark (`Shale-13M` / `25M` / `110M` `T158`) | Wave 16 | **Wave 17 Measured** | Latency / Memory | Gain |
| :--- | :---: | :---: | :---: | :---: |
| **`13M` GT 740M (`2-SMX Mega Burst` / `1-Step`)** | `1,081.02` / `748.43` | **`1,226.83` / `813.96 tok/s`** | **`0.82`** / `1.23 ms/tok` (`25.8%` BW) | **`+13.5%` (Record!)** |
| **`13M` GT 740M (`2-SMX Mega Prefill`, `128` tok)** | `934.05 tok/s` | **`1,215.95 tok/s`** | **`105.27 ms`** | **`+30.2%`** |
| **`13M` CPU `SSSE3 INT8` (`K=4 Prefill`, `2T` / `4T`)** | `813.48` / — | **`1,141.07` / `986.57 tok/s`** | **`112.18`** / `129.74 ms` | **`+40.3%`** |
| **`13M` HD 4000 (`1-WG Mega` / `Burst` / `Prefill`)** | `261.00` / `384.17` / `293.64` | **`302.98` / `389.55` / `400.52 tok/s`** | `3.30` / `2.57 ms` / `319.58 ms` | **`+36.4%` prefill** |
| **`13M` GT 740M `ctx=512` (`FP32` / `KV-FP16`)** | `311.60` / `316.65` | **`676.11` / `687.06 tok/s`** | `2.50` / **`1.25 MB`** | **`2.17x`** |
| **`13M` HD 4000 `ctx=512` (`FP32` / `FP16` / `INT8`)** | `86.64` / `26.33` / — | **`172.40` / `133.72` / `109.60 tok/s`** | `2.50` / `1.25` / **`0.70 MB`** | **`1.99x` / `5.08x`** |
| **`13M` `ctx=1024` (`740M FP32/FP16` \| `HD4K FP32/INT8`)** | — | **`381.84 / 377.34`** \| **`93.49 / 54.15 tok/s`** | `2.50 MB` \| **`1.41 MB`** | Verified `1024` ceiling |
| **`Shale-25M` (`740M Mega` / `HD4K Burst` / `HD4K Mega`)** | `478.16` / `209.24` / `143.83` | **`518.62` / `234.16` / `187.81 tok/s`** | `1.93` / `4.27` / `5.32 ms` | **`+8.5%..+30.6%`** |
| **`Stress-110M` (`740M Burst` / `Mega` / `HD4K Burst`)** | `341.73` / `288.28` / `109.51` | **`349.17` / `300.80` / `110.99 tok/s`** | **`38.6%` HW BW** (`4.95 GB/s`) | `+4.3%` 1-step |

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
