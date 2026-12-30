# Shale Hardware Performance Benchmarks

> **Cross-platform hardware performance ledger** covering **Desktop PC (`RX 7900 XTX RDNA 3` + `i7-13700K AVX2/VNNI`)**, **Web (`WASM SIMD128` + `WebGPU` + `WebNN`)**, **Xbox One S (`GCN 1.1` + `Jaguar 6C`)**, and **2013 legacy laptop silicon (`i5-3337U` + `GT 740M` + `HD 4000`)**.
> - **Retired/intermediate laptop suites** (`Waves 1–16` profiles, speculative decoding, `--bench-power`) are preserved verbatim in [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md).
> - For model quality (`ValLoss`, `PPL`, `BPB`, `BLiMP`, `StoryCloze`, QA/Generalist/Tier-2, RAG recall), see [`MODEL-QUALITY.md`](MODEL-QUALITY.md).
> - For external GGUF model instructions, see [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md).

---

## 1. Cross-Platform Verified Peaks (`Desktop`, `Web`, `Xbox One S`, `2013 Laptop`)

| Platform / Port | Compute / Training Peak | Native `T158` Decode Peak | External `Q4_0` / Large-Model Peak | Retrieval / Engine Note |
| :--- | :--- | :--- | :--- | :--- |
| **[Desktop PC (Win + WSL2)](docs/ports/desktop-rdna3.md)** | **`78.28 TFLOP/s`** WMMA (`NT`) · **`77.4k tok/s`** `85M` QAT · **`65.5k tok/s`** `125M` QAT (`52.5k` `NorMuon`) · **`10.5k–11.2k tok/s`** `Shale-MoE-1.5B` (`S=2048, SAC-full`) | **`5,797.9 tok/s`** `13M` `CPU INT8` · **`1,495.6 tok/s`** `13M` `RDNA 3 Burst` · **`1,436.6 tok/s`** `110M` `AVX2/VNNI` | **`1,097.6 tok/s`** `Qwen2.5-0.5B` (`305.2 GB/s`) · **`696.1 tok/s`** `TinyLlama-1.1B` (`405.3 GB/s`) | `.silrag` v2 **`2.51M` docs**: **`8.0 ms/q`** dense scan (`33 ms/q` BM25F), **`953 docs/s`** encode (`10T`), pure-C99 `.silemb` **`1.92 it/s`** train |
| **[Web Browser](docs/ports/web.md)** | Inference-only (`zero Emscripten`) | **`13,593.9 tok/s`** `2M` · **`3,521.7 tok/s`** `13M` · **`2,232.3 tok/s`** `25M` (`SAB WASM SIMD128`) | **`563.9 tok/s`** `SmolLM2-135M` · **`269.4 tok/s`** `360M` · **`120.2 tok/s`** `TinyLlama-1.1B` (`70.0 GB/s`) | `>2 GiB` streaming (`SmolLM2-1.7B`, `Llama-3.2-3B`) + `WebNN` NPU/GPU/CPU |
| **[Xbox One S (UWP)](docs/ports/xbox-one-s.md)** | **`545.99 GFLOP/s`** `SGEMM` · **`17,577.2 tok/s`** `2M` QAT · **`2,562.2 tok/s`** `25M` QAT (`S=128`) | **`807.2 tok/s`** `13M` CPU / **`727.7 tok/s`** `D3D12 Burst` · **`3,119.5 tok/s`** `13M` prefill | **`341.4 tok/s`** `135M T158` · **`49.7 tok/s`** `1.1B Q4_0` · **`29.1 tok/s`** `Llama-3.2-3B` · **`15.0 tok/s`** `Mistral-7B` | Cross-compiled & signed MSIX on macOS (`5120 MB` Game Mode) |
| **2013 Laptop (`GK208 + HD4K`)** | **`1,721 tok/s`** `13M` Dual-GPU QAT · **`709 tok/s`** `25M` Dual-GPU QAT | **`1,226.8 tok/s`** `13M` `740M` · **`1,224.9 tok/s`** `CPU INT8` · **`389.6 tok/s`** `HD 4000` | **`60.4 tok/s`** `SmolLM2-135M Q4_0` · **`15.8 tok/s`** `TinyLlama-1.1B Q4_0` | Full breakdown in Sections 2–4 below |

---

## 2. 2013 Laptop Ongoing Benchmarks: Initial Baseline -> Latest Peak (Waves 17–23)

Ongoing native **Shale** (`T158` + `ReLU^2`) benchmarks tracked from Wave 1 (or initial introduction) through **Wave 23**, keeping initial baselines visible alongside latest peaks to show end-to-end engineering progress:

| Benchmark (`Shale-13M` / `25M` / `50M` / `110M` `T158`) | Initial Baseline | **Latest Measured (`Waves 17–23`)** | Latency / Memory | Total Gain |
| :--- | :---: | :---: | :---: | :---: |
| **`13M` GT 740M (`Mega Burst` / `1-Step`)** | `212.92 tok/s` *(W1 Mega)* | **`1,226.83` / `813.96 tok/s`** | **`0.82`** / `1.23 ms/tok` (`25.8%` BW) | **`5.76x` / `3.82x`** |
| **`13M` CPU (`SSSE3 INT8 2T` / `AVX1 4T`)** | `197.19 tok/s` *(W1 AVX1 4T)* | **`1,224.86` / `717.43 tok/s`** *(W11)* | **`0.82`** / `1.39 ms/tok` | **`6.21x` / `3.64x`** |
| **`13M` Intel HD 4000 (`1-WG Burst` / `Mega`)** | `14.35 tok/s` *(W1 SLM)* | **`389.55` / `302.98 tok/s`** | `2.57` / `3.30 ms/tok` | **`27.15x` / `21.11x`** |
| **`13M` `128`-Tok Prefill (`740M` / `CPU` / `HD4K`)** | `934.05` / `813.48` / `293.64` *(W16)* | **`1,215.95` / `1,141.07` / `400.52 tok/s`** | `105.27` / `112.18` / `319.58 ms` | **`+30.2%` / `+40.3%` / `+36.4%`** |
| **`13M` `ctx=512` (`740M FP16` / `HD4K FP32/FP16/INT8`)** | `316.65` / `86.64` / `26.33` / — *(W16)* | **`687.06` / `172.40` / `133.72` / `109.60 tok/s`** | `1.25` / `2.50` / `1.25` / **`0.70 MB`** | **`2.17x` / `1.99x` / `5.08x`** |
| **`13M` `ctx=1024` (`740M FP32/FP16` \| `HD4K FP32/INT8`)** | *new ceiling (W17)* | **`381.84 / 377.34`** \| **`93.49 / 54.15 tok/s`** | `2.50 MB` \| **`1.41 MB`** | Verified `1024` ceiling |
| **`Shale-25M` (`740M Burst` / `Mega` / `HD4K Burst`)** | `609.62` / `478.16` / `209.24` *(W16)* | **`609.62` / `518.62` / `234.16 tok/s`** | `1.64` / `1.93` / `4.27 ms/tok` | **`+8.5%` Mega / `+11.9%` HD4K** |
| **`Shale-50M` (`CPU INT8 4T` / `740M Burst` / `HD4K Burst`)** | *new in W23 (`d=576, L=14`)* | **`369.87`** / **`354.57`** (`Mega 318.25`) / **`129.26 tok/s`** | `2.70` / `2.82 ms/tok` (`11.17 MB` active) | Dual-GPU `--grad-ckpt`: **`366–370`** (`290` @ `S=256 B=4`) |
| **`Shale-85M` (`CPU INT8 4T` / `740M Burst` / `HD4K Burst`)** | *new in W24 (`d=704, L=16`)* | **`262.87`** / **`249.93`** (`Mega 223.80`) / **`85.14 tok/s`** | `3.80 ms/tok` (`17.35 MB` active, `35.5%` BW) | Inference-only (`err=-4` `2 GB` VRAM train wall) |
| **`Stress-110M` CPU (`SSSE3 INT8 4T`)** | `41.39 tok/s` *(W1 AVX1 4T)* | **`447.87 tok/s`** *(W14 peak)* | `2.23 ms/tok` | **`10.82x`** |
| **`Stress-110M` GT 740M (`Mega Burst` / `1-Step`)** | `61.04 tok/s` *(W1 Fused)* | **`349.17` / `300.80 tok/s`** *(W14 `352.25`)* | **`38.6%` HW BW** (`4.95 GB/s`) | **`5.72x` (`5.77x` peak)** |
| **`Stress-110M` Intel HD 4000 (`1-WG Burst`)** | `3.08 tok/s` *(W1 SLM)* | **`110.99 tok/s`** | `9.01 ms/tok` | **`36.04x`** |
| **`13M` QAT Training (`AdamW` / `Muon ga=8`)** | `542 tok/s` *(W1 `740M`)* | **`1,721` (`QAT Dual 5+3`) / `1,218–1,351` (`Dual PWM`)** / `954 tok/s` | **`561.51 ms`** (`740M`) + **`71.0 GFLOP/s`** (`HD4K`) | **`3.18x` burst / `2.34x` sustained** |
| **`25M` QAT Training (`S=128` \| `S=256` Dual)** | *new in W20/W21* | **`709` (`4+2`) / `645–698 tok/s` (`Dual PWM`, `S=256 ga=8`)** | `600` (`S=128`) / `506` (`S=256` 1-GPU) | **`+40.1%` (`4+2`) / `+28%–38%` sustained** |

```mermaid
xychart-beta
    title "How Far We Came: Wave 1 Baseline vs Latest Peak Inference (tok/s)"
    x-axis ["13M 740M", "13M CPU", "13M HD4K", "110M CPU", "110M 740M", "110M HD4K"]
    y-axis "Tokens / Sec" 0 --> 1250
    bar [212.9, 197.2, 14.4, 41.4, 61.0, 3.1]
    bar [1226.8, 1224.9, 389.6, 447.9, 349.2, 111.0]
```
*Bars (left to right): **Bar 1** = Wave 1 initial baseline, **Bar 2** = Latest measured peak (`Shale T158`).*

> **Wave 22 Dual-GPU + Thermal Auto-Rebalancing Speedup (`docs/27`)**: Runs `GT 740M` PTX + `Intel HD 4000` OpenCL 1.2 (`-DSIL_PORTABLE_CL`, `priv_spill = 0 B`, `60.4–71.0 GFLOP/s`, `max_err = 0.000000` on `--train-check-dual`) concurrently on asymmetric `grad_accum` microbatches with **bit-exact** `loss`/`gnorm` parity, fixed `WaitForSingleObject(INFINITE)` join, and EMA thermal PWM auto-rebalancing (`5+3 <-> 4+4`): **`1,470 tok/s`** FP32 / **`1,721 tok/s`** QAT burst (**`+27.9%`**) and **`1,218–1,351 tok/s`** sustained (`13M`), plus **`709 tok/s`** (`+40.1%`) / **`645–698 tok/s`** sustained (`25M` `S=256`).
>
> **Wave 23 Activation Gradient Checkpointing & `Shale-50M` Fit (`docs/28`)**: `--grad-ckpt` recomputes per-layer forward activations (`run_layer_fwd`) during backward (`--train-check 259.5 GFLOP/s`), enabling **`50M`** (`d=576, L=14`, `52.9M` total / `50.6M` non-emb) training inside `2 GB` GT 740M VRAM at `323 tok/s` (1-GPU `ga=2`) and **`366–370 tok/s` (`Dual-GPU` `ga=4, 3+1`)**. Also measured `--dual-fp16` (`1,659` vs `1,693` on `13M`, `894` vs `940` on `25M`); FP32 DMA sync stays default ([`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md)).

---

## 3. 2013 Laptop Wave 19: Real Pretrained External GGUF Inference (`--import-gguf`)

Zero-dependency `--import-gguf` + `BPE2` (`GPT-2` / `SentencePiece`) + `SIL_FLAG_SILU` SwiGLU verified `100% EXACT` across CPU Scalar, CPU AVX1, GT 740M (`Fused` / `2-SMX Megakernel` / `Burst`), and Intel HD 4000 (`SLM` / `1-WG Mega` / `KV-FP16` / `KV-INT8`) on real Hugging Face weights (`ctx = 512`, `temp = 0.0`):

| Model & Quant (`--import-gguf`) | `CPU AVX1` (`2T/4T`) | `HD 4000` (`SLM`) | `GT 740M Fused` | `GT 740M 2-SMX Mega` | Prefill Peak | `--verify` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M-Instruct`** (`Q8_0 -> Q4_0`, `72.28 MB` active) | `27.43 tok/s` | `17.50 tok/s` | `59.64 tok/s` | **`60.38 tok/s`** | **`157.79 tok/s`** (`gt740m`, `42` tok) | **`17/17` (`100% EXACT`**, `<= 0.000059`) |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0` lossless, `555.27 MB` active) | `3.88 tok/s` | — | **`15.79 tok/s`** | *(fallback -> `gt740m`)* | **`20.97 tok/s`** (`gt740m`, `43` tok) | Identical greedy text `gt740m` vs `cpu` |

*(Unlike `T158` (`1.60 bpw`), where `SSSE3 pshufb` INT8 LUT reads `3.47x` fewer bytes than `Q4_0` so CPU outruns the GT 740M's `64`-bit DDR3 bus, real `Q4_0` (`4.50 bpw`) pretrained weights invert the ranking back to the discrete GPU, beating CPU AVX1 by **`2.20x`** on `SmolLM2-135M` and **`4.07x`** (`4.82x` prefill) on `TinyLlama-1.1B`. Native Shale models remain Priority #1; see [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) for optional external-model tuning notes.)*

---

## 4. 2013 Laptop Wave 18: Industry Small-LLM Shape Benchmarks (`--bench-shapes`, `135M` to `1.1B`)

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

## 5. Hardware Benchmarking & Profiling Citations

| Metric / Methodology | Reference & Source | How Shale Applies It (`src/bench/bench.c`, `src/train/train.c`) |
| :--- | :--- | :--- |
| **Roofline Bandwidth & `% HW BW`** (`active_bytes * tok/s`) | **Williams, Waterman & Patterson (2009)**, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"*, Communications of the ACM, [`doi:10.1145/1498765.1498785`](https://doi.org/10.1145/1498765.1498785) | Measures effective DDR3 bandwidth (`active_bytes * tok/s`) against hardware ceilings (`GT 740M = 12.83 GB/s`, `HD 4000 = 12.59 GB/s`). |
| **OpenCL Hardware Event Profiling** (`--profile`, `clGetEventProfilingInfo`) | **Khronos Group**, [*OpenCL Registry & Specification*](https://registry.khronos.org/OpenCL/) | Nanosecond GPU command-queue timestamps (`CL_QUEUE_PROFILING_ENABLE`) attributing Step-2 training time across `SGEMM`, `Attention`, `GradNorm+AdamW`, `Norm+RoPE+GLU+Emb`, and `QAT+CE`. |
| **Autoregressive Decode Benchmarking** (`tok/s`, `ms/tok`, `Q4_0` Baseline) | **Georgi Gerganov / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** | Standardized single-stream token generation throughput reporting (`tok/s`, `ms/tok`), `GGUF` format import, and block-32 `Q4_0` baseline. |
| **Speculative Decoding & `SSD` Metrics** | **Leviathan, Kalman & Matias (2022)**, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192); **Stanford / Princeton / Together AI (2026)**, [`arXiv:2603.03251`](https://arxiv.org/abs/2603.03251); **Hugging Face Blog**, [*"Assisted Generation"*](https://huggingface.co/blog/assisted-generation) | Reports draft acceptance rate (`accept`), async `SSD` lookahead bonus hits (`ssd`), and end-to-end heterogeneous `tok/s` with `100% EXACT` greedy verification. |
| **Exact Activation-Sparsity Metric** (`FFN_sparsity`) | **Song et al. (2023/2024)**, *PowerInfer* ([`arXiv:2312.12456`](https://arxiv.org/abs/2312.12456)) & *Turbo Sparse* ([`arXiv:2406.05955`](https://arxiv.org/abs/2406.05955)) | Measures live fraction of inactive (`ReLU^2 <= 0`) FFN channels skipped during inference (`--bench`). |

For complete citations across all algorithms, kernels, and benchmarks, see [`docs/REFERENCES.md`](docs/REFERENCES.md).
