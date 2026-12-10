# Shale

> *Squeezing liquid fuel out of 2013 silicon.*

**Shale** is a zero-dependency C + AVX1 + OpenCL/Kepler PTX language model training and inference engine built from scratch for constrained 2013 laptop hardware (**priority #1: native BitNet `T158` + sparse `ReLU^2` models**, plus **`--import-gguf`** compatibility for pretrained Hugging Face GGUF weights):

- **CPU**: Intel Core i5-3337U (Ivy Bridge, 2C/4T, AVX1 + F16C + SSE4.2, no AVX2/FMA3)
- **dGPU**: NVIDIA GeForce GT 740M (Kepler GK208, `sm_35`, 2 SMX / 384 cores, 2 GB 64-bit DDR3, `12.83 GB/s`)
- **iGPU**: Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs, 64 KB SLM, `12.59 GB/s` 4 KB zero-copy)

On decade-old mobile DDR3 silicon (`12.83 GB/s` GPU), Shale reaches **`1,226.83 tok/s`** (`5.76x` vs Wave 1 `212.92`, **`0.82 ms/tok`**) on `13M T158` (`GT 740M Mega Burst`), **`1,224.86 tok/s`** (`6.21x` vs Wave 1, `1,141.07 tok/s` `K=4` prefill) on `CPU SSSE3 INT8`, **`389.55 tok/s`** (**`27.15x`** vs Wave 1 `14.35`, **`2.2%` CPU `dGPU=NO`**) on **Intel HD 4000 `1-WG` FlashAttention**, **`1,721 tok/s` QAT burst / `1,218–1,351 tok/s` sustained** (`13M`), **`635–709 tok/s`** (`25M`), & **`370 tok/s`** (`50M --grad-ckpt`) via **Dual-GPU (`GT 740M + HD 4000`) asymmetric training**, and **`17.09x` lower WikiText-103 PPL** (`58.16`, **`1.820 Organic BPB` / `64.35 PPL`** on `25M-v3` & **`24/24 BLiMP` / `48/64 GenBench`** on `13M-v3-8K`) alongside **`PPL = 9.34` (`0.850 BPB`)** on TinyStories — plus **`100% EXACT` GGUF inference** across **`SmolLM2-135M/360M`**, **`Baguettotron-321M`**, **`MiniCPM5-1B`** (`head_dim=128`), and **`TinyLlama-1.1B`**.

> New to the repo? Start with [`AGENTS.md`](AGENTS.md) for repo layout and rules, [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) for Wave 1 -> latest speeds, [`MODEL-QUALITY.md`](MODEL-QUALITY.md) for `BPB`/`PPL`/`BLiMP`/`StoryCloze` (including Shale vs GGUF comparisons), and [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) for GGUF commands. **Full repository documentation index: [`docs/TOC.md`](docs/TOC.md).**

---

## Latest Model Layout & Current Snapshot

```mermaid
flowchart TD
    IN["Byte-Level BPE Token ID (BPE1 V=4096/8192 | BPE2 GGUF) -> token_emb"] --> BLK["L x Transformer Block (2M | 13M | 25M | 50M | External GGUF)"]
    BLK --> ATTN["RMSNorm -> GQA Q/K/V -> RoPE -> Causal Attn -> Optional SubLN -> Wo + Residual"]
    ATTN --> FFN["RMSNorm -> Gate W1 / Up W3 -> ReLU^2 Sparse Skip (Shale) or SiLU (GGUF) -> W2 + Residual"]
    FFN --> OUT["Final RMSNorm -> lm_head -> CPU AVX1/INT8 | GT 740M Fused & Megakernel | HD 4000 1-WG"]
```

| Workload / Model | Wave 1 / Initial Baseline | **Latest Peak / Result** |
| :--- | :---: | :--- |
| **`13M T158` GT 740M (`Mega Burst` / `1-Step` / `ctx=512`)** | `212.92 tok/s` *(W1 Mega)* | **`1,226.83`** (`0.82 ms`, **`5.76x`**) / **`813.96`** / **`687.06 tok/s`** (`KV-FP16`) |
| **`13M T158` CPU `SSSE3` INT8 (`2T` / `K=4 Prefill`)** | `197.19 tok/s` *(W1 AVX1)* | **`1,224.86 tok/s`** (**`6.21x`**, `0.82 ms`) / **`1,141.07 tok/s`** prefill |
| **`13M T158` Intel HD 4000 (`1-WG Burst` / `Prefill`)** | `14.35 tok/s` *(W1 SLM)* | **`389.55 tok/s`** (**`27.15x`**, `2.2%` CPU `dGPU=NO`) / **`400.52`** prefill |
| **`13M` & `25M` QAT Training (`GT 740M + HD 4000`)** | `542 tok/s` *(W1 `740M`)* | **`1,721` burst / `1,218–1,351` sust.** (`13M`) \| **`709` (`+40.1%`) / `645–698 tok/s`** (`25M`, thermal PWM) |
| **`Shale-25M T158`** (`13.39 MB`, `d=448, L=12`) | `478.16` `Mega` / `209.24` `HD4K` | **`609.62 tok/s`** (`740M Burst`, **`518.62`** `Mega`) / **`602.98`** (`CPU INT8`) / **`234.16`** (`HD4K`) |
| **`Shale-50M` & `85M T158`** (`11.17` / `17.35 MB` act.) | *W23–W24 (`--grad-ckpt`)* | **`50M`: `369.87`** (`INT8`) / **`354.57`** (`740M`) / **`129.26`** (`HD4K`) \| **`85M`: `262.87` / `249.93` / `85.14 tok/s`** |
| **`Stress-110M T158`** (`CPU INT8 4T` / `740M` / `HD4K`) | `41.39` / `61.04` / `3.08 tok/s` | **`447.87`** (**`10.82x`**) / **`352.25`** (**`5.77x`**) / **`110.99 tok/s`** (**`36.04x`**) |
| **Native Organic Quality (`25M-v3` \| `13M-v3-8K` \| `13M-15K`)** | `13M PPL 90.43` \| `2M 54.87` | **`25M-v3`: `1.820 BPB` (`64.35` Org, `58.16` WT103)** \| **`13M-v3-8K`: `1.828 BPB`, `24/24` BLiMP, `48/64` Gen64** \| **`13M-15K`: `0.850` TS `BPB`** |
| **External Pretrained GGUFs (`2024–2026`, `--import-gguf`, `Q4_0`)** | *Waves 19–20* | **`SmolLM2-135M`: `60.38`** (`1.646` Org `BPB`) \| **`360M`: `24.22`** (`1.531`) \| **`Baguettotron-321M`: `23.79`** \| **`MiniCPM5-1B` (`May 2026`): `16.12 tok/s`** (`1.901`) \| **`TinyLlama-1.1B`: `15.79`** |
| **Industry Shape Sweep (`--bench-shapes`, `T158` / `Q4_0`)** | *new in Wave 18* | **`SmolLM2-135M`: `212.09`** \| **`Qwen2.5-0.5B`: `83.18`** \| **`TinyLlama-1.1B`: `47.88 tok/s` `T158`** (`99.6%` BW `Q4_0`) |

---

## Highlights

- **Bespoke `T158` (`1.60 bpw`) + `T-MAC` / `T2+T3` Split-Byte Engine**: Eliminates weight-activation multiplies via `16 KB` L1d-blocked `SSSE3 pshufb` INT8 LUTs on CPU (`--fast-int8`, `K=4` batched prefill) and a `9 + 27` float SLM LUT on GT 740M & Intel HD 4000 (`0` FMAs, `0` divisions), paired with exact **`ReLU^2` `W3` zero-skipping** (`50%–79.6%` sparsity, `100% EXACT`) and adaptive sparse `W2^T`.
- **Hardware-Resident Persistent Megakernels & FlashDecoding**: Specialized `gk208_megakernel_{t158,q4,fp32}` (`2-SMX`, inline Kepler PTX `shfl.down.b32` / `ld.global.nc.v4`, `KV-FP16`, Burst, negative-`n_steps` prefill) and `hd4000_megakernel_*` (`1-WG` `64 KB` SLM tiled FlashAttention, native `KV-INT8`, `4 KB` zero-copy at **`2.2%` CPU**, `dGPU=NO`), plus heterogeneous 2-way/3-way speculative decoding (`322.63 tok/s`).
- **Dual-GPU Thermal-Rebalanced QAT Trainer, `--grad-ckpt`, & `--orpo`**: Vectorized `LDS.128`/`STG.128` `sgemm128` (**`259.5 GFLOP/s`**, `0 B` spill), OpenCL 1.2 `-DSIL_PORTABLE_CL` Intel HD 4000 worker (`71.0 GFLOP/s`, `WaitForSingleObject(INFINITE)` fix, `--train-check-dual`) with thermal PWM rebalancing (`5+3 <-> 4+4`), **`--grad-ckpt`** (`50M` inside `2 GB` VRAM @ `370 tok/s`), `S<=256` doc-masked Attention, `.siltok` cache, BitNet STE QAT (`--qat-after N`), `WSD` / `AdamW` / `Muon NS5`, `.silckpt` resume, replay `--sft`, & zero-reference **`--orpo`**.
- **Clean Modularity, `Organic v3/v4` (`8K` BPE), BM25 `--rag`, & `--eval-useful`**: **Shale-bespoke** [`src/core/`](src/core/) (`O(N log N)` BPE), [`src/layers/`](src/layers/) *(intrinsic deferral)*, [`src/compat/`](src/compat/) (`--import-gguf`, `head_dim=128`), [`src/runtime/rag.c`](src/runtime/rag.c) (zero-dependency ISO C99 BM25 `--rag` + `--no-repeat-ngram`), geo-stub-purged `FineWeb-Edu` organic data + `8K` BPE (`+11.57%`) + replay SFT/ORPO ([`scripts/fetch_organic_corpus.ps1`](scripts/fetch_organic_corpus.ps1)), `--min-p` + stop-buffered streaming, **`10 GB`** hygiene, `--eval` (`GenBench 64`) + `--eval-useful` [`src/eval/`](src/eval/), & green **6-job** CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Build & Quick Start

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
# Portable ISO C99 build (zero SIMD / zero OpenCL): make PORTABLE=1
```

```powershell
# Self-test, backend list & parity verification
.\build\shale.exe --backends
.\build\shale.exe --self-test
.\build\shale.exe --verify models\shale_13m_15k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil

# Benchmark throughput, battery efficiency, or 135M-1.1B industry shapes
.\build\shale.exe --bench models\shale_13m_15k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil
.\build\shale.exe --bench-power models\shale_13m_15k_best_t158.sil 2
.\build\shale.exe --bench-shapes

# Evaluate quality (PPL, BPB, BLiMP, StoryCloze) & chat on native Shale models
.\build\shale.exe --eval models\shale_13m_15k_best_t158.sil models\tokenizer.silbpe data\corpus.txt --fast-int8
.\build\shale.exe --chat models\shale_13m_sft5k_t158.sil models\tokenizer.silbpe --backend cpu_int8 --kv fp16 --ctx 512 --tokens 80 --temp 0.0

# Import & run external Hugging Face GGUF models (full steps in EXTERNAL-MODELS.md)
.\build\shale.exe --import-gguf models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf models\tinyllama_1b_q4.sil models\tinyllama_1b.silbpe --quant q4_0 --ctx 512

# Share models/ and data/ with other Shale devices on your LAN (read-only HTTP + Range resume)
powershell -ExecutionPolicy Bypass -File .\scripts\serve_files.ps1 -Port 8080
```

---

## Documentation

- **Full Index & All 29 Engineering Wave Docs**: [`docs/TOC.md`](docs/TOC.md)
- **Contributor Rules & Repo Layout**: [`AGENTS.md`](AGENTS.md)
- **Active Speed Benchmarks (`Wave 1 -> Wave 24`)**: [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) *(historical archive: [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md))*
- **Model Quality (`Wave 1 -> Active`, `BPB`, `BLiMP`, `StoryCloze`)**: [`MODEL-QUALITY.md`](MODEL-QUALITY.md) *(historical archive: [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md))*
- **External GGUF Models Guide & Results**: [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md)
- **Architecture & Binary Spec**: [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) | [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md)

---

## License

Released under the [MIT License](LICENSE).
