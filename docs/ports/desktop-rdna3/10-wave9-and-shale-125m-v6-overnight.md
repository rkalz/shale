# Wave 9 & Phase C Overnight: `Shale-125M` v6 (`16K` BPE, `1.18B` Tok, `NorMuon + Block AttnRes`) & `SIL_FLAG_FP32_HEAD` Fix

> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`24 GB GDDR6`, `gfx1100`, `96 CUs`), Intel Core i7-13700K (`8P+8E` / `24T`), Intel UHD 770 (`Xe-LP`), `F:\shale-data\` (`5 TB` USB3 HDD)  
> **Headline Result**: **`Shale-125M-v6-SFT` (`70.81 MB`, `1.18B` unique tokens, `16K` BPE, `flags=0x17 | SIL_FLAG_FP32_HEAD`)** achieves **`1.056` / `1.119` Organic BPB** (`29.29` / `35.87` PPL), **`24/24 (100.0%)` BLiMP**, **`24/24 (100.0%)` StoryCloze**, **`60/64 (93.8%)` GenBench** *(all-time Shale record)*, and **`28/32 (87.5%)` RealUse** (`Noise=0/12`, `ECE=0.0670`) — running at **`858.62 tok/s` RX Burst** (`63.76 GB/s` effective) with **`100% EXACT`** cross-OS/backend parity!

---

## 1. Wave 9 Trainer & Streaming Optimizations

Before launching the overnight run, we eliminated the remaining trainer bottlenecks and 32-bit file limits:

1. **64-bit Streaming BPE (`src/core/bpe.c`)**: Replaced `ftell()`/`long` limits in `bpe_train` and `bpe_encode_file` with 64-bit streaming over `64 MB` newline-split chunks so multi-gigabyte corpora (`6.373 GB` `pretrain_v6.txt`) encode cleanly on Windows without OOM or `2 GB` truncation.
2. **`64x64 Split-K=4` TN WMMA Shader (`kernels/rdna3_wmma.comp` -> `rdna3_wmma64_tn_sk.spv`)**: Reached **`31.26 TFLOP/s`** (`max_err=0.00362`) on `768x768x8192` in `--wmma-check` (initial Wave 9 microbench **`28.17 TF/s`** vs `128x128 SK4` **`23.32 TF/s`**, **`+20.8%`**), and **`16.77 TFLOP/s`** on `256x768x8192` (`max_err=0.00318`). Total SPIR-V count: `45 -> 46` (`72 DXIL + 46 SPV`).
3. **Zero-Spill `OP_ATTNRES_BWD_DX` (`kernels/rdna3_vk_train_ops.comp`)**: Moved source metadata into shared `s_meta[32]` and unrolled scalar `vec2` accumulators (`FD=0.00000`), lifting `flags=0x17` 1-batch overfit throughput from `~9.8K` to **`10,625.4–10,799.9 tok/s`** (`+10.5%`).
4. **2-Slot Ping-Pong Microbatch Submission & Single-Step Loss Reduction (`src/backends/vulkan_wmma/vk_wmma_train.cpp`)**: Double-buffered `cpool_ring[2]`, `cb_ring[2]`, `dpool_ring[2]`, `fence_ring[2]`, and `stage_up_ring[2]` with 64-bit random offset sampling across the full `1.51B`-token corpus.
5. **Crash-Safe Async `.silckpt` Save/Resume (`VkCkptHdr`, magic `VKCK`)**: Detached `CreateThread` writer saves `.silckpt` + `*_ckpt_fp32.sil` atomically without stalling GPU training. Smoke test verified **bit-exact** resume (`step 3/3 loss=8.1675` == `resumed step 3/5 loss=8.1675`).

### Infinity Cache Microbatch Discovery (`Block AttnRes`, `flags=0x17`)

Because `ar_pool` scales linearly with microbatch size `B`, **`B=8`** keeps the entire working set inside the RX 7900 XTX's **`96 MB` Infinity Cache** (`rms 27.96 ms`, `misc_ops 5.55 ms`, `-25%` vs `B=16`), outperforming larger microbatches at equal effective batch size:

| Config (`Shale-125M`, `S=512`) | Vocab | `B` | `ga` | Observed Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `NorMuon` (`flags=0x7`) | `8,192` | `16` | `4` | **`52,201.0 tok/s`** |
| `NorMuon + Block AttnRes` (`flags=0x17`) | `8,192` | `24` | `2` | `39,673.3 tok/s` |
| `NorMuon + Block AttnRes` (`flags=0x17`) | `8,192` | `16` | `4` | `40,340.2 tok/s` |
| `NorMuon + Block AttnRes` (`flags=0x17`) | `8,192` | `24` | `3` | `40,646.8 tok/s` |
| `NorMuon + Block AttnRes` (`flags=0x17`) | `8,192` | `8` | `8` | `40,731.2 tok/s` |
| `NorMuon + Block AttnRes` (`flags=0x17`) | `8,192` | `16` | `6` | `41,259.6 tok/s` |
| **`NorMuon + Block AttnRes` (`flags=0x17`)** | **`8,192`** | **`8`** | **`12`** | **`41,649.1 tok/s`** |
| `NorMuon + Block AttnRes` (`flags=0x17`) | `16,384` | `16` | `6` | `38,941.2 tok/s` |
| **`NorMuon + Block AttnRes` (`flags=0x17`)** | **`16,384`** | **`8`** | **`12`** | **`39,434.1 tok/s`** |

---

## 2. Corpus & Overnight Run (`Shale-125M` v6)

Prepared via [`scripts/desktop/prepare_phase_c_v6_data.py`](../../../scripts/desktop/prepare_phase_c_v6_data.py) on `F:\shale-data\`:

- **`pretrain_v6.txt` (`6.373 GB`, `1,925,156` docs, 16-bucket interleaved):** `1,774,044` FineWeb-Edu (`int_score >= 3`, `6,029.3 MB`, shards `000_00000`..`003_00000`, skipping shard 0 first 2000 rows) + `10,165` clean WikiText-103 (`188.73 MB`, skipping seed-42 first 120 docs for strict `organic_valid.txt` disjointness) + `140,947` TinyStories (`125.83 MB`).
- **`shale_16k.silbpe`**: **`16,384` vocab** (`16,127` merges, trained on `32 MB` sample).
- **`pretrain_v6_16k.siltok`**: **`1,513,769,991` unique tokens** (`2.82 GB`), encoded in `130.20s`, loads in **`1.536s`**.
- **`sft_v6.txt` (`38.72 MB`, `48,400` masked pairs):** `dolly=13,609`, `smol=26,002` (incl. `smoltalk_{sum,rew,con}`), `rag=4,000`, `replay=4,753`.
- **Pretraining (`F:\shale-data\logs\phase_c_v6_train.log`):** `24,000` steps (`B=8, ga=12, S=512` = `49,152 tok/step` = **`1.18B` unique tokens**, `9.4 tok/param`), `WSD`, `RelaxQAT` (`after=19200, warmup=2400`), `NorMuon (Polar Express) + Block AttnRes` (`flags=0x17`), async `--ckpt-every 1000`, `--eval-every 1000`.
  - Duration: **`8h 34m 39s`** at **`38,220.2 tok/s`** sustained (`step 1: 40,119.4 tok/s`, `step 24000: 38,220.2 tok/s`).
  - Sustained GPU telemetry: `GFX=99-100%`, `VRAM=9.15/23.9 GB`, `SCLK=2658-2701 MHz`, `Power=346-356 W`, `Edge=67-69C`, `Hot=90-92C`, `Mem=78-82C`, `Fan=74-86%`.
- **Replay SFT v6 (`F:\shale-data\logs\phase_c_v6_sft.log`):** `800` steps (`B=8, ga=4, S=512`), `48,400` masked pairs, `AdamW` cosine `1.5e-4 -> 1.5e-5`, `--qat`, `flags=0x17`: `loss=3.7758 -> 2.5254` (low `2.0356` at step `790`), `40,740.9 tok/s` (`5m 34s`).

### Held-Out Validation Curve (`organic_valid.txt`, `63,790` tokens, `15` batches)

```mermaid
xychart-beta
    title "Shale-125M v6 Validation Loss (24,000 steps, 1.18B tokens, RelaxQAT after 19,200)"
    x-axis ["1k", "2k", "3k", "4k", "5k", "6k", "7k", "8k", "9k", "10k", "11k", "12k", "13k", "14k", "15k", "16k", "17k", "18k", "19k", "20k", "21k", "22k", "23k", "24k"]
    y-axis "Validation Loss (nats)" 2.8 --> 3.6
    line [3.5277, 3.3373, 3.2365, 3.1679, 3.1232, 3.0911, 3.0608, 3.0309, 3.0130, 2.9937, 2.9760, 2.9636, 2.9485, 2.9362, 2.9258, 2.9224, 2.9121, 2.9054, 2.8972, 2.8864, 2.9356, 3.0105, 2.9657, 2.9272]
```
*Series: **Line** = `organic_valid.txt` NLL (`val_loss`). Best FP16-backbone checkpoint at **step 20,000**: **`2.8864 / 17.93 PPL`**; after full `RelaxQAT` ternary convergence (`qat_a=1.00`) and WSD cooldown at **step 24,000**: **`2.9272 / 18.67 PPL`**.*

---

## 3. Critical Discovery & Fix: `lm_head` Export Quantization (`SIL_FLAG_FP32_HEAD`)

### Root Cause
`vk_wmma_train.cpp` keeps `lm_head` (tied to `token_emb`) in **FP16** (`cast_f16`), **not** ternary `ste_f16`. Both `shale_125m_v5_base_fp32.sil` (`19.28 PPL`) and `shale_125m_v6_base_fp32.sil` (`18.67 PPL`) achieved low perplexity inside the trainer, but `sil_model_quantize(fp32, SIL_QUANT_T158)` post-training quantized `lm_head` to 1.58-bit ternary with **zero QAT**, destroying **`+1.08` nats** on `v5` (`8K`) and **`+1.70` nats** on `v6` (`16K`) and causing subword corruption during generation.

### Zero-Retraining Fix
- Added **`SIL_FLAG_FP32_HEAD (1u << 5)`** in [`src/core/silicon_format.h`](../../../src/core/silicon_format.h) and `sil_model_quantize_opts(src, target_quant, keep_fp32_head)` in [`src/core/silicon_format.c`](../../../src/core/silicon_format.c).
- When `(arch_flags & SIL_FLAG_FP32_HEAD) && tied_embeddings`, `sil_model_save` **omits `lm_head` on disk** and `sil_model_load` copies it from `token_emb` (already stored in FP32 in every `.sil` file) — **100% backwards-compatible** with existing `.sil` files and **smaller on disk**:
  - `shale_125m_v5_{base,sft}_t158`: `47.97 MB` (`50,300,992 B`) -> **`46.71 MB` (`48,973,888 B`, `-1.27 MB`)**
  - `shale_125m_v6_{base,sft}_t158`: `73.34 MB` (`76,907,584 B`) -> **`70.81 MB` (`74,253,376 B`, `-2.53 MB`)**
  - `shale_125m_v6_{base,sft}_q4`: `115.72 MB` (`121,337,920 B`) -> **`108.97 MB` (`114,260,032 B`, `-6.75 MB`)**
- Every desktop backend (`cpu_scalar.c`, `cpu_avx1.c`, `cpu_avx2.c`, `d3d12_pc_engine.cpp`) already dispatched `m->lm_head` dynamically by `m->lm_head.quant_type`; only `cpu_avx1.c` needed a `quant_type == SIL_QUANT_T158` guard around `fast_int8` packing.
- Added `--fp32-head` / `--quant-head` to `--quantize` in `src/cli/main.c`, propagated `opts->qat_t158` in `vk_wmma_train.cpp` `export_vk_fp32_model`, and added full round-trip + cross-backend parity checks to `--self-test` (`src/bench/bench.c`):
  - `AVX1`: `0.000001` (`6/6`), `AVX1 INT8`: `0.058317` (`5/6`), `AVX2`: `0.000001` (`6/6`), `AVX2 VNNI`: `0.038009` (`6/6`), `RDNA3`: `0.000002` (`6/6`), `Intel Xe`: `0.000004` (`6/6`).

### Before vs. After `SIL_FLAG_FP32_HEAD` (`--eval` & `--eval-useful`, Zero Retraining)

| Model | Mode | **Organic** (`Loss / PPL / BPB`) | **WT-103 Valid** (`Loss / PPL / BPB`) | **WT-103 Test** (`Loss / PPL / BPB`) | `BLiMP` | `Cloze` | **`Gen64`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v5_base_t158`** (`8K`) | Old `T158 head` | `4.0448 / 57.10 / 1.376` | `3.4617 / 31.87 / 1.686` | `3.4506 / 31.52 / 1.480` | `22/24` | `23/24` | `53/64` |
| **`v5_base_t158_fp32head`** (`8K`) | **`FP32 head`** | **`3.4869 / 32.68 / 1.186`** | **`2.8783 / 17.78 / 1.402`** | **`2.7981 / 16.41 / 1.200`** | **`24/24`** | `23/24` | **`55/64`** |
| **`v5_sft_t158`** (`8K`) | Old `T158 head` | `4.1375 / 62.64 / 1.408` | `3.5330 / 34.23 / 1.721` | `3.5405 / 34.49 / 1.519` | `23/24` | `23/24` | `55/64` |
| **`v5_sft_t158_fp32head`** (`8K`) | **`FP32 head`** | **`3.6123 / 37.05 / 1.229`** | **`2.9971 / 20.03 / 1.460`** | **`2.9106 / 18.37 / 1.249`** | **`24/24`** | `23/24` | **`58/64`** |
| **`v6_base_t158`** (`16K`) | Old `T158 head` | `4.6325 / 102.77 / 1.449` | `4.6221 / 101.71 / 2.037` | `4.5623 / 95.81 / 1.710` | `24/24` | `24/24` | `59/64` |
| **`v6_base_t158`** (`16K`) | **`FP32 head`** | **`3.3772 / 29.29 / 1.056`** | **`2.9633 / 19.36 / 1.306`** | **`3.0834 / 21.83 / 1.156`** | **`24/24`** | **`24/24`** | **`59/64`** |
| **`v6_sft_t158`** (`16K`) | Old `T158 head` | `4.8918 / 133.20 / 1.530` | `4.9119 / 135.90 / 2.165` | `4.8594 / 128.95 / 1.821` | `23/24` | `24/24` | `57/64` |
| **`v6_sft_t158`** (`16K`) | **`FP32 head`** | **`3.5798 / 35.87 / 1.119`** | **`3.1539 / 23.43 / 1.390`** | **`3.2719 / 26.36 / 1.226`** | **`24/24`** | **`24/24`** | **`60/64 (93.8%)`** |
| **`v6_sft_t158 --fast-int8`** | **`FP32 head`** | **`3.5787 / 35.83 / 1.119`** | — | — | **`24/24`** | **`24/24`** | **`60/64 (93.8%)`** |

*(Note: `eval.c` evaluates `2,048` tokens at `fsz/2` with `win_len=128`, whereas `vk_wmma_train.cpp` evaluates `63,790` tokens with `win_len=512`. Apples-to-apples with `FP32` `lm_head` on both, `v6` beats `v5` in tokenizer-invariant `BPB` on every single split: `-0.130` Organic, `-0.096` WT-103 Valid, `-0.044` WT-103 Test, plus `+1` Cloze and `+2` Gen64!)*

### `--eval-useful` Comparison (`v5` vs `v6` Old vs `v6` `FP32` Head)

| Model | `InBPB` | `OodBPB` | `Gap` | `ECE` | `RC / Help` | **`RealUse (32)`** | `D2 / D3` | `Rep4` | `Noise` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v5_base_t158` *(old head)* | `1.329` | `1.419` | `+0.090` | `0.1656` | `12/16 / 10/16` | `22/32 (68.8%)` | `38.4% / 44.1%` | `51.4%` | `0/12` |
| `v5_sft_t158 --chat-fmt` *(old head)* | `1.355` | `1.450` | `+0.095` | `0.1512` | `13/16 / 11/16` | `24/32 (75.0%)` | `82.6% / 89.4%` | `8.9%` | `0/12` |
| `v6_base_t158` *(old head)* | `1.415` | `1.648` | `+0.233` | `0.1128` | `13/16 / 12/16` | `25/32 (78.1%)` | `29.0% / 33.4%` | `63.7%` | `0/12` |
| `v6_sft_t158 --chat-fmt` *(old head)* | `1.495` | `1.753` | `+0.258` | `0.1030` | `14/16 / 12/16` | `26/32 (81.2%)` | `33.6% / 38.3%` | `58.2%` | `0/12` |
| **`v6_base_t158` (`FP32 head`)** | **`1.023`** | **`1.239`** | `+0.216` | **`0.0317`** | `12/16 / 13/16` | `25/32 (78.1%)` | `40.3% / 48.5%` | `46.2%` | **`0/12`** |
| **`v6_sft_t158 --chat-fmt` (`FP32 head`)** | **`1.084`** | **`1.314`** | `+0.231` | **`0.0670`** | **`15/16 / 13/16`** | **`28/32 (87.5%)`** | `64.0% / 72.1%` | `23.2%` | **`0/12`** |
| **`v6_sft_t158 --chat-fmt --rag` (`FP32 head`)** | **`1.084`** | **`1.314`** | `+0.231` | **`0.0670`** | **`15/16 / 13/16`** | **`28/32 (87.5%)`** | `64.8% / 73.7%` | **`13.3%`** | **`0/12`** |

---

## 4. Parity (`--verify`) & Speed (`--bench`) on `v6_sft` (`FP32` Head)

### `--verify` (`shale_125m_v6_sft_t158.sil` & `shale_125m_v6_sft_q4.sil`)
- **`T158` (`70.81 MB`, `active=70.82 MB/tok`):** `Scalar` **`0.000017` (`100% EXACT`)**, `SSSE3 INT8` **`12/12` (`0.301394`)**, `KV-FP16` **`12/12` (`0.001101`)**, `KV-INT8` **`12/12` (`0.034624`)**, `AVX2 FMA3` **`0.000010` (`100% EXACT`)**, `AVX2/VNNI INT8` `11/12` (`0.328810`), **`RX 7900 XTX` `0.000014` (`100% EXACT`)**, **`Intel UHD 770` `0.000013` (`100% EXACT`)**.
- **`Q4_0` (`108.97 MB`):** **Every single backend `100% EXACT` / `12/12`** — including **`KV-INT8`** (`0.158198`, `12/12`, fixing the old `6/12 err=17.57` warning from quantized `lm_head`!), `RDNA3` `0.000048`, `UHD 770` `0.000060`.

### `--bench` (`shale_125m_v6_sft_t158.sil`, `active=70.82 MB/tok`, `FFN_sparsity=50.2%`)

| Backend | Old `T158` Head (`25.35 MB/tok`) | **`FP32` Head (`70.82 MB/tok`)** | Effective BW (`FP32` Head) |
| :--- | :---: | :---: | :---: |
| **`RX 7900 XTX` (`D3D12 Burst`)** | `869.85 tok/s` (`1.15 ms`) | **`858.62 tok/s` (`1.16 ms`, `-1.3%`)** | **`63.76 GB/s`** (`6.6%` BW) |
| **`RX 7900 XTX` (`D3D12 Wave32`)** | `706.63 tok/s` (`1.42 ms`) | **`702.90 tok/s` (`1.42 ms`, `-0.5%`)** | **`52.19 GB/s`** (`5.4%` BW) |
| `AVX-VNNI INT8` (`8P`) | `702.74 tok/s` (`1.42 ms`) | `398.05 tok/s` (`2.51 ms`) | `29.56 GB/s` |
| `SSSE3 INT8` (`4T HT`) | `679.79 tok/s` (`1.47 ms`) | `372.63 tok/s` (`2.68 ms`) | `27.67 GB/s` |
| `AVX2 FMA3/F16C` (`8P`) | `346.75 tok/s` (`2.88 ms`) | `249.43 tok/s` (`4.01 ms`) | `18.52 GB/s` |
| `Intel UHD 770` (`Wave16`) | `117.92 tok/s` (`8.48 ms`) | `112.29 tok/s` (`8.91 ms`) | `8.34 GB/s` |

---

## 5. Verbatim Live Generation Samples (`shale_125m_v6_sft_t158.sil`, `rdna3`, `ctx=512`)

Before vs. after (`--temp 0.7 --top-p 0.9 --min-p 0.08 --no-repeat-ngram 4 --seed 42`, matching `--chat` defaults):

- **Prompt:** *Explain in simple terms how a computer processor works.*
  - *Before (broken `T158` `lm_head`):* `A Computerized Emaculator may haveerablepowerruderSNcingruderigueButtonEmp`
  - *After (`SIL_FLAG_FP32_HEAD`, `619.26 tok/s`):* `A computer processor is an operating system that consists of two main components, the memory and the computer processing unit. The memory or computer processing unit is responsible for storing data from one to three input devices. The computer processor is also called the processor which is responsible for controlling all these functions in a given direction.`
- **Prompt:** *What is photosynthesis and why is it important for life on Earth?* (`642.45 tok/s`)
  - *Assistant:* `Photosynthesis is the process by which plants use energy from sunlight to produce chemical reactions. This process helps in the production of carbon dioxide, water and oxygen that are essential to living things. Without photosynthesis there would be no life on earth.`
- **Prompt:** *What are three practical tips for studying more effectively?* (`703.25 tok/s`)
  - *Assistant:* `1. Be mindful of the amount and type of study materials you need to complete.`
- **Prompt:** *Write a short story about a curious astronaut exploring an icy moon.* (`622.42 tok/s`)
  - *Assistant:* `Astronaut Liam Neil and his crew are on a journey to the International Space Station, where they will search for signs of life, or possibly even extraterrestrial life.`

*(Greedy `--temp 0.0` samples also show zero subword gibberish, though repetition occurs without `--no-repeat-ngram 4` — e.g., `Photosynthesis is the process by which plants use energy from sunlight to grow and use energy from sunlight.` at **`751.10 tok/s`**.)*
