# Wave 23: Organic v3 (`FineWeb-Edu`), `8K` Vocab, `--grad-ckpt`, `Shale-50M`, & `25M-v3` (`1.820 BPB`)

**Wave 23** upgrades Shale's data hygiene, vocabulary efficiency, memory ceiling, and native organic model quality in four stages:
1. **Trainer & Runtime Upgrades**: activation gradient checkpointing (`--grad-ckpt`) unlocking **`Shale-50M`** (`d=576, L=14`) training inside `2 GB` GT 740M VRAM, `--min-p` dynamic sampling, `stream_chat_chunk` stop-marker buffering, a `--qat-after N` CLI enablement fix, and a measured `--dual-fp16` ablation.
2. **Stub-Filtered `Organic v3` + `8K` BPE Tokenizer**: stripped `2,444` boilerplate geo-stubs from SimpleWiki and `13` from Dolly, added high-signal organic `FineWeb-Edu`, and built an `8,192`-vocab `BPE1` tokenizer (`+11.57%` compression over `4K`).
3. **`Shale-50M` Benchmarks & `Shale-13M-Organic-v3-8K`**: `100% BLiMP (24/24)` and `48/64 (75.0%) GenBench` at `13M`, plus full CPU/iGPU/dGPU decode & dual-GPU training fit for `50M`.
4. **`Shale-25M-Organic-v3` Base + Replay SFT**: drops held-out Organic perplexity **`78.01 -> 64.35`** (`1.820 BPB`), cuts WikiText-103 Valid **`98.25 -> 58.16`** (`58.10` SFT), and cuts frozen WikiText-103 Test **`127.69 -> 83.45`** (`19/19 --verify PASS`).

---

## 1. Engine & Trainer Changes

- **Activation Gradient Checkpointing (`--grad-ckpt`, `src/train/train.{h,c}`, `src/cli/main.c`)**:
  - Recomputes per-layer forward activations (`run_layer_fwd`) during backward rather than storing all layer activations across `L` layers.
  - Verified bit-exact on `13M` (`8.3829 -> 8.1516` loss; `969 tok/s` vs `1,242 tok/s` uncheckpointed) and enables **`Shale-50M` training inside `2 GB` VRAM** (`8.5307 -> 8.1593`).
- **`--size 50m` Preset (`src/cli/main.c`)**:
  - Added `50m`: `d=576`, `L=14`, `H=18/2` (`head_dim=32`), `d_ff=1664` (`52.9M` total / `50.6M` non-embedding parameters, `active=11.17 MB/tok` in `T158`).
- **Sampling & Streaming Fixes (`src/cli/main.c`)**:
  - Added `--min-p <f>` relative probability floor filtering (`min_p * p_max`) alongside `--temp`, `--top-p`, and `--rep-pen`.
  - Added `stream_chat_chunk` stop-marker buffering so partial `<|endoftext|>` / role markers are never flushed mid-stream.
  - Fixed `--qat-after N` in `src/cli/main.c` to automatically enable `qat = 1` when `--qat-after` is passed without an explicit `--qat`.
- **Gate 1 Verification**:
  - `--train-check`: **`259.5 GFLOP/s`** (`max_err=0.000000`, `0 B` spill).
  - `--train-check-dual`: **`ALL CHECKS PASSED`**.
- **Measured Rejection — `--dual-fp16` Sync (`kernels/gk208_train.cl`, `docs/DEAD-ENDS.md`)**:
  - Implemented `pack_f32_to_f16`, `unpack_f16_to_f32`, and `vec_add_f16` kernels for FP16 dual-GPU weight/gradient DMA sync.
  - Verified bit-exact, **but slower than FP32 DMA sync** (`13M`: `1,659` vs `1,693 tok/s`; `25M`: `894` vs `940 tok/s`). Kept opt-in; FP32 sync remains default.

---

## 2. `Organic v3` Corpus & `8K` BPE Tokenizer

Built via `scripts/fetch_organic_corpus.ps1 -V3` with `IsBoilerplateGeoStub`, `IsRefusalOrAiMeta`, `HasCleanSftLengthV3`, and `ChunkTextCleanEx`, leaving all held-out validation/test splits (`data/organic_valid.txt`, `data/wikitext103_valid.txt`, `data/wikitext103_test.txt`) untouched:

- **Boilerplate Purge**: Removed `2,444` SimpleWiki geo-stub chunks and `13` Dolly geo-stub pairs.
- **Pretrain Corpus (`data/organic_train_v3.txt`)**: **`110.45 MB`** (`115,812,759` bytes, `31,415` chunks) = `44 MB` `FineWeb-Edu` (`HuggingFaceFW/fineweb-edu`) + `20 MB` `SimpleWiki-Pure` + `24 MB` `Gutenberg` + `22 MB` `BabyLM`.
- **SFT Corpus (`data/organic_sft_v3.txt`)**: **`4.68 MB`**, **`12,534` pairs** = `7,696` Dolly + `1,705` OASST2 + `3,133` clean organic replay pairs.
- **Tokenizer (`models/tokenizer_organic_v3_8k.silbpe`)**: `8,192` vocab (`7,935` merges). Encodes `organic_train_v3.txt` into **`33,211,918` tokens** (`3.4871 B/tok`) vs **`37,053,159` tokens** on `4K` `tokenizer_organic.silbpe` (`3.1255 B/tok`, **`+11.57%` compression**).

---

## 3. `Shale-50M` Benchmarks & Dual-GPU Fit Probe

Hardware throughput (`T158-TMAC`, `d=576, L=14`, `active=11.17 MB/tok`):

| Backend / Mode | Speed (`tok/s`) | Notes |
| :--- | :---: | :--- |
| **`CPU AVX1`** (`1T` / `2T` / `4T`) | `84.52` / `127.37` / `156.65` | `FFN_sparsity = 49.9%` |
| **`CPU SSSE3 INT8`** (`1T` / `2T` / `4T`) | `261.06` / `335.65` / **`369.87`** | `2.70 ms/tok`, `4.33 GB/s` |
| **`GT 740M`** (`Fused PTX` / `2-SMX Mega` / **`Burst`**) | `195.77` / `318.25` / **`354.57`** | `2.82 ms/tok` Burst |
| **`Intel HD 4000`** (`SLM` / `1-WG Mega` / **`Burst`**) | `48.51` / `101.37` / **`129.26`** | Zero dGPU usage |

Training fit probes (`S=256`, `--grad-ckpt`):
- **`1-GPU 50M --grad-ckpt (ga=2)`**: fits inside `2 GB` VRAM — `step 1 loss=8.4859 gnorm=7.582 | 323 tok/s | 6.3s`.
- **`Dual-GPU 50M --grad-ckpt (ga=4, split=3+1)`**: fits across both GPUs (`FP32 202.0 MB pack sync/step`) — `step 1 loss=8.4733 | 370 tok/s`, `step 2 loss=8.4197 | 366 tok/s`.

---

## 4. Model Quality Results (`13M-Organic-v3-8K` & `25M-Organic-v3`)

### Standard `--eval` (Base QAT, Pre-QAT PTQ, and Replay SFT)

| Model & Quant | Training | **Organic Valid** (`Loss / PPL / BPB / T1 / T5`) | **WT103 Valid** (`Loss / PPL / BPB`) | **WT103 Test** (`Loss / PPL / BPB`) | `BLiMP (24)` | `Cloze (24)` | `Gen64 (64)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `13M-v3-8K` (`FP32`, `qat=0`) | `1,800` steps (`3h39m54s`, `1,128 tok/s`, `14.75M` tok) | `4.5347 / 93.20 / 1.822` | — | — | `21/24` | `22/24` | `46/64` |
| `13M-v3-8K` (`Q4`, PTQ) | Same run | `4.5416 / 93.84 / 1.825` | — | — | — | — | — |
| `13M-v3-8K` (`T158`, pre-fix `qat=0` PTQ) | Same run *(diagnostic)* | `5.7710 / 320.85 / 2.319` | — | — | — | — | — |
| **`13M-Organic-v3-8K`** (`T158` STE QAT) | `+540` QAT steps (`1h6m5s`, `1,130 tok/s`, `19.17M` cum.) | **`4.5491 / 94.55 / 1.828`** (`20.8%` / `41.1%`) | `4.5401 / 93.70 / 2.204` | `4.8936 / 133.43 / 2.159` | **`24/24 (100%)`** | `20/24 (83.3%)` | **`48/64 (75.0%)`** |
| `13M-v3-8K` (`--fast-int8`) | Same `t158` checkpoint | `4.5491 / 94.55 / 1.828` | — | — | — | — | — |
| **`13M-Organic-v3-8K-SFT`** (`T158`) | `200` SFT steps (`23m49s`, `1,178 tok/s`) | `4.6139 / 100.88 / 1.854` (`21.4%` / `40.3%`) | `4.5670 / 96.25 / 2.217` | `4.9624 / 142.94 / 2.190` | **`24/24 (100%)`** | `21/24 (87.5%)` | **`48/64 (75.0%)`** |
| **`25M-Organic-v3`** (`4K`, `T158`) | `1,800` cont. from `25M-v2`, QAT>`1260` (`6h29m17s`, `635 tok/s`) | **`4.1643 / 64.35 / 1.820`** (`22.9%` / `44.5%`) | **`4.0631 / 58.16 / 2.207`** (`23.9%` / `48.1%`) | **`4.4243 / 83.45 / 2.189`** (`21.2%` / `44.2%`) | `20/24 (83.3%)` | `21/24 (87.5%)` | `43/64 (67.2%)` |
| `25M-Organic-v3` (`--fast-int8`) | Same `t158` checkpoint | `4.1644 / 64.36 / 1.820` (`22.9%` / `44.7%`) | — | — | **`22/24 (91.7%)`** | `21/24 (87.5%)` | `43/64 (67.2%)` |
| **`25M-Organic-v3-SFT`** (`T158`) | `200` SFT steps (`43m48s`, `636 tok/s`; `100`: `4.2057 / 67.07`) | `4.2251 / 68.38 / 1.847` (`22.0%` / `43.8%`) | **`4.0621 / 58.10 / 2.206`** (`24.0%` / `48.5%`) | `4.4934 / 89.42 / 2.223` (`20.9%` / `43.2%`) | `21/24 (87.5%)` | **`22/24 (91.7%)`** | `45/64 (70.3%)` |

- **STE QAT Proof**: Without QAT, `13M-v3-8K` suffered a `+0.497 BPB` PTQ collapse (`1.822 -> 2.319 BPB`). `540` STE QAT steps closed it to `+0.006 BPB` (`1.828 BPB`) while lifting `BLiMP` to **`24/24 (100%)`** and `GenBench` to **`48/64 (75.0%)`**.
- **`25M-Organic-v3` Progress**: `25M-v3` Base (`1.820 Org BPB`, `64.35 PPL`) beats `13M-v3-8K` (`1.828`), Wave 22 `25M-v2` (`1.905 / 78.01`), `MiniCPM5-1B` (`1.901`), and `Baguettotron-321M` (`1.831`) on Organic BPB, and slashes WikiText-103 Valid (`98.25 -> 58.16`, `58.10` SFT) and Test (`127.69 -> 83.45`).
- **Backend Parity (`--verify`)**: Both `shale_13m_organic_v3_8k_qat_t158.sil` and `shale_25m_organic_v3_t158.sil` passed **`19/19 PASS`** (`0.000002–0.000004` scalar/GPU max error, `100% EXACT` greedy match across CPU Scalar, AVX1, SSSE3 INT8, GT 740M, HD 4000, KV-FP16, KV-INT8, and Prefill kernels).

### Usefulness Suite (`--eval-useful`) & Qualitative Decoding

| Model & Mode | `InBPB` | `OodBPB` | `Gap` | `ECE` | `RC` | `Help` | **`RealUse (32)`** | `D2% / D3%` | `Rep4%` | `Noise/12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`13M-Organic-v3-8K`** *(QAT)* | `1.817` | `2.126` | `+0.309` | `0.0332` | `8/16` | `9/16` | `17/32 (53.1%)` | `29.8% / 42.7%` | `39.9%` | `0/12` |
| **`13M-Organic-v3-8K-SFT`** *(plain)* | `1.842` | `2.159` | `+0.317` | `0.0306` | `8/16` | `10/16` | `18/32 (56.2%)` | `35.1% / 39.2%` | `50.0%` | `0/12` |
| **`13M-Organic-v3-8K-SFT`** *(`--chat-fmt`)* | `1.842` | `2.159` | `+0.317` | `0.0306` | `8/16` | `10/16` | `18/32 (56.2%)` | `27.1% / 32.4%` | `59.9%` | `0/12` |
| **`25M-Organic-v3`** *(Base)* | **`1.809`** | `2.161` | `+0.352` | `0.0356` | `9/16` | `9/16` | `18/32 (56.2%)` | `22.2% / 28.9%` | `52.0%` | `0/12` |
| **`25M-Organic-v3-SFT`** *(plain)* | `1.832` | `2.193` | `+0.360` | `0.0464` | `9/16` | `8/16` | `17/32 (53.1%)` | **`43.5% / 50.2%`** | `46.9%` | `0/12` |
| **`25M-Organic-v3-SFT`** *(`--chat-fmt`)* | `1.832` | `2.193` | `+0.360` | `0.0464` | `9/16` | `8/16` | `17/32 (53.1%)` | `29.7% / 37.4%` | `49.1%` | `0/12` |

- Qualitative `--generate --chat-fmt --min-p 0.08 --temp 0.6 --tokens 80 --seed 42` on `25M-Organic-v3-SFT` ran at `380.58–403.29 tok/s` (`prefill 647.22–651.83 tok/s`) on GT 740M megakernel and terminated cleanly via `<|endoftext|>` in `18–40` tokens (`0/12` gibberish), while confirming that ungrounded open-domain factual depth remains the core bottleneck motivating **Wave 24** (`50M-Organic-v4-8K` + factual cooldown + `S=512` RC SFT + `ORPO` + zero-dependency C BM25 `--rag`).
- **Disk Hygiene**: Pruned `8` obsolete `.silckpt` files; total `models/ + data/` usage sits at **`5.328 GB`** (`models=5.038 GB`, `data=0.29 GB`), comfortably inside our `10.0 GB` budget.
