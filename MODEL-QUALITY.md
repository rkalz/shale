# Shale Model Quality Benchmarks

> **Latest active model quality ledger (`Waves 14–20`, organic + synthetic + cross-model 2024–2026 suite)** alongside **Wave 1 initial baselines**, evaluated via `--eval` across three strictly disjoint held-out validation splits (**`Organic Valid`** `SimpleWiki+Gutenberg+BabyLM`, **`WikiText-103 Valid`**, and **`TinyStories Valid`** `64 KB @ 15 MB`), plus zero-shot **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`** (`32` general-English syntax + `32` factual completion).
> - **Superseded intermediate checkpoints (`Waves 2–13`) and controlled `2M` ablations** are preserved verbatim in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md).
> - For raw kernel/backend inference and training speeds, see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) ([`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) for historical waves).

---

## 1. Native Shale Progress: Wave 1 Baselines -> Latest Active Models (`T158` `1.60 bpw`)

| Model (`T158` `1.60 bpw`) | Wave | Domain & Training Data | **Organic** (`ValLoss / PPL / BPB`) | **WikiText-103** (`ValLoss / PPL / BPB`) | **TinyStories** (`ValLoss / PPL / BPB`) | `BLiMP (24)` | `StoryCloze (24)` | **`GenBench (64)`** |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** *(Initial Baseline)* | W1 | Synthetic TinyStories (`450` steps, `137.8s`) | — | — | `4.0049 / 54.87 / —` | `15/24 (62.5%)` | `17/24 (70.8%)` | — |
| **`Shale-2M-8K-Muon`** *(Latest `2M`)* | W14 | Synthetic TinyStories (`+2K` `Muon`, `472s`) | `6.1333 / 460.97 / 2.955` | `7.4140 / 1659.06 / 5.163` | `2.7156 / 15.11 / 1.033` | `21/24 (87.5%)` | `23/24 (95.8%)` | `32/64 (50.0%)` |
| **`SiliconLM-13M-v1`** *(Initial Baseline)* | W1 | Synthetic TinyStories (`240` steps, `453.3s`) | — | — | `4.5046 / 90.43 / —` | `15/24 (62.5%)` | `16/24 (66.7%)` | — |
| **`Shale-13M-15K`** *(Latest Synthetic `13M`)* | W15 | Synthetic TinyStories (`15K` WSD, `7,635s`) | `6.0048 / 405.37 / 2.893` | `6.8978 / 990.09 / 4.803` | **`2.2347 / 9.34 / 0.850`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** | `34/64 (53.1%)` |
| **`Shale-13M-SFT5K`** *(Synthetic Chat)* | W16 | Synthetic SFT (`600` steps, `5,072` pairs) | `6.2642 / 525.44 / 3.018` | `6.9984 / 1094.83 / 4.873` | `2.5103 / 12.31 / 0.954` | `21/24 (87.5%)` | **`23/24 (95.8%)`** | `34/64 (53.1%)` |
| **`Shale-13M-Organic-3K`** *(**Latest Base `13M`**)* | **W20** | **100% Organic** (`3K` steps WSD, `3.07M` tok, `2,651s`) | **`4.6331 / 102.83 / 2.025`** | **`4.7157 / 111.69 / 2.561`** | `4.0706 / 58.59 / 1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-SFT`** *(Human Chat)* | **W20** | **Human SFT** (`600` steps Cosine, `6,272` pairs) | `4.9555 / 141.95 / 2.166` | `4.8743 / 130.88 / 2.647` | `4.2522 / 70.26 / 1.830` | `17/24 (70.8%)` | `18/24 (75.0%)` | `40/64 (62.5%)` |
| **`Shale-25M` *(100-Step Cal.)*** | W16 | Synthetic TinyStories (`100` steps calibration) | — | — | `5.0391 / 154.33 / —` | `10/24 (41.7%)` | `13/24 (54.2%)` | — |
| **`Shale-25M-Organic-2K`** *(**Latest `25M`**)* | **W20** | **100% Organic** (`2K` steps WSD, `2.05M` tok, `3,400s`) | `4.8010 / 121.63 / 2.099` | `4.8635 / 129.47 / 2.641` | `4.1953 / 66.37 / 1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |

*(Transitioning `Shale-13M` from synthetic TinyStories onto `3M` tokens of organic text cut held-out **WikiText-103 PPL `8.86x`** (`990.09 -> 111.69`), cut **Organic PPL `3.94x`** (`405.37 -> 102.83`), and jumped **`GenBench (64)` by `+14.1%`** (`53.1% -> 67.2%`). At `2,000` steps (`2.05M` tok), `Shale-25M-Organic` already beat `13M-Organic` (`4.8010` vs `4.8701`), making training throughput and more organic tokens the top Wave 21–22 priority.)*

---

## 2. Shale vs. 2024–2026 Open-Weight LLMs (`BPB`, `BLiMP`, `StoryCloze`, `GenBench 64`)

Direct `--eval` comparison across **all 11 models** on held-out **Organic**, **WikiText-103**, and **TinyStories** using tokenizer-invariant **`BPB` (Bits per UTF-8 Byte)** alongside zero-shot **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`**:

| Model & Quantization | Active Size | Tokenizer (`Vocab`) | **Organic `BPB`** *(lower=better)* | **WT-103 `BPB`** | **TinyStories `BPB`** | **`BLiMP (24)`** | **`StoryCloze (24)`** | **`GenBench (64)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-8K-Muon`** (`T158`, W14) | `2.87 MB` | `BPE1` (`4096`) | `2.955` | `5.163` | `1.033` | `21/24 (87.5%)` | `23/24 (95.8%)` | `32/64 (50.0%)` |
| **`Shale-13M-15K`** (`T158`, W15) | `7.57 MB` | `BPE1` (`4096`) | `2.893` | `4.803` | **`0.850`** | `19/24 (79.2%)` | `23/24 (95.8%)` | `34/64 (53.1%)` |
| **`Shale-13M-SFT5K`** (`T158`, W16) | `7.57 MB` | `BPE1` (`4096`) | `3.018` | `4.873` | `0.954` | `21/24 (87.5%)` | `23/24 (95.8%)` | `34/64 (53.1%)` |
| **`Shale-13M-Organic-3K`** (`T158`, **W20**) | `7.57 MB` | `BPE1` (`4096`) | **`2.025`** | **`2.561`** | `1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-SFT`** (`T158`, W20) | `7.57 MB` | `BPE1` (`4096`) | `2.166` | `2.647` | `1.830` | `17/24 (70.8%)` | `18/24 (75.0%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-2K`** (`T158`, W20) | `12.77 MB` | `BPE1` (`4096`) | `2.099` | `2.641` | `1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Baguettotron-321M`** (`Q4_0`, Nov 2025) | `172.48 MB` | `BPE2 GPT-2` (`65536`) | `1.831` | `1.641` | `1.295` | `22/24 (91.7%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`MiniCPM5-1B`** (`Q4_0`, **May 2026**) | `472.37 MB` | `BPE2 GPT-2` (`130560`) | `1.901` | `1.453` | `1.157` | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`, 2024) | `555.27 MB` | `BPE2 SPM` (`32000`) | `1.735` | `1.576` | `1.057` | `22/24 (91.7%)` | `23/24 (95.8%)` | `57/64 (89.1%)` |
| **`SmolLM2-135M-Instruct`** (`Q4_0`, 2024) | `72.28 MB` | `BPE2 GPT-2` (`49152`) | `1.646` | `1.477` | `1.054` | `20/24 (83.3%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`SmolLM2-360M-Instruct`** (`Q4_0`, 2024) | `194.30 MB` | `BPE2 GPT-2` (`49152`) | **`1.531`** | **`1.329`** | **`0.905`** | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |

```mermaid
xychart-beta
    title "Held-Out Organic & WikiText-103 Bits/Byte (lower is better): Shale vs 2024-2026 GGUFs"
    x-axis ["13M-15K (Synth)", "13M-Org (3M tok)", "25M-Org (2M tok)", "Baguettotron-321M", "MiniCPM5-1B", "TinyLlama-1.1B", "SmolLM2-360M"]
    y-axis "Bits Per Byte (BPB)" 0 --> 5.0
    bar [2.893, 2.025, 2.099, 1.831, 1.901, 1.735, 1.531]
    bar [4.803, 2.561, 2.641, 1.641, 1.453, 1.576, 1.329]
```
*Bars (left to right): **Bar 1** = `Organic Valid` BPB, **Bar 2** = `WikiText-103 Valid` BPB. Notice `Shale-13M-Organic-3K` (`7.57 MB`, trained on just `3.07M` organic tokens) sits within `0.124 BPB` of May 2026 `MiniCPM5-1B` (`1.901 BPB`) on Organic prose.*

```mermaid
xychart-beta
    title "GenBench (64) General English & Factual Completion Accuracy (%)"
    x-axis ["13M-15K", "13M-Org-3K", "25M-Org-2K", "TinyLlama-1.1B", "SmolLM2-135M", "Baguettotron-321M", "MiniCPM5-1B", "SmolLM2-360M"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [53.1, 67.2, 65.6, 89.1, 92.2, 92.2, 93.8, 93.8]
```
*Series: **Bar 1** = Zero-shot `GenBench (64)` accuracy (`32` general-English syntax pairs + `32` real-world factual completions).*

---

## 3. Latest `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Quality

Measuring dynamic per-80-column INT8 activation quantization (`SSSE3` `pshufb` 16-way LUT) on Wave 14–20 native Shale models (`--eval ... --fast-int8`; earlier Waves 9–13 runs archived in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md#2-earlier-ssse3-int8-lut---fast-int8-vs-exact-inference-parity-waves-913)):

| Model & Mode (`Dataset`) | `ValLoss` | `PPL` | `BPB` | `Top-1` | `Top-5` | `BLiMP` / `Cloze` / `Gen64` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-13M-Organic-3K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.6331` / `4.6333` | `102.83` / `102.86` | `2.025` / `2.025` | `19.4%` / `19.5%` | `38.3%` / `38.5%` | `19/24` / `19/24` / `43/64` *(exact)* | `11/12` (`max_logit_err=0.058730`) |
| **`Shale-25M-Organic-2K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.8010` / `4.8006` | `121.63` / `121.59` | `2.099` / `2.099` | `18.1%` / `18.3%` | `35.5%` / `35.6%` | `18/24` / `15/24` / `42/64` *(exact)* | **`12/12` `100% EXACT`** (`max_logit_err=0.037423`) |
| **`Shale-13M-15K`** Exact / **`SSSE3 INT8`** (`TinyStories`) | **`2.2347` / `2.2357`** | **`9.34` / `9.35`** | `0.850` / — | **`49.6%` / `49.7%`** | **`75.7%` / `75.9%`** | `19/24` / **`23/24`** / `34/64` | **`13/13` `100% EXACT`** (`max_logit_err=0.157228`) |

---

## 4. `13M` Ternary Quality Progression Overview

```mermaid
xychart-beta
    title "13M Ternary Quality Progression Across Synthetic (W1-W15) -> Organic (W20)"
    x-axis ["13M-v1 (TS)", "13M-3K (TS)", "13M-15K (TS)", "13M-15K (Org)", "13M-Org-3K (Org)", "13M-15K (WT103)", "13M-Org-3K (WT103)"]
    y-axis "Perplexity" 0 --> 1000
    bar [90.43, 15.27, 9.34, 405.37, 102.83, 990.09, 111.69]
```
*Series: **Bar 1** = Held-out Perplexity across **TinyStories** (`90.43 -> 9.34`, `9.68x` cut), **Organic Valid** (`405.37 -> 102.83`, `3.94x` cut), and **WikiText-103** (`990.09 -> 111.69`, `8.86x` cut).*

---

## 5. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval/eval.c`) |
| :--- | :--- | :--- |
| **100% Organic Pretraining Suite (`BabyLM` + `SimpleWiki` + `Gutenberg`)** | **Warstadt et al. (2024/2025)**, [`arXiv:2412.05149`](https://arxiv.org/abs/2412.05149) / [`arXiv:2504.08165`](https://arxiv.org/abs/2504.08165); [`BabyLM-2026-Strict`](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict); [Simple English Wikipedia](https://simple.wikipedia.org/); [Project Gutenberg](https://www.gutenberg.org/) | Strictly disjoint `7%` organic prose validation split (`data/organic_valid.txt`, `3.90 MB`, `\n\n`-separated for unbiased cross-model `BPB`). |
| **Official `WikiText-103` Validation** | **Merity et al. (2016)**, *"Pointer Sentinel Mixture Models"*, [`arXiv:1609.07843`](https://arxiv.org/abs/1609.07843); [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | Out-of-sample Good/Featured English Wikipedia articles (`data/wikitext103_valid.txt`, `3,760` rows) for standardized open-domain comparison. |
| **Human SFT (`Dolly 15k` + `OASST2`)** | **Conover et al. (2023)**, [`databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k); **Köpf et al. (2023)**, [`arXiv:2304.07327`](https://arxiv.org/abs/2304.07327) (`OpenAssistant/oasst2`) | Zero-synthetic-distillation instruction & chat pairs (`6,272` human pairs) used for prompt-masked `--sft` tuning. |
| **`TinyStories` Continuity Split** | **Eldan & Li (2023)**, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Retained strictly for Wave 1–19 continuity (`data/corpus.txt`, `64 KB @ 15 MB`). |
| **Held-Out Perplexity & `BPB`** | **Hugging Face Docs**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Exact next-token NLL (`ValLoss`), `PPL`, tokenizer-invariant Bits/UTF-8 Byte (`BPB`), and `Top-1/5`. |
| **`BLiMP (24)`, `StoryCloze (24)` & `GenBench (64)`** | **Warstadt et al. (2019)**, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582); **Mostafazadeh et al. (2016)**, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot grammar minimal pairs (`24`), narrative completion (`24`), and general-English syntax + factual completion (`64`). |

For full citations across the repository, see [`docs/REFERENCES.md`](docs/REFERENCES.md).
