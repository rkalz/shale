# Shale Model Quality Benchmarks

> **Latest active model quality ledger (`Waves 14–16` + `Wave 19` cross-model comparison)** alongside **Wave 1 initial baselines**, evaluated via `--eval` on strictly disjoint held-out data (`64 KB` @ `15 MB` offset of `TinyStoriesV2-GPT4-valid.txt`), alongside `24` BLiMP English syntax minimal pairs and `24` StoryCloze narrative completion items.
> - **Superseded intermediate checkpoints (`Waves 2–13`) and controlled `2M` ablations** are preserved verbatim in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md).
> - For raw kernel/backend inference and training speeds, see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) ([`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) for historical waves).

---

## 1. Native Shale Progress: Wave 1 Baselines -> Latest Active Models (`T158` `1.60 bpw`)

| Model (`T158` `1.60 bpw`) | Wave | Schedule & Training Data | Val Loss | PPL | `BPB` | Top-1 | Top-5 | BLiMP (`24`) | StoryCloze (`24`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** *(Initial Baseline)* | Wave 1 | `450` steps Cosine (`137.8s`, `12 MB` slice) | `4.0049` | `54.87` | — | `29.5%` | `51.0%` | `15/24 (62.5%)` | `17/24 (70.8%)` |
| **`Shale-2M-8K-Muon`** *(Latest `2M`)* | Wave 14 | `+2000` steps `--opt muon` WSD (`472.0s`, warm-start) | **`2.7156`** *(INT8 `2.7175`)* | **`15.11`** *(**`3.63x` cut**)* | **`1.033`** | **`43.3%`** | `67.4%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |
| **`SiliconLM-13M-v1`** *(Initial Baseline)* | Wave 1 | `240` steps Cosine (`453.3s`, `0.08` epochs) | `4.5046` | `90.43` | — | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |
| **`Shale-13M-14K-Muon`** | Wave 14 | `+2000` steps `--opt muon` WSD (`3,731.4s`, warm-start) | `2.2881` *(INT8 `2.2876`)* | `9.86` *(INT8 `9.85`)* | — | `48.3%` | `74.9%` | **`22/24 (91.7%)`** | `22/24 (91.7%)` |
| **`Shale-13M-15K`** *(Latest Best `13M`)* | **Wave 15** | `+3000` steps resumed `AdamW` WSD (`7,635.2s` cum.) | **`2.2347`** *(INT8 **`2.2357`**)* | **`9.34`** *(**`9.68x` cut**)* | **`0.850`** | **`49.6%`** | **`75.7%`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** |
| **`Shale-13M-SFT5K`** *(Latest Chat)* | **Wave 16** | `600` steps Cosine `--sft --qat` (`5,072` pairs) | `2.5103` *(INT8 `2.5103`)* | `12.31` *(INT8 `12.31`)* | **`0.954`** | `47.2%` | `73.0%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |
| **`Shale-25M` *(100-Step Cal.)*** | **Wave 16** | `100`-step GT 740M calibration (`pending full run`) | `5.0391` | `154.33` | — | `21.5%` | `39.6%` | `10/24 (41.7%)` | `13/24 (54.2%)` |

---

## 2. Shale vs. Pretrained Open-Weight LLMs (`BPB`, `BLiMP`, `StoryCloze`)

Direct `--eval` comparison on the same **GT 740M** evaluator (`data/corpus.txt` held-out TinyStories tail + zero-shot `BLiMP (24)` + zero-shot `StoryCloze (24)`):
- **`BPB` (Bits per Byte)** measures exact cross-entropy normalized by UTF-8 byte count (`sum_nll / (val_bytes * ln 2)`), making compression directly comparable across `Shale` (`V=4096`), `SmolLM2` (`V=49152` `GPT-2`), and `TinyLlama` (`V=32000` `SPM`).
- **`BLiMP` & `StoryCloze`** score forced-choice full-sequence log-probabilities on general English syntax and narrative commonsense (**out-of-domain** for `TinyStories`, **in-domain** for general-purpose `11T`-/`3T`-token pretrained models).

| Model & Quantization | Size (`Active`) | Tokenizer (`Vocab`) | `ValLoss` | `PPL` *(per tok)* | **`BPB`** *(lower=better)* | `Top-1 / Top-5` | **`BLiMP (24)`** | **`StoryCloze (24)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-8K-Muon`** (`T158`) | `~2M` (`<3 MB`) | `BPE1` (`4096`) | `2.7156` | `15.11` | **`1.033`** | `43.3% / 67.4%` | `21/24 (87.5%)` | `23/24 (95.8%)` |
| **`Shale-13M-15K`** (`T158`) | `~13M` (`7.9 MB`) | `BPE1` (`4096`) | **`2.2347`** | **`9.34`** | **`0.850`** | **`49.6% / 75.7%`** | `19/24 (79.2%)` *(14K `22/24`)* | `23/24 (95.8%)` |
| **`Shale-13M-SFT5K`** (`T158`) | `~13M` (`7.9 MB`) | `BPE1` (`4096`) | `2.5103` | `12.31` | **`0.954`** | `47.2% / 73.0%` | `21/24 (87.5%)` | `23/24 (95.8%)` |
| **`SmolLM2-135M-Instruct`** (`Q4_0`) | `135M` (`72.3 MB`) | `BPE2 GPT-2` (`49152`) | `2.9653` | `19.40` | `1.054` | `39.2% / 67.9%` | `20/24 (83.3%)` | **`24/24 (100.0%)`** |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`) | `1.1B` (`555.3 MB`) | `BPE2 SPM` (`32000`) | `2.6303` | `13.88` | `1.057` | `49.3% / 74.8%` | **`22/24 (91.7%)`** | `22/24 (91.7%)` |

```mermaid
xychart-beta
    title "Grammar & Commonsense Accuracy (%): Shale T158 vs Pretrained GGUFs"
    x-axis ["Shale-2M-8K", "Shale-13M-15K", "Shale-13M-SFT5K", "SmolLM2-135M", "TinyLlama-1.1B"]
    y-axis "Accuracy (%)" 0 --> 105
    bar [87.5, 79.2, 87.5, 83.3, 91.7]
    bar [95.8, 95.8, 95.8, 100.0, 91.7]
```
*Bars (left to right): **Bar 1** = `BLiMP (24)` English grammar (`%`), **Bar 2** = `StoryCloze (24)` narrative completion (`%`). Note `Shale-13M-14K-Muon` also previously matched `TinyLlama-1.1B`'s `22/24 (91.7%)` on BLiMP.*

---

## 3. Latest `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Quality

Measuring dynamic per-80-column INT8 activation quantization (`SSSE3` `pshufb` 16-way LUT) on **`Shale-13M-14K-Muon`** and **`Shale-13M-15K`** (`--eval ... --fast-int8`; earlier Waves 9–13 runs archived in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md#2-earlier-ssse3-int8-lut---fast-int8-vs-exact-inference-parity-waves-913)):

| Model & Mode | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP` | `StoryCloze` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-13M-14K-Muon` Exact** / **`SSSE3 INT8`** | `2.2881` / `2.2876` | `9.86` / `9.85` | `48.3%` / `48.4%` | `74.9%` / `75.1%` | **`22/24 (91.7%)`** | `22/24 (91.7%)` | **`12/12` `100% EXACT`** (`max_logit_err=0.113902`) |
| **`Shale-13M-15K` Exact** / **`SSSE3 INT8`** | **`2.2347` / `2.2357`** | **`9.34` / `9.35`** | **`49.6%` / `49.7%`** | **`75.7%` / `75.9%`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** | **`13/13` `100% EXACT`** (`max_logit_err=0.157228`) |

---

## 4. `13M` Ternary Quality Progression Overview

```mermaid
xychart-beta
    title "13M Ternary Quality Progression: Held-Out Perplexity (lower is better)"
    x-axis ["13M-v1", "13M-v2", "13M-3K (1K)", "13M-3K (3K)", "13M-6K", "13M-12K", "13M-15K"]
    y-axis "Perplexity" 0 --> 100
    bar [90.43, 45.46, 28.57, 15.27, 12.22, 9.71, 9.34]
    line [90.43, 45.46, 28.57, 15.27, 12.22, 9.71, 9.34]
```
*Series: **Bar 1 / Line 1** = Held-out validation perplexity (`90.43 -> 9.34`, **`9.68x` reduction** across Waves 1–15; full earlier checkpoints in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md)).*

---

## 5. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval/eval.c`) |
| :--- | :--- | :--- |
| **`TinyStories` Corpus** (`TinyStoriesV2-GPT4-{train,valid}.txt`) | **Eldan & Li (2023)**, *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"*, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); Dataset Card [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Synthetic children's story training slices (`12 MB` / `60 MB`) and strictly disjoint `64 KB @ 15 MB` held-out validation split (`data/corpus.txt`). |
| **Held-Out Perplexity & `BPB` (Bits/Byte)** (`ValLoss`, `PPL`, `BPB`, `Top-1/5`) | **Hugging Face Documentation**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Token-level `PPL = exp(ValLoss)` and tokenizer-invariant **Bits per UTF-8 Byte (`BPB`)** for cross-model comparison across arbitrary vocab sizes. |
| **`BLiMP` (`24` Minimal Pairs)** | **Warstadt et al. (2019)**, *"BLiMP: The Benchmark of Linguistic Minimal Pairs for English"*, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582) | Zero-shot English grammar sensitivity comparing sequence log-probabilities across acceptable vs. ungrammatical minimal pairs. |
| **`StoryCloze` (`24` Narrative Items)** | **Mostafazadeh et al. (2016)**, *"A Corpus and Evaluation Framework for Descriptive Common Sense Story Generation"*, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot narrative coherence test comparing log-probabilities of plausible vs. implausible story endings given context. |

For full paper and technical documentation links across the project, see [`docs/REFERENCES.md`](docs/REFERENCES.md#5-sampling-corpus--evaluation-benchmarks).
