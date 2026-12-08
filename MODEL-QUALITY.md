# Shale Model Quality Benchmarks

> **Latest active model quality ledger (`Waves 14–16`)** evaluated via `--eval` on strictly disjoint held-out data (`64 KB` @ `15 MB` offset of `TinyStoriesV2-GPT4-valid.txt`), alongside `24` BLiMP English syntax minimal pairs and `24` StoryCloze narrative completion items.
> - **Superseded early checkpoints (`Waves 1–13`) and controlled `2M` ablations** have been archived verbatim to [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md).
> - For raw kernel/backend inference and training speed numbers, see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) (or [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) for historical waves).

---

## 1. Latest Active Models (`T158` `1.60 bpw`, Waves 14–16)

| Model (`T158` `1.60 bpw`) | Wave | Schedule & Training Data | Val Loss | PPL | Top-1 | Top-5 | BLiMP (`24`) | StoryCloze (`24`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-8K-Muon`** | Wave 14 | `+2000` steps `--opt muon` WSD (`472.0s`, warm-start) | **`2.7156`** *(INT8 `2.7175`)* | **`15.11`** *(INT8 `15.14`)* | **`43.3%`** *(INT8 `43.1%`)* | `67.4%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |
| **`Shale-13M-14K-Muon`** | Wave 14 | `+2000` steps `--opt muon` WSD (`3,731.4s`, warm-start) | `2.2881` *(INT8 `2.2876`)* | `9.86` *(INT8 `9.85`)* | `48.3%` *(INT8 `48.4%`)* | `74.9%` *(INT8 `75.1%`)* | **`22/24 (91.7%)`** | `22/24 (91.7%)` |
| **`Shale-13M-15K`** | **Wave 15** | `+3000` steps resumed `AdamW` WSD (`7,635.2s` cum., `1,167 tok/s`) | **`2.2347`** *(INT8 **`2.2357`**)* | **`9.34`** *(INT8 **`9.35`**)* | **`49.6%`** *(INT8 **`49.7%`**)* | **`75.7%`** *(INT8 **`75.9%`**)* | `19/24 (79.2%)` *(step 7K **`22/24`**)* | **`23/24 (95.8%)`** |
| **`Shale-13M-SFT5K`** | **Wave 16** | `600` steps Cosine `--sft --qat` (`516.0s` @ `1,191 tok/s`, `5,072` single/2-turn pairs) | `2.5103` *(INT8 `2.5103`)* | `12.31` *(INT8 `12.31`)* | `47.2%` *(INT8 `47.0%`)* | `73.0%` *(INT8 `72.9%`)* | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |
| **`Shale-25M` *(100-Step Cal.)*** | **Wave 16** | `100`-step GT 740M calibration (`171.4s` @ `597–616 tok/s`, `B=8 S=128`, pending full run) | `5.0391` | `154.33` | `21.5%` | `39.6%` | `10/24 (41.7%)` | `13/24 (54.2%)` |

> **Multi-Turn SFT Note (`Shale-13M-SFT5K`)**: Expanding `--sft` to `5,072` single- + 2-turn pairs with last-`Assistant:` masking preserved entity continuity across live `--chat` turns (*"dog named Max"* / *"cat named Tom"* -> *"What happened next?"* continuation @ `807.89 / 586.39 tok/s` CPU INT8) while recovering held-out `BLiMP` (`20 -> 21/24`) and cutting TinyStories PPL drift (`15.52 -> 12.31`). Combining `4,700` TinyStories pairs with `372` (`4×`) identity Q&A pairs pulled general identity prompts toward story tone.

---

## 2. Latest `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Quality

Measuring dynamic per-80-column INT8 activation quantization (`SSSE3` `pshufb` 16-way LUT) on **`Shale-13M-14K-Muon`** and **`Shale-13M-15K`** (`--eval ... --fast-int8`; earlier Waves 9–13 runs archived in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md#2-earlier-ssse3-int8-lut---fast-int8-vs-exact-inference-parity-waves-913)):

| Model & Mode | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP` | `StoryCloze` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-13M-14K-Muon` Exact** / **`SSSE3 INT8`** | `2.2881` / `2.2876` | `9.86` / `9.85` | `48.3%` / `48.4%` | `74.9%` / `75.1%` | **`22/24 (91.7%)`** | `22/24 (91.7%)` | **`12/12` `100% EXACT`** (`max_logit_err=0.113902`) |
| **`Shale-13M-15K` Exact** / **`SSSE3 INT8`** | **`2.2347` / `2.2357`** | **`9.34` / `9.35`** | **`49.6%` / `49.7%`** | **`75.7%` / `75.9%`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** | **`13/13` `100% EXACT`** (`max_logit_err=0.157228`) |

---

## 3. `13M` Ternary Quality Progression Overview

```mermaid
xychart-beta
    title "13M Ternary Quality Progression: Held-Out Perplexity (lower is better)"
    x-axis ["13M-v1", "13M-v2", "13M-3K (1K)", "13M-3K (3K)", "13M-6K", "13M-12K", "13M-15K"]
    y-axis "Perplexity" 0 --> 100
    bar [90.43, 45.46, 28.57, 15.27, 12.22, 9.71, 9.34]
    line [90.43, 45.46, 28.57, 15.27, 12.22, 9.71, 9.34]
```
*Series: **Bar 1 / Line 1** = Held-out validation perplexity (`90.43 -> 9.34` across Waves 1–15; full earlier checkpoints in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md)).*

---

## 4. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval/eval.c`) |
| :--- | :--- | :--- |
| **`TinyStories` Corpus** (`TinyStoriesV2-GPT4-{train,valid}.txt`) | **Eldan & Li (2023)**, *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"*, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); Dataset Card [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Synthetic children's story training slices (`12 MB` / `60 MB`) and strictly disjoint `64 KB @ 15 MB` held-out validation split (`data/corpus.txt`). |
| **Held-Out Perplexity & Cross-Entropy** (`ValLoss`, `PPL`, `Top-1 / Top-5`) | **Hugging Face Documentation**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Exact next-token negative log-likelihood (`PPL = exp(ValLoss)`) and top-1/top-5 accuracy computed over the held-out validation slice. |
| **`BLiMP` (`24` Minimal Pairs)** | **Warstadt et al. (2019)**, *"BLiMP: The Benchmark of Linguistic Minimal Pairs for English"*, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582) | Zero-shot English grammar sensitivity comparing sequence log-probabilities across acceptable vs. ungrammatical minimal pairs. |
| **`StoryCloze` (`24` Narrative Items)** | **Mostafazadeh et al. (2016)**, *"A Corpus and Evaluation Framework for Descriptive Common Sense Story Generation"*, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot narrative coherence test comparing log-probabilities of plausible vs. implausible story endings given context. |

For full paper and technical documentation links across the project, see [`docs/REFERENCES.md`](docs/REFERENCES.md#5-sampling-corpus--evaluation-benchmarks).
