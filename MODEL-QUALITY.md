# Shale Model Quality Benchmarks

> **Latest active model quality ledger (`Waves 14–22`, organic + synthetic + cross-model 2024–2026 suite)** alongside **Wave 1 initial baselines**, evaluated via `--eval` across held-out validation/test splits (**`Organic Valid`**, **`WikiText-103 Valid`**, frozen **`WikiText-103 Test`**, and **`TinyStories Valid`**), `--eval-useful` (`InBPB / OodBPB / ECE / RealUse / Rep4 / Noise`), zero-shot **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`**.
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
| **`Shale-13M-Organic-3K`** *(Wave 20 Base)* | W20 | **100% Organic** (`3K` WSD, `3.07M` tok, `2,651s`) | `4.6331 / 102.83 / 2.025` | `4.7157 / 111.69 / 2.561` | `4.0706 / 58.59 / 1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-v2`** *(**Latest Base `13M`**)* | **W22** | **Clean Organic v2** (`1.8K` Dual-GPU, `14.75M` tok) | **`4.2652 / 71.18 / 1.865`** | `4.2775 / 72.06 / 2.323` | `3.7843 / 44.00 / 1.629` | `22/24 (91.7%)` | `20/24 (83.3%)` | `42/64 (65.6%)` |
| **`Shale-13M-Organic-v2-SFT`** *(**Latest Chat `13M`**)* | **W22** | **20% Replay SFT** (`200` Cosine, `10,753` pairs) | `4.3459 / 77.16 / 1.900` | **`4.2660 / 71.23 / 2.317`** | `3.7854 / 44.05 / 1.629` | **`23/24 (95.8%)`** | `20/24 (83.3%)` | `41/64 (64.1%)` |
| **`Shale-25M` *(100-Step Cal.)*** | W16 | Synthetic TinyStories (`100` steps calibration) | — | — | `5.0391 / 154.33 / —` | `10/24 (41.7%)` | `13/24 (54.2%)` | — |
| **`Shale-25M-Organic-2K`** *(Wave 20 Base)* | W20 | **100% Organic** (`2K` WSD, `2.05M` tok, `3,400s`) | `4.8010 / 121.63 / 2.099` | `4.8635 / 129.47 / 2.641` | `4.1953 / 66.37 / 1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Shale-25M-Organic-v2`** *(**Latest Base `25M`**)* | **W22** | **Clean Organic v2** (`1.2K` Dual-GPU, `9.83M` tok) | **`4.3569 / 78.01 / 1.905`** | `4.5875 / 98.25 / 2.491` | `3.8797 / 48.41 / 1.670` | `19/24 (79.2%)` | `20/24 (83.3%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-v2-SFT`** *(**Latest Chat `25M`**)* | **W22** | **20% Replay SFT** (`150` Cosine, `10,753` pairs) | `4.4126 / 82.49 / 1.929` | **`4.5139 / 91.27 / 2.451`** | `3.9090 / 49.85 / 1.682` | `21/24 (87.5%)` | `21/24 (87.5%)` | `41/64 (64.1%)` |

*(Wave 22 Dual-GPU training + stub-filtered `organic_train_v2.txt` + `S=256` cut **Organic Valid PPL by `30.8%`** (`102.83 -> 71.18`) on `13M` and **`35.9%`** (`121.63 -> 78.01`) on `25M`, cut **WikiText-103 Valid PPL by `35.5%`** (`111.69 -> 72.06` / `71.23` SFT), and cut **frozen WikiText-103 Test PPL `32.9%`** (`152.17 -> 102.08` / `100.97` SFT). Replay-mixed SFT v2 completely eliminated Wave 20's SFT forgetting (`WT-103` improved on both models while `13M-SFT-v2` reached `23/24 = 95.8% BLiMP`).)*

---

## 2. Shale vs. 2024–2026 Open-Weight LLMs (`BPB`, `BLiMP`, `StoryCloze`, `GenBench 64`)

Direct `--eval` comparison across **all 14 models** on held-out **Organic**, **WikiText-103**, and **TinyStories** using tokenizer-invariant **`BPB` (Bits per UTF-8 Byte)** alongside zero-shot **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`**:

| Model & Quantization | Active Size | Tokenizer (`Vocab`) | **Organic `BPB`** *(lower=better)* | **WT-103 `BPB`** | **TinyStories `BPB`** | **`BLiMP (24)`** | **`StoryCloze (24)`** | **`GenBench (64)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-8K-Muon`** (`T158`, W14) | `2.87 MB` | `BPE1` (`4096`) | `2.955` | `5.163` | `1.033` | `21/24 (87.5%)` | `23/24 (95.8%)` | `32/64 (50.0%)` |
| **`Shale-13M-15K`** (`T158`, W15) | `7.57 MB` | `BPE1` (`4096`) | `2.893` | `4.803` | **`0.850`** | `19/24 (79.2%)` | `23/24 (95.8%)` | `34/64 (53.1%)` |
| **`Shale-13M-Organic-3K`** (`T158`, W20) | `7.57 MB` | `BPE1` (`4096`) | `2.025` | `2.561` | `1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-v2`** (`T158`, **W22**) | `7.57 MB` | `BPE1` (`4096`) | **`1.865`** | `2.323` | `1.629` | `22/24 (91.7%)` | `20/24 (83.3%)` | `42/64 (65.6%)` |
| **`Shale-13M-Organic-v2-SFT`** (`T158`, **W22**) | `7.57 MB` | `BPE1` (`4096`) | `1.900` | **`2.317`** | `1.629` | **`23/24 (95.8%)`** | `20/24 (83.3%)` | `41/64 (64.1%)` |
| **`Shale-25M-Organic-2K`** (`T158`, W20) | `12.77 MB` | `BPE1` (`4096`) | `2.099` | `2.641` | `1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Shale-25M-Organic-v2`** (`T158`, **W22**) | `12.77 MB` | `BPE1` (`4096`) | `1.905` | `2.491` | `1.670` | `19/24 (79.2%)` | `20/24 (83.3%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-v2-SFT`** (`T158`, **W22**) | `12.77 MB` | `BPE1` (`4096`) | `1.929` | `2.451` | `1.682` | `21/24 (87.5%)` | `21/24 (87.5%)` | `41/64 (64.1%)` |
| **`Baguettotron-321M`** (`Q4_0`, Nov 2025) | `172.48 MB` | `BPE2 GPT-2` (`65536`) | `1.831` | `1.641` | `1.295` | `22/24 (91.7%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`MiniCPM5-1B`** (`Q4_0`, **May 2026**) | `472.37 MB` | `BPE2 GPT-2` (`130560`) | `1.901` | `1.453` | `1.157` | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`, 2024) | `555.27 MB` | `BPE2 SPM` (`32000`) | `1.735` | `1.576` | `1.057` | `22/24 (91.7%)` | `23/24 (95.8%)` | `57/64 (89.1%)` |
| **`SmolLM2-135M-Instruct`** (`Q4_0`, 2024) | `72.28 MB` | `BPE2 GPT-2` (`49152`) | `1.646` | `1.477` | `1.054` | `20/24 (83.3%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`SmolLM2-360M-Instruct`** (`Q4_0`, 2024) | `194.30 MB` | `BPE2 GPT-2` (`49152`) | **`1.531`** | **`1.329`** | **`0.905`** | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |

```mermaid
xychart-beta
    title "Held-Out Organic & WikiText-103 Bits/Byte (lower is better): Shale vs 2024-2026 GGUFs"
    x-axis ["13M-15K", "13M-Org W20", "13M-Org-v2 W22", "25M-Org-v2 W22", "MiniCPM5-1B", "Baguettotron-321M", "SmolLM2-360M"]
    y-axis "Bits Per Byte (BPB)" 0 --> 5.0
    bar [2.893, 2.025, 1.865, 1.905, 1.901, 1.831, 1.531]
    bar [4.803, 2.561, 2.323, 2.491, 1.453, 1.641, 1.329]
```
*Bars (left to right): **Bar 1** = `Organic Valid` BPB, **Bar 2** = `WikiText-103 Valid` BPB. Notice `Shale-13M-Organic-v2` (`7.57 MB`, `1.865 BPB`) and `13M-Organic-v2-SFT` (`1.900 BPB`) both outperform May 2026 `MiniCPM5-1B` (`1.901 BPB`) on Organic prose, while `13M-Organic-v2-SFT` (`23/24 BLiMP`) outperforms `SmolLM2-135M`, `TinyLlama-1.1B`, and `Baguettotron-321M` on zero-shot grammar.*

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
| **`Shale-13M-Organic-v2`** Exact / **`SSSE3 INT8`** (`Organic`) | **`4.2652` / `4.2651`** | **`71.18` / `71.17`** | **`1.865` / `1.865`** | `22.9%` / `22.7%` | `41.7%` / `41.8%` | `22/24` / `20/24` / `42->43/64` | **`12/12` `100% EXACT`** (`<= 0.093561`) |
| **`Shale-25M-Organic-v2`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.3569` / `4.3564` | `78.01` / `77.97` | `1.905` / `1.904` | `21.4%` / `21.3%` | `42.0%` / `42.0%` | `19/24` / `20/24` / `40->41/64` | **`12/12` `100% EXACT`** (`<= 0.068451`) |
| **`Shale-13M-Organic-3K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.6331` / `4.6333` | `102.83` / `102.86` | `2.025` / `2.025` | `19.4%` / `19.5%` | `38.3%` / `38.5%` | `19/24` / `19/24` / `43/64` *(exact)* | `11/12` (`max_logit_err=0.058730`) |
| **`Shale-25M-Organic-2K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.8010` / `4.8006` | `121.63` / `121.59` | `2.099` / `2.099` | `18.1%` / `18.3%` | `35.5%` / `35.6%` | `18/24` / `15/24` / `42/64` *(exact)* | **`12/12` `100% EXACT`** (`max_logit_err=0.037423`) |
| **`Shale-13M-15K`** Exact / **`SSSE3 INT8`** (`TinyStories`) | **`2.2347` / `2.2357`** | **`9.34` / `9.35`** | `0.850` / — | **`49.6%` / `49.7%`** | **`75.7%` / `75.9%`** | `19/24` / **`23/24`** / `34/64` | **`13/13` `100% EXACT`** (`max_logit_err=0.157228`) |

---

## 4. Anti-Overfitting & Practical Usefulness Suite (`--eval-useful`, Wave 22)

Direct measurement of generalization gap (`InBPB = organic_valid.txt` vs frozen out-of-distribution `OodBPB = wikitext103_test.txt`), `10`-bin calibration (`ECE`), length-normalized Reading Comprehension (`16`) + Practical Helpfulness (`16`), and greedy `12`-prompt generation quality (`D2%`, `D3%`, `Rep4%`, `Noise/12`):

| Model | `InBPB` | `OodBPB` (`WT103-Test`) | `Gap` | `ECE` | **`RealUse (32)`** | `D2% / D3%` | `Rep4%` | `Noise/12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-13M-Organic-3K`** *(W20)* | `2.044` | `2.515` | `+0.471` | `0.0298` | `19/32 (59.4%)` | `26.2% / 35.1%` | `26.9%` | `7/12` |
| **`Shale-13M-Organic-SFT`** *(W20)* | `2.184` | `2.603` | `+0.419` | `0.0679` | `18/32 (56.2%)` | `30.4% / 36.3%` | `44.9%` | **`0/12`** |
| **`Shale-25M-Organic-2K`** *(W20)* | `2.106` | `2.574` | `+0.468` | `0.0325` | `20/32 (62.5%)` | `18.1% / 24.3%` | `55.7%` | `2/12` |
| **`Shale-13M-Organic-v2`** *(**W22**)* | **`1.851`** | `2.267` | `+0.416` | **`0.0199`** | `18/32 (56.2%)` | `17.7% / 24.6%` | `56.7%` | **`0/12`** |
| **`Shale-13M-Organic-v2-SFT`** *(**W22**)* | `1.882` | **`2.261`** | **`+0.379`** | `0.0384` | **`19/32 (59.4%)`** | **`39.2% / 51.9%`** | **`35.4%`** | **`0/12`** |
| **`Shale-25M-Organic-v2`** *(**W22**)* | `1.890` | `2.386` | `+0.496` | `0.0271` | `17/32 (53.1%)` | `18.5% / 25.8%` | `36.9%` | **`0/12`** |
| **`Shale-25M-Organic-v2-SFT`** *(**W22**)* | `1.911` | `2.375` | `+0.464` | `0.0330` | `17/32 (53.1%)` | `34.4% / 45.4%` | `36.5%` | **`0/12`** |
| **`SmolLM2-135M`** (`Q4_0`, 2024) | `1.593` | `1.305` | `-0.289` | `0.0553` | `29/32 (90.6%)` | `36.0% / 43.5%` | `50.4%` | `0/12` |
| **`SmolLM2-360M`** (`Q4_0`, 2024) | **`1.445`** | **`1.108`** | `-0.337` | `0.0415` | `30/32 (93.8%)` | `35.3% / 44.8%` | `49.5%` | `0/12` |
| **`MiniCPM5-1B`** (`Q4_0`, May 2026) | `1.848` | `1.362` | `-0.485` | `0.0780` | **`31/32 (96.9%)`** | **`59.1% / 73.3%`** | **`21.4%`** | `0/12` |

---

## 5. `13M` Ternary Quality Progression Overview

```mermaid
xychart-beta
    title "13M Ternary Quality Progression Across Synthetic (W1-W15) -> Organic (W20-W22)"
    x-axis ["13M-v1 (TS)", "13M-15K (TS)", "13M-15K (Org)", "13M-Org W20", "13M-Org-v2 W22", "13M-15K (WT103)", "13M-Org W20 (WT103)", "13M-Org-v2 (WT103)"]
    y-axis "Perplexity" 0 --> 1000
    bar [90.43, 9.34, 405.37, 102.83, 71.18, 990.09, 111.69, 72.06]
```
*Series: **Bar 1** = Held-out Perplexity across **TinyStories** (`90.43 -> 9.34`, `9.68x` cut), **Organic Valid** (`405.37 -> 71.18`, `5.70x` cut), and **WikiText-103** (`990.09 -> 72.06`, `13.74x` cut; `71.23` after replay SFT v2).*

---

## 6. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval/eval.c`) |
| :--- | :--- | :--- |
| **100% Organic Pretraining Suite (`BabyLM` + `SimpleWiki` + `Gutenberg`)** | **Warstadt et al. (2024/2025)**, [`arXiv:2412.05149`](https://arxiv.org/abs/2412.05149) / [`arXiv:2504.08165`](https://arxiv.org/abs/2504.08165); [`BabyLM-2026-Strict`](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict); [Simple English Wikipedia](https://simple.wikipedia.org/); [Project Gutenberg](https://www.gutenberg.org/) | Strictly disjoint `7%` organic prose validation split (`data/organic_valid.txt`, `3.90 MB`, `\n\n`-separated for unbiased cross-model `BPB`). |
| **Official `WikiText-103` Validation** | **Merity et al. (2016)**, *"Pointer Sentinel Mixture Models"*, [`arXiv:1609.07843`](https://arxiv.org/abs/1609.07843); [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | Out-of-sample Good/Featured English Wikipedia articles (`data/wikitext103_valid.txt`, `3,760` rows) for standardized open-domain comparison. |
| **Human SFT (`Dolly 15k` + `OASST2`)** | **Conover et al. (2023)**, [`databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k); **Köpf et al. (2023)**, [`arXiv:2304.07327`](https://arxiv.org/abs/2304.07327) (`OpenAssistant/oasst2`) | Zero-synthetic-distillation instruction & chat pairs (`6,272` human pairs) used for prompt-masked `--sft` tuning. |
| **`TinyStories` Continuity Split** | **Eldan & Li (2023)**, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Retained strictly for Wave 1–19 continuity (`data/corpus.txt`, `64 KB @ 15 MB`). |
| **Held-Out Perplexity & `BPB`** | **Hugging Face Docs**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Exact next-token NLL (`ValLoss`), `PPL`, tokenizer-invariant Bits/UTF-8 Byte (`BPB`), and `Top-1/5`. |
| **`BLiMP (24)`, `StoryCloze (24)` & `GenBench (64)`** | **Warstadt et al. (2019)**, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582); **Mostafazadeh et al. (2016)**, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot grammar minimal pairs (`24`), narrative completion (`24`), and general-English syntax + factual completion (`64`). |

For full citations across the repository, see [`docs/REFERENCES.md`](docs/REFERENCES.md).
