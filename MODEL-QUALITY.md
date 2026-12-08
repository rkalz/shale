# Shale Model Quality Benchmarks

> Evaluated via `--eval` on strictly disjoint held-out data (`64 KB` @ `15 MB` offset of `TinyStoriesV2-GPT4-valid.txt`), alongside `24` BLiMP English syntax minimal pairs and `24` StoryCloze narrative completion items.
> For raw kernel/backend inference and training speed numbers, see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md).

---

## 1. Held-Out Quality Progression Across All Models (`T158` `1.60 bpw`)

| Model (`T158` `1.60 bpw`) | Wave | Schedule & Training Data | Val Loss | PPL | Top-1 | Top-5 | BLiMP (`24`) | StoryCloze (`24`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** | Wave 1 | `450` steps Cosine (`137.8s`, `12 MB` slice) | `4.0049` | `54.87` | `29.5%` | `51.0%` | `15/24 (62.5%)` | `17/24 (70.8%)` |
| **`SiliconLM-2M-v2`** | Wave 3 | `400` steps WSD (`94.9s`, `12 MB` slice) | `3.8896` | `48.89` | `30.6%` | `51.8%` | `16/24 (66.7%)` | `18/24 (75.0%)` |
| **`Shale-2M-SubLN`** | Wave 5 | `400` steps WSD `--subln` (`59.2s`) | `4.1041` | `60.59` | `27.5%` | `49.4%` | `16/24 (66.7%)` | `16/24 (66.7%)` |
| **`2M-AB-AdamW`** (`200`-step A/B) | Wave 10 | `200` steps WSD `--opt adamw` (`26.4s`) | `4.3977` | `81.26` | `26.5%` | `45.3%` | `15/24 (62.5%)` | `15/24 (62.5%)` |
| **`2M-AB-Muon`** (`200`-step A/B) | Wave 10 | `200` steps WSD `--opt muon` (`41.6s`) | `4.3891` | `80.57` | `24.0%` | `46.3%` | `14/24 (58.3%)` | `15/24 (62.5%)` |
| **`Shale-2M-3K`** | Wave 11 | `3000` steps WSD QAT (`464.1s`, `6,620 tok/s`) | `2.9336` | `18.79` | `40.3%` | `64.9%` | **`21/24 (87.5%)`** | `21/24 (87.5%)` *(peak `23/24`)* |
| **`Shale-2M-6K`** | Wave 13 | `+3000` steps WSD on `60 MB` (`482.6s`, warm-start) | `2.7272` *(INT8 `2.7272`)* | `15.29` *(INT8 `15.29`)* | `42.9%` *(INT8 `43.0%`)* | **`67.5%`** | `19/24` *(INT8 `20/24`)* | **`23/24 (95.8%)`** |
| **`Shale-2M-8K-Muon`** | **Wave 14** | `+2000` steps `--opt muon` WSD (`472.0s`, warm-start) | **`2.7156`** *(INT8 `2.7175`)* | **`15.11`** *(INT8 `15.14`)* | **`43.3%`** *(INT8 `43.1%`)* | `67.4%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |
| **`SiliconLM-13M-v1`** | Wave 1 | `240` steps Cosine (`453.3s`, `0.08` epochs) | `4.5046` | `90.43` | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |
| **`SiliconLM-13M-v2`** | Wave 2 | `500` steps Cosine (`855.3s`, `0.16` epochs) | `3.8169` | `45.46` | `32.4%` | `53.4%` | `19/24 (79.2%)` | `16/24 (66.7%)` |
| **`Shale-13M-3K`** | Wave 5 | `3000` steps WSD (`2,466.2s`, `0.96` epochs) | `2.7256` *(INT8 `2.7254`)* | `15.27` *(INT8 `15.26`)* | `43.4%` | `68.2%` | `18/24 (75.0%)` *(peak `21/24`)* | **`23/24 (95.8%)`** |
| **`Shale-13M-6K`** | Wave 12 | `+3000` steps WSD on `60 MB` (`2,527.7s`, warm-start) | `2.5032` *(INT8 `2.5028`)* | `12.22` *(INT8 `12.22`)* | `46.3%` | `71.8%` | `21/24 (87.5%)` | **`23/24 (95.8%)`** |
| **`Shale-13M-12K`** | Wave 13 | `+6000` steps WSD on `60 MB` (`5,014.6s`, warm-start) | `2.2729` *(INT8 `2.2725`)* | `9.71` *(INT8 `9.70`)* | `49.0%` | `75.1%` *(INT8 `75.2%`)* | `20/24 (83.3%)` *(peak `22/24`)* | **`23/24 (95.8%)`** |
| **`Shale-13M-14K-Muon`** | Wave 14 | `+2000` steps `--opt muon` WSD (`3,731.4s`, warm-start) | `2.2881` *(INT8 `2.2876`)* | `9.86` *(INT8 `9.85`)* | `48.3%` *(INT8 `48.4%`)* | `74.9%` *(INT8 `75.1%`)* | **`22/24 (91.7%)`** | `22/24 (91.7%)` |
| **`Shale-13M-15K`** | **Wave 15** | `+3000` steps resumed `AdamW` WSD (`7,635.2s` cum., `1,167 tok/s`) | **`2.2347`** *(INT8 **`2.2357`**)* | **`9.34`** *(INT8 **`9.35`**)* | **`49.6%`** *(INT8 **`49.7%`**)* | **`75.7%`** *(INT8 **`75.9%`**)* | `19/24 (79.2%)` *(step 7K **`22/24`**)* | **`23/24 (95.8%)`** |
| **`Shale-13M-SFT` *(PoC)*** | **Wave 15** | `300` steps prompt-masked `--sft --qat` (`93` local `User:`/`Assistant:` pairs) | `2.7418` *(TinyStories shift)* | `15.52` | `43.3%` | `70.0%` | `20/24 (83.3%)` | **`23/24 (95.8%)`** |
| **`Shale-13M-SFT5K`** | **Wave 16** | `600` steps Cosine `--sft --qat` (`516.0s` @ `1,191 tok/s`, `5,072` single/2-turn pairs) | `2.5103` *(INT8 `2.5103`)* | `12.31` *(INT8 `12.31`)* | `47.2%` *(INT8 `47.0%`)* | `73.0%` *(INT8 `72.9%`)* | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |
| **`Shale-25M` *(100-Step Cal.)*** | **Wave 16** | `100`-step GT 740M calibration (`171.4s` @ `597–616 tok/s`, `B=8 S=128`, pending full run) | `5.0391` | `154.33` | `21.5%` | `39.6%` | `10/24 (41.7%)` | `13/24 (54.2%)` |

> **Multi-Turn SFT Note (`Shale-13M-SFT5K` vs PoC)**: Expanding `--sft` to `5,072` single- + 2-turn pairs with last-`Assistant:` masking preserved entity continuity across live `--chat` turns (*"dog named Max"* / *"cat named Tom"* -> *"What happened next?"* continuation @ `807.89 / 586.39 tok/s` CPU INT8) while recovering held-out `BLiMP` (`20 -> 21/24`) and cutting TinyStories PPL drift (`15.52 -> 12.31`). However, combining `4,700` TinyStories pairs with only `372` (`4×`) identity Q&A pairs pulled general identity prompts toward story tone.

---

## 2. `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Quality

Measuring the dynamic per-80-column INT8 activation quantization introduced in Wave 9 (`SSSE3` `pshufb` 16-way LUT) on **`Shale-13M-3K`** and **`Shale-13M-6K`** (`--eval ... --fast-int8`):

| Model & Mode | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP` | `StoryCloze` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-13M-3K` Exact** (GT 740M / CPU AVX1) | `2.7256` | `15.27` | **`43.4%`** | `68.2%` | `18/24 (75.0%)` | `23/24 (95.8%)` | Reference (`max_logit_err <= 0.000004`) |
| **`Shale-13M-3K` `SSSE3 INT8`** (`--fast-int8`) | **`2.7254`** | **`15.26`** | `43.3%` | **`68.2%`** | **`18/24 (75.0%)`** | **`23/24 (95.8%)`** | **`12/12` `100% EXACT`** (`max_logit_err=0.040361`) |
| **`Shale-13M-6K` Exact** (GT 740M / CPU AVX1) | `2.5032` | `12.22` | `46.3%` | `71.8%` | **`21/24 (87.5%)`** | `23/24 (95.8%)` | Reference (`max_logit_err <= 0.000004`) |
| **`Shale-13M-6K` `SSSE3 INT8`** (`--fast-int8`) | `2.5028` *(W13 `bias=63`)* | `12.22` | `46.4%` | `71.7%` | **`21/24 (87.5%)`** | `23/24 (95.8%)` | **`12/12` `100% EXACT`** (`max_logit_err=0.104724`) |
| **`Shale-13M-12K` Exact** (GT 740M / CPU AVX1) | `2.2729` | `9.71` | **`49.0%`** | `75.1%` | `20/24 (83.3%)` | **`23/24 (95.8%)`** | Reference (`max_logit_err <= 0.000007`) |
| **`Shale-13M-12K` `SSSE3 INT8`** (`--fast-int8`) | **`2.2725`** *(Hybrid `bias=63`)* | **`9.70`** | **`49.0%`** | **`75.2%`** | `20/24 (83.3%)` | **`23/24 (95.8%)`** | **`12/12` `100% EXACT`** (`max_logit_err=0.146488`) |
| **`Shale-13M-14K-Muon` Exact** / **`SSSE3 INT8`** | `2.2881` / `2.2876` | `9.86` / `9.85` | `48.3%` / `48.4%` | `74.9%` / `75.1%` | **`22/24 (91.7%)`** | `22/24 (91.7%)` | **`12/12` `100% EXACT`** (`max_logit_err=0.113902`) |
| **`Shale-13M-15K` Exact** / **`SSSE3 INT8`** | **`2.2347` / `2.2357`** | **`9.34` / `9.35`** | **`49.6%` / `49.7%`** | **`75.7%` / `75.9%`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** | **`13/13` `100% EXACT`** (`max_logit_err=0.157228`) |

---

## 3. Controlled `2M` Optimizer & Architecture Ablations (Waves 10 & 13)

- **Wave 13 `2,000`-step crossover (`--size 2m --steps 2000 --qat --seed 1337`)**: `--opt muon` led every evaluation checkpoint (`500..2000`), finishing at **`ValLoss 3.0458 | PPL 21.03 | Top1 39.47%`** (`466.47s`) vs `AdamW` **`3.0870 | PPL 21.91 | Top1 38.14%`** (`314.39s`) vs `--subln` `3.1802 | PPL 24.05` (`338.11s`, `BLiMP 20/24`).
- **Wave 13 `1,000`-step architectural bake-off (`--size 2m --steps 1000 --qat --seed 1337`)**: `ab_2m_base` (`3.3892 / PPL 29.64`) outperformed `--softcap` (`3.3929 / 29.75`), `--vres` (`3.3956 / 29.83`), and `--qknorm` (`3.4078 / 30.20`), even though `--vres` (`3.7788` vs `3.8005`) and `--softcap` (`3.7965`) improved step-`500` warmup; all three remain opt-in CLI flags (`arch_flags` @ `0x3C`). See [`docs/18-wave13-ablations-cpu-int8-and-13m-12k.md`](docs/18-wave13-ablations-cpu-int8-and-13m-12k.md) and [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md).

Identical seed (`1337`), `3,205,936`-token corpus, `200` steps WSD (`lr=1.5e-3 -> 1e-4`), BitNet QAT (`--eval` on exported `T158`):

| Optimizer | Train Speed | Step `100` Loss | Step `200` Loss | `ValLoss` | `PPL` | `Top-1 / Top-5` | `BLiMP` | `StoryCloze` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AdamW`** (`--opt adamw`) | **`7,763 tok/s`** (`26.4s`) | `5.0529` | `4.2235` | `4.3977` | `81.26` | **`26.5%`** `/ 45.3%` | **`15/24`** | `15/24` |
| **`Muon NS5`** (`--opt muon`) | `4,929 tok/s` (`41.6s`) | **`4.7536`** | **`4.1942`** | **`4.3891`** | **`80.57`** | `24.0% /` **`46.3%`** | `14/24` | `15/24` |

---

## 4. `13M` & `2M` Ternary Quality Progression Chart

```mermaid
xychart-beta
    title "13M Ternary Quality Progression: Held-Out Perplexity (lower is better)"
    x-axis ["13M-v1", "13M-v2", "13M-3K (1K)", "13M-3K (3K)", "13M-6K", "13M-12K", "13M-15K"]
    y-axis "Perplexity" 0 --> 100
    bar [90.43, 45.46, 28.57, 15.27, 12.22, 9.71, 9.34]
    line [90.43, 45.46, 28.57, 15.27, 12.22, 9.71, 9.34]
```
*Series: **Bar 1 / Line 1** = Held-out validation perplexity (`90.43 -> 9.34` on `Shale-13M-15K` in Wave 15).*

---

## 5. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval/eval.c`) |
| :--- | :--- | :--- |
| **`TinyStories` Corpus** (`TinyStoriesV2-GPT4-{train,valid}.txt`) | **Eldan & Li (2023)**, *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"*, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); Dataset Card [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Synthetic children's story training slices (`12 MB` / `60 MB`) and strictly disjoint `64 KB @ 15 MB` held-out validation split (`data/corpus.txt`). |
| **Held-Out Perplexity & Cross-Entropy** (`ValLoss`, `PPL`, `Top-1 / Top-5`) | **Hugging Face Documentation**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Exact next-token negative log-likelihood (`PPL = exp(ValLoss)`) and top-1/top-5 accuracy computed over the held-out validation slice. |
| **`BLiMP` (`24` Minimal Pairs)** | **Warstadt et al. (2019)**, *"BLiMP: The Benchmark of Linguistic Minimal Pairs for English"*, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582) | Zero-shot English grammar sensitivity comparing sequence log-probabilities across acceptable vs. ungrammatical minimal pairs. |
| **`StoryCloze` (`24` Narrative Items)** | **Mostafazadeh et al. (2016)**, *"A Corpus and Evaluation Framework for Descriptive Common Sense Story Generation"*, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot narrative coherence test comparing log-probabilities of plausible vs. implausible story endings given context. |

For full paper and technical documentation links across the project, see [`docs/REFERENCES.md`](docs/REFERENCES.md#5-sampling-corpus--evaluation-benchmarks).
