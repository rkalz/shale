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
| **`Shale-2M-3K`** | Wave 11 | `3000` steps WSD QAT (`464.1s`, `6,620 tok/s`) | **`2.9336`** | **`18.79`** | **`40.3%`** | **`64.9%`** | **`21/24 (87.5%)`** | **`21/24 (87.5%)`** *(peak `23/24`)* |
| **`SiliconLM-13M-v1`** | Wave 1 | `240` steps Cosine (`453.3s`, `0.08` epochs) | `4.5046` | `90.43` | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |
| **`SiliconLM-13M-v2`** | Wave 2 | `500` steps Cosine (`855.3s`, `0.16` epochs) | `3.8169` | `45.46` | `32.4%` | `53.4%` | `19/24 (79.2%)` | `16/24 (66.7%)` |
| **`Shale-13M-3K`** | Wave 5 | `3000` steps WSD (`2,466.2s`, `0.96` epochs) | `2.7256` *(INT8 `2.7254`)* | `15.27` *(INT8 `15.26`)* | `43.4%` | `68.2%` | `18/24 (75.0%)` *(peak `21/24`)* | **`23/24 (95.8%)`** |
| **`Shale-13M-6K`** | **Wave 12** | `+3000` steps WSD on `60 MB` (`2,527.7s`, warm-start) | **`2.5032`** *(INT8 `2.5039`)* | **`12.22`** *(INT8 `12.23`)* | **`46.3%`** | **`71.8%`** | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** |

---

## 2. `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Quality

Measuring the dynamic per-80-column INT8 activation quantization introduced in Wave 9 (`SSSE3` `pshufb` 16-way LUT) on **`Shale-13M-3K`** and **`Shale-13M-6K`** (`--eval ... --fast-int8`):

| Model & Mode | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP` | `StoryCloze` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-13M-3K` Exact** (GT 740M / CPU AVX1) | `2.7256` | `15.27` | **`43.4%`** | `68.2%` | `18/24 (75.0%)` | `23/24 (95.8%)` | Reference (`max_logit_err <= 0.000004`) |
| **`Shale-13M-3K` `SSSE3 INT8`** (`--fast-int8`) | **`2.7254`** | **`15.26`** | `43.3%` | **`68.2%`** | **`18/24 (75.0%)`** | **`23/24 (95.8%)`** | **`12/12` `100% EXACT`** (`max_logit_err=0.040361`) |
| **`Shale-13M-6K` Exact** (GT 740M / CPU AVX1) | **`2.5032`** | **`12.22`** | **`46.3%`** | **`71.8%`** | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** | Reference (`max_logit_err <= 0.000004`) |
| **`Shale-13M-6K` `SSSE3 INT8`** (`--fast-int8`) | `2.5039` | `12.23` | `46.3%` | `71.7%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** | **`12/12` `100% EXACT`** (`max_logit_err=0.072734`) |

---

## 3. Controlled `2M` Optimizer A/B (`AdamW` vs. `Muon NS5`, Wave 10)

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
    x-axis ["13M-v1 (240)", "13M-v2 (500)", "13M-3K (1000)", "13M-3K (2000)", "13M-3K (3000)", "13M-6K (5000)", "13M-6K (6000)"]
    y-axis "Perplexity" 0 --> 100
    bar [90.43, 45.46, 28.57, 19.98, 15.27, 14.65, 12.22]
    line [90.43, 45.46, 28.57, 19.98, 15.27, 14.65, 12.22]
```
*Series: **Bar 1 / Line 1** = Held-out validation perplexity (lower is better).*

---

## 5. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval.c`) |
| :--- | :--- | :--- |
| **`TinyStories` Corpus** (`TinyStoriesV2-GPT4-{train,valid}.txt`) | **Eldan & Li (2023)**, *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"*, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); Dataset Card [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Synthetic children's story training slices (`12 MB` / `60 MB`) and strictly disjoint `64 KB @ 15 MB` held-out validation split (`data/corpus.txt`). |
| **Held-Out Perplexity & Cross-Entropy** (`ValLoss`, `PPL`, `Top-1 / Top-5`) | **Hugging Face Documentation**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Exact next-token negative log-likelihood (`PPL = exp(ValLoss)`) and top-1/top-5 accuracy computed over the held-out validation slice. |
| **`BLiMP` (`24` Minimal Pairs)** | **Warstadt et al. (2019)**, *"BLiMP: The Benchmark of Linguistic Minimal Pairs for English"*, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582) | Zero-shot English grammar sensitivity comparing sequence log-probabilities across acceptable vs. ungrammatical minimal pairs. |
| **`StoryCloze` (`24` Narrative Items)** | **Mostafazadeh et al. (2016)**, *"A Corpus and Evaluation Framework for Descriptive Common Sense Story Generation"*, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot narrative coherence test comparing log-probabilities of plausible vs. implausible story endings given context. |

For full paper and technical documentation links across the project, see [`docs/REFERENCES.md`](docs/REFERENCES.md#5-sampling-corpus--evaluation-benchmarks).
