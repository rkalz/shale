# Wave 20: 100% Organic Pretraining & SFT, `GenBench (64)`, `MiniCPM5-1B` (May 2026), & `10 GB` Disk Hygiene

> **Priority #1 — Native Organic Shale**: Moves Shale training off synthetic/distilled stories onto 100% human-authored prose & human SFT (`Simple English Wikipedia` + `Project Gutenberg` + `BabyLM`, `WikiText-103` validation, and `Databricks Dolly 15k + OpenAssistant OASST2`), adds non-saturated `GenBench (64)` evaluation, generalizes GK208 inference attention up to `head_dim = 128` for **May 2026 `MiniCPM5-1B`**, and enforces automatic **`10 GB`** combined `models/` + `data/` disk cleanup.

---

## 1. Organic Corpus Pipeline & Tokenizer (`scripts/fetch_organic_corpus.ps1`, `src/core/bpe.c`)

1. **100% Human-Authored Corpora (Zero Synthetic Data)**:
   - Built via [`scripts/fetch_organic_corpus.ps1`](../scripts/fetch_organic_corpus.ps1) (pure PowerShell 5.1 + `curl.exe` + inline C# `System.Web.Extensions`, with `-DownloadOnly`, `-BuildOnly`, `-KeepRaw`, and `-Force`):
     - **Pretraining Mix (`organic_train.txt`, `60.24 MB`, `17,182` chunks separated by `<|endoftext|>`)**: `Simple English Wikipedia` (`24.00 MB`) + `Project Gutenberg` (`24.00 MB`) + `BabyLM` clean spoken/child-directed/subtitle human corpora (`12.00 MB`, via `BabyLM-community/BabyLM-2026-Strict` & `Strict-Small`).
     - **Held-Out Organic Validation (`organic_valid.txt`, `3.90 MB`, `1,136` chunks, `\n\n`-separated for fair cross-model `BPB`)**: Strictly disjoint **`93% / 7%`** split (`SimpleWiki 1.56 MB` + `Gutenberg 1.56 MB` + `BabyLM 0.78 MB`) with zero `<|endoftext|>` leakage.
     - **Official `WikiText-103` Validation (`wikitext103_valid.txt`, `1.09 MB`, `3,760` rows)**: Out-of-sample standard English Wikipedia benchmark from `Salesforce/wikitext` (`wikitext-103-raw-v1`).
     - **Human-Authored SFT (`organic_sft.txt`, `1.26 MB`, `6,272` pairs)**: `5,472` single-turn human instructions from `databricks/databricks-dolly-15k` (`CC BY-SA 3.0`) + `800` top-ranked English multi-turn trees from `OpenAssistant/oasst2` (`Apache 2.0`, fixing `JavaScriptSerializer` array deserialization via `IList`).
2. **Organic BPE Scalability Fixes (`src/core/bpe.c`)**:
   - **`bpe_train()` Dynamic Pair Hash Table**: Replaced fixed open-addressing capacity (`65536`) with dynamic resizing (`262144` initial capacity, 2x growth at 50% load factor) after hitting **`126,066`** unique word segments across `16.00 MB` of diverse organic prose (which previously hung linear probing on full buckets). Trained `models/tokenizer_organic.silbpe` (`3,839` merges, `V = 4096`) cleanly in **`48s`**.
   - **`spm_encode_span()` `O(N log N)` Heap Encoder**: Replaced the `O(N^2)` SentencePiece rescan with a doubly-linked list + binary max-heap respecting exact tie-breaking (`score > b.score || (score == b.score && pos < b.pos)`).

---

## 2. `GenBench (64)`, `Q4_1`/`Q5_1` GGUF Support, & `head_dim = 128` GK208 Fix

1. **`GenBench (64)` in `--eval` (`src/eval/eval.h`, `src/eval/eval.c`, `src/train/train.c`)**:
   - Kept `BLiMP (24)` and `StoryCloze (24)` untouched for Waves 1–19 continuity.
   - Added `GEN_SYNTAX_PAIRS[32]` (challenging general-English subject-verb agreement, reflexives, NPIs, island constraints, and irregular morphology) + `GEN_FACT_ITEMS[32]` (real-world geography, science, astronomy, biology, and history completions), printed in `[EVAL]` and `[EVAL-MID]`.
2. **`GGUF` `Q4_1` / `Q5_1` Import & `head_dim <= 128` GPU Attention**:
   - Added `GGML_T_Q4_1 = 3` (`20 bytes / 32 weights`) and `GGML_T_Q5_1 = 7` (`24 bytes / 32 weights`) decoding in [`src/compat/gguf.c`](../src/compat/gguf.c), unblocking `SmolLM2-360M-Instruct-Q4_0.gguf` (`blk.0.ffn_down.weight`).
   - Generalized `gqa_attn_sm35` and `gqa_attn_batch_sm35` in [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl) from 2 elements/lane (`head_dim <= 64`) to 4 elements/lane (`lane`, `lane+32`, `lane+64`, `lane+96` for `head_dim <= 128`), fixing `MiniCPM5-1B` (`d=1536, H=16/2, hd=128`) on GT 740M (**`16.12 tok/s`** decode, **`30.88 tok/s`** prefill, matching CPU AVX1's exact English greedy output; previously `head_dim=128` truncated dims `64..127` with `max_logit_err=18.83`).
   - *(Note on `MiniCPM5-1B` HD 4000)*: Because `MiniCPM5-1B` carries a `V = 130,560` FP32 `token_emb` table (**`802 MB`**), Intel HD 4000 (`clCreateBuffer(RO, 802160640)` failed `-61`) cannot allocate it, while GT 740M (`2 GB` VRAM) and CPU AVX1 (`max_logit_err=0.000030` vs Scalar) run it cleanly.

---

## 3. Native Organic Shale Training Results (GT 740M, `B=8, S=128`)

All native models were trained directly on GT 740M (`16,261,905` tokens in `organic_train.txt`, quantized to `T158` `1.60 bpw`):

| Checkpoint | Schedule & Data | `3K / 2K` Wall Time | Best Held-Out **Organic** (`ValLoss / PPL / BPB`) | **WikiText-103** (`ValLoss / PPL / BPB`) | `BLiMP` | `Cloze` | `Gen64` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-13M-Organic-3K`** | `3,000` steps QAT WSD (`lr=8e-4->1e-4`, `~1,165 tok/s`) | `2,651.03s` | **`4.6331 / 102.83 / 2.025`** *(INT8 `4.6333 / 102.86 / 2.025`)* | **`4.7157 / 111.69 / 2.561`** | **`19/24 (79.2%)`** | **`19/24 (79.2%)`** | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-SFT`** | `600` steps QAT Cosine (`6,272` Dolly+OASST2 pairs, `lr=3e-4->3e-5`, `~1,183 tok/s`) | `532.26s` | `4.9555 / 141.95 / 2.166` | `4.8743 / 130.88 / 2.647` | `17/24 (70.8%)` | `18/24 (75.0%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-2K`** | `2,000` steps QAT WSD (`lr=5e-4->5e-5`, `606 tok/s`) | `3,400.43s` | **`4.8010 / 121.63 / 2.099`** *(INT8 `4.8006 / 121.59 / 2.099`)* | `4.8635 / 129.47 / 2.641` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |

- **Training Curve (`Shale-13M-Organic-3K` on GT 740M)**: Step `500` (`5.5412 / 254.99 PPL / 2.422 BPB / 41/64 Gen64`) -> `1000` (`5.2483 / 190.25`) -> `1500` (`4.9552 / 141.91`) -> `2000` (`4.8701 / 130.33`) -> `2500` (`4.7949 / 120.90 / 2.096 BPB / 40/64`) -> **`3000` (`4.6331 / 102.83 PPL / 2.025 BPB / 43/64 Gen64`)**.
- **Scaling Signal (`25M` vs `13M`)**: At the matched `2,000`-step mark (`2.05M` tokens), **`Shale-25M-Organic`** already beat **`Shale-13M-Organic`** (`ValLoss 4.8010` / `PPL 121.63` vs `4.8701` / `130.33`) and achieved `100%` `12/12` `CPU-INT8` greedy match, motivating training-speed & longer-run upgrades in Wave 21+.
- **Full `19/19 [PASS]` Cross-Backend `--verify` Parity**: Both `shale_13m_organic_3k_best_t158.sil` and `shale_25m_organic_2k_best_t158.sil` passed **19/19 `[PASS]` `100% EXACT`** across Scalar (`0.000003` / `0.000006`), `SSSE3 INT8` (`0.058730` `11/12` / `0.037423` `12/12`), GT 740M (`Fused` / `Mega` / `Burst` / `KV-FP16`), Intel HD 4000 (`SLM` / `1-WG Mega` / `Burst` / `KV-FP16` / `KV-INT8`), and all Prefill engines.

---

## 4. Full 11-Model Multi-Domain `--eval` Comparison (Shale `2M–25M` vs `2024–2026` Open LLMs)

All 11 models evaluated on the same Shale `--eval` pipeline across three held-out text domains + three zero-shot suites:

| Model & Quant (`Release`) | Size (`Active`) | **Organic `BPB`** *(lower=better)* | **WikiText-103 `BPB`** | **TinyStories `BPB`** | `BLiMP (24)` | `StoryCloze (24)` | **`GenBench (64)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-8K-Muon`** (`T158`, W14 TinyStories) | `~2M` (`2.87 MB`) | `2.955` | `5.163` | `1.033` | `21/24 (87.5%)` | `23/24 (95.8%)` | `32/64 (50.0%)` |
| **`Shale-13M-15K`** (`T158`, W15 TinyStories) | `~13M` (`7.57 MB`) | `2.893` | `4.803` | **`0.850`** | `19/24 (79.2%)` | `23/24 (95.8%)` | `34/64 (53.1%)` |
| **`Shale-13M-SFT5K`** (`T158`, W16 TinyStories SFT) | `~13M` (`7.57 MB`) | `3.018` | `4.873` | `0.954` | `21/24 (87.5%)` | `23/24 (95.8%)` | `34/64 (53.1%)` |
| **`Shale-13M-Organic-3K`** (`T158`, **W20 3M tok**) | `~13M` (`7.57 MB`) | **`2.025`** | **`2.561`** | `1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-SFT`** (`T158`, W20 Human SFT) | `~13M` (`7.57 MB`) | `2.166` | `2.647` | `1.830` | `17/24 (70.8%)` | `18/24 (75.0%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-2K`** (`T158`, W20 2M tok) | `~25M` (`12.77 MB`) | `2.099` | `2.641` | `1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Baguettotron-321M`** (`Q4_0`, Nov 2025, `23.79 tok/s`) | `321M` (`172.48 MB`) | `1.831` | `1.641` | `1.295` | `22/24 (91.7%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`SmolLM2-135M-Instruct`** (`Q4_0`, 2024, `60.38 tok/s`) | `135M` (`72.28 MB`) | `1.646` | `1.477` | `1.054` | `20/24 (83.3%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`, 2024, `15.79 tok/s`) | `1.1B` (`555.27 MB`) | `1.735` | `1.576` | `1.057` | `22/24 (91.7%)` | `23/24 (95.8%)` | `57/64 (89.1%)` |
| **`MiniCPM5-1B`** (`Q4_0`, **May 2026**, `16.12 tok/s`) | `1B` (`472.37 MB`) | `1.901` | `1.453` | `1.157` | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`SmolLM2-360M-Instruct`** (`Q4_0`, 2024, `24.22 tok/s`) | `360M` (`194.30 MB`) | **`1.531`** | **`1.329`** | **`0.905`** | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |

- **8.86x WikiText-103 PPL Reduction**: Switching `Shale-13M` from `15,000` synthetic TinyStories steps onto just `3,000` organic steps (`3.07M` tokens, `0.19` epochs) cut WikiText-103 PPL **`8.86x`** (`990.09 -> 111.69`), cut Organic PPL **`3.94x`** (`405.37 -> 102.83`), lifted **`GenBench (64)` by `+14.1%`** (`53.1% -> 67.2%`), and brought `Shale-13M-Organic-3K` within **`+0.124 BPB`** of May 2026 **`MiniCPM5-1B`** (`1.901`) on held-out Organic prose.

---

## 5. Verbatim Sample Generations & `10 GB` Disk Hygiene

- **`Shale-13M-Organic-3K`** (`529.27 tok/s` `mega`, `ctx=256`, `temp=0.0`):
  > `The solar system consists of "Sims" (900). = = = ANTO) = = = Tusia Kanos is a commune in the U.S. state of South America, United States. It is about the population of 1,388.`
- **`Shale-25M-Organic-2K`** (`363.61 tok/s` `mega`, `ctx=256`, `temp=0.0`):
  > `In the year 1842, the expedition set out "The Lion of Brandes Father". = = = Nexte Kriti = = = Phado Luayan (1989) was a municipality in Bota. He is known for his debut studio album in the north of France.`
- **`SmolLM2-360M-Instruct`** (`24.22 tok/s` `mega`, `--chat-fmt`, `temp=0.0`):
  > `Gravity is a force that attracts objects toward each other, causing them to fall towards the ground.`
- **`Baguettotron-321M`** (`23.79 tok/s` `mega`, `temp=0.0`):
  > `The capital city of France is ● located in the administrative region of Île-de-France, which is itself a major metropolitan area.`
- **`MiniCPM5-1B`** (`16.12 tok/s` `gt740m`, `--chat-fmt`, `temp=0.0`, post `head_dim=128` fix):
  > `The capital of France is Paris. This is a known fact, and the response is in English.`
- **`10 GB` Combined `models/` + `data/` Hygiene**: [`scripts/prune_models.ps1`](../scripts/prune_models.ps1) and [`scripts/prune_data.ps1`](../scripts/prune_data.ps1) enforce a **`10.0 GB`** combined cap, clearing `data\raw/` (`328.8 MB -> 0 MB`), compressing retired synthetic corpora (`data\archive\retired_synthetic_data.zip`) and finished training files (`data\archive\organic_train_data.zip`), and pruning redundant intermediates so `models\` + `data\` stay lean well below `10 GB`.
