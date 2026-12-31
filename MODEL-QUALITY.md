# Shale Model Quality Benchmarks

> **Living cross-platform model quality ledger** spanning **Desktop RDNA 3 (`Shale-125M` -> `Shale-300M` -> `Shale-MoE-1.5B` Wave 15 + active Wave 16)** and **legacy 2013 laptop baselines (`Wave 1` -> `Wave 23`)**, evaluated via `--eval`, `--eval-useful`, `--score-mc`, `--gen-batch`, `run_qa_eval.py`, `run_tier2_eval.py`, and `audit_rag_recall.py`.
> - **Superseded intermediate checkpoints (`Waves 2–13`) and controlled `2M` ablations** are preserved verbatim in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md).
> - For raw kernel/backend inference and training speeds, see [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) ([`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) for historical waves).
> - Detailed Wave 15/16 trackers: [`docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md`](docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md) · [`docs/ports/desktop-rdna3/19-wave16-scaling-and-rag-v2.md`](docs/ports/desktop-rdna3/19-wave16-scaling-and-rag-v2.md).

---

## 1. Latest Flagship: `Shale-MoE-1.5B` (`v7`, Wave 15 Release Candidate & Wave 16 Progress)

- **Pretraining & Cooldown (`RX 7900 XTX`, `S=2048, V=32K, NorMuon + RelaxQAT + Rho-1 + MTP`):**
  - Wave 15 Leg 1 (`35,000` steps): `val_loss=2.6300 / val_ppl=13.87` → `1,500`-step cooldown: **`val_ppl=11.54`**.
  - Wave 16 Leg 2 (`35,000 → 55,000`, **running**): best observed **`val_loss=2.5360 / val_ppl=12.63`** at `step 47,000` (`10,515+ tok/s`).

| Benchmark (`Shale-MoE-1.5B v7`, `T158`) | W14 Baseline | **W15 Merged (`t158` RC)** | W15 Hybrid (`t158`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Base `--eval` (`ValLoss / PPL / Top-1`) | — | `3.4344 / 31.01` / **`38.2%`** | **`3.4170 / 30.48`** / `37.5%` | Both **`BLiMP=24/24`**, **`Cloze=24/24`**, **`Gen64=60/64 (93.8%)`** |
| `--eval-useful --rag` (`RealUse / Rep4 / Noise`) | — | `28/32 (87.5%)` / `11.4%` / `0/12` | **`29/32 (90.6%)`** / **`2.4%`** / `0/12` | Both `RC=15/16` |
| `arc_easy` (`acc_norm`, `N=250`) | `44.8%` | `45.2%` (`52.0%` raw) | **`45.6%`** (`52.0%` raw) | `+0.4`–`+0.8` pts vs. W14 |
| `piqa` (`acc_norm`, `N=250`) | `57.2%` | **`60.8%`** (`57.2%` raw) | `60.0%` (`57.2%` raw) | **`+3.6` pts** vs. W14 |
| `hellaswag` (`acc_norm`, `N=250`) | `31.2%` | `34.0%` (`35.6%` raw) | **`35.2%`** (`36.8%` raw) | **`+2.8`–`+4.0` pts** vs. W14 |
| `gsm8k` (`no-think` / `--think-mode`, `N=100`) | `3.0%` / `8.0%` | **`3.0%`** / `4.0%` (`wf=96%`) | `0.0%` / **`4.0%`** (`wf=98%`) | `100/100` emitted `<think>` when prompted |
| `mbpp` / `mbpp_plus` (`no-think`, `N=100`) | `1.0%–4.0%` / `3.0%` | `4.0%` / **`5.0%`** | **`6.0%`** / `4.0%` | New `mbpp_plus` high on W15 Merged |
| Tier-2 `ifeval` (`N=150`) / `math500` (`N=100`) | `10.7%` / `1.0%` | **`13.3%`** / `2.0%` | `12.0%` / **`3.0%`** | New `ifeval` high on W15 Merged |
| Tier-2 `niah2048` (`N=20`) | `50.0%` | **`30.0%`** (`6/20`) | `10.0%` (`2/20`) | **3×** better than Hybrid |
| `hotpot_distractor` (`contains / f1 / false_refusal`) | — | **`28.0% / 21.0% / 2.7%`** | `19.3% / 13.9% / 5.3%` | `false_premise` `0/2` failed (vs `2/2` Hybrid) |
| `coqa_multiturn` (`contains / f1`) | — | **`18.7% / 16.8%`** | `14.0% / 10.6%` | `repeat_prev_turn` **`6.46%`** vs `9.85%` |
| 100-Conv Fuzz (`think_tag_bleed / forum_bp`) | `0.00% / 0.62%` | **`0.00% / 0.00%`** | `17.23% / 0.00%` | **Verdict: `w15_merged_t158` promoted as W15 RC** |

- **Full-English-Wikipedia `.silrag` Recall (`nq_open_val_200`, `rag_open_v7.silrag`, `2,505,261` docs):** BM25F `recall@2` `16.5%` (W15 `348K`) → **`34.5% (69/200)`**, **`recall@3=37.5% (75/200)`**, **`recall@8=39.5% (79/200)`**, `gated_empty=2`, theoretical ceiling **`79.0% (158/200)`**, warm `6.62s` (`33 ms/q`). Dense-only `shale_emb` first pass (`2.366 GB` `.silrag` v2) achieved `8.0 ms/q` (**4× faster than BM25F**) and is currently being retrained with lowercase + header-aligned + BM25 hard-negative triplets to close the lexical miss gap.

---

## 2. Native Shale Progress: Wave 1 Baselines -> `Shale-300M` (`T158` `1.60 bpw`)

| Model (`T158` `1.60 bpw`) | Wave | Domain & Training Data | **Organic** (`ValLoss / PPL / BPB`) | **WikiText-103** (`ValLoss / PPL / BPB`) | **TinyStories** (`ValLoss / PPL / BPB`) | `BLiMP (24)` | `StoryCloze (24)` | **`GenBench (64)`** |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** *(Initial Baseline)* | W1 | Synthetic TinyStories (`450` steps, `137.8s`) | — | — | `4.0049 / 54.87 / —` | `15/24 (62.5%)` | `17/24 (70.8%)` | — |
| **`Shale-2M-8K-Muon`** *(Latest `2M`)* | W14 | Synthetic TinyStories (`+2K` `Muon`, `472s`) | `6.1333 / 460.97 / 2.955` | `7.4140 / 1659.06 / 5.163` | `2.7156 / 15.11 / 1.033` | `21/24 (87.5%)` | `23/24 (95.8%)` | `32/64 (50.0%)` |
| **`SiliconLM-13M-v1`** *(Initial Baseline)* | W1 | Synthetic TinyStories (`240` steps, `453.3s`) | — | — | `4.5046 / 90.43 / —` | `15/24 (62.5%)` | `16/24 (66.7%)` | — |
| **`Shale-13M-15K`** *(Latest Synthetic `13M`)* | W15 | Synthetic TinyStories (`15K` WSD, `7,635s`) | `6.0048 / 405.37 / 2.893` | `6.8978 / 990.09 / 4.803` | **`2.2347 / 9.34 / 0.850`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** | `34/64 (53.1%)` |
| **`Shale-13M-SFT5K`** *(Synthetic Chat)* | W16 | Synthetic SFT (`600` steps, `5,072` pairs) | `6.2642 / 525.44 / 3.018` | `6.9984 / 1094.83 / 4.873` | `2.5103 / 12.31 / 0.954` | `21/24 (87.5%)` | **`23/24 (95.8%)`** | `34/64 (53.1%)` |
| **`Shale-13M-Organic-3K`** *(Wave 20 Base)* | W20 | **100% Organic** (`3K` WSD, `3.07M` tok, `2,651s`) | `4.6331 / 102.83 / 2.025` | `4.7157 / 111.69 / 2.561` | `4.0706 / 58.59 / 1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-v2`** *(Wave 22 Base `13M`)* | W22 | Clean Organic v2 (`1.8K` Dual-GPU, `14.75M` tok) | `4.2652 / 71.18 / 1.865` | `4.2775 / 72.06 / 2.323` | `3.7843 / 44.00 / 1.629` | `22/24 (91.7%)` | `20/24 (83.3%)` | `42/64 (65.6%)` |
| **`Shale-13M-Organic-v2-SFT`** *(Wave 22 Chat `13M`)* | W22 | 20% Replay SFT (`200` Cosine, `10,753` pairs) | `4.3459 / 77.16 / 1.900` | `4.2660 / 71.23 / 2.317` | `3.7854 / 44.05 / 1.629` | `23/24 (95.8%)` | `20/24 (83.3%)` | `41/64 (64.1%)` |
| **`Shale-13M-Organic-v3-8K`** *(**Latest Base `13M` `8K`**)* | **W23** | **Organic v3 + `FineWeb-Edu`** (`1.8K`+`540` QAT, `8K`) | `4.5491 / 94.55 / 1.828` | `4.5401 / 93.70 / 2.204` | — | **`24/24 (100.0%)`** | `20/24 (83.3%)` | **`48/64 (75.0%)`** |
| **`Shale-13M-Organic-v3-8K-SFT`** *(**Latest Chat `13M` `8K`**)* | **W23** | **Replay SFT v3** (`200` steps, `12,534` pairs) | `4.6139 / 100.88 / 1.854` | `4.5670 / 96.25 / 2.217` | — | **`24/24 (100.0%)`** | `21/24 (87.5%)` | **`48/64 (75.0%)`** |
| **`Shale-25M` *(100-Step Cal.)*** | W16 | Synthetic TinyStories (`100` steps calibration) | — | — | `5.0391 / 154.33 / —` | `10/24 (41.7%)` | `13/24 (54.2%)` | — |
| **`Shale-25M-Organic-2K`** *(Wave 20 Base)* | W20 | **100% Organic** (`2K` WSD, `2.05M` tok, `3,400s`) | `4.8010 / 121.63 / 2.099` | `4.8635 / 129.47 / 2.641` | `4.1953 / 66.37 / 1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Shale-25M-Organic-v2`** *(Wave 22 Base `25M`)* | W22 | Clean Organic v2 (`1.2K` Dual-GPU, `9.83M` tok) | `4.3569 / 78.01 / 1.905` | `4.5875 / 98.25 / 2.491` | `3.8797 / 48.41 / 1.670` | `19/24 (79.2%)` | `20/24 (83.3%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-v2-SFT`** *(Wave 22 Chat `25M`)* | W22 | 20% Replay SFT (`150` Cosine, `10,753` pairs) | `4.4126 / 82.49 / 1.929` | `4.5139 / 91.27 / 2.451` | `3.9090 / 49.85 / 1.682` | `21/24 (87.5%)` | `21/24 (87.5%)` | `41/64 (64.1%)` |
| **`Shale-25M-Organic-v3`** *(**Latest Base `25M`**)* | **W23** | **Organic v3 Cont.** (`1.8K` Dual-GPU, QAT>`1260`) | **`4.1643 / 64.35 / 1.820`** | `4.0631 / 58.16 / 2.207` | — | `20/24 (83.3%)` *(22 INT8)* | `21/24 (87.5%)` | `43/64 (67.2%)` |
| **`Shale-25M-Organic-v3-SFT`** *(Wave 23 Chat `25M`)* | W23 | Replay SFT v3 (`200` steps, `12,534` pairs) | `4.2251 / 68.38 / 1.847` | `4.0621 / 58.10 / 2.206` | — | `21/24 (87.5%)` | `22/24 (91.7%)` | `45/64 (70.3%)` |
| **`Shale-125M-v5-Base`** *(Phase C Base `125M` `8K`, `FP32 head`)* | **PhC** | **Organic v5** (`6K` `NorMuon`+`RelaxQAT`, `196.6M` tok) | `3.4869 / 32.68 / 1.186` | `2.8783 / 17.78 / 1.402` | — | **`24/24 (100.0%)`** | `23/24 (95.8%)` | `55/64 (85.9%)` |
| **`Shale-125M-v5-SFT`** *(Phase C Chat `125M` `8K`, `FP32 head`)* | **PhC** | **Replay SFT v5** (`400` steps, `17,558` pairs) | `3.6123 / 37.05 / 1.229` | `2.9971 / 20.03 / 1.460` | — | **`24/24 (100.0%)`** | `23/24 (95.8%)` | `58/64 (90.6%)` |
| **`Shale-125M-v6-Base`** *(Overnight Base `125M` `16K`, `FP16 head`)* | **W10** | **Organic v6** (`24K` `NorMuon+AttnRes`, `1.18B` tok) | **`3.3771 / 29.29 / 1.056`** | **`2.9630 / 19.36 / 1.306`** | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`Shale-125M-v6-SFT`** *(Overnight Chat `125M` `16K`, `FP32 head`)* | **W9** | **Replay SFT v6** (`800` steps, `48,400` pairs) | `3.5798 / 35.87 / 1.119` | `3.1539 / 23.43 / 1.390` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`Shale-125M-v6-SFT2`** *(`S=1024` Rich SFT, `FP16 head`)* | **W10** | **UltraFeedback+SFT v6** (`1K` steps, `29,079` pairs) | `3.5775 / 35.78 / 1.119` | `3.1887 / 24.26 / 1.405` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`Shale-125M-v6-ORPO`** *(**`S=1024` Aligned `125M`, `FP16 head`**)* | **W10** | **ORPO** (`400` steps, `20K` prefs, `lam=0.15`) | `3.6083 / 36.90 / 1.128` | `3.2415 / 25.57 / 1.429` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `55/64 (85.9%)` |
| **`Shale-300M-v1-Base`** *(**Phase D Base `306M` `16K`, `FP16 head`**)* | **PhD** | **Organic v6** (`14K` `NorMuon+AttnRes`, `688.1M` tok) | **`3.3366 / 28.12 / 1.043`** | **`2.9239 / 18.61 / 1.289`** | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`Shale-300M-v1-SFT`** *(Phase D `S=1024` SFT, `FP16 head`)* | **PhD** | **UltraFeedback+SFT v6** (`1K` steps, `29,072` pairs) | `3.4973 / 33.03 / 1.094` | `3.1059 / 22.33 / 1.369` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`Shale-300M-v1-ORPO`** *(**Phase D `S=1024` ORPO, `FP16 head`**)* | **PhD** | **ORPO** (`400` steps, `20K` prefs, `lam=0.15`) | `3.5178 / 33.71 / 1.100` | `3.1434 / 23.18 / 1.385` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |

*(Wave 23 geo-stub-purged `Organic v3` (`FineWeb-Edu` + `SimpleWiki` + `Gutenberg` + `BabyLM`) pushed `Shale-13M-Organic-v3-8K` to **`24/24 (100%) BLiMP` + `48/64 (75.0%) GenBench`**, and pushed `Shale-25M-Organic-v3` to **`64.35` Organic Valid PPL (`1.820 BPB`)**, **`58.16` WT-103 Valid PPL** (`58.10` SFT), and **`83.45` frozen WT-103 Test PPL** (`-34.6%` vs Wave 22 `127.69`).)*

---

## 3. Shale (`2M`–`300M`) vs. 2024–2026 Open-Weight LLMs (`BPB`, `BLiMP`, `StoryCloze`, `GenBench 64`)

Direct `--eval` comparison across **25 model checkpoints** on held-out **Organic**, **WikiText-103**, and **TinyStories** using tokenizer-invariant **`BPB` (Bits per UTF-8 Byte)** alongside zero-shot **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`**:

| Model & Quantization | Active Size | Tokenizer (`Vocab`) | **Organic `BPB`** *(lower=better)* | **WT-103 `BPB`** | **TinyStories `BPB`** | **`BLiMP (24)`** | **`StoryCloze (24)`** | **`GenBench (64)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-8K-Muon`** (`T158`, W14) | `2.87 MB` | `BPE1` (`4096`) | `2.955` | `5.163` | `1.033` | `21/24 (87.5%)` | `23/24 (95.8%)` | `32/64 (50.0%)` |
| **`Shale-13M-15K`** (`T158`, W15) | `7.57 MB` | `BPE1` (`4096`) | `2.893` | `4.803` | **`0.850`** | `19/24 (79.2%)` | `23/24 (95.8%)` | `34/64 (53.1%)` |
| **`Shale-13M-Organic-3K`** (`T158`, W20) | `7.57 MB` | `BPE1` (`4096`) | `2.025` | `2.561` | `1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | **`43/64 (67.2%)`** |
| **`Shale-13M-Organic-v2`** (`T158`, W22) | `7.57 MB` | `BPE1` (`4096`) | `1.865` | `2.323` | `1.629` | `22/24 (91.7%)` | `20/24 (83.3%)` | `42/64 (65.6%)` |
| **`Shale-13M-Organic-v2-SFT`** (`T158`, W22) | `7.57 MB` | `BPE1` (`4096`) | `1.900` | `2.317` | `1.629` | `23/24 (95.8%)` | `20/24 (83.3%)` | `41/64 (64.1%)` |
| **`Shale-13M-Organic-v3-8K`** (`T158`, **W23**) | `12.83 MB` | `BPE1` (`8192`) | `1.828` | `2.204` | — | **`24/24 (100.0%)`** | `20/24 (83.3%)` | `48/64 (75.0%)` |
| **`Shale-13M-Organic-v3-8K-SFT`** (`T158`, **W23**) | `12.83 MB` | `BPE1` (`8192`) | `1.854` | `2.217` | — | **`24/24 (100.0%)`** | `21/24 (87.5%)` | `48/64 (75.0%)` |
| **`Shale-25M-Organic-2K`** (`T158`, W20) | `12.77 MB` | `BPE1` (`4096`) | `2.099` | `2.641` | `1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Shale-25M-Organic-v2`** (`T158`, W22) | `12.77 MB` | `BPE1` (`4096`) | `1.905` | `2.491` | `1.670` | `19/24 (79.2%)` | `20/24 (83.3%)` | `40/64 (62.5%)` |
| **`Shale-25M-Organic-v2-SFT`** (`T158`, W22) | `12.77 MB` | `BPE1` (`4096`) | `1.929` | `2.451` | `1.682` | `21/24 (87.5%)` | `21/24 (87.5%)` | `41/64 (64.1%)` |
| **`Shale-25M-Organic-v3`** (`T158`, **W23**) | `12.77 MB` | `BPE1` (`4096`) | **`1.820`** | `2.207` | — | `20/24 (83.3%)` | `21/24 (87.5%)` | `43/64 (67.2%)` |
| **`Shale-25M-Organic-v3-SFT`** (`T158`, W23) | `12.77 MB` | `BPE1` (`4096`) | `1.847` | `2.206` | — | `21/24 (87.5%)` | `22/24 (91.7%)` | `45/64 (70.3%)` |
| **`Shale-125M-v5-Base`** (`T158`+`FP32 head`, **PhC**) | `46.71 MB` | `BPE1` (`8192`) | `1.186` | `1.402` | — | **`24/24 (100.0%)`** | `23/24 (95.8%)` | `55/64 (85.9%)` |
| **`Shale-125M-v5-SFT`** (`T158`+`FP32 head`, **PhC**) | `46.71 MB` | `BPE1` (`8192`) | `1.229` | `1.460` | — | **`24/24 (100.0%)`** | `23/24 (95.8%)` | `58/64 (90.6%)` |
| **`Shale-125M-v6-Base`** (`T158`+`FP16 head`, **W10**) | `46.81 MB` | `BPE1` (`16384`) | **`1.056`** | **`1.306`** | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`Shale-125M-v6-SFT`** (`T158`+`FP32 head`, **W9**) | `70.81 MB` | `BPE1` (`16384`) | `1.119` | `1.390` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`Shale-125M-v6-ORPO`** (`T158`+`FP16 head`, **W10**) | `46.81 MB` | `BPE1` (`16384`) | `1.128` | `1.429` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `55/64 (85.9%)` |
| **`Shale-300M-v1-Base`** (`T158`+`FP16 head`, **PhD**) | `88.89 MB` | `BPE1` (`16384`) | **`1.043`** | **`1.289`** | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`Shale-300M-v1-SFT`** (`T158`+`FP16 head`, **PhD**) | `88.89 MB` | `BPE1` (`16384`) | `1.094` | `1.369` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`Shale-300M-v1-ORPO`** (`T158`+`FP16 head`, **PhD**) | `88.89 MB` | `BPE1` (`16384`) | `1.100` | `1.385` | — | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`Baguettotron-321M`** (`Q4_0`, Nov 2025) | `172.48 MB` | `BPE2 GPT-2` (`65536`) | `1.831` | `1.641` | `1.295` | `22/24 (91.7%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`MiniCPM5-1B`** (`Q4_0`, **May 2026**) | `472.37 MB` | `BPE2 GPT-2` (`130560`) | `1.901` | `1.453` | `1.157` | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`, 2024) | `555.27 MB` | `BPE2 SPM` (`32000`) | `1.735` | `1.576` | `1.057` | `22/24 (91.7%)` | `23/24 (95.8%)` | `57/64 (89.1%)` |
| **`SmolLM2-135M-Instruct`** (`Q4_0`, 2024) | `72.28 MB` | `BPE2 GPT-2` (`49152`) | `1.646` | `1.477` | `1.054` | `20/24 (83.3%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`SmolLM2-360M-Instruct`** (`Q4_0`, 2024) | `194.30 MB` | `BPE2 GPT-2` (`49152`) | **`1.531`** | **`1.329`** | **`0.905`** | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |

```mermaid
xychart-beta
    title "Held-Out Organic & WikiText-103 Bits/Byte (lower is better): Shale vs 2024-2026 GGUFs"
    x-axis ["13M-15K", "13M-v2 W22", "13M-v3-8K W23", "25M-v2 W22", "25M-v3 W23", "MiniCPM5-1B", "Baguettotron-321M", "SmolLM2-360M"]
    y-axis "Bits Per Byte (BPB)" 0 --> 5.0
    bar [2.893, 1.865, 1.828, 1.905, 1.820, 1.901, 1.831, 1.531]
    bar [4.803, 2.323, 2.204, 2.491, 2.207, 1.453, 1.641, 1.329]
```
*Bars (left to right): **Bar 1** = `Organic Valid` BPB, **Bar 2** = `WikiText-103 Valid` BPB. Notice **`Shale-25M-Organic-v3`** (`1.820 BPB`) and **`Shale-13M-Organic-v3-8K`** (`1.828 BPB`) both outperform May 2026 `MiniCPM5-1B` (`1.901 BPB`) and Nov 2025 `Baguettotron-321M` (`1.831 BPB`) on Organic prose, while `13M-Organic-v3-8K` achieves **`24/24 (100%)` zero-shot BLiMP**.*

```mermaid
xychart-beta
    title "GenBench (64) General English & Factual Completion Accuracy (%)"
    x-axis ["13M-15K", "13M-v2 W22", "13M-v3-8K W23", "25M-v3 W23", "25M-v3-SFT", "TinyLlama-1.1B", "SmolLM2-135M", "MiniCPM5-1B"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [53.1, 65.6, 75.0, 67.2, 70.3, 89.1, 92.2, 93.8]
```
*Series: **Bar 1** = Zero-shot `GenBench (64)` accuracy (`32` general-English syntax pairs + `32` real-world factual completions).*

---

## 4. Latest `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Quality

Measuring dynamic per-80-column INT8 activation quantization (`SSSE3` `pshufb` 16-way LUT) on Wave 14–20 native Shale models (`--eval ... --fast-int8`; earlier Waves 9–13 runs archived in [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md#2-earlier-ssse3-int8-lut---fast-int8-vs-exact-inference-parity-waves-913)):

| Model & Mode (`Dataset`) | `ValLoss` | `PPL` | `BPB` | `Top-1` | `Top-5` | `BLiMP` / `Cloze` / `Gen64` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-25M-Organic-v3`** Exact / **`SSSE3 INT8`** (`Organic`) | **`4.1643` / `4.1644`** | **`64.35` / `64.36`** | **`1.820` / `1.820`** | `22.9%` / `22.9%` | `44.5%` / `44.7%` | `20->22/24` / `21/24` / `43/64` | **`12/12` `100% EXACT`** (`<= 0.100347`) |
| **`Shale-13M-Organic-v3-8K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.5491` / `4.5491` | `94.55` / `94.55` | `1.828` / `1.828` | `20.8%` / — | `41.1%` / — | **`24/24`** / `20/24` / `48/64` | **`19/19 --verify PASS`** |
| **`Shale-13M-Organic-v2`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.2652` / `4.2651` | `71.18` / `71.17` | `1.865` / `1.865` | `22.9%` / `22.7%` | `41.7%` / `41.8%` | `22/24` / `20/24` / `42->43/64` | **`12/12` `100% EXACT`** (`<= 0.093561`) |
| **`Shale-25M-Organic-v2`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.3569` / `4.3564` | `78.01` / `77.97` | `1.905` / `1.904` | `21.4%` / `21.3%` | `42.0%` / `42.0%` | `19/24` / `20/24` / `40->41/64` | **`12/12` `100% EXACT`** (`<= 0.068451`) |
| **`Shale-13M-Organic-3K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.6331` / `4.6333` | `102.83` / `102.86` | `2.025` / `2.025` | `19.4%` / `19.5%` | `38.3%` / `38.5%` | `19/24` / `19/24` / `43/64` *(exact)* | `11/12` (`max_logit_err=0.058730`) |
| **`Shale-25M-Organic-2K`** Exact / **`SSSE3 INT8`** (`Organic`) | `4.8010` / `4.8006` | `121.63` / `121.59` | `2.099` / `2.099` | `18.1%` / `18.3%` | `35.5%` / `35.6%` | `18/24` / `15/24` / `42/64` *(exact)* | **`12/12` `100% EXACT`** (`max_logit_err=0.037423`) |
| **`Shale-13M-15K`** Exact / **`SSSE3 INT8`** (`TinyStories`) | **`2.2347` / `2.2357`** | **`9.34` / `9.35`** | `0.850` / — | **`49.6%` / `49.7%`** | **`75.7%` / `75.9%`** | `19/24` / **`23/24`** / `34/64` | **`13/13` `100% EXACT`** (`max_logit_err=0.157228`) |

---

## 5. Anti-Overfitting & Practical Usefulness Suite (`--eval-useful`, Waves 22–23 & Desktop `125M`)

Direct measurement of generalization gap (`InBPB = organic_valid.txt` vs frozen out-of-distribution `OodBPB = wikitext103_test.txt`), `10`-bin calibration (`ECE`), length-normalized Reading Comprehension (`16`) + Practical Helpfulness (`16`), and greedy `12`-prompt generation quality (`D2%`, `D3%`, `Rep4%`, `Noise/12`):

| Model | `InBPB` | `OodBPB` (`WT103-Test`) | `Gap` | `ECE` | **`RealUse (32)`** | `D2% / D3%` | `Rep4%` | `Noise/12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-13M-Organic-3K`** *(W20)* | `2.044` | `2.515` | `+0.471` | `0.0298` | `19/32 (59.4%)` | `26.2% / 35.1%` | `26.9%` | `7/12` |
| **`Shale-13M-Organic-SFT`** *(W20)* | `2.184` | `2.603` | `+0.419` | `0.0679` | `18/32 (56.2%)` | `30.4% / 36.3%` | `44.9%` | **`0/12`** |
| **`Shale-25M-Organic-2K`** *(W20)* | `2.106` | `2.574` | `+0.468` | `0.0325` | `20/32 (62.5%)` | `18.1% / 24.3%` | `55.7%` | `2/12` |
| **`Shale-13M-Organic-v2`** *(**W22**)* | **`1.851`** | `2.267` | `+0.416` | **`0.0199`** | `18/32 (56.2%)` | `17.7% / 24.6%` | `56.7%` | **`0/12`** |
| **`Shale-13M-Organic-v2-SFT`** *(**W22**)* | `1.882` | **`2.261`** | **`+0.379`** | `0.0384` | **`19/32 (59.4%)`** | **`39.2% / 51.9%`** | **`35.4%`** | **`0/12`** |
| **`Shale-25M-Organic-v2`** *(**W22**)* | `1.890` | `2.386` | `+0.496` | `0.0271` | `17/32 (53.1%)` | `18.5% / 25.8%` | `36.9%` | **`0/12`** |
| **`Shale-25M-Organic-v2-SFT`** *(W22)* | `1.911` | `2.375` | `+0.464` | `0.0330` | `17/32 (53.1%)` | `34.4% / 45.4%` | `36.5%` | **`0/12`** |
| **`Shale-13M-Organic-v3-8K`** *(**W23**)* | `1.817` | **`2.126`** | **`+0.309`** | `0.0332` | `17/32 (53.1%)` | `29.8% / 42.7%` | `39.9%` | **`0/12`** |
| **`Shale-13M-Organic-v3-8K-SFT`** *(**W23**)* | `1.842` | `2.159` | `+0.317` | `0.0306` | `18/32 (56.2%)` | `35.1% / 39.2%` | `50.0%` | **`0/12`** |
| **`Shale-25M-Organic-v3`** *(**W23**)* | **`1.809`** | `2.161` | `+0.352` | `0.0356` | `18/32 (56.2%)` | `22.2% / 28.9%` | `52.0%` | **`0/12`** |
| **`Shale-25M-Organic-v3-SFT`** *(**W23**)* | `1.832` | `2.193` | `+0.360` | `0.0464` | `17/32 (53.1%)` | **`43.5% / 50.2%`** | `46.9%` | **`0/12`** |
| **`Shale-125M-v5-Base`** *(**PhC**)* | **`1.329`** | **`1.419`** | **`+0.090`** | `0.1656` | `22/32 (68.8%)` | `38.4% / 44.1%` | `51.4%` | **`0/12`** |
| **`Shale-125M-v5-SFT --chat-fmt`** *(PhC, old head)* | `1.355` | `1.450` | `+0.095` | `0.1512` | `24/32 (75.0%)` | **`82.6% / 89.4%`** | **`8.9%`** | **`0/12`** |
| **`Shale-125M-v6-Base`** *(**W9, `FP32 head`**)* | **`1.023`** | **`1.239`** | `+0.216` | **`0.0317`** | `25/32 (78.1%)` | `40.3% / 48.5%` | `46.2%` | **`0/12`** |
| **`Shale-125M-v6-SFT --chat-fmt`** *(**W9, `FP32 head`**)* | `1.084` | `1.314` | `+0.231` | `0.0670` | **`28/32 (87.5%)`** | `64.0% / 72.1%` | `23.2%` | **`0/12`** |
| **`Shale-125M-v6-SFT --chat-fmt --rag`** *(W9, `FP32 head`)* | `1.084` | `1.314` | `+0.231` | `0.0670` | `28/32 (87.5%)` | `64.8% / 73.7%` | **`13.3%`** | **`0/12`** |
| **`Shale-125M-v6-SFT2 --chat-fmt`** *(W10, `S=1024`, `FP16 head`)* | `1.083` | `1.332` | `+0.249` | `0.0774` | `27/32 (84.4%)` | `68.4% / 77.5%` | `18.6%` | **`0/12`** |
| **`Shale-125M-v6-ORPO --chat-fmt`** *(**W10, `S=1024`, `FP16 head`**)* | `1.090` | `1.350` | `+0.260` | `0.0908` | **`29/32 (90.6%)`** | `67.5% / 78.7%` | `17.0%` | **`0/12`** |
| **`Shale-125M-v6-ORPO --chat-fmt --rag`** *(W10, `FP16 head`)* | `1.090` | `1.350` | `+0.260` | `0.0908` | `28/32 (87.5%)` | `59.0% / 69.2%` | `16.7%` | **`0/12`** |
| **`SmolLM2-135M`** (`Q4_0`, 2024) | `1.593` | `1.305` | `-0.289` | `0.0553` | `29/32 (90.6%)` | `36.0% / 43.5%` | `50.4%` | `0/12` |
| **`SmolLM2-360M`** (`Q4_0`, 2024) | **`1.445`** | **`1.108`** | `-0.337` | `0.0415` | `30/32 (93.8%)` | `35.3% / 44.8%` | `49.5%` | `0/12` |
| **`MiniCPM5-1B`** (`Q4_0`, May 2026) | `1.848` | `1.362` | `-0.485` | `0.0780` | **`31/32 (96.9%)`** | **`59.1% / 73.3%`** | **`21.4%`** | `0/12` |

---

## 6. `13M` Ternary Quality Progression Overview

```mermaid
xychart-beta
    title "13M Ternary Quality Progression Across Synthetic (W1-W15) -> Organic (W20-W22)"
    x-axis ["13M-v1 (TS)", "13M-15K (TS)", "13M-15K (Org)", "13M-Org W20", "13M-Org-v2 W22", "13M-15K (WT103)", "13M-Org W20 (WT103)", "13M-Org-v2 (WT103)"]
    y-axis "Perplexity" 0 --> 1000
    bar [90.43, 9.34, 405.37, 102.83, 71.18, 990.09, 111.69, 72.06]
```
*Series: **Bar 1** = Held-out Perplexity across **TinyStories** (`90.43 -> 9.34`, `9.68x` cut), **Organic Valid** (`405.37 -> 71.18`, `5.70x` cut), and **WikiText-103** (`990.09 -> 72.06`, `13.74x` cut; `71.23` after replay SFT v2).*

---

## 7. Benchmark & Evaluation Citations

| Benchmark / Metric | Reference & Source | What It Measures in Shale (`src/eval/eval.c`) |
| :--- | :--- | :--- |
| **100% Organic Pretraining Suite (`FineWeb-Edu` + `BabyLM` + `SimpleWiki` + `Gutenberg`)** | **Penedo et al. (2024)**, [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu); **Warstadt et al. (2024/2025)**, [`arXiv:2412.05149`](https://arxiv.org/abs/2412.05149) / [`arXiv:2504.08165`](https://arxiv.org/abs/2504.08165); [`BabyLM-2026-Strict`](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict); [Simple English Wikipedia](https://simple.wikipedia.org/); [Project Gutenberg](https://www.gutenberg.org/) | Strictly disjoint `7%` organic prose validation split (`data/organic_valid.txt`, `3.90 MB`, `\n\n`-separated for unbiased cross-model `BPB`). Wave 23 (`v3`) adds `FineWeb-Edu` and purges SimpleWiki/Dolly geo-stubs. |
| **Official `WikiText-103` Validation** | **Merity et al. (2016)**, *"Pointer Sentinel Mixture Models"*, [`arXiv:1609.07843`](https://arxiv.org/abs/1609.07843); [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | Out-of-sample Good/Featured English Wikipedia articles (`data/wikitext103_valid.txt`, `3,760` rows) for standardized open-domain comparison. |
| **Human SFT (`Dolly 15k` + `OASST2`)** | **Conover et al. (2023)**, [`databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k); **Köpf et al. (2023)**, [`arXiv:2304.07327`](https://arxiv.org/abs/2304.07327) (`OpenAssistant/oasst2`) | Zero-synthetic-distillation instruction & chat pairs (`6,272` human pairs) used for prompt-masked `--sft` tuning. |
| **`TinyStories` Continuity Split** | **Eldan & Li (2023)**, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759); [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories) | Retained strictly for Wave 1–19 continuity (`data/corpus.txt`, `64 KB @ 15 MB`). |
| **Held-Out Perplexity & `BPB`** | **Hugging Face Docs**, [*Perplexity of Fixed-Length Models*](https://huggingface.co/docs/transformers/perplexity) | Exact next-token NLL (`ValLoss`), `PPL`, tokenizer-invariant Bits/UTF-8 Byte (`BPB`), and `Top-1/5`. |
| **`BLiMP (24)`, `StoryCloze (24)` & `GenBench (64)`** | **Warstadt et al. (2019)**, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582); **Mostafazadeh et al. (2016)**, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot grammar minimal pairs (`24`), narrative completion (`24`), and general-English syntax + factual completion (`64`). |

For full citations across the repository, see [`docs/REFERENCES.md`](docs/REFERENCES.md).
