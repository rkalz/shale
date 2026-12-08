# Shale Historical Quality Benchmarks Archive (Waves 1–13)

> Superseded early checkpoints, historical `SSSE3 INT8` parity checks, and controlled `2M` optimizer/architecture ablations moved out of [`../MODEL-QUALITY.md`](../MODEL-QUALITY.md) so the living quality ledger reflects the latest active models (`Waves 14–16`).
> For hardware throughput history, see [`BENCHMARKS-ARCHIVE.md`](BENCHMARKS-ARCHIVE.md).

---

## 1. Superseded Checkpoints (Waves 1–13, `T158` `1.60 bpw`)

Evaluated via `--eval` on strictly disjoint held-out data (`64 KB` @ `15 MB` offset of `TinyStoriesV2-GPT4-valid.txt`), alongside `24` BLiMP English syntax minimal pairs and `24` StoryCloze narrative completion items:

| Model (`T158` `1.60 bpw`) | Wave | Schedule & Training Data | Val Loss | PPL | Top-1 | Top-5 | BLiMP (`24`) | StoryCloze (`24`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** | Wave 1 | `450` steps Cosine (`137.8s`, `12 MB` slice) | `4.0049` | `54.87` | `29.5%` | `51.0%` | `15/24 (62.5%)` | `17/24 (70.8%)` |
| **`SiliconLM-2M-v2`** | Wave 3 | `400` steps WSD (`94.9s`, `12 MB` slice) | `3.8896` | `48.89` | `30.6%` | `51.8%` | `16/24 (66.7%)` | `18/24 (75.0%)` |
| **`Shale-2M-SubLN`** | Wave 5 | `400` steps WSD `--subln` (`59.2s`) | `4.1041` | `60.59` | `27.5%` | `49.4%` | `16/24 (66.7%)` | `16/24 (66.7%)` |
| **`2M-AB-AdamW`** (`200`-step A/B) | Wave 10 | `200` steps WSD `--opt adamw` (`26.4s`) | `4.3977` | `81.26` | `26.5%` | `45.3%` | `15/24 (62.5%)` | `15/24 (62.5%)` |
| **`2M-AB-Muon`** (`200`-step A/B) | Wave 10 | `200` steps WSD `--opt muon` (`41.6s`) | `4.3891` | `80.57` | `24.0%` | `46.3%` | `14/24 (58.3%)` | `15/24 (62.5%)` |
| **`Shale-2M-3K`** | Wave 11 | `3000` steps WSD QAT (`464.1s`, `6,620 tok/s`) | `2.9336` | `18.79` | `40.3%` | `64.9%` | **`21/24 (87.5%)`** | `21/24 (87.5%)` *(peak `23/24`)* |
| **`Shale-2M-6K`** | Wave 13 | `+3000` steps WSD on `60 MB` (`482.6s`, warm-start) | `2.7272` *(INT8 `2.7272`)* | `15.29` *(INT8 `15.29`)* | `42.9%` *(INT8 `43.0%`)* | **`67.5%`** | `19/24` *(INT8 `20/24`)* | **`23/24 (95.8%)`** |
| **`SiliconLM-13M-v1`** | Wave 1 | `240` steps Cosine (`453.3s`, `0.08` epochs) | `4.5046` | `90.43` | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |
| **`SiliconLM-13M-v2`** | Wave 2 | `500` steps Cosine (`855.3s`, `0.16` epochs) | `3.8169` | `45.46` | `32.4%` | `53.4%` | `19/24 (79.2%)` | `16/24 (66.7%)` |
| **`Shale-13M-3K`** | Wave 5 | `3000` steps WSD (`2,466.2s`, `0.96` epochs) | `2.7256` *(INT8 `2.7254`)* | `15.27` *(INT8 `15.26`)* | `43.4%` | `68.2%` | `18/24 (75.0%)` *(peak `21/24`)* | **`23/24 (95.8%)`** |
| **`Shale-13M-6K`** | Wave 12 | `+3000` steps WSD on `60 MB` (`2,527.7s`, warm-start) | `2.5032` *(INT8 `2.5028`)* | `12.22` *(INT8 `12.22`)* | `46.3%` | `71.8%` | `21/24 (87.5%)` | **`23/24 (95.8%)`** |
| **`Shale-13M-12K`** | Wave 13 | `+6000` steps WSD on `60 MB` (`5,014.6s`, warm-start) | `2.2729` *(INT8 `2.2725`)* | `9.71` *(INT8 `9.70`)* | `49.0%` | `75.1%` *(INT8 `75.2%`)* | `20/24 (83.3%)` *(peak `22/24`)* | **`23/24 (95.8%)`** |
| **`Shale-13M-SFT` *(PoC)*** | Wave 15 | `300` steps prompt-masked `--sft --qat` (`93` local `User:`/`Assistant:` pairs) | `2.7418` *(TinyStories shift)* | `15.52` | `43.3%` | `70.0%` | `20/24 (83.3%)` | **`23/24 (95.8%)`** |

---

## 2. Earlier `SSSE3` INT8 LUT (`--fast-int8`) vs. Exact Inference Parity (Waves 9–13)

| Model & Mode | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP` | `StoryCloze` | `--verify` Greedy Match (`12` steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Shale-13M-3K` Exact** (GT 740M / CPU AVX1) | `2.7256` | `15.27` | **`43.4%`** | `68.2%` | `18/24 (75.0%)` | `23/24 (95.8%)` | Reference (`max_logit_err <= 0.000004`) |
| **`Shale-13M-3K` `SSSE3 INT8`** (`--fast-int8`) | **`2.7254`** | **`15.26`** | `43.3%` | **`68.2%`** | **`18/24 (75.0%)`** | **`23/24 (95.8%)`** | **`12/12` `100% EXACT`** (`max_logit_err=0.040361`) |
| **`Shale-13M-6K` Exact** (GT 740M / CPU AVX1) | `2.5032` | `12.22` | `46.3%` | `71.8%` | **`21/24 (87.5%)`** | `23/24 (95.8%)` | Reference (`max_logit_err <= 0.000004`) |
| **`Shale-13M-6K` `SSSE3 INT8`** (`--fast-int8`) | `2.5028` *(W13 `bias=63`)* | `12.22` | `46.4%` | `71.7%` | **`21/24 (87.5%)`** | `23/24 (95.8%)` | **`12/12` `100% EXACT`** (`max_logit_err=0.104724`) |
| **`Shale-13M-12K` Exact** (GT 740M / CPU AVX1) | `2.2729` | `9.71` | **`49.0%`** | `75.1%` | `20/24 (83.3%)` | **`23/24 (95.8%)`** | Reference (`max_logit_err <= 0.000007`) |
| **`Shale-13M-12K` `SSSE3 INT8`** (`--fast-int8`) | **`2.2725`** *(Hybrid `bias=63`)* | **`9.70`** | **`49.0%`** | **`75.2%`** | `20/24 (83.3%)` | **`23/24 (95.8%)`** | **`12/12` `100% EXACT`** (`max_logit_err=0.146488`) |

---

## 3. Controlled `2M` Optimizer & Architecture Ablations (Waves 10 & 13)

- **Wave 13 `2,000`-step crossover (`--size 2m --steps 2000 --qat --seed 1337`)**: `--opt muon` led every evaluation checkpoint (`500..2000`), finishing at **`ValLoss 3.0458 | PPL 21.03 | Top1 39.47%`** (`466.47s`) vs `AdamW` **`3.0870 | PPL 21.91 | Top1 38.14%`** (`314.39s`) vs `--subln` `3.1802 | PPL 24.05` (`338.11s`, `BLiMP 20/24`).
- **Wave 13 `1,000`-step architectural bake-off (`--size 2m --steps 1000 --qat --seed 1337`)**: `ab_2m_base` (`3.3892 / PPL 29.64`) outperformed `--softcap` (`3.3929 / 29.75`), `--vres` (`3.3956 / 29.83`), and `--qknorm` (`3.4078 / 30.20`), even though `--vres` (`3.7788` vs `3.8005`) and `--softcap` (`3.7965`) improved step-`500` warmup; all three remain opt-in CLI flags (`arch_flags` @ `0x3C`). See [`18-wave13-ablations-cpu-int8-and-13m-12k.md`](18-wave13-ablations-cpu-int8-and-13m-12k.md) and [`DEAD-ENDS.md`](DEAD-ENDS.md).

Identical seed (`1337`), `3,205,936`-token corpus, `200` steps WSD (`lr=1.5e-3 -> 1e-4`), BitNet QAT (`--eval` on exported `T158`):

| Optimizer | Train Speed | Step `100` Loss | Step `200` Loss | `ValLoss` | `PPL` | `Top-1 / Top-5` | `BLiMP` | `StoryCloze` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AdamW`** (`--opt adamw`) | **`7,763 tok/s`** (`26.4s`) | `5.0529` | `4.2235` | `4.3977` | `81.26` | **`26.5%`** `/ 45.3%` | **`15/24`** | `15/24` |
| **`Muon NS5`** (`--opt muon`) | `4,929 tok/s` (`41.6s`) | **`4.7536`** | **`4.1942`** | **`4.3891`** | **`80.57`** | `24.0% /` **`46.3%`** | `14/24` | `15/24` |
