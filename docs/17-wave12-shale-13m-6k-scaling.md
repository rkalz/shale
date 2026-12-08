# Wave-12: `Shale-13M-6K` (`60 MB` Slice Scaling -> `PPL = 12.22`)

Wave 12 removes the `12 MB` data ceiling (`0.96` epochs in `Shale-13M-3K`), adds dedicated trainer flags (`--eval-corpus`, `--lr`, `--min-lr`) in [`src/main.c`](../src/main.c), and continues BitNet QAT for **`3,000` extra steps (`6,000` total)** on a **`60 MB` (`16,084,362` BPE tokens) slice** of `TinyStoriesV2-GPT4-train.txt`, evaluated strictly on the held-out `64 KB @ 15 MB` validation slice in [`data/corpus.txt`](../data/corpus.txt):

- **Held-Out Perplexity**: `15.27` (`Shale-13M-3K`) -> **`12.22`** (`-20.0%` PPL reduction, `ValLoss = 2.5032`)
- **Held-Out Accuracy**: `Top-1: 43.4% ->` **`46.3%`** | `Top-5: 68.2% ->` **`71.8%`**
- **Linguistic Benchmarks**: `BLiMP: 18/24 (75.0%) ->` **`21/24 (87.5%)`** | `StoryCloze:` **`23/24 (95.8%)`**
- **`--fast-int8` Fidelity**: **`ValLoss = 2.5039 | PPL = 12.23`** (`+0.01` PPL, `12/12 100% EXACT`)
- **Live FFN Sparsity & Speed**: **`79.5%`** exact `ReLU^2` zero-skipping; **`1,169.68 tok/s`** (`CPU SSSE3 INT8 4T`), **`1,054.25 tok/s`** (`GT 740M Mega Burst`)

---

## 1. CLI Additions (`--eval-corpus`, `--lr`, `--min-lr`) & Training Setup

1. **`--eval-corpus <path>` (`src/main.c`)**: Decouples the training text stream from the validation/BLiMP/StoryCloze corpus so scaling training sets (`data\tinystories_train_60m.txt`, `--max-train-mb 60`) still evaluate against the exact disjoint `64 KB` @ `15 MB` validation benchmark in `data\corpus.txt` (with a safety warning if `--max-train-mb > 15` overlaps a shared file).
2. **`--lr <F>` & `--min-lr <F>` (`src/main.c`)**: Exposes peak and cooldown floor learning rates cleanly on the CLI without recompiling (`8e-4 / 1.5e-3 -> 1e-4` defaults).
3. **Training Run (`models\shale_13m_6k`)**:
   ```powershell
   .\build\shale.exe --train data\tinystories_train_60m.txt models\tokenizer.silbpe models\shale_13m_6k `
     --size 13m --steps 3000 --qat --lr-sched wsd --lr 6e-4 --min-lr 5e-5 --max-train-mb 60 `
     --eval-corpus data\corpus.txt --init-from models\shale_13m_3k_best_fp32.sil --ckpt-every 1000 --eval-every 500
   ```
   - Warm-started from `models\shale_13m_3k_best_fp32.sil` (`0.96` epochs / `3,000` prior steps) with fresh AdamW moment states.
   - Completed all `3,000` QAT steps (`B=8, S=128`, `1,218 tok/s`, `2527.71s` total elapsed) and exported `models\shale_13m_6k_{fp32,q4,t158}.sil` + `models\shale_13m_6k_best_t158.sil`.

---

## 2. 500-Step Held-Out Validation Trajectory (`models/shale_13m_6k_metrics.csv`)

| Stage (`6K` Run Step) | Cumulative Steps | Learning Rate | Train Loss | Held-Out `ValLoss` | Held-Out `PPL` | `Top-1` | `Top-5` | `BLiMP` (`24`) | `StoryCloze` (`24`) | Elapsed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-13M-3K` Baseline** | `3,000` | `1.00e-4` | `—` | `2.7256` | `15.27` | `43.4%` | `68.2%` | `18/24` | **`23/24`** | `2466.2s` |
| **Step `500`** | `3,500` | `6.00e-4` | `2.3512` | `2.8063` | `16.55` | `41.7%` | `67.4%` | `19/24` | `22/24` | `414.2s` |
| **Step `1,000`** | `4,000` | `6.00e-4` | `2.5385` | `2.7404` | `15.49` | `41.5%` | `67.8%` | `19/24` | `23/24` | `831.3s` |
| **Step `1,500`** | `4,500` | `6.00e-4` | `2.4185` | `2.7281` | `15.30` | `42.3%` | `68.3%` | `20/24` | `23/24` | `1251.7s` |
| **Step `2,000`** *(New Best #2)* | `5,000` | `6.00e-4` | `2.4541` | `2.6842` | `14.65` | `43.1%` | `68.4%` | `20/24` | `21/24` | `1674.6s` |
| **Step `2,500`** *(Cooldown)* | `5,500` | `5.63e-4` | `2.4373` | `2.6527` | `14.19` | `42.8%` | `69.6%` | `20/24` | `23/24` | `2096.3s` |
| **Step `3,000`** *(Final Best)* | **`6,000`** | `5.00e-5` | `2.2818` | **`2.5032`** | **`12.22`** | **`46.3%`** | **`71.8%`** | **`21/24`** | **`23/24`** | `2527.7s` |

*(Resetting fresh AdamW moments slightly bumped step 500 `PPL` to `16.55`, before fresh data pushed `PPL` below `13M-3K` by step 2,000 and down to **`12.22`** once the 20% WSD cooldown kicked in.)*

```mermaid
xychart-beta
    title "Shale-13M Ternary Quality Scaling (240 to 6000 Steps): Held-Out Perplexity"
    x-axis ["240 (13M-v1)", "500 (13M-v2)", "3000 (13M-3K)", "4000 (+1K 60M)", "5000 (+2K 60M)", "6000 (13M-6K)"]
    y-axis "Perplexity (lower is better)" 0 --> 95
    bar [90.43, 45.46, 15.27, 15.49, 14.65, 12.22]
    line [90.43, 45.46, 15.27, 15.49, 14.65, 12.22]
```
*Series: **Bar 1 / Line 1** = Held-out validation perplexity (`PPL`) on `data/corpus.txt`.*

---

## 3. Verification, Exact vs. `--fast-int8` Eval & `--bench` Results

### Held-Out `--eval` (`Shale-13M-6K`, `1.60 bpw` `T158`)

| Mode | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP` (`24`) | `StoryCloze` (`24`) | `--verify` Parity vs CPU `AVX1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP32 LUT Exact** (`AVX1` / `GT 740M` / `HD 4000`) | **`2.5032`** | **`12.22`** | **`46.3%`** | **`71.8%`** | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** | `max_logit_err <= 0.000004` (**100% EXACT**) |
| **`CPU SSSE3 INT8`** (`--fast-int8`) | `2.5039` | `12.23` | `46.3%` | `71.7%` | `21/24 (87.5%)` | `23/24 (95.8%)` | `max_logit_err = 0.072734`, `12/12` (**100% EXACT**) |

### `--bench` (`Shale-13M-6K` + `Shale-2M-3K` Draft)

- **`13M-6K T158` `FFN_sparsity`**: **`79.5%`** exact `ReLU^2` zero-skipping
- **`13M-6K T158` CPU `SSSE3 INT8`**: **`1,169.68 tok/s`** (`0.85 ms/tok`, `3.15 GB/s`, `4T HT`) | `962.24` (`2T`) | `802.88` (`1T`)
- **`13M-6K T158` GT 740M**: **`1,054.25 tok/s`** (`0.95 ms/tok`, `22.1%` HW BW, `Mega Burst`) | `620.60` (`1-Step Mega`) | `373.55` (`Fused`)
- **`13M-6K T158` CPU `AVX1` Exact**: **`708.67 tok/s`** (`1.41 ms/tok`, `4T`) | `500.67` (`2T`) | `448.71` (`1T`)
- **`13M-6K T158` Intel HD 4000 SLM**: **`111.51 tok/s`** (`8.97 ms/tok`, `2.4%` HW BW)
- **Speculative (`Shale-2M-3K` `PPL 18.79` -> `Shale-13M-6K` `PPL 12.22`)**:
  - `CPU AVX1 Draft + GT740M`: **`274.69 tok/s`** (`accept=46.8% (51/109)`, `ssd=8/26`)
  - `HD 4000 Draft + GT740M`: **`126.17 tok/s`** (`accept=46.8% (51/109)`)
  - *Observation*: `Shale-2M-3K` accepted `63.3%` on same-corpus `13M-3K`, and `46.8%` against stronger `60 MB`-trained `13M-6K` — a natural candidate for future `Shale-2M-6K` alignment.
- **`Stress-110M T158` Highlights**: `CPU SSSE3 INT8` **`392.19 tok/s`** (`2T`, new `2T` peak) / `407.99` (`4T`), `GT 740M Mega Burst` `333.55 tok/s`, `Intel HD 4000` `46.07 tok/s`.

---

## 4. Sample Generated Stories (`--backend cpu --fast-int8 --temp 0.7 --top-p 0.9 --rep-pen 1.15`)

- **Prompt 1 (`"Once upon a time, there was a little "`, `0.211s`, `568.99 tok/s`)**:
  > Once upon a time, there was a little er named Ocusy. Cow lived in a small house with many pretty colors. Every day, David would play with her friends and laugh with her. One sunny day, they went to the park to play.
  > At the park, Wally saw a big puddle. She wanted to climb it so high that she could reach it. But when Draga ran after it, it was hard to run away. Yesterday, Danny found a small, red ball. The ball bounced all around the yard, but it kept falling from the ground

- **Prompt 2 (`"Lily wanted to build a "`, `0.189s`, `635.21 tok/s`)**:
  > Lily wanted to build a igloo. She used her beak to move the wall and make it look good for the picture of the wall.
  > "Hello, Lily!" said Lily. "Do you want to watch your picture?"
  > Lily thought for a moment. She had an idea. She put the frame on the wall with a scarf and started to spray water. It was so soft, she heard a voice from her head.
  > "Oh no! I am a magic snowman!" Lily said. "I don't like that. You have hurt yourself. What are you doing?"
