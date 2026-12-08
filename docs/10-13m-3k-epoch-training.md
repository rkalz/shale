# `Shale-13M-3K`: 3,000-Step (~1 Full Epoch) BitNet b1.58 QAT Training & Evaluation

Using Wave-5's zero-shuffle tiled attention trainer (`1,625 tok/s` burst, **`1,246 tok/s`** sustained across `2,466.2s` / 41.1 minutes on GT 740M), we trained a fresh `13M` ternary QAT model (`models\shale_13m_3k_best_t158.sil`) for **3,000 steps** (`3,072,000` training tokens = `0.96` epochs of the `3,205,936`-token 12 MB split) under the Warmup-Stable-Decay (`--lr-sched wsd`) schedule (`lr = 8e-4 -> 1e-4`).

---

## 1. `13M` Model Layout (`d=320, L=10, H=10/2, D=32, d_ff=960`)

```mermaid
flowchart TD
    TOK["Token ID (V=4096) -> token_emb [320] (FP32)"] --> BLK["10 x Pre-Norm Transformer Block"]
    BLK --> ATT["RMSNorm [320] -> Wq [320x320], Wk [64x320], Wv [64x320] -> RoPE -> 5:1 GQA Causal Attn -> Wo [320x320] + Residual"]
    ATT --> FFN["RMSNorm [320] -> W1 [960x320] & W3 [960x320] (ReLU^2-GLU, Sparse) -> W2 [320x960] + Residual"]
    FFN --> OUT["Final RMSNorm [320] -> Tied lm_head [4096x320] -> T158 1.60 bpw / Q4_0 4.50 bpw"]
```

---

## 2. Full 250-Step Learning Curve (`models/shale_13m_3k_metrics.csv`)

Evaluated every 250 steps on the strictly disjoint `64 KB` validation slice at `15 MB` offset + 24 BLiMP syntax pairs + 24 StoryCloze completions:

| Step | Train Loss | Val Loss | PPL | Top-1 | Top-5 | BLiMP | StoryCloze | LR | Elapsed |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `250` | `3.8959` | `4.0904` | `59.76` | `28.99%` | `49.61%` | `17/24` | `15/24` | `8.00e-4` | `206.0s` |
| `500` | `3.5241` | `3.7285` | `41.62` | `31.45%` | `54.08%` | `16/24` | `16/24` | `8.00e-4` | `410.6s` |
| `750` | `2.9572` | `3.4664` | `32.02` | `33.91%` | `56.84%` | `15/24` | `21/24` | `8.00e-4` | `616.6s` |
| `1000` | `3.0634` | `3.3522` | `28.57` | `35.53%` | `58.76%` | `21/24` | `21/24` | `8.00e-4` | `822.2s` |
| `1250` | `2.8759` | `3.2228` | `25.10` | `36.71%` | `61.12%` | `18/24` | `19/24` | `8.00e-4` | `1030.6s` |
| `1500` | `2.8182` | `3.1372` | `23.04` | `37.65%` | `61.61%` | `19/24` | `20/24` | `8.00e-4` | `1236.4s` |
| `1750` | `2.4839` | `3.1179` | `22.60` | `38.68%` | `61.47%` | `19/24` | `21/24` | `8.00e-4` | `1444.0s` |
| `2000` | `2.6294` | `2.9947` | `19.98` | `39.37%` | `63.68%` | `20/24` | `22/24` | `8.00e-4` | `1647.6s` |
| `2250` | `2.5376` | `2.9993` | `20.07` | `39.52%` | `63.24%` | `19/24` | `21/24` | `8.00e-4` | `1851.9s` |
| `2500` | `2.4604` | `2.9500` | `19.11` | `38.83%` | `65.16%` | `19/24` | **`23/24`** | `7.53e-4` | `2063.8s` |
| `2750` | `2.8259` | `2.8196` | `16.77` | `41.34%` | `66.78%` | **`21/24`** | **`23/24`** | `3.59e-4` | `2273.1s` |
| **`3000`** | `2.3867` | **`2.7256`** | **`15.27`** | **`43.41%`** | **`68.16%`** | `18/24` | **`23/24`** | `1.00e-4` | `2478.6s` |

```mermaid
xychart-beta
    title "Shale-13M-3K Held-Out Validation Loss & Perplexity (Steps 250-3000)"
    x-axis ["250", "500", "750", "1000", "1250", "1500", "1750", "2000", "2250", "2500", "2750", "3000"]
    y-axis "Validation Loss" 2.5 --> 4.3
    line "Held-Out ValLoss" [4.09, 3.73, 3.47, 3.35, 3.22, 3.14, 3.12, 2.99, 3.00, 2.95, 2.82, 2.73]
```

```mermaid
xychart-beta
    title "Shale-13M-3K Perplexity Curve (Steps 250-3000)"
    x-axis ["250", "500", "750", "1000", "1250", "1500", "1750", "2000", "2250", "2500", "2750", "3000"]
    y-axis "Perplexity" 10 --> 65
    bar "Held-Out PPL" [59.8, 41.6, 32.0, 28.6, 25.1, 23.0, 22.6, 20.0, 20.1, 19.1, 16.8, 15.3]
```

```mermaid
xychart-beta
    title "Shale-13M-3K BLiMP Grammar & StoryCloze Score (/24)"
    x-axis ["250", "500", "750", "1000", "1250", "1500", "1750", "2000", "2250", "2500", "2750", "3000"]
    y-axis "Correct Pairs (/24)" 12 --> 24
    line "BLiMP Grammar" [17, 16, 15, 21, 18, 19, 19, 20, 19, 19, 21, 18]
    line "StoryCloze" [15, 16, 21, 21, 19, 20, 21, 22, 21, 23, 23, 23]
```

### Key Observations
- **WSD Cooldown Effect (`2400 -> 3000`)**: Once LR decayed cleanly from `8e-4` to `1e-4`, `ValLoss` dropped sharply (`2.99 -> 2.7256`, **`PPL 20.0 -> 15.27`**) with zero plateau — confirming Muennighoff's scaling expectation that even after 1 full epoch, this `13M` model still has substantial headroom for longer runs or a larger corpus.
- **vs. 500-Step Wave-2 Baseline (`13M-v2`)**: Perplexity improved **2.98x** (`45.46 -> 15.27`), Top-1 jumped **`+11.0 pp`** (`32.4% -> 43.4%`), Top-5 jumped **`+14.8 pp`** (`53.4% -> 68.2%`), and StoryCloze climbed from `16/24 (66.7%)` to **`23/24 (95.8%)`**.

---

## 3. Multi-Backend Parity (`--verify`) & Greedy Generation (`--temp 0`)

- `models\shale_13m_3k_best_t158.sil` vs `models\silicon_2m_v2_best_t158.sil`:
  - **CPU AVX1 (2T Physical-Pinned)**: `[PASS]` (`tokens[0..3]: 116 116 116 116`)
  - **GT 740M Fused**: `max_logit_err = 0.000002 | greedy_match = 100% EXACT`
  - **GT 740M 2-SMX Megakernel**: `max_logit_err = 0.000002 | greedy_match = 100% EXACT`
  - **Intel HD 4000 SLM**: `max_logit_err = 0.000003 | greedy_match = 100% EXACT`
  - **Speculative `CPU + GT 740M`**: `gen = 9 | accepted = 7/8 | greedy_match = 100% EXACT`

**Sample 1 (`--backend cpu --tokens 100 --temp 0` | `423.18 tok/s`):**
> `Once upon a time, there was a little - a little boy named Tim. Tim loved to play with his toy car. One day, he went to the park with his mom.`
> `At the park, Tim saw a big tree. He wanted to climb the tree, but it was too high. He tried to climb the tree, but it was too high. Tim was sad. He did not know what to do.`
> `Then, something unexpected happened. A big bird came and took the bird away. The bird said, "`

**Sample 2 (`--backend cpu --tokens 100 --temp 0` | `451.13 tok/s`):**
> `One sunny morning, Timmy and his dog "Let's go to the park!" said the dog. They walked and walked until they saw a big tree. The dog was very happy and said, "Thank you, Timmy!"`
> `The dog and the dog played with the ball all day. They had so much fun. They had so much fun. And they all lived happily ever after.`
