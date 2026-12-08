# Small-LLM Evaluation Suite & Wave-1 Quality Results

To measure actual language quality beyond training loss, `--eval` scores every checkpoint against three completely unseen checks:
1. **Held-out Validation Loss / Perplexity / Top-1 / Top-5** on `64 KB` (`2048`-token windows) starting at byte offset `15 MB` of `corpus.txt`.
2. **24 BLiMP-style Grammar Minimal Pairs** (subject-verb agreement, irregular plurals/past tense, determiners, reflexives).
3. **24 StoryCloze-style Commonsense Completions**.

## Wave-1 QAT Training & Evaluation Results

| Model (`T158` 1.60 bpw) | Config | Training Throughput | Steps | Val Loss | PPL | Top-1 | Top-5 | BLiMP | StoryCloze |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** | `d=160, L=4, H=5, KV=1, hd=32, ff=480` (~1.82M params) | `3,344 tok/s` (`137.8s`) | `450` | `4.0049` | `54.87` | `29.5%` | `51.0%` | `15/24 (62.5%)` | `17/24 (70.8%)` |
| **`SiliconLM-13M-v1`** | `d=320, L=10, H=10, KV=2, hd=32, ff=960` (~13.0M params) | `542 tok/s` (`453.3s`) | `240` | `4.5046` | `90.43` | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |

*(Note: QAT trains with ternary STE quantization active in the forward pass, so exporting `FP32` or post-hoc `Q4_0` without `T158` yielded PPL ~`266-270`, confirming the master weights live cleanly around the ternary manifold while `T158` is the true forward-pass model.)*

### Wave-1 Accuracy & Held-Out Perplexity Comparison

```mermaid
xychart-beta
    title "Wave-1 Quality Benchmarks (%): 2M (450 Steps) vs 13M-v1 (240 Steps)"
    x-axis ["Top-1", "Top-5", "BLiMP", "StoryCloze"]
    y-axis "Accuracy (%)" 0 --> 80
    bar [29.5, 51.0, 62.5, 70.8]
    bar [25.2, 45.2, 62.5, 66.7]
```
*Bars (left to right): **Bar 1** = `2M` (450 steps), **Bar 2** = `13M-v1` (240 steps).*

## Diminishing-Returns & Corpus Scaling Math

- At `1,024` tokens/step (`batch=8, seq=128`), `12 MB` (`3,205,936` tokens) = **~3,130 steps per epoch**.
- At `240-450` steps, both models had seen only **`0.08-0.14` epochs** (< 1/7th of a single pass!).
- By Muennighoff et al.'s data-constrained scaling rule (~`4` epochs before repeating tokens stops reducing unseen validation loss), diminishing returns on this `12-20 MB` corpus do not begin until **`~12,500-20,000` steps**.
