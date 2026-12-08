# Shale Performance & Benchmarks History

> End-to-end measured performance and quality progression on 2013 Toshiba laptop silicon (**Intel Core i5-3337U** Ivy Bridge 2C/4T AVX1+F16C, **NVIDIA GeForce GT 740M** Kepler GK208 `sm_35` 64-bit DDR3 `12.83 GB/s`, and **Intel HD Graphics 4000** 16 EUs `12.59 GB/s` 4 KB zero-copy).

Every single inference backend verified **`100% EXACT` greedy token parity** against CPU AVX1 reference at every optimization wave (`max_logit_err <= 0.000004`).

---

## 1. Training Throughput Over Time (GT 740M GK208)

| Benchmark | Wave 1 | Wave 2 | Wave 3 | Wave 4 | Wave 5 | Total Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`13M` BitNet QAT (`B=8, S=128`)** | `542 tok/s` | `599 tok/s` | `890 tok/s` | `1,227 tok/s` | **`1,625 tok/s`** | **3.00x** |
| **Toy `--train-check` (`80` steps)** | `3,235 tok/s` | `8,865 tok/s` | `9,437 tok/s` | **`10,379 tok/s`** | `10,285 tok/s` | **3.18x–3.21x** |
| **Kepler SGEMM (`512^3`, `max_err=0.000000`)** | `64x64` baseline | `131.1 GFLOP/s` (`128x64`) | `128.1 GFLOP/s` | **`211.8 GFLOP/s`** (`128x128`) | `211.3 GFLOP/s` | **+65%** vs Wave 3 |

```mermaid
xychart-beta
    title "13M BitNet QAT Peak Training Throughput (tok/s)"
    x-axis ["Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 5"]
    y-axis "Tokens / Sec" 0 --> 1800
    bar [542, 599, 890, 1227, 1625]
    line [542, 599, 890, 1227, 1625]
```
*Series: **Bar 1 / Line 1** = `13M` QAT training throughput (`tok/s`).*

---

## 2. `13M` GPU Kernel Profile Over Time (`--profile` Step 2, `B=8, S=128`)

| Kernel Bucket | Wave 3 | Wave 4 | Wave 5 | Wave 3 -> 5 Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Step 2 Total GPU Kernel Sum** | `1,294.84 ms` | `852.46 ms` | **`587.15 ms`** | **2.21x** |
| — `SGEMM_TN` (`bwd_dw`) | `367.86 ms (28.4%)` | `195.53 ms (22.9%)` | **`163.42 ms (27.8%)`** | **2.25x** |
| — `SGEMM_NN` (`bwd_dx`) | `299.86 ms (23.2%)` | `157.02 ms (18.4%)` | **`131.43 ms (22.4%)`** | **2.28x** |
| — `SGEMM_NT` (`fwd`) | `248.19 ms (19.2%)` | `138.53 ms (16.3%)` | **`125.92 ms (21.4%)`** | **1.97x** |
| — **`Attention` Total (`fwd + dQ + dKV`)** | `253.71 ms (19.6%)` | `263.42 ms (30.9%)` | **`68.94 ms (11.7%)`** | **3.68x** (`3.82x` vs W4) |
| &nbsp;&nbsp;&nbsp;• `Attn_Fwd` (`10 calls`) | — | — | `28.54 ms (4.9%)` | Zero-shuffle 16Q |
| &nbsp;&nbsp;&nbsp;• `Attn_Bwd_dQ` (`10 calls`) | — | — | `29.52 ms (5.0%)` | Zero-shuffle 16Q |
| &nbsp;&nbsp;&nbsp;• `Attn_Bwd_dKV` (`10 calls`) | — | — | **`10.88 ms (1.9%)`** | Coalesced 16-col tile |
| — `Norm + RoPE + GLU + Emb` | `51.03 ms (3.9%)` | `48.16 ms (5.6%)` | `48.08 ms (8.2%)` | `float4` GLU |
| — `GradNorm + AdamW` | `62.82 ms (4.9%)` | `38.45 ms (4.5%)` | **`38.24 ms (6.5%)`** | **1.64x** (`float4`) |
| — `QAT_STE` + `CrossEntropy` | `11.38 ms (0.9%)` | `11.35 ms (1.3%)` | `11.13 ms (1.9%)` | `< 2%` |

```mermaid
xychart-beta
    title "13M Step-2 GPU Kernel Time Breakdown (ms): Wave 3 vs Wave 4 vs Wave 5"
    x-axis ["Total Step", "SGEMM (All 3)", "Attention (All)"]
    y-axis "Milliseconds (lower is faster)" 0 --> 1400
    bar [1294.8, 915.9, 253.7]
    bar [852.5, 491.1, 263.4]
    bar [587.2, 420.8, 68.9]
```
*Bars (left to right): **Bar 1** = Wave 3, **Bar 2** = Wave 4, **Bar 3** = Wave 5.*

---

## 3. Inference Throughput Over Time (`--bench`, `tok/s`)

| Model & Backend | Wave 1 | Wave 2 | Wave 3 | Waves 4–5 | Wave 6 | Wave 7 | Wave 8 (`Mega Burst` / Sparse Gate) | Gain vs W1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`13M T158` CPU SSSE3 INT8 (`--fast-int8`, `4T`)** | — | — | — | — | — | — | — | **`1,160.60`** (`0.86 ms`, `1.64x` AVX1) |
| **`13M T158` CPU SSSE3 INT8 (`2T` / `1T`)** | — | — | — | — | — | — | — | **`1,224.86`** (`2T`, `0.82 ms`) / **`899.40`** (`1T`) |
| **`13M T158` GT 740M Megakernel** | `212.92` | `239.10` | `252.24` | `269.36` | `707.39` | `754.44` | **`1,060.42`** *(Burst)* / `729.12` *(1-step)* | **4.98x** |
| **`13M T158` CPU AVX1 (4T HT)** | `197.19` | `472.79` | `515.07` | `553.58` | `618.69` | `617.50` | **`705.53`** (`625.86` warm, `711.71` peak) | **3.58x** |
| **`13M T158` CPU AVX1 (2T Pinned)** | — | — | — | `383.93` | `527.85` | `515.39` | **`608.80`** (`1.64 ms/tok`) | **+58.6%** vs W5 |
| **`13M T158` CPU AVX1 (1T)** | `75.83` | `308.10` | `316.44` | `381.90` | `406.29` | `408.68` | **`458.25`** (`404.83` W9 run) | **6.04x** |
| **`13M T158` GT 740M Fused** | `185.41` | — | `207.76` | `242.31` | `273.32` | `264.41` (`345.18` peak) | **`343.20`** (`309.28` W8 run) | **1.85x** |
| **`13M T158` Intel HD 4000 SLM** | `14.35` | `70.21` | — | `77.46` | `101.99` | **`111.50`** (`8.97 ms/tok`) | `105.86` (`9.45 ms/tok`) | **7.77x** |
| **`13M Q4_0` GT 740M Megakernel** | `309.12` | `333.32` | `355.56` | `380.50` | `380.50` | `453.94` | **`509.20`** *(Burst)* / `414.87` *(1-step)* | **1.65x** |
| **`13M Q4_0` GT 740M Fused** | `362.59` | `244.41` *(regressed)* | `350.53` | **`391.48`** | `391.48` | `326.34` (`391.48` peak) | `357.80` (`2.79 ms/tok`) | **1.08x** |
| **`13M FP32` GT 740M Megakernel** | `163.52` | `188.42` | `206.90` | **`211.79`** | `211.79` | *verified exact* | *verified exact (incl. Burst)* | **1.30x** |
| **`13M FP32` Intel HD 4000** | — | — | `75.10` | **`84.61`** | `84.61` | — | *verified exact* | **+12.7%** vs W3 |
| **`Stress-110M T158` CPU SSSE3 INT8 (`4T`)** | — | — | — | — | — | — | — | **`409.85`** (`2.44 ms`, `2.68x` AVX1) |
| **`Stress-110M T158` CPU SSSE3 INT8 (`2T` / `1T`)** | — | — | — | — | — | — | — | **`348.69`** (`2T`) / **`249.78`** (`1T`, `3.28x`) |
| **`Stress-110M T158` GT 740M Megakernel** | — | — | — | `70.85` | `278.19` | `287.11` (`296.21` peak) | **`352.25`** *(Burst)* / **`302.98`** *(1-step)* | **4.97x** vs W5 |
| **`Stress-110M T158` GT 740M Fused** | `61.04` | — | `69.42` | `73.88` | `177.56` | **`190.19`** (`5.26 ms/tok`, `21.0%` BW) | `183.19` (`178.26` W9 run) | **3.12x** |
| **`Stress-110M T158` CPU AVX1 (`4T HT`)** | `41.39` | `105.41` | `115.21` | `115.96` | `144.85` | **`157.72`** (`6.34 ms/tok`, `50.2%` sparse) | `153.69` (`153.09` W9 run) | **3.81x** |
| **`Stress-110M T158` Intel HD 4000** | `3.08` | `28.97` | — | `36.48` | `39.39` | `50.23` (`19.91 ms/tok`) | **`50.42`** (`19.83 ms/tok`) | **16.37x** |
| **`Stress-110M Q4_0` GT 740M Fused** | `148.68` | `114.81` *(regressed)* | `166.30` | `178.55` | `179.39` | **`185.90`** (`5.38 ms/tok`, `58.0%` BW) | `184.46` (`174.60` W9 run) | **1.25x** |
| **`Stress-110M Q4_0` GT 740M Megakernel** | — | — | — | — | `131.15` | `136.03` (`7.35 ms/tok`, `42.4%` BW) | **`152.16`** *(Burst)* / `140.16` *(1-step)* | **+16.0%** vs W6 |
| **Speculative `CPU + GT 740M`** | — | `150.70` | `179.99` | `179.70` | `157.86` | `220.58` (`225.66` peak) | **`322.63`** *(W11 `63.3%` accept, `ssd=10/22`)* | **+114%** vs W2 |
| **Speculative `HD 4000 + GT 740M`** | `33.77` | `72.81` | `86.34` | `91.50` | `86.69` | `113.13` (`117.71` peak) | **`146.39`** *(W11 `Shale-2M-3K` + `argmax_batch`)* | **4.33x** |

*(Live PowerInfer/TurboSparse exact `ReLU^2` FFN zero-skipping activation sparsity measured in `--bench`: **`61.9%`** on `13M-v2 T158`, **`79.6%`** on 1-epoch `13M-3K T158`, **`68.3%`** on `13M Q4_0`, **`69.1%`** on `13M FP32`, and **`50.2%–50.5%`** on `Stress-110M`.)*

```mermaid
xychart-beta
    title "Inference Speedup Across Key Backends (tok/s): Wave 1 vs Latest Peak"
    x-axis ["13M CPU-INT8 2T", "13M 740M-Burst", "13M Q4 740M-Burst", "110M CPU-INT8 4T", "110M 740M-Burst", "Spec CPU+740M"]
    y-axis "Tokens / Sec" 0 --> 1250
    bar [197.2, 212.9, 309.1, 41.4, 70.9, 150.7]
    bar [1224.9, 1060.4, 509.2, 409.9, 352.3, 322.6]
```
*Bars (left to right): **Bar 1** = Wave 1 (or initial baseline), **Bar 2** = Latest Peak (Waves 8–11).*

---

## 4. Model Quality Progression (`--eval` Held-Out Benchmarks)

Evaluated on strictly disjoint held-out data (`64 KB` @ `15 MB` offset of `TinyStoriesV2-GPT4-valid.txt`), plus 24 BLiMP syntax pairs and 24 StoryCloze completions:

| Model (`T158` 1.60 bpw) | Wave | Schedule / Notes | Val Loss | PPL | Top-1 | Top-5 | BLiMP | StoryCloze |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M`** | Wave 1 | `450` steps Cosine (`137.8s`) | `4.0049` | `54.87` | `29.5%` | `51.0%` | `15/24 (62.5%)` | `17/24 (70.8%)` |
| **`SiliconLM-2M-v2`** | Wave 3 | `400` steps WSD (`200+200` resume, `94.9s`) | `3.8896` | `48.89` | `30.6%` | `51.8%` | `16/24 (66.7%)` | `18/24 (75.0%)` |
| **`Shale-2M-3K`** | Wave 11 | `3000` steps WSD QAT (`464.1s`, `6,620 tok/s`) | **`2.9336`** | **`18.79`** | **`40.3%`** | **`64.9%`** | **`21/24 (87.5%)`** | **`21/24 (87.5%)`** *(peak `23/24`)* |
| **`Shale-2M-SubLN`** | Wave 5 | `400` steps WSD `--subln` (`59.2s`) | `4.1041` | `60.59` | `27.5%` | `49.4%` | `16/24 (66.7%)` | `16/24 (66.7%)` |
| **`SiliconLM-13M-v1`** | Wave 1 | `240` steps Cosine (`453.3s`) | `4.5046` | `90.43` | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |
| **`SiliconLM-13M-v2`** | Wave 2 | `500` steps Cosine (`855.3s`, `0.16` epochs) | `3.8169` | `45.46` | `32.4%` | `53.4%` | `19/24 (79.2%)` | `16/24 (66.7%)` |
| **`2M-AB-AdamW` (`T158` A/B)** | Wave 10 | `200` steps WSD `--opt adamw` (`26.4s`, `7,763 tok/s`) | `4.3977` | `81.26` | **`26.5%`** | `45.3%` | **`15/24 (62.5%)`** | `15/24 (62.5%)` |
| **`2M-AB-Muon` (`T158` A/B)** | Wave 10 | `200` steps WSD `--opt muon` (`41.6s`, `4,929 tok/s`) | **`4.3891`** | **`80.57`** | `24.0%` | **`46.3%`** | `14/24 (58.3%)` | `15/24 (62.5%)` |
| **`Shale-13M-3K`** | Wave 5 | `3000` steps WSD (`2,466.2s`, `0.96` epochs) | **`2.7256`** *(INT8 `2.7254`)* | **`15.27`** *(INT8 `15.26`)* | **`43.4%`** | **`68.2%`** | `18/24 (75.0%)` *(peak `21/24`)* | **`23/24 (95.8%)`** |

```mermaid
xychart-beta
    title "13M Ternary Quality Progression: Held-Out Perplexity (lower is better)"
    x-axis ["13M-v1 (240 steps)", "13M-v2 (500 steps)", "13M-3K (1000 steps)", "13M-3K (2000 steps)", "13M-3K (3000 steps)"]
    y-axis "Perplexity" 0 --> 100
    bar [90.43, 45.46, 28.57, 19.98, 15.27]
    line [90.43, 45.46, 28.57, 19.98, 15.27]
```
*Series: **Bar 1 / Line 1** = Held-out validation perplexity (lower is better).*
