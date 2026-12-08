# Shale Hardware Performance Benchmarks

> End-to-end measured throughput, bandwidth, and kernel profiling on 2013 Toshiba laptop silicon (**Intel Core i5-3337U** Ivy Bridge 2C/4T AVX1+F16C, **NVIDIA GeForce GT 740M** Kepler GK208 `sm_35` 64-bit DDR3 `12.83 GB/s`, and **Intel HD Graphics 4000** 16 EUs `12.59 GB/s` 4 KB zero-copy).
> For model loss, perplexity, BLiMP, StoryCloze, and optimizer quality comparisons, see [`MODEL-QUALITY.md`](MODEL-QUALITY.md).

Every single inference backend is verified against CPU AVX1 reference via `--verify` (`100% EXACT` greedy token parity, `max_logit_err <= 0.000006` across FP32/Q4/T158 kernels, and `12/12` `100% EXACT` with `max_logit_err = 0.040361–0.146488` for `--fast-int8`).

---

## 1. Training Throughput Over Time (GT 740M GK208)

| Benchmark | Wave 1 | Wave 2 | Wave 3 | Wave 4 | Wave 5 | Waves 10–12 | Total Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`13M` BitNet QAT (`B=8, S=128`)** | `542 tok/s` | `599 tok/s` | `890 tok/s` | `1,227 tok/s` | **`1,625 tok/s`** | `1,625 tok/s` peak / `1,228` `12K` (`5,014.6s`) | **3.00x** |
| **`2M` BitNet QAT (`B=8, S=128`)** | — | — | `4,316 tok/s` | — | `6,919 tok/s` | **`7,763 tok/s`** (`AdamW`) / `6,399` (`2M-6K`) / `4,449` (`Muon 2K`) | **1.80x** vs W3 |
| **Toy `--train-check` (`80` steps)** | `3,235 tok/s` | `8,865 tok/s` | `9,437 tok/s` | `10,379 tok/s` | `10,285 tok/s` | **`10,865 tok/s`** | **3.36x** |
| **Kepler SGEMM (`512^3`, `max_err=0.000000`)** | `64x64` baseline | `131.1 GFLOP/s` (`128x64`) | `128.1 GFLOP/s` | **`211.8 GFLOP/s`** (`128x128`) | `211.3 GFLOP/s` | `210.9 GFLOP/s` (`+ Muon NS5 max_err=0.000000`) | **+65%** vs W3 |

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

| Model & Backend | Wave 1 | Waves 2–5 | Wave 6 | Wave 7 | Wave 8 (Burst / Sparse) | Wave 9 (`SSSE3 INT8`) | Wave 11 (`13M-3K`) | Waves 13–14 (`13M-12K` Modular) | Gain vs W1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`13M T158` CPU `SSSE3 INT8` (`2T Pinned`)** | — | — | — | — | — | `1,059.53` | **`1,224.86`** (`0.82 ms`) | `1,138.09` (`W14`: `1,110.79`) | — |
| **`13M T158` CPU `SSSE3 INT8` (`4T HT`)** | — | — | — | — | — | `1,160.60` | `1,189.93` (`0.84 ms`) | `1,191.37` *(W13 B2 **`1,216.89`**)* | — |
| **`13M T158` CPU `SSSE3 INT8` (`1T`)** | — | — | — | — | — | `749.32` | **`899.40`** (`1.11 ms`) | `850.85` (Hybrid **`876.84`**) | — |
| **`13M T158` GT 740M `Mega Burst`** | — | — | — | — | `1,056.94` | **`1,060.42`** | `1,057.93` (`0.95 ms`) | `1,052.83` (`0.95 ms`) | **4.98x** vs W1 Mega |
| **`13M T158` GT 740M `1-Step Megakernel`** | `212.92` | `269.36` | `707.39` | **`754.44`** | `729.12` | `719.60` | `732.02` (`15.4%` BW) | `748.43` (`15.7%` BW) | **3.54x** |
| **`13M T158` CPU AVX1 Exact (`4T HT`)** | `197.19` | `553.58` | `618.69` | `617.50` | `625.86` (`711.71` peak) | `705.53` | **`717.43`** (`1.39 ms`) | `708.17` (`1.41 ms`) | **3.64x** |
| **`13M T158` CPU AVX1 Exact (`2T Pinned`)** | — | `383.93` | `527.85` | `515.39` | `605.25` | `608.80` | **`622.78`** (`1.61 ms`) | `614.59` (`1.63 ms`) | **+62.2%** vs W5 |
| **`13M T158` CPU AVX1 Exact (`1T`)** | `75.83` | `381.90` | `406.29` | `408.68` | `458.25` | `404.83` | `450.38` (`2.22 ms`) | **`473.26`** (`2.11 ms`) | **6.24x** |
| **`13M T158` GT 740M Fused** | `185.41` | `242.31` | `273.32` | `264.41` (`345.18` peak) | `309.28` | `343.20` | **`405.75`** (`2.46 ms`) | `378.01` (`2.65 ms`) | **2.19x** |
| **`13M T158` Intel HD 4000 SLM** | `14.35` | `77.46` | `101.99` | `111.50` | `103.35` | `105.86` | `110.59` (`9.04 ms`) | **`120.84`** (`8.28 ms`) | **8.42x** |
| **`13M Q4_0` GT 740M `Mega Burst` / `1-Step`** | `309.12` | `380.50` | `380.50` | `453.94` | **`509.20`** *(Burst)* | — | *verified exact* | *—* | **1.65x** |
| **`13M Q4_0` GT 740M Fused** | `362.59` | **`391.48`** | `391.48` | `326.34` | `357.80` | — | *verified exact* | *—* | **1.08x** |
| **`13M FP32` GT 740M Megakernel** | `163.52` | **`211.79`** | `211.79` | *exact* | *exact (incl. Burst)* | *exact* | *verified exact* | *—* | **1.30x** |
| **`13M FP32` Intel HD 4000 SLM** | — | **`84.61`** | `84.61` | *exact* | *exact* | *exact* | *verified exact* | *—* | **+12.7%** vs W3 `75.10` |
| **`Stress-110M T158` CPU `SSSE3 INT8` (`4T HT`)** | — | — | — | — | — | `409.85` | `401.62` | **`447.87`** *(W14 `4T`)* | — |
| **`Stress-110M T158` CPU `SSSE3 INT8` (`2T` / `1T`)** | — | — | — | — | — | `348.69` / `249.78` | `367.91` / `262.51` | **`401.94` / `289.98`** | — |
| **`Stress-110M T158` GT 740M `Mega Burst`** | — | — | — | — | `340.22` | **`352.25`** | `340.94` (`37.7%` BW) | `340.14` (`37.6%` BW) | **4.97x** vs W5 Mega |
| **`Stress-110M T158` GT 740M `1-Step Megakernel`** | — | `70.85` | `278.19` | `287.11` | `297.83` | **`302.98`** | `287.65` (`31.8%` BW) | `294.71` (`32.6%` BW) | **4.28x** vs W5 |
| **`Stress-110M T158` GT 740M Fused** | `61.04` | `73.88` | `177.56` | **`190.19`** | `183.19` | `178.26` | `178.96` (`5.59 ms`) | `184.18` (`5.43 ms`) | **3.12x** |
| **`Stress-110M T158` CPU AVX1 (`4T HT`)** | `41.39` | `115.96` | `144.85` | **`157.72`** | `153.69` | `153.09` | `153.28` (`6.52 ms`) | `153.53` (`6.51 ms`) | **3.81x** |
| **`Stress-110M T158` Intel HD 4000 SLM** | `3.08` | `36.48` | `39.39` | `50.23` | **`50.42`** | `40.53` | `45.53` (`21.97 ms`) | `43.08` (`23.21 ms`) | **16.37x** |
| **`Stress-110M Q4_0` GT 740M Fused** | `148.68` | `178.55` | `179.39` | **`185.90`** | `184.46` | `174.60` | `181.44` (`56.6%` BW) | `179.20` (`55.9%` BW) | **1.25x** |
| **`Stress-110M Q4_0` GT 740M `Mega Burst`** | — | — | `131.15` *(1-step)* | `136.03` *(1-step)* | **`152.16`** | `152.07` | `152.10` (`47.5%` BW) | `150.43` (`46.9%` BW) | **+16.0%** vs W6 |
| **Speculative `CPU + GT 740M`** | — | `179.99` | `157.86` | `220.58` | `226.32` | `231.35` | **`322.63`** (`63.3%` accept) | `280.59` (`50.0%` accept) | **2.14x** vs W2 `150.70` |
| **Speculative `3-Way` (`CPU+HD4000+740M`)** | — | — | — | — | — | — | — | `175.39` (`51.5%`, `alt=1`) | Opt-in (`+31%` vs HD4K) |
| **Speculative `HD 4000 + GT 740M`** | `33.77` | `91.50` | `86.69` | `113.13` | `113.36` | `116.37` | **`146.39`** (`63.3%` accept) | `139.52` (`52.9%` accept) | **4.33x** |

*(Live PowerInfer/TurboSparse exact `ReLU^2` FFN zero-skipping activation sparsity measured in `--bench`: **`61.9%`** on `13M-v2 T158`, **`79.6%`** on `13M-3K T158`, **`79.5%`** on `13M-6K T158`, **`78.1%–78.5%`** on `13M-12K T158`, **`68.3%`** on `13M Q4_0`, **`69.1%`** on `13M FP32`, and **`50.2%–50.5%`** on `Stress-110M`. For Wave 15 Intel HD Graphics 4000 `1-WG` megakernel (`380.32–384.17 tok/s` `13M`, `109.77 tok/s` `110M`) and `--bench-power` CPU-utilization telemetry, see [Section 5](#5-wave-15-hd-4000-1-wg-megakernel--bench-power-telemetry).)*

```mermaid
xychart-beta
    title "Inference Speedup Across Key Backends (tok/s): Wave 1 vs Latest Peak"
    x-axis ["13M CPU-INT8 2T", "13M 740M-Burst", "13M Q4 740M-Burst", "110M CPU-INT8 4T", "110M 740M-Burst", "Spec CPU+740M"]
    y-axis "Tokens / Sec" 0 --> 1250
    bar [197.2, 212.9, 309.1, 41.4, 70.9, 150.7]
    bar [1224.9, 1060.4, 509.2, 446.7, 352.3, 322.6]
```
*Bars (left to right): **Bar 1** = Wave 1 (or initial baseline), **Bar 2** = Latest Peak (Waves 8–13).*

---

## 4. Heterogeneous Speculative Decoding Progression

| Optimization Milestone | Acceptance Rate | `SSD` Lookahead Hits | `CPU + GT 740M` | `HD 4000 + GT 740M` |
| :--- | :---: | :---: | :---: | :---: |
| **Wave 6 Baseline** (`2M-v2` FP32 LUT) | `~44%` | — | `157.86 tok/s` | `86.69 tok/s` |
| **Wave 7 (`Vec-LUT` + Async `SSD`)** | `44.0%` | `4/28` (`14.3%`) | `220.58 tok/s` (`225.66` peak) | `113.13 tok/s` |
| **Wave 9 (`13M-3K` + `2M-v2`)** | `44.0% (51/116)` | `4/28` (`14.3%`) | `231.35 tok/s` | `116.37 tok/s` |
| **Wave 11 Engine (`INT8` Draft + `argmax_batch_sm35`)** | `44.0% (51/116)` | `4/28` (`14.3%`) | `258.94 tok/s` | `124.69 tok/s` |
| **Wave 11 Full (`Shale-2M-3K` -> `Shale-13M-3K`)** | **`63.3% (57/90)`** | **`10/22` (`45.5%`)** | **`322.63 tok/s`** | **`146.39 tok/s`** |
| **Wave 12 Cross-Corpus (`Shale-2M-3K` -> `Shale-13M-6K`)** | `46.8% (51/109)` | `8/26` (`30.8%`) | `274.69 tok/s` | `126.17 tok/s` |
| **Wave 13 (`Shale-2M-6K` -> `Shale-13M-12K`)** | `50.0%` (`53/106` CPU) / `52.9%` (HD4000) | `4/26` | `270.50 tok/s` | `139.52 tok/s` |
| **Wave 14 `2-Way` vs `3-Way` (`13M-12K` + `2M-6K`)** | `50.0%` / `51.5%` (`3-Way`, `alt=1`) | `4/26` / `4/25` | `280.59 tok/s` *(3-Way `175.39`)* | `133.56 tok/s` |
| **Wave 14 (`Shale-2M-8K-Muon` -> `Shale-13M-12K`)** | `44.3% (51/115)` | `6/28` | `259.91 tok/s` *(3-Way `154.48`)* | `116.45 tok/s` |
| **Wave 15 (`HD 4000 1-WG` + `2M-8K-Muon` -> `13M-12K`)** | `44.3%–48.3%` | `6/28` | *exact* | **`169.41–170.44 tok/s`** *(`+46.4%`, 3-Way **`179.46–183.35`**)* |

```mermaid
xychart-beta
    title "Speculative Decoding Throughput on 13M T158 (tok/s): Wave 6 to Wave 11"
    x-axis ["Wave 6", "Wave 7 (SSD)", "Wave 9", "W11 (Engine)", "W11 (Shale-2M-3K)"]
    y-axis "Tokens / Sec" 0 --> 350
    bar [157.9, 220.6, 231.4, 258.9, 322.6]
    bar [86.7, 113.1, 116.4, 124.7, 146.4]
```
*Bars (left to right): **Bar 1** = `CPU + GT 740M`, **Bar 2** = `Intel HD 4000 + GT 740M` (all `100% EXACT`; Wave 15 later lifted `HD 4000 + GT 740M` to **`170.44 tok/s`** and `3-Way` to **`183.35 tok/s`** on `2M-8K-Muon`).*

---

## 5. Wave 15 HD 4000 `1-WG` Megakernel & `--bench-power` Telemetry

### A. Intel HD Graphics 4000 `1-WG` Persistent Megakernel (`--bench`)

| Benchmark (`2M-8K-Muon` draft, `13M-12K` & `110M` targets) | Wave 14 `SLM` | Wave 15 `SLM` (`9.22 KB`) | **`1-WG Megakernel`** | **`1-WG Mega Burst`** | Speedup vs Wave 14 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`13M T158` (`Intel HD 4000`)** | `103.28 tok/s` | `162.63–175.19` | **`254.71–261.00`** (`5.4%–5.6%` BW) | **`380.32–384.17 tok/s`** (`8.1%` BW) | **3.68x** *(26.5x vs W1)* |
| **`Stress-110M T158` (`Intel HD 4000`)** | `41.19 tok/s` | `41.19–47.49` | **`79.11–86.34`** | **`108.67–109.77 tok/s`** (`12.4%` BW) | **2.66x** |
| **`Stress-110M Q4_0` (`Intel HD 4000`)** | `33.52 tok/s` | `33.52–33.76` | **`40.45–40.49`** | **`41.68–41.72 tok/s`** (`13.3%` BW) | **1.24x** |
| **`13M FP32` (`Intel HD 4000`)** | `84.61 tok/s` | `84.61` | **`100% EXACT`** (`max_err=0.000080`) | **`100% EXACT`** | Verified exact |

### B. Power & CPU-Utilization Efficiency (`--bench-power models\shale_13m_12k_best_t158.sil 2`)

Measured under `Host Power State: AC Online` via `sil_process_cpu_sec()`:

| Backend (`Shale-13M T158`, `2s` Sustained) | `tok/s` | `ms/tok` | `CPU_util` | `tok / CPU-s` | `dGPU` Awake? | KV Cache RAM (`ctx=1024`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CPU AVX1` (`1T` / `2T` / `4T`)** | `343.88` / `405.92` / `434.23` | `2.91` / `2.46` / `2.30` | `100.0%` / `199.2%` / `395.1%` | `343.9` / `203.7` / `109.9` | **NO** | `FP32 = 5.00 MB` |
| **`CPU SSSE3 INT8` (`1T` / `2T` / `4T`)** | `509.45` / **`589.33`** / `564.48` | `1.96` / `1.70` / `1.77` | `96.0%` / `198.2%` / `397.6%` | `530.7` / `297.4` / `142.0` | **NO** | `FP32 = 5.00 MB` |
| **`CPU INT8` (`2T`, `KV-FP16` / `KV-INT8`, `ctx=512`)** | `400.69` / `386.31` | `2.50` / `2.59` | `195.9%` / `198.3%` | `204.5` / `194.8` | **NO** | **`2.50 MB (2.0x)` / `1.41 MB (3.6x)`** at `ctx=1024` |
| **`Intel HD 4000` (`1-WG Mega`)** | `166.92` | `5.99` | **`7.0%`** | **`2,375.1`** | **NO** | Zero-copy UMA (`dGPU` asleep) |
| **`Intel HD 4000` (`1-WG Burst`)** | **`384.17`** | **`2.60`** | **`2.2%`** | **`17,749.3`** | **NO** | **Peak CPU efficiency (`dGPU=NO`)** |
| **`GT 740M` (`2-SMX Mega` / `Burst`)** | `581.94` / **`1,073.94`** | `1.72` / **`0.93`** | `94.5%` / `98.7%` | `615.7` / `1,088.6` | YES | Dedicated DDR3 VRAM |

---

## 6. Wave 16: Prompt Prefill, GPU `KV-FP16` (`ctx = 512`), & `Shale-25M` Scaling

### A. `128`-Token Prompt Prefill & `ctx = 512` GPU `KV-FP16` (`13M T158`)

Unified `sil_engine_prefill()` skips intermediate `lm_head` passes across prompt tokens (`K=8` `Vec-LUT` or negative-`n_steps` megakernel with WDDM TDR-safe `16`-/`64`-tok chunks); `--kv fp16` uses `sm_35` PTX `cvt.rn.f16.f32`/`cvt.f32.f16` on GT 740M and OpenCL `vload_half`/`vstore_half` on Intel HD 4000 (`0%` burst regression: `GT 740M Mega Burst = 1,081.02 tok/s`, `CPU SSSE3 INT8 2T = 1,191.72 tok/s`):

| Benchmark (`Shale-13M T158`) | Measured Throughput | Latency / Memory | `--verify` Parity |
| :--- | :---: | :---: | :--- |
| **GT 740M (`2-SMX Mega Prefill`, `128` tok)** | **`934.05 tok/s`** | **`137.04 ms`** | `0.000003` (`100% EXACT`) |
| **GT 740M (`Vec-LUT Prefill K=8`, `128` tok)** | **`890.39–902.41 tok/s`** | `141.84–143.76 ms` | `0.000003` (`100% EXACT`) |
| **CPU `SSSE3 INT8` (`2T`, `128`-tok prefill)** | **`743.09–813.48 tok/s`** | `157.35–172.25 ms` | `0.000002` (`AVX1` exact ref) |
| **Intel HD 4000 (`1-WG Mega Prefill`, `128` tok)** | **`286.93–293.64 tok/s`** | `435.90–446.10 ms` | `0.000004` (`100% EXACT`) |
| **GT 740M `ctx=512` Burst (`FP32` -> `KV-FP16`)** | `311.60` -> **`316.65 tok/s`** | **`2.50 -> 1.25 MB`** (`2.0x` VRAM cut) | `0.000755` (`12/12 EXACT`) |
| **HD 4000 `ctx=512` Burst (`FP32` -> `KV-FP16`)** | **`86.64`** -> `26.33 tok/s` | `2.50 -> 1.25 MB` *(Gen7 scalar lowering)* | `0.000681` (`12/12 EXACT`) |

### B. `Shale-25M` (`d=448, L=12`, `13.39 MB` T158, `5.77 MB/tok` Active)

`100`-step calibration (`B=8, S=128` QAT) trained cleanly inside GT 740M `2 GB` VRAM at **`597–616 tok/s`** (`171.4s` = `~1.71 s/step`). Inference `--verify` passed **`17/17` (`100% EXACT`)** across all backends:

| Backend (`Shale-25M T158`, `13.39 MB`) | Throughput | Latency | Bandwidth / Sparsity | `--verify` |
| :--- | :---: | :---: | :---: | :--- |
| **GT 740M (`2-SMX Mega Burst`)** | **`609.62 tok/s`** | **`1.64 ms/tok`** | `3.69 GB/s` (`28.7%` HW BW) | `100% EXACT` |
| **CPU `SSSE3 INT8` (`4T HT` / `2T` / `1T`)** | **`602.98`** / **`575.44`** / `449.13` | `1.66` / `1.74` / `2.23 ms/tok` | `2.72–3.65 GB/s` (`54.4%` sparse) | `12/12 EXACT` (`0.028462`) |
| **GT 740M (`2-SMX Megakernel` / `Fused`)** | **`478.16`** / `273.83 tok/s` | `2.09` / `3.65 ms/tok` | `2.89` / `1.66 GB/s` | `0.000001` (`EXACT`) |
| **CPU `AVX1 Exact` (`4T` / `2T` / `1T`)** | `297.09` / `246.22` / `164.90` | `3.37–6.06 ms/tok` | `1.00–1.80 GB/s` (`54.5%` sparse) | Reference |
| **Intel HD 4000 (`1-WG Mega Burst` / `Mega`)** | **`209.24`** / `143.83 tok/s` | `4.78` / `6.95 ms/tok` | `1.27` / `0.87 GB/s` (`10.1%` BW) | `0.000002` (`EXACT`) |

---

## 7. Wave 17: Dual-SMX FlashDecoding, HD 4000 Tiled FlashAttn & `KV-INT8`, and CPU `K=4` Prefill

Wave 17 unlocked **`1,226.83 tok/s`** (`0.82 ms/tok`) on `13M T158` (`GT 740M Burst`), **`2.17x`** longer-context `GT 740M` FlashDecoding, **`5.08x`** `HD 4000` `KV-FP16` recovery (`133.72 tok/s`) + native `KV-INT8` (`3.6x` UMA compression), and **`1,141.07 tok/s`** CPU `SSSE3 INT8` `K=4` prompt prefill (`--verify` **`21/21` `13M` / `19/19` `25M` `100% EXACT`**):

| Benchmark (`Shale-13M` / `25M` / `110M` `T158`) | Wave 16 | **Wave 17 Measured** | Latency / Memory | Gain |
| :--- | :---: | :---: | :---: | :---: |
| **`13M` GT 740M (`2-SMX Mega Burst` / `1-Step`)** | `1,081.02` / `748.43` | **`1,226.83` / `813.96 tok/s`** | **`0.82`** / `1.23 ms/tok` (`25.8%` BW) | **`+13.5%` (Record!)** |
| **`13M` GT 740M (`2-SMX Mega Prefill`, `128` tok)** | `934.05 tok/s` | **`1,215.95 tok/s`** | **`105.27 ms`** | **`+30.2%`** |
| **`13M` CPU `SSSE3 INT8` (`K=4 Prefill`, `2T` / `4T`)** | `813.48` / — | **`1,141.07` / `986.57 tok/s`** | **`112.18`** / `129.74 ms` | **`+40.3%`** |
| **`13M` HD 4000 (`1-WG Mega` / `Burst` / `Prefill`)** | `261.00` / `384.17` / `293.64` | **`302.98` / `389.55` / `400.52 tok/s`** | `3.30` / `2.57 ms` / `319.58 ms` | **`+36.4%` prefill** |
| **`13M` GT 740M `ctx=512` (`FP32` / `KV-FP16`)** | `311.60` / `316.65` | **`676.11` / `687.06 tok/s`** | `2.50` / **`1.25 MB`** | **`2.17x`** |
| **`13M` HD 4000 `ctx=512` (`FP32` / `FP16` / `INT8`)** | `86.64` / `26.33` / — | **`172.40` / `133.72` / `109.60 tok/s`** | `2.50` / `1.25` / **`0.70 MB`** | **`1.99x` / `5.08x`** |
| **`13M` `ctx=1024` (`740M FP32/FP16` \| `HD4K FP32/INT8`)** | — | **`381.84 / 377.34`** \| **`93.49 / 54.15 tok/s`** | `2.50 MB` \| **`1.41 MB`** | Verified `1024` ceiling |
| **`Shale-25M` (`740M Mega` / `HD4K Burst` / `HD4K Mega`)** | `478.16` / `209.24` / `143.83` | **`518.62` / `234.16` / `187.81 tok/s`** | `1.93` / `4.27` / `5.32 ms` | **`+8.5%..+30.6%`** |
| **`Stress-110M` (`740M Burst` / `Mega` / `HD4K Burst`)** | `341.73` / `288.28` / `109.51` | **`349.17` / `300.80` / `110.99 tok/s`** | **`38.6%` HW BW** (`4.95 GB/s`) | `+4.3%` 1-step |

---

## 8. Wave 18: Industry Small-LLM Shape Benchmarks (`--bench-shapes`, `135M` to `1.1B`)

Direct low-RAM synthetic benchmarks (`sil_model_create_synthetic_direct()`, `ctx = 128`) measuring hardware memory/compute throughput across four modern small-LLM architectures (with `SmolLM2-135M` cross-backend parity verified `EXACT` on GT 740M `0.000005`, HD 4000 `0.000007`, CPU INT8 `0.354644`):

| Shape & Quant | Total RAM (`Active/tok`) | `CPU AVX1` (`4T`) | `CPU SSSE3 INT8` (`1T` / `2T` / `4T`) | `HD 4000` (`SLM` / `Burst`) | `GT 740M` (`Fused` / `Mega` / `Burst`) | Peak Hardware Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M` `T158`** | `142.30 MB` (`28.68 MB`) | `68.50` | `137.17` / `203.79` / **`212.09`** | `22.94` / **`51.26`** | `93.70` / `158.52` / **`167.79`** | `CPU INT8 4T`: `4.72 ms/tok` |
| **`SmolLM2-135M` `Q4_0`** | `185.90 MB` (`72.28 MB`) | `43.55` | — | `17.80` / `25.20` | **`94.71`** / `80.90` / `85.64` | `740M Fused`: `7.18 GB/s` (`55.9%` BW) |
| **`SmolLM2-360M` `T158`** | `259.86 MB` (`69.86 MB`) | `28.51` | `67.30` / `104.17` / **`109.60`** | `15.81` (`SLM`) | `41.28` / `88.68` / **`94.13`** | `CPU INT8 4T`: `8.03 GB/s` |
| **`SmolLM2-360M` `Q4_0`** | `384.30 MB` (`194.30 MB`) | `16.52` | — | — | **`51.81`** (`Fused`) | `10.56 GB/s` (`82.3%` HW BW) |
| **`Qwen2.5-0.5B` `T158`** | `622.94 MB` (`100.63 MB`) | `21.48` | `43.71` / `79.60` / **`83.18`** | *SKIP (`544.5 MB` emb > `512 MB`)* | `30.64` / `69.77` / **`71.98`** | `CPU INT8 4T`: `8.78 GB/s` |
| **`Qwen2.5-0.5B` `Q4_0`** | `787.46 MB` (`265.15 MB`) | `11.22` | — | — | **`37.18`** (`Fused`) | `10.34 GB/s` (`80.6%` HW BW) |
| **`TinyLlama-1.1B` `T158`** | `456.71 MB` (`201.21 MB`) | `10.04` | `26.44` / `41.57` / **`47.88`** | `6.90` (`SLM`) | `17.59` / `28.75` / **`28.93`** | **`1.1B` @ `47.88 tok/s`** (`10.10 GB/s`) |
| **`TinyLlama-1.1B` `Q4_0`** | `810.77 MB` (`555.27 MB`) | `5.72` | — | — | **`21.96`** (`Fused`) | **`12.78 GB/s = 99.6%` HW BW Roof!** |

---

## 9. Hardware Benchmarking & Profiling Citations

| Metric / Methodology | Reference & Source | How Shale Applies It (`src/cli/main.c`, `src/train/train.c`) |
| :--- | :--- | :--- |
| **Roofline Bandwidth & `% HW BW`** (`active_bytes * tok/s`) | **Williams, Waterman & Patterson (2009)**, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"*, Communications of the ACM, [`doi:10.1145/1498765.1498785`](https://doi.org/10.1145/1498765.1498785) | Measures effective DDR3 bandwidth (`active_bytes * tok/s`) against hardware ceilings (`GT 740M = 12.83 GB/s`, `HD 4000 = 12.59 GB/s`). |
| **OpenCL Hardware Event Profiling** (`--profile`, `clGetEventProfilingInfo`) | **Khronos Group**, [*OpenCL Registry & Specification*](https://registry.khronos.org/OpenCL/) | Nanosecond GPU command-queue timestamps (`CL_QUEUE_PROFILING_ENABLE`) attributing Step-2 training time across `SGEMM`, `Attention`, `GradNorm+AdamW`, `Norm+RoPE+GLU+Emb`, and `QAT+CE`. |
| **Autoregressive Decode Benchmarking** (`tok/s`, `ms/tok`, `Q4_0` Baseline) | **Georgi Gerganov / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** | Standardized single-stream token generation throughput reporting (`tok/s`, `ms/tok`) and block-32 `Q4_0` bandwidth comparison baseline. |
| **Speculative Decoding & `SSD` Metrics** | **Leviathan, Kalman & Matias (2022)**, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192); **Stanford / Princeton / Together AI (2026)**, [`arXiv:2603.03251`](https://arxiv.org/abs/2603.03251); **Hugging Face Blog**, [*"Assisted Generation"*](https://huggingface.co/blog/assisted-generation) | Reports draft acceptance rate (`accept`), async `SSD` lookahead bonus hits (`ssd`), and end-to-end heterogeneous `tok/s` with `100% EXACT` greedy verification. |
| **Exact Activation-Sparsity Metric** (`FFN_sparsity`) | **Song et al. (2023/2024)**, *PowerInfer* ([`arXiv:2312.12456`](https://arxiv.org/abs/2312.12456)) & *Turbo Sparse* ([`arXiv:2406.05955`](https://arxiv.org/abs/2406.05955)) | Measures live fraction of inactive (`ReLU^2 <= 0`) FFN channels skipped during inference (`--bench`). |

For complete citations across all algorithms, kernels, and benchmarks, see [`docs/REFERENCES.md`](docs/REFERENCES.md).
