# 09 — Phase C: `Shale-125M` Organic v5 Pretraining, AMP Loss-Scaling Fix, Desktop Monitor & Replay SFT

> **Branch**: `desktop-rdna3`  
> **Hardware**: AMD Radeon RX 7900 XTX (`RDNA 3` / `gfx1100`, `24 GB GDDR6`, `355 W TDP`), Intel Core i7-13700K (`8P+8E` / `24T`), `F:\shale-data\` (`WD Elements` USB3 HDD)  
> **Headline Result**: **`Shale-125M-v5-Base` (`T158`, `47.97 MB`)** hit **`1.376` Organic BPB (`PPL 57.10`)**, **`31.52` frozen WikiText-103 Test PPL (`1.480` BPB)**, **`22/24` BLiMP**, **`23/24` StoryCloze**, and **`53/64` GenBench**; **`Shale-125M-v5-SFT` (`T158`, `47.97 MB`)** hit **`1.408` Organic BPB (`PPL 62.64`)**, **`23/24 (95.8%)` BLiMP**, **`23/24 (95.8%)` StoryCloze**, **`55/64 (85.9%)` GenBench**, **`24/32 (75.0%)` RealUse** (`Rep4=8.9%`, `Noise=0/12`), **`100% EXACT`** cross-backend `--verify`, and **`1,157.81 tok/s`** (`RX Burst`) / **`1,155.15 tok/s`** (`AVX-VNNI INT8 8P`) decode!

---

## 1. Critical Fix: FP16 Cross-Entropy Gradient Underflow (AMP Loss Scaling)

During initial Phase C `150`-step pilots at `V=8192, B=16, S=512, ga=2`, `ce_scale = 1 / (valid_cnt * ga) = 6.1e-5`. Near uniform initialization (`p ≈ 1/8192 = 1.22e-4`), non-target gradients were:

```
dLogits_f16 = p * ce_scale ≈ 7.45e-9   (< 5.96e-8 FP16 min subnormal!)
```

All `8,191` non-target logits flushed to `0.0` in FP16 while the target gradient (`-6.1e-5`) survived, causing all three pilots to rebound (`9.07 -> 7.46–7.50 -> 7.96–8.27`).

**Fix in `src/backends/vulkan_wmma/vk_wmma_train.cpp`:**
- Set `ce_scale = 1.0f` inside `run_fwd_graph` (when `with_loss_grad && valid_cnt > 0u`) and `fa_grad_scale` to `1.0f` so non-target FP16 gradients sit safely at `~1.22e-4` (well above normal min `6.1e-5`).
- Accumulate `uint64_t total_valid_toks` across microbatches in FP32, then unscale right before clipping and optimizer updates:
  ```cpp
  float inv_tok = (total_valid_toks > 0u) ? (1.0f / (float)total_valid_toks) : 1.0f;
  float norm = sqrtf(sq_sum) * inv_tok;
  float clip = (opts->grad_clip > 0.0f) ? opts->grad_clip : 1.0f;
  float gscale = ((norm > clip) ? (clip / (norm + 1e-6f)) : 1.0f) * inv_tok;
  ```
- Verified via `--wmma-check`: `4096^2 NT` `78.55 TF/s` (`max_err=0.000044`), `TN` `71.54 TF/s`, FlashAttn `hd=32/64/128` (`dQ_e=0.00000–0.00002`), `Block AttnRes` FD `0.00000`, `OP_CE` `V=4093`/`8189` (`loss_e=0.000003–0.000004`), chunked CSR `OP_EMBED_BWD` (`max_err=0.000003`), and all 3 1-batch overfits PASS.

---

## 2. Corpus & Tokenizer (`F:\shale-data\`, `scripts/desktop/prepare_phase_c_data.py`)

| Artifact | Size / Count | Details |
| :--- | :---: | :--- |
| `pretrain_v5.txt` | `894.90 MB` (`239,922` docs) | `184,281` FineWeb-Edu (`int_score>=3`, `731.92 MB`) + clean WikiText-103 (`~110 MB`) + `49,463` TinyStories (`44.04 MB`), `<\|endoftext\|>` delimited |
| `organic_valid.txt` | `545.7 KB` (`119` docs) | Strictly disjoint FineWeb-Edu + WikiText-103 validation split (`69,657` tokens encoded by `vk_load_eval_tail`) |
| `wikitext103_valid.txt` / `test.txt` | `1.14 MB` / `1.29 MB` | Official `wikitext-103-raw-v1` splits |
| `rag_wiki.txt` | `2.10 MB` (`7,310` passages) | Clean WikiText-103 factual passages |
| `sft_v5.txt` | `10.06 MB` (`17,558` pairs) | `dolly=12,743`, `smoltalk=2,009`, `replay=2,678`, curated Shale turns (`<= 1,600` chars/block) |
| `shale_8k.silbpe` | `8,192` vocab (`7,935` merges) | Byte-level BPE trained in `37s` on `24 MB` sample |
| `pretrain_v5_8k.siltok` | `235,757,791` tokens | Cached token stream (encoded in `18.16s`, loads in **`0.229–0.258s`**) |

---

## 3. Three-Way Organic Pilot A/B (`150` steps, `B=16, S=512, ga=2`, `seed=42`)

| Pilot | Optimizer & Arch Flags | Train Loss (`150`) | `organic_valid` Loss | `organic_valid` PPL | Speed (`ga=2`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A (Selected)** | `NorMuon` (`flags=0x7`: QKNorm/VRes/Softcap) | `4.9152` | **`4.8338`** | **`125.69`** | `46,645.0 tok/s` |
| **B** | `NorMuon + Block AttnRes` (`flags=0x17`) | `4.7636` | **`4.6821`** | **`108.00`** | `36,518.3 tok/s` |
| **C** | `AdamW` (`flags=0x7`: QKNorm/VRes/Softcap) | `5.7997` | `5.6557` | `285.92` | **`54,023.9 tok/s`** |

`NorMuon` cut validation perplexity by **`2.27x`** vs `AdamW` (`125.69` vs `285.92`). Pilot A (`flags=0x7`) was selected for the main run to complete `6,000` steps (`196.6M` tokens) within the ~60-minute budget (~81 min estimated for Pilot B at `ga=4`).

---

## 4. `Shale-125M` v5 Pretraining (`6,000` steps = `196.6M` tokens) & Replay SFT (`400` steps)

- **Base pretraining:** `B=16, ga=4, S=512` (`32,768` tok/step), `WSD`, `RelaxQAT` (`after=4200, warmup=800`), `NorMuon` (`lr=1e-3 -> 1e-4`), `flags=0x7`.
- **Duration / Throughput:** **`1h 03m 56s`**, average **`51,403.1 tok/s`** (`~185M tok/hr`).
- **Peak RX 7900 XTX telemetry (live monitor `http://localhost:8138`):** `GFX=99–100%`, `MemCtrl=24–27%`, `VRAM=11.6 / 24.0 GB`, `SCLK=2535–2566 MHz`, **`Board Power=345–350 W`** (`355 W` TDP), `Edge=67–68°C`, `Hotspot=89–91°C`, `VRAM Temp=76–80°C`, `Fan=70–86%`.

```mermaid
xychart-beta
    title "Shale-125M v5 Pretraining Validation Loss (organic_valid.txt)"
    x-axis ["500", "1000", "1500", "2000", "2500", "3000", "3500", "4000", "4500", "5000", "5500", "6000"]
    y-axis "Validation Loss" 2.8 --> 3.8
    line [3.6701, 3.4052, 3.2826, 3.1913, 3.1404, 3.1022, 3.0623, 3.0370, 3.0169, 3.1340, 3.0386, 2.9590]
```
*Line: `organic_valid.txt` validation loss across `6,000` steps (`RelaxQAT` ramps `4200 -> 5000`, `WSD` decay `4800 -> 6000`). Final ternary `qat_a=1.00` checkpoint hit **`val_loss=2.9590` (`val_ppl=19.28`)**, lower than FP32 at step 4000 (`3.0370` / `20.84`).*

- **Replay SFT (`400` steps):** `B=16, ga=2, S=512`, `17,558` masked pairs (`sft_v5.txt`), `AdamW` cosine `1.5e-4 -> 1.5e-5`, `--qat` (`qat_a=1.00`), **`2m 2s`** at **`58,568.5 tok/s`**, loss **`3.1411 -> 2.4521`**.

**Exported artifacts (`F:\shale-data\models\`):**
- `shale_125m_v5_base_fp32.sil` (`480.11 MB`), `_q4.sil` (`88.23 MB`), `_t158.sil` (`47.97 MB`)
- `shale_125m_v5_sft_fp32.sil` (`480.11 MB`), `_q4.sil` (`88.23 MB`), `_t158.sil` (`47.97 MB`)

---

## 5. Evaluation, Parity, Throughput & Live Samples

### 5.1 Multi-Domain `--eval` & `--eval-useful`

| Model | Size | **Organic** (`Loss / PPL / BPB`) | **WT-103 Valid** (`Loss / PPL / BPB`) | **WT-103 Test** (`Loss / PPL / BPB`) | `BLiMP` | `Cloze` | `Gen64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shale_125m_v5_base_t158`** (`AVX1`) | `47.97 MB` | **`4.0448 / 57.10 / 1.376`** | **`3.4617 / 31.87 / 1.686`** | **`3.4506 / 31.52 / 1.480`** | `22/24 (91.7%)` | **`23/24 (95.8%)`** | `53/64 (82.8%)` |
| **`shale_125m_v5_sft_t158`** (`AVX1`) | `47.97 MB` | `4.1375 / 62.64 / 1.408` | `3.5330 / 34.23 / 1.721` | `3.5405 / 34.49 / 1.519` | **`23/24 (95.8%)`** | **`23/24 (95.8%)`** | **`55/64 (85.9%)`** |
| **`shale_125m_v5_sft_t158`** (`--fast-int8`) | `47.97 MB` | `4.1374 / 62.64 / 1.408` | `3.5336 / 34.25 / 1.721` | `3.5420 / 34.53 / 1.520` | **`23/24 (95.8%)`** | **`23/24 (95.8%)`** | **`55/64 (85.9%)`** |
| `shale_125m_v5_base_q4` *(no Q4 QAT)* | `88.23 MB` | `6.8747 / 967.48 / 2.339` | `5.8131 / 334.65 / 2.832` | `6.0655 / 430.75 / 2.602` | `15/24` | `15/24` | `42/64` |
| `shale_125m_v5_sft_q4` *(no Q4 QAT)* | `88.23 MB` | `6.9105 / 1002.78 / 2.351` | `5.8160 / 335.62 / 2.833` | `6.0464 / 422.59 / 2.594` | `17/24` | `15/24` | `39/64` |

*(Poor post-training `Q4_0` scores are expected because the weights were trained with `T158` ternary RelaxQAT (`qat_a=1.00`), not `Q4_0` QAT.)*

| `--eval-useful` Variant | `InBPB` | `OodBPB` | `Gap` | `ECE` | `RC (16)` | `Help (16)` | **`RealUse (32)`** | `D2% / D3%` | `Rep4%` | `Noise/12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base_t158`** | **`1.329`** | **`1.419`** | **`+0.090`** | `0.1656` | `12/16` | `10/16` | `22/32 (68.8%)` | `38.4% / 44.1%` | `51.4%` | **`0/12`** |
| **`sft_t158 --chat-fmt`** | `1.355` | `1.450` | `+0.095` | **`0.1512`** | **`13/16`** | **`11/16`** | **`24/32 (75.0%)`** | **`82.6% / 89.4%`** | **`8.9%`** | **`0/12`** |
| `sft_t158 --chat-fmt --rag` | `1.355` | `1.450` | `+0.095` | `0.1512` | `13/16` | `9/16` | `22/32 (68.8%)` | `81.2% / 88.2%` | `9.9%` | `0/12` |

### 5.2 Parity (`--verify`) & Inference Throughput (`--bench`, `sft_t158` `active=23.97 MB/tok`, `FFN_sparsity=70.1%`)

- **`--verify` `sft_t158` (`100% EXACT` on all 9 backends):** `Scalar` `0.000005`, `SSSE3 INT8` `12/12`, `KV-FP16` `12/12` (`0.000572`), `KV-INT8` `12/12` (`0.012192`), `AVX2 (8T)` `0.000003`, `AVX2/VNNI INT8 (8T)` `12/12`, **`RX 7900 XTX` `0.000003`**, **`Intel UHD 770` `0.000004`**.
- **`--verify` `sft_q4` (`100% EXACT` on all 8 backends):** `0.000003–0.000005` (`AVX2/VNNI INT8 12/12`).
- **`--bench` `sft_t158`:** `RX 7900 XTX Burst` **`1,157.81 tok/s`** (`0.86 ms/tok`), `RX 7900 XTX Wave32` `884.72 tok/s`, **`AVX-VNNI INT8 (8P)` `1,155.15 tok/s` (`29.04 GB/s`)**, `SSSE3 INT8 (4T)` `789.05 tok/s`, `Intel UHD 770` `131.95 tok/s`.
- **`--bench` `sft_q4`:** `RX 7900 XTX Burst` **`1,358.26 tok/s`** (`91.49 GB/s`), `AVX-VNNI INT8 (16T)` `659.02 tok/s`, `UHD 770` `227.60 tok/s`.

### 5.3 Live `--generate --chat-fmt` Samples (`rdna3`, `temp=0.7, top-p=0.9, min-p=0.08, rep-pen=1.15, no-repeat-ngram=4`)

- **Photosynthesis** (`982.77 tok/s`, `prefill=996.12 tok/s`): *"Photosynthesis is the process of converting plants into animals into living creatures."*
- **Astronaut icy moon** (`662.76 tok/s`, `prefill=989.75 tok/s`): *"One day, the sun was very bright and the stars were all shining. The crews were busy walking around with their favorite objects. When they got to the bottom of the island, they saw that there was something unstable. The crew was excited to see it, so they sat down on a lake."*
- **Computer processor** (`897.14 tok/s`, `prefill=974.38 tok/s`): *"When it comes to hardware and software, it's important to understand what steps you can take to make your task more efficient by performing those steps on top of that partitions."*
- **Studying tips** (`805.13 tok/s`, `prefill=966.49 tok/s`): *"It is important to be patient in your day and notify others if you need more exercise. If you are not yet feeling fullness, it is always worth it to be on an excitement. This will reduce your stress so that you are there longer for those who do not have exercise."*

---

## 6. Desktop Utilization & Training Monitor (`src/ui/desktop/`)

Built a standalone Win32 web monitor (`build/win/shale_monitor.exe`, `0` warnings, `-static`, zero hard PE imports on `dxgi.dll`, `pdh.dll`, `atiadlxx.dll`, `psapi.dll`, `libc++.dll`, `libunwind.dll`) mirroring the Xbox/Web Task Manager aesthetic:
- **Backend:** `src/ui/desktop/desktop_monitor.cpp` — 1 Hz telemetry thread reading `NtQuerySystemInformation(8)` per-thread CPU (`P-core` vs `E-core`), `DXGI` + `PDH` adapter-wide VRAM/Shared/Disk I/O, AMD **`ADL2`** (`atiadlxx.dll`, RDNA 3 board power sensor ID **`73`**, SCLK/MCLK, Edge/Hotspot/VRAM temps, Fan RPM/%), `shale.exe` process stats, UTF-8 & UTF-16 LE shared log reader, and `F:\shale-data\models\` scanner.
- **Frontend:** `src/ui/desktop/index.html` — zero external CDNs, live `<canvas>` sparklines & 24-thread P/E grid, live Train/Val loss chart, models tab, and syntax-tinted log tail.
- **Wired into:** `scripts/desktop/build_desktop.ps1` (`[5/5]`).
