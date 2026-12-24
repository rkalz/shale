# Phase D: `Shale-300M` v1 (`T158 + FP16 Head`), ORPO Leak Fix & Staged `v7` Human-Curated Corpus (`7.00B` Tok)

> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`24 GB GDDR6`, `gfx1100`, `96 CUs`), Intel Core i7-13700K (`8P+8E` / `24T`), Intel UHD 770 (`Xe-LP`), `F:\shale-data\` (`5 TB` USB3 HDD)  
> **Headline Results**:
> - **New best native Shale perplexity across all 3 held-out splits** — **`Shale-300M-v1-Base` (`88.89 MB` `T158 + FP16 head`, `688.1M` unique tok)** hits **`28.12 PPL / 1.043 BPB`** (`Organic Valid`), **`18.61 / 1.289`** (`WT-103 Valid`), **`20.65 / 1.135`** (`WT-103 Test`), **`24/24` BLiMP**, **`24/24` Cloze**, and **`60/64 (93.8%)` Gen64** — beating `Shale-125M` v6 (`1.18B` tok) with **42% fewer tokens**!
> - **`Shale-300M-v1-SFT` (`S=1024`, `88.89 MB`):** **`33.03 / 1.094`** `Organic`, **`24.84 / 1.204`** `WT-103 Test`, **`28/32 (87.5%)` RealUse** (`15/16` RC, `13/16` Help), **`24/24` BLiMP / Cloze**, `59/64` Gen64.
> - **`Shale-300M-v1-ORPO` (`S=1024`, `88.89 MB`):** **`33.71 / 1.100`** `Organic`, **`25.40 / 1.212`** `WT-103 Test`, **`D3=87.9%`**, **`Rep4=7.4%`** (less than half `125M` v6 ORPO's `17.0%`!), **`Noise=0/12`**, **`59/64` Gen64** (zero SFT regression), running at **`576.42 tok/s`** (`RX 7900 XTX Burst`, `1.73 ms/tok`) & **`235.70 tok/s`** (`AVX-VNNI INT8 8P`).
> - **`vk_wmma_train.cpp` ORPO Leak Fix:** Removed two stray `d_seq_scales` allocations inside the 24-layer loops -> `1-batch ORPO overfit` jumped **`15,061.8 -> 50,945.3 tok/s` (`3.38x`)**.
> - **Staged `v7` Anti-Collapse Human-Curated Corpus (`F:\shale-data\v7\`):** **`25.102 GB`** / **`6,998,753,444` unique tokens** across **9 modular text domains** (`44.63%` prose/everyday/wiki/books vs `55.37%` code/SE/math/OER/papers, including Dec-2026 Wikipedia & Common Pile) + **`shale_32k_v7.silbpe`** (`+71.3%` C++, `+51.9%` Rust, `+48.0%` Python compression).

---

## 1. Architecture Preset & Pretraining Setup (`--size 300m`)

- **Preset (`src/cli/main.c`):** `d_model=1024`, `n_layers=24`, `n_heads=16`, `n_kv_heads=4`, `head_dim=64`, `d_ff=3072` (`306.2M` params at `V=16,384`, `def_lr=2.5e-4f`, `def_seed=30026u`).
- **Disk Footprint (`FP16` tied `lm_head`):**
  - `*_fp32.sil`: `1,292,247,104 B` (`1,232.38 MB`)
  - `*_q4.sil`: `196,747,328 B` (`187.63 MB`)
  - `*_t158.sil`: **`93,208,640 B` (`88.89 MB`)**
- **Microbatch Sweep (`S=512, 49,152 tok/step`, `NorMuon + Block AttnRes`, `flags=0x17`, 10 steps each):**
  - `B=4, ga=24`: `17,811.5 tok/s` (`loss=6.8929`)
  - `B=8, ga=12`: `18,434.3 tok/s` (`loss=6.8928`)
  - **`B=12, ga=8`** *(selected)*: **`18,880.0 tok/s`** (`loss=6.8931`, `18.74 / 23.94 GB` VRAM live)

### Overnight Base Run (`shale_300m_v1_base`)
- **Config:** `pretrain_v6_16k.siltok` (`1.51B` tok), `14,000` steps (`688.1M` unique tok, `2.25 tok/param`), `WSD` `8e-4 -> 8e-5`, `--qat-after 11200 --qat-warmup 1400`, `--opt normuon --qknorm --vres --softcap --attnres --train-backend vk_wmma`.
- **Duration & Throughput:** **`10h 12m 32s`** @ **`18,736.8 tok/s`** final sustained (`0` warnings/errors, async `.silckpt` every 1,000 steps).

```mermaid
xychart-beta
    title "Shale-300M v1 Base In-Training Validation PPL (organic_valid, S=512)"
    x-axis ["1k", "2k", "3k", "4k", "5k", "6k", "7k", "8k", "9k", "10k", "11k", "12k", "13k", "14k"]
    y-axis "Validation PPL (lower=better)" 15 --> 36
    line [33.36, 26.71, 24.14, 22.68, 21.48, 20.59, 19.98, 19.46, 19.06, 18.82, 18.33, 18.10, 19.18, 17.96]
```
*Series: **Line** = held-out `organic_valid.txt` validation perplexity (10 batches) across steps `1,000..14,000`. Note the textbook RelaxQAT dip-and-recovery: `qat_a` ramped `0 -> 1.00` over steps `11,200..12,600`, briefly bumping PPL from `18.10` (`12k`) to `19.18` (`13k`) before recovering past the FP32 plateau to **`17.96`** (`val_loss=2.8882`) at step `14,000`.*

---

## 2. `vk_wmma_train.cpp` ORPO Leak Fix & `S=1024` Post-Training

- **Bug Fix:** Removed two duplicate stray `if (orpo_ok) { ctx.alloc_buf(&d_seq_scales, ...); }` calls that had slipped inside the 24-layer forward and backward loops of `src/backends/vulkan_wmma/vk_wmma_train.cpp` (keeping the single setup allocation and final `free_buf`).
- **Impact:** `--wmma-check` `VK WMMA 1-Batch ORPO Overfit (AttnRes+QAT)` jumped from **`15,061.8 -> 50,945.3 tok/s` (`3.38x`)** (`loss = 4.2283 -> 0.1000`).
- **Post-Training Runs (`B=4, ga=8, S=1024`, `--qat`, `AdamW` cosine, `flags=0x17`, `fp16 lm_head`):**
  - **Stage 1 (`shale_300m_v1_sft`):** `sft_v6_rich.txt` (`29,072` masked pairs), `1,000` steps (`1e-4 -> 1e-5`), **`31m 10s`** @ **`17,739.7 tok/s`**, `loss = 2.6197 -> 1.7383` (low `1.6537` at step `900`).
  - **Stage 2 (`shale_300m_v1_orpo`):** `orpo_v6.txt` (`20,000` preference pairs, `lambda=0.150`), `400` steps (`3e-5 -> 3e-6`), **`12m 56s`** @ **`17,424.6 tok/s`**, `loss = 1.9838 -> 1.8171` (low `1.5595` at step `30`).
- **Boilerplate Refusal Filter:** Added `"may not be meaningful"` / `"I'm here to help"` filtering to `scripts/desktop/prepare_phase_c_v6_post.py` (`sft_v6_rich.txt` reduced from raw refusals down to `6` benign sign-offs; `orpo_v6.txt` matches reside inside `Rejected:` entries).

---

## 3. Evaluation Comparison: `Shale-300M` v1 vs. `Shale-125M` v6

All evaluations run via `--eval ... --fast-int8` and `--eval-useful ... --chat-fmt`:

| Model (`T158 + FP16 head`) | Size | Tokens | **Organic** (`PPL / BPB`) | **WT-103 V** (`PPL / BPB`) | **WT-103 T** (`PPL / BPB`) | `BLiMP` | `Cloze` | `Gen64` | `RC / Help` | **`RealUse`** | `D2 / D3` | **`Rep4`** | `Noise` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `125M-v6-Base` | `46.81 MB` | `1.18B` | `29.29 / 1.056` | `19.36 / 1.306` | `21.83 / 1.156` | **`24/24`** | **`24/24`** | `59/64` | `12/16 / 13/16` | `25/32 (78.1%)` | `40.3% / 48.5%` | `46.2%` | `0/12` |
| `125M-v6-SFT2` (`S=1024`) | `46.81 MB` | `+33M` | `35.78 / 1.119` | `24.26 / 1.405` | `27.15 / 1.237` | **`24/24`** | **`24/24`** | `59/64` | `15/16 / 12/16` | `27/32 (84.4%)` | `68.4% / 77.5%` | `18.6%` | `0/12` |
| `125M-v6-ORPO` (`S=1024`) | `46.81 MB` | `+13M` | `36.90 / 1.128` | `25.57 / 1.429` | `27.94 / 1.248` | **`24/24`** | **`24/24`** | `55/64` | **`16/16 / 13/16`** | **`29/32 (90.6%)`** | `67.5% / 78.7%` | `17.0%` | `0/12` |
| **`300M-v1-Base`** | **`88.89 MB`** | `0.69B` | **`28.12 / 1.043`** | **`18.61 / 1.289`** | **`20.65 / 1.135`** | **`24/24`** | **`24/24`** | **`60/64`** | `14/16 / 12/16` | `26/32 (81.2%)` | `50.5% / 61.7%` | `30.5%` | **`0/12`** |
| **`300M-v1-SFT`** (`S=1024`) | **`88.89 MB`** | `+33M` | `33.03 / 1.094` | `22.33 / 1.369` | `24.84 / 1.204` | **`24/24`** | **`24/24`** | `59/64` | `15/16 / 13/16` | `28/32 (87.5%)` | `62.4% / 74.1%` | `22.7%` | **`0/12`** |
| **`300M-v1-ORPO`** (`S=1024`) | **`88.89 MB`** | `+13M` | `33.71 / 1.100` | `23.18 / 1.385` | `25.40 / 1.212` | **`24/24`** | **`24/24`** | `59/64` | `14/16 / 12/16` | `26/32 (81.2%)` | **`75.3% / 87.9%`** | **`7.4%`** | **`0/12`** |
| `300M-v1-ORPO --rag` | `88.89 MB` | — | — | — | — | — | — | — | `14/16 / 10/16` | `24/32 (75.0%)` | `69.0% / 77.5%` | `19.8%` | **`0/12`** |

*(Generalization gap `--eval-useful`: `base` `InBPB=1.006 OodBPB=1.220 Gap=+0.213 ECE=0.0243`; `sft` `1.055 / 1.295 / +0.240 / 0.0775`; `orpo` `1.059 / 1.307 / +0.247 / 0.0762`.)*

---

## 4. Verification & Hardware Benchmarks (`shale_300m_v1_orpo_t158.sil`, `88.89 MB/tok`)

| Backend | `--bench` Throughput | Latency / BW | `--verify base` (`12` tok) | `--verify orpo` (`12` tok) |
| :--- | :---: | :---: | :---: | :---: |
| **RX 7900 XTX (`D3D12 Burst`)** | **`576.42 tok/s`** | `1.73 ms/tok` (`53.73 GB/s`) | **`100% EXACT`** (`0.000013`) | **`100% EXACT`** (`0.000013`) |
| **RX 7900 XTX (`D3D12 Wave32`)** | **`504.56 tok/s`** | `1.98 ms/tok` (`47.03 GB/s`) | **`100% EXACT`** (`0.000013`) | **`100% EXACT`** (`0.000013`) |
| **AVX-VNNI / `vpshufb` INT8 (`8P`)** | **`235.70 tok/s`** | `4.24 ms/tok` (`21.97 GB/s`) | **`12/12` EXACT** (`0.276156`) | `8/12` (`12.592785`*) |
| **CPU SSSE3 INT8 (`4T HT`)** | `227.47 tok/s` | `4.40 ms/tok` (`21.20 GB/s`) | `9/12` (`6.918739`*) | **`12/12` EXACT** (`0.228167`) |
| **AVX2 FMA3/F16C (`8P`)** | `153.26 tok/s` | `6.53 ms/tok` (`14.29 GB/s`) | **`100% EXACT`** (`0.000010`) | **`100% EXACT`** (`0.000010`) |
| **CPU AVX1 (`4T HT` / `2T`)** | `117.16` / `102.67 tok/s` | `8.54` / `9.74 ms/tok` | **`100% EXACT`** (ref) | **`100% EXACT`** (ref) |
| **CPU AVX1 `KV-FP16` / `KV-INT8`** | — | — | **`12/12` EXACT** (`0.0013` / `0.0316`) | **`12/12` EXACT** (`0.0018` / `0.0391`) |
| **Intel UHD 770 (`D3D12 Wave16`)** | **`55.78 tok/s`** | `17.93 ms/tok` (`5.20 GB/s`) | **`100% EXACT`** (`0.000014`) | **`100% EXACT`** (`0.000013`) |

*(\* At `L=24` layers, one near-tie argmax token flip inside the 12-token greedy rollout diverges downstream INT8 tokens; all FP32/FP16/D3D12 backends remain exact at `0.000010–0.000023`. `FFN_sparsity = 53.8%`.)*

---

## 5. Verbatim Live Chat & Web API Smoke Tests (`rdna3`, `ctx=1024`)

- **`orpo` greedy — `"Who are you?"`** (`42 tok`, **`512.22 tok/s`**, prefill `488.86 tok/s`):  
  `I am not a professional medical professional, but I can certainly help you with your questions. Please provide more details or clarify your questions, and I will do my best to provide accurate and helpful information.`
- **`orpo` sampled (`T=0.6`) — `"Explain photosynthesis in three simple sentences."`** (`49 tok`, **`427.29 tok/s`**):  
  `In plants, the process of photosynthesis involves the breakdown of organic compounds into simpler sugars and water molecules. Photosynthesis occurs when sunlight is absorbed by plants' chloroplasts and converts it into energy for plant growth and development.`
- **`orpo` sampled (`T=0.6`) — `"What causes seasons on Earth?"`** (`50 tok`, **`465.10 tok/s`**):  
  `There are no seasons on Earth. Earth's climate is constantly changing, and the planet is constantly experiencing its own weather patterns. It is important to note that seasonal changes can occur over time, but they cannot be caused by a specific event or phenomenon.`
- **`POST /api/chat` plain (`"Why is the sky blue?"`)**: `ok=True`, `3,140 ms` cold / `402.98 tok/s` gen (`69 tok`, prefill `523.35 tok/s`).
- **`POST /api/chat` RAG (`"What is the capital of France?"`)**: `ok=True`, `959 ms` (`18 tok`, prefill `517.74 tok/s`). *(Retrieved an unrelated Wikipedia chunk from small `rag_wiki.txt`, demonstrating why larger retrieval coverage + `v7` `squad_v2` unanswerable training matter.)*

---

## 6. Key Learnings & Staged `v7` Human-Curated Corpus (`F:\shale-data\v7\`)

1. **Token-starvation dominates at `300M`:** At `688.1M` tokens (`2.25 tok/param`, ~9× below Chinchilla-optimal), validation PPL dropped smoothly from `33.36 -> 17.96` without plateauing, explaining why grammar/diversity (`24/24 BLiMP`, `24/24 Cloze`, `60/64 Gen64`, `Rep4=7.4%`) jumped while factual recall lagged.
2. **Staged `v7` corpus built off-GPU in parallel (`prepare_v7_corpus.py`, `prepare_v7_addon.py`, `train_v7_bpe2.py`):**
   - **`25.102 GB` (`6,728,676` docs) -> `6,998,753,444` unique tokens** (`13,997,506,912 B` `.siltok`, `3.85 B/tok`, **zero unaudited bulk AI dumps**).
   - **9 modular domains (`44.63%` prose/everyday/wiki/books | `55.37%` code/SE/math/OER/papers):** `01_web_edu` (`6.000 GB`), `02_code` (`4.500 GB`: `stackv2_edu_filtered` + `the-stack-smol-xl` 25 langs + `codeparrot-clean`), `09_everyday_howto` (`2.897 GB`: `dclm-baseline-1.0` + `comma/youtube` + `news+foodista` + Simple Wiki + practical SE `diy`/`cooking`), `03_stackexchange` (`2.800 GB`), `04_math_stem` (`2.400 GB`), `05_textbooks_oer` (`2.200 GB`: `libretexts` + `pressbooks` + `doab`), `07_papers` (`2.000 GB`: `cp_arxiv` + `peS2o`), `06_wikipedia_2026` (`1.864 GB`, **Dec 2026** `wikimedia/structured-wikipedia`), `08_books` (`0.441 GB`, Project Gutenberg).
   - **Human SFT packs (`F:\shale-data\v7\sft\`):** `sft_general` (`50,543`), `sft_rc_science` (`27,809`: `18,000` `squad_v2` incl. `5,500` unanswerable + `9,809` `sciq`), `sft_code` (`56,306`), `sft_math` (`7,473` `GSM8K`), `sft_writing` (`13,190`), `sft_v7_balanced` (`61,473`).
   - **Shared 32K `BPE2` tokenizer (`shale_32k_v7.silbpe`, `774.3 KB`):** `100%` byte-for-byte lossless round-trip (`<|endoftext|>=0`), **`+71.3%` C++**, **`+51.9%` Rust**, **`+48.0%` Python**, **`+25.9%` Math**, and **`+12.5%` Prose** vs `shale_16k.silbpe`.
3. **Next phase (`v7` Big Leap):** Tier-1 upgrades (`mmap` `>2B`-token `.siltok` + `--lr-sched decay` for 12–24h stages, `--grad-ckpt`, Rho-1 Selective Token Loss, `t+2` Curriculum MTP) + **Fine-Grained Sparse MoE (`~1.5B–2B` total / `~300M` active)** + **RLVR/GRPO** & expanded **Code / `GSM8K` / `ARC-Easy` / `PIQA` / `HellaSwag`** evals.
