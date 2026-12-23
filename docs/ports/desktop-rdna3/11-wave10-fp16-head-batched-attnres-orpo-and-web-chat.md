# Wave 10: `FP16` Tied `lm_head`, Batched `AttnRes` Prefill, Vulkan `ORPO`, `S=1024` Alignment & Web Chat UI

> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`24 GB GDDR6`, `gfx1100`, `96 CUs`), Intel Core i7-13700K (`8P+8E` / `24T`), Intel UHD 770 (`Xe-LP`), `F:\shale-data\` (`5 TB` USB3 HDD)  
> **Headline Results**:
> - **`SIL_QUANT_FP16` tied `lm_head` (`SIL_FLAG_FP16_HEAD`):** Shrinks `Shale-125M` v6 `t158` from **`70.81 MB` -> `46.81 MB` (`-33.9%`)** with **zero quality loss** (`v6_base`: **`29.29 PPL / 1.056 BPB`**), while boosting `AVX-VNNI INT8` **`+33.0%`** (`398.05 -> 529.51 tok/s`), `SSSE3 INT8` **`+32.7%`**, `AVX2` **`+23.2%`**, and `RX 7900 XTX Burst` **`858.62 -> 892.95 tok/s` (`906.65` on `v6_orpo`)**!
> - **Batched `B=16` `AttnRes`/`VRes` Prefill:** Lifts `160`-token RAG prefill on `rdna3` from **`615.30 -> 792.63 tok/s` (`+28.8%`)** (`0.000001–0.000003` parity vs Scalar across AVX2, RDNA3, and Intel Xe).
> - **Vulkan WMMA `--orpo` + `S=1024` Post-Training:** **`Shale-125M-v6-ORPO` (`46.81 MB`, `ctx=1024`)** hits **`29/32 (90.6%)` RealUse (`16/16` RC — tying `SmolLM2-135M`!)**, **`24/24` BLiMP**, **`24/24` Cloze**, `D3=78.7%`, `Rep4=17.0%`, `Noise=0/12`, and **`100% EXACT`** `--verify` across all backends.
> - **Interactive Web Chat & RAG UI (`http://localhost:8138`):** Live side-by-side chat + RAG panel inside `shale_monitor.exe` returning replies in **`469–922 ms` end-to-end** with zero shell invocation and zero forbidden PE imports.

---

## 1. Wave 10: `SIL_QUANT_FP16` Tied `lm_head` & Batched `AttnRes` Prefill

### Implementation Summary
- **Format (`src/core/silicon_format.{h,c}`):** Added `SIL_QUANT_FP16 = 3`, `SilMatrix::f16`, and **`SIL_FLAG_FP16_HEAD (1u << 6)`**. When `(arch_flags & SIL_FLAG_FP16_HEAD) && tied_embeddings`, `sil_model_save` writes the tied matrix once as `uint16_t` FP16 and `sil_model_load` upcasts `token_emb` on load. Master `*_fp32.sil` files keep full FP32 weights; `main.c` automatically exports `q4` and `t158` with `head_mode = 2` (`fp16 lm_head`) for `vk_wmma` QAT runs, and `--quantize` adds `--fp16-head` / `--fp32-head` / `--quant-head`.
- **Compute Kernels:** Added `SIL_QUANT_FP16` GEMV in `cpu_scalar.c`, `cpu_avx1.c` (`_mm256_cvtph_ps` F16C), `cpu_avx2.c` (`2x`-unrolled F16C+FMA3), and `kernels/rdna3_infer.hlsl` (`gemv_fp16_rdna3`, Wave32 4 rows/WG `uint4` + `f16tof32` / Wave16 1 row/WG; `72 -> 74` DXIL).
- **Batched `B=16` `AttnRes` + `VRes` Prefill:** Enabled `allow_batch = true` in both `d3d12_pc_engine.cpp` and `cpu_avx2.c` (`rope_qk_kv_rdna3` `p12` `v0_off`, `attnres_rdna3` `p6` `B_stride` batched over `SV_GroupID.x`, `par_pool` / `par_p` / `pv0` scratch buffers).

### `FP32` Head vs. `FP16` Head (`Shale-125M` v6)

| Metric | `v6` `T158` Head (old) | `v6` `FP32` Head | **`v6` `FP16` Head (W10)** | Delta vs `FP32` Head |
| :--- | :---: | :---: | :---: | :---: |
| **`t158` Disk Size (`base`/`sft`)** | `73.34 MB` | `70.81 MB` | **`46.81 MB`** (`49,087,552 B`) | **`-24.00 MB` (`-33.9%`)** |
| **`q4` Disk Size (`sft2`/`orpo`)** | `115.72 MB` | `108.97 MB` | **`84.97 MB`** (`89,094,208 B`) | **`-24.00 MB` (`-22.0%`)** |
| **`active` Bytes / tok** | `25.35 MB` | `70.82 MB` | **`46.82 MB`** | `-33.9%` |
| **`v6_base` Organic (`Loss/PPL/BPB`)** | `4.6325 / 102.77 / 1.449` | `3.3772 / 29.29 / 1.056` | **`3.3771 / 29.29 / 1.056`** | `-0.0001` (exact) |
| **`v6_base` WT-103 Valid** | `4.6221 / 101.71 / 2.037` | `2.9633 / 19.36 / 1.306` | **`2.9630 / 19.36 / 1.306`** | `-0.0003` (exact) |
| **`v6_base` WT-103 Test** | `4.5623 / 95.81 / 1.710` | `3.0834 / 21.83 / 1.156` | **`3.0835 / 21.83 / 1.156`** | `+0.0001` (exact) |
| **`v6_sft` Organic (`Loss/PPL/BPB`)** | `4.8918 / 133.20 / 1.530` | `3.5798 / 35.87 / 1.119` | **`3.5804 / 35.89 / 1.120`** | `+0.0006` |
| **`RX 7900 XTX` Burst (`v6_sft`)** | `869.85 tok/s` | `858.62 tok/s` | **`892.95 tok/s`** (`1.12 ms`) | **`+4.0%`** |
| **`RX 7900 XTX` Wave32 (`v6_sft`)** | `706.63 tok/s` | `702.90 tok/s` | **`731.75 tok/s`** (`1.37 ms`) | **`+4.1%`** |
| **`AVX-VNNI INT8` `8P` (`v6_sft`)** | `702.74 tok/s` | `398.05 tok/s` | **`529.51 tok/s`** (`1.89 ms`) | **`+33.0%`** |
| **`SSSE3 INT8` `4T HT` (`v6_sft`)** | `679.79 tok/s` | `372.63 tok/s` | **`494.35 tok/s`** (`2.02 ms`) | **`+32.7%`** |
| **`AVX2 FMA3/F16C` `8P` (`v6_sft`)** | `346.75 tok/s` | `249.43 tok/s` | **`307.28 tok/s`** (`3.25 ms`) | **`+23.2%`** |
| **`Intel UHD 770` Wave16** | `117.92 tok/s` | `112.29 tok/s` | **`116.41 tok/s`** (`8.59 ms`) | **`+3.7%`** |
| **`160`-Tok RAG Prefill (`rdna3`)** | — | `615.30 tok/s` | **`792.63 tok/s`** | **`+28.8%`** |

*(Self-test parity: `FP16-Head` `max_err` `0.000001` AVX1/AVX2, `0.000002` RDNA3, `0.000003` Intel Xe; `Prefill(16+1) AttnRes` `max_err` `0.000001` AVX2/RDNA3, `0.000003` Intel Xe.)*

---

## 2. Vulkan WMMA `--orpo` & `S=1024` Post-Training (`SFT2` -> `ORPO`)

### Trainer Additions
- Added **`OP_SCALE_ROWS_F16`** (`tr_scale_rows_f16.spv`, `46 -> 47` SPIR-V) in `kernels/rdna3_vk_train_ops.comp`.
- Ported exact ORPO odds-ratio loss & per-sequence gradient scaling into `src/backends/vulkan_wmma/vk_wmma_train.cpp` with `orpo_amp = 128.0` so `d_logits16` stays `O(1)` in FP16 before unscaling by `1 / (orpo_amp * (B/2) * ga)`.
- Verified via new `--wmma-check` **12-step 1-batch ORPO overfit** (`AttnRes+QAT`, `B=2, S=16`): `loss = 4.2283 -> 0.2750 -> 0.1000` @ **`15,061.8 tok/s`**.

### Data & Training Runs (`scripts/desktop/prepare_phase_c_v6_post.py`, `F:\shale-data\`)
- Downloaded `HuggingFaceH4/ultrafeedback_binarized` (`train_prefs`, `215.4 MB`).
- **`sft_v6_rich.txt` (`29.40 MB`, `52,000` blocks):** `20,000` UltraFeedback chosen + `32,000` from `sft_v6.txt` (Dolly + SmolTalk + RAG + organic replay) -> **`29,079`** masked `S=1024` pairs.
- **`orpo_v6.txt` (`34.66 MB`, `20,000` pairs):** Highest score-margin (`chosen - rejected >= 0.5`) UltraFeedback pairs fitting `S=1024`.
- **Stage 1 — `shale_125m_v6_sft2` (`S=1024, B=4, ga=8, 1,000 steps`, `AdamW` cosine `1.5e-4 -> 1.5e-5`, `--qat`, `flags=0x17`):**
  - Duration: **`16m 03s`** @ **`34,424.1 tok/s`** (`loss = 2.5530 -> 2.0530`, low `1.7086` at step `800`).
- **Stage 2 — `shale_125m_v6_orpo` (`S=1024, B=4, ga=8, 400 steps`, `--orpo-lambda 0.15`, `AdamW` cosine `5e-5 -> 5e-6`, `--qat`, `flags=0x17`):**
  - Duration: **`7m 12s`** @ **`32,684.4 tok/s`** (`loss = 2.0502 -> 2.0752`, low `1.6362` at step `330`).

### Full Evaluation Comparison (`S=512` `v6_sft` vs `S=1024` `v6_sft2` vs `S=1024` `v6_orpo`)

| Model (`T158`, `46.81 MB` `FP16 head`) | **Organic** (`PPL / BPB`) | **WT-103 V** (`PPL / BPB`) | **WT-103 T** (`PPL / BPB`) | `BLiMP` | `Cloze` | `Gen64` | `RC / Help` | **`RealUse (32)`** | `D2 / D3` | `Rep4` | `Noise` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v6_base` (`16K`, `1.18B` tok) | **`29.29 / 1.056`** | **`19.36 / 1.306`** | **`21.83 / 1.156`** | **`24/24`** | **`24/24`** | `59/64` | `12/16 / 13/16` | `25/32 (78.1%)` | `40.3% / 48.5%` | `46.2%` | `0/12` |
| `v6_sft` (`S=512`, `FP32 head`) | `35.87 / 1.119` | `23.43 / 1.390` | `26.36 / 1.226` | **`24/24`** | **`24/24`** | **`60/64`** | `15/16 / 13/16` | `28/32 (87.5%)` | `64.0% / 72.1%` | `23.2%` | `0/12` |
| `v6_sft2` (`S=1024`, `FP16 head`) | `35.78 / 1.119` | `24.26 / 1.405` | `27.15 / 1.237` | **`24/24`** | **`24/24`** | `59/64` | `15/16 / 12/16` | `27/32 (84.4%)` | **`68.4%`** / `77.5%` | `18.6%` | `0/12` |
| **`v6_orpo` (`S=1024`, `FP16 head`)** | `36.90 / 1.128` | `25.57 / 1.429` | `27.94 / 1.248` | **`24/24`** | **`24/24`** | `55/64` | **`16/16` / `13/16`** | **`29/32 (90.6%)`** | `67.5%` / **`78.7%`** | **`17.0%`** | **`0/12`** |
| `v6_orpo --rag` (`FP16 head`) | — | — | — | — | — | — | **`16/16` / `12/16`** | `28/32 (87.5%)` | `59.0% / 69.2%` | **`16.7%`** | **`0/12`** |

*(Tradeoff note: `ORPO` achieved **perfect `16/16` Reading Comprehension**, **`29/32 (90.6%)` RealUse** (tying `SmolLM2-135M` at `46.81 MB` vs `72.28 MB`!), higher `D3` (`78.7%`), and lower `Rep4` (`17.0%`), with a small alignment tax on `Gen64` (`59 -> 55/64`) and `Organic BPB` (`1.119 -> 1.128`). `v6_orpo_t158` passes `--verify` **`12/12` (`100% EXACT`)** on **every** backend including `AVX2/VNNI INT8`, and reaches **`906.65 tok/s`** `RX 7900 XTX Burst` / **`753.95 tok/s`** `Wave32` / **`542.71 tok/s`** `AVX-VNNI INT8 16T`!)*

```mermaid
xychart-beta
    title "Shale-125M Practical Usefulness Progression (RealUse / 32, %)"
    x-axis ["v5 Base", "v5 SFT", "v6 Base (old)", "v6 SFT (old)", "v6 SFT (FP32)", "v6 SFT2", "v6 ORPO", "SmolLM2-135M"]
    y-axis "RealUse (%)" 60 --> 95
    bar [68.8, 75.0, 78.1, 81.2, 87.5, 84.4, 90.6, 90.6]
```
*Series: **Bar** = `--eval-useful` `RealUse` score (Reading Comprehension 16 + Practical Helpfulness 16).*

---

## 3. Interactive Web Chat & RAG UI (`shale_monitor.exe`)

- Added `POST /api/chat` and `bpes` / `rag_available` discovery in `/api/stats` inside [`src/ui/desktop/desktop_monitor.cpp`](../../../src/ui/desktop/desktop_monitor.cpp).
- Spawns `shale.exe --generate` directly via Win32 `CreateProcessA` with anonymous pipe capture, strict filename/backend/KV whitelisting, Windows MSVCRT argument escaping, and `CRITICAL_SECTION` serialization — **zero shell invocation** and **zero forbidden hard PE imports** (`shale_monitor.exe` imports only `WS2_32.dll`, `KERNEL32.dll`, and UCRT; `shale.exe` imports only `KERNEL32.dll` and UCRT).
- Added side-by-side **Chat & RAG** tab in [`src/ui/desktop/index.html`](../../../src/ui/desktop/index.html) with auto-matched model/tokenizer dropdowns, backend picker (`rdna3`, `avx2_vnni`, `avx2`, `xe`), RAG toggle, temperature/tokens controls, and per-reply `tok/s` + `prefill tok/s` pills.
- **API Smoke Tests (`http://localhost:8138/api/chat`):**
  - `v6_sft_t158_fp16head`: `ok=True`, **`469 ms` total** (`44` tokens @ `627.00 tok/s`, prefill `780.34 tok/s`).
  - `v6_orpo_t158` (`use_rag: false`): `ok=True`, **`734 ms` total** (`160` tokens @ `481.23 tok/s`, prefill `777.97 tok/s`).
  - `v6_orpo_t158` (`use_rag: true`, `162`-tok RAG prefill): `ok=True`, **`922 ms` total** (`prefill 769.65 tok/s`).

---

## 4. Verbatim Live Chat Samples (`v6_orpo_t158.sil`, `rdna3`, `ctx=1024`)

Compare `--temp 0.7 --top-p 0.9 --min-p 0.08 --no-repeat-ngram 4 --seed 42`:

- **Prompt:** *What are three practical tips for studying more effectively?* (`474.05 tok/s`, `160` tok; `v6_sft` previously stopped after 19 tokens):
  > `1. Prioritize tasks and deadlines to ensure that you have the time and energy necessary to complete them.`  
  > `2. Set clear goals and objectives for your study. This helps you identify areas where you need to improve or develop, and can help you stay focused on your studies.`  
  > `3. Use consistent study schedules to keep track of what you need to achieve during the study period.`  
  > `4. Take time to review everything you've covered beforehand. This will allow you to focus more on your notes and understanding of each new chapter.`  
  > `5. Avoid distractions, such as textbook or electronic devices, that can distract you from studying. Instead, focus on other aspects of your life, such as reading, watching TV, or taking a walk.`
- **Prompt:** *Explain in simple terms how a computer processor works.* (`465.72 tok/s`, `160` tok):
  > `A computer processor is a type of machine used for processing information and storing data. It consists of several components, including the processor, memory, storage device, hardware components, software, and other essential elements that provide power to the computer system. The main function of a computer processor is to process information from one place to another by means of logic operations. This includes input/output devices such as input pins, switches, or sensors.`
- **Prompt:** *Write a short story about a curious astronaut exploring an icy moon.* (`512.48 tok/s`, `127` tok):
  > `A curious man in a hat and two pieces of jewelry, he finds himself at the edge of space. He is wearing a new suit with a pendant-like crown and his head tucked under a blanket. The man asks his friends if they can explore the world outside of our planet. His friends are impressed by the strange objects on the surface of the moon, including a small rock that he found near the edge of an ice-capped volcano.`

*(Honest observation for future data curation: UltraFeedback includes occasional boilerplate refusal/clarification prefixes like `"Hello! I'm here to help you with your question. However, I must point out that the question itself may not be meaningful."` — visible on the greedy `temp=0.0` computer-processor prompt — which should be filtered in the next SFT/ORPO pass.)*
