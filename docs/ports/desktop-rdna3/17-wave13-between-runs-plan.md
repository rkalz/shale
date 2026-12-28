# 17 — Wave 13 Between-Runs Engineering Specification (Post-Stage-1 Playbook)

> **Status:** Partial CPU-only preparation **completed while `task-3099` runs** (zero GPU touch); GPU/trainer/kernel items remain queued until `Shale-MoE-1.5B` `v7` Stage 1 (`12,000` steps) completes.  
> **Branch:** `desktop-rdna3` (isolated from `main`)  
> **Citations:** Full verified arXiv table in [`../../REFERENCES.md`](../../REFERENCES.md)

This document consolidates every diagnostic finding, hardware telemetry measurement, benchmark target, paper-backed speedup/quality upgrade, and post-training fix gathered while Stage 1 ran on the RX 7900 XTX so nothing is lost across sessions.

---

## 0. Stage 1 Complete (`step 11,000`, `720.9M` tok) & Verification Status

- **Stage 1 Run (`v7_moe15b_s1`):** Stopped cleanly after server restart at the intact **`step 11,000`** constant-LR plateau checkpoint (`91.7%` of planned `12K` steps, `720.9M` unique tokens seen at `10,041–10,047 tok/s`, zero schedule penalty since `--lr-sched constant`).
  - Exported & quantized: `F:\shale-data\models\shale_moe15b_v7_s1_step11k_t158.sil` (**`350.89 MB`**, `T158 + tied FP16 lm_head`, published as GitHub Pre-release **`v1.2.0-moe1.5b-v7-s1`**).
  - Resumable checkpoint retained: `shale_moe15b_v7_s1.silckpt` (`8,974.7 MB`) + `shale_moe15b_v7_s1_ckpt_fp32.sil` (`5,777.8 MB`).
  - **Verification:** `build_desktop.ps1` (`0` warnings, clean PE imports), `--self-test` ALL CHECKS PASSED, **`--wmma-check` PASS (incl. 10-step GPU `--grpo` check @ `54,824.6 tok/s`)**, and `--verify` **`100% EXACT` across all 8 backends** (Scalar, AVX1/INT8/KV-FP16/KV-INT8, AVX2, AVX-VNNI, RX 7900 XTX `0.000006`, Intel UHD 770 `0.000010`).
  - **Checkpointing decision:** Keep `--ckpt-every 500` (~55 min/save) and add rolling **`--ckpt-keep 5`** snapshots (`_ckpt_fp32_s<step>.sil`) for **WSM** trailing-window checkpoint merging ([`arXiv:2507.17634`](https://arxiv.org/abs/2507.17634)).

---

## 1. Phase 1 — Stage 1 Quality Audit & MoE Expert Inspector (`--inspect-moe`) — **COMPLETED**

### 1.1 Generalist + Balanced Prose Eval Audit vs. `Shale-300M` v1 & External Ladder
Run `scripts/eval/run_generalist_eval.py` (`--suite fast`, RX 7900 XTX `rdna3`, `10m33s`) + `--eval` / `--eval-useful --rag` on `shale_moe15b_v7_s1_step11k_t158.sil` (`shale_32k_v7.silbpe`):

| Model | Params (Active) | Precision | Train Tokens | `ARC-Easy` | `PIQA` | `HellaSwag` | `GSM8K` | `MBPP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-MoE-1.5B-v7-S1` *(ours, raw flat-LR)*** | `1.5B` (`~300M`) | `T158` (`350.9 MB`) | **`0.72B`** | `41.2%` (**`54.4%` raw**) | **`59.6%`** (`58.4%` raw) | `29.2%` (`33.6%` raw) | `0.0%` *(pre-SFT)* | `0.0%` *(pre-SFT)* |
| `Shale-300M-v1-Base` *(ours)* | `306M` | `T158` (`89 MB`) | `0.69B` | `43.6%` (`51.6%` raw) | `57.6%` | `31.2%` (`37.2%` raw) | `0.0%` | `0.0%` |
| `Shale-300M-v1-ORPO` *(ours)* | `306M` | `T158` (`89 MB`) | `0.69B` | **`45.6%`** (`50.8%` raw) | **`58.0%`** | **`33.6%`** (`38.0%` raw) | `0.0%` | `0.0%` |
| GPT-2 Medium *(OpenAI)* | `355M` | `FP32` | `~10B` | `43.8–49.1%` | `62.9–67.6%` | `31.1–33.3%` | `~0%` | — |
| Pythia-410M *(EleutherAI)* | `410M` | `FP16` | `300B` | `51.9%` | `66.7%` | `40.5%` | `~1–2%` | — |
| SmolLM2-135M *(HF)* | `135M` | `BF16` | `2T` | `43.9%` *(avg)* | `68.4%` | `42.1%` | `1.4%` *(5-shot)* | — |
| SmolLM2-360M *(HF)* | `360M` | `BF16` | `4T` | `53.0%` *(avg)* | `71.7%` | `54.5%` | `3.2%` / `7.4%` inst | — |
| Llama-3.2-1B *(Meta, distilled)* | `1.2B` | `BF16` | `9T` | `63.2%` | `74.2%` | `60.8%` | `38.2%` *(4-shot)* | — |
| BitNet b1.58 2B4T *(Microsoft)* | `2.0B` | `1.58-bit` (`400 MB`) | `4T` | `74.8%` | `77.1%` | `68.4%` | `58.4%` *(4-shot)* | — |
| Qwen2.5-1.5B *(Alibaba)* | `1.5B` | `BF16` | `18T` | `76.0%` | `76.1%` | `68.3%` | `56.8%` *(4-shot)* | — |

**Balanced Prose & `USEFUL+RAG` (`shale_moe15b_v7_s1_step11k_t158.sil`):**
- `val_v7_balanced.txt` (`CPU-INT8`): `ValLoss=3.4213` | `PPL=30.61` | `BPB=1.198` | `Top1=37.2%` | `Top5=59.7%` | **`BLiMP=24/24 (100.0%)`** | **`StoryCloze=24/24 (100.0%)`** | **`Gen64=58/64 (90.6%)`**.
- `USEFUL+RAG` (`rag_wiki_2026.txt`): `InBPB=1.141` | **`OodBPB=1.084`** (`Gap=-0.058`, zero overfitting) | `ECE=0.0365` | **`RealUse=27/32 (84.4%)`** (`RC=14/16`, `Help=13/16`, `Noise=0/12`, raw greedy `Rep4=39.5%`).
- `AVX-VNNI INT8` (`8P`, live Web Chat): **`146–150 tok/s`** decode / **`193–215 tok/s`** prefill; `rdna3` `--gen-batch`: **`137–158 tok/s`**.

### 1.2 `--inspect-moe` Expert-Specialization & Knockout Ablation — **COMPLETED (`673.42s`, `21` active cats, `368` experts)**
- **Saved:** `F:\shale-data\evals\results\shale_moe15b_v7_s1_11k_moe.json` (live on `http://localhost:8138` **MoE Map** tab via `GET /api/moe`).
- **21-Subdomain PPL Spread:** Code **`3.33–7.11`** (`code_sql_shell 3.33`, `code_c_cpp 3.91`, `code_systems_zig_go 5.16`, `code_rust 5.17`, `code_gpu_shaders 7.05`, `code_python 7.11`, `code_js_ts 12.56`), Papers/STEM/Math **`12.30–18.34`** (`papers_cs_ml 12.30`, `oer_physics_chem 15.01`, `math_proofs_latex 15.30`, `chat_instruct_qa 16.02`, `oer_bio_med 16.35`, `papers_nat_sci 16.48`, `wiki2026_history_geo 16.59`, `math_word_arithmetic 18.34`, `se_sysadmin_unix 18.63`), Web/SE **`23.58–33.00`** (`se_programming_qa 23.58`, `web_edu_humanities 23.63`, `web_edu_science 25.67`, `wiki2026_tech_modern 33.00`), **`everyday_diy_cooking 56.17`** (weakest — noisy web/DIY shard!).
- **Routing & Roles (`368` experts):** Balanced across depth (`L1: 3.56..9.68%`, `L12: 4.57..8.23%`, `L22: 4.46..7.98%`, entropy `2.04–2.42`). Roles: **`160` generalists**, **`38` emerging specialists** (`33–39%` single-domain share), **`170` weak/low-impact** (`L1 E10`: `load=4.4%, ramp=0.00` — classic bias-pushed filler!). **`0` redundant co-firing pairs** (`overlap >= 0.60`). `ReLU²` active neuron density: **`45–55%`**.
- **Top Critical Experts (Knockout `ΔLoss`):** `L12 E1` (`+0.0187`, math/punctuation), `L17 E9` (`+0.0182`, history/geo), `L21 E13` (`+0.0174`, SQL/shell), `L20 E12` (`+0.0134`, Rust), `L14 E7` (`+0.0133`, nat sci).
- **Stage 2 Decisions from Inspection:**
  - Lower **`--moe-bias-lr 0.005 → 0.001`** to let specialists sharpen and stop forcing filler activations like `L1 E10`.
  - **Skip `--clone-split-moe`** (zero overloaded bottlenecks and zero `>=0.60` redundant pairs).
  - Fix **`everyday_diy_cooking`** & online `OP_RHO_MASK` noise bias (below).
  - **8 Dead Early "Zombie" Experts (`act < 4%, ramp < 0.35`, all `L1–L6`):** `L1 E10` (`0.1%, 0.003`), `L5 E01` (`0.3%, 0.011`), `L6 E15` (`0.4%, 0.087`), `L6 E00` (`0.8%, 0.109`), `L5 E14` (`1.7%, 0.153`), `L4 E06` (`2.1%, 0.330`), `L6 E10` (`2.6%, 0.311`), `L5 E06` (`3.7%, 0.293`) — plus borderline `L1 E09` (`6.9%, 0.249`). Surgically re-seed those 8 via **`--reseed-moe`** directly in `shale_moe15b_v7_s1.silckpt` (reset weights + router bias to `0` + NorMuon momentum `m`/`v_row` + AdamW `w_gate` momentum, matching median active `w_gate` row L2 norm) before Stage 2.
  - **Do NOT prune active negative-KO experts yet** (`L11 E03` `ko=-0.0138`, `L21 E05`, `L15 E02`, `L11 E08`, `L9 E05`): they have `48–55%` activations and positive home-domain knockouts — re-audit after Stage 3 cooldown (`gamma=0`) + WSM/WSD-SWA.
  - **21-Category BPB Rebalancing Dial (Stage 2 & Stage 3):** Upweight `code_js_ts` (`1.474` BPB / `12.6` PPL), `everyday_diy_cooking` (`1.382` / `56.2`), `papers_nat_sci` (`1.236`), `se_sysadmin_unix` (`1.200`), `wiki2026_tech_modern` (`1.185` / `33.0`), `web_edu_science` (`1.143` / `25.7`), `math_word_arithmetic` (`1.108`), `math_proofs_latex` (`1.086`); trim thriving `code_sql_shell` (`0.567`), `code_c_cpp` (`0.575`), `code_systems_zig_go` (`0.712`), `code_python` (`0.752`), `code_rust` (`0.805`).
  - **Multi-Wave Roadmap (`Wave 13 → 14 → 15+`):** Wave 13 (now): GPU throughput + `Shale-MoE-1.5B` Stage 2/3 annealing (`3B–6B` tok) + `SFT v2 → RFT/STaR → ORPO v7 → Dr. GRPO/DAPO` + 5-pack RAG. Wave 14: test-time `<think>` RLVR + sandboxed Python REPL tool use + Tier-2 evals (`ARC-Challenge`, `MMLU`, `IFEval`, `HumanEval+/MBPP+`, `MATH-500`, `NIAH-2048`). Wave 15+: warm-grow the trained `24L` checkpoint (`16 → 32` experts `~3B` MoE keeping `~300M` active for fast CPU decode, or `24L → 30/32L` `G_stack` depth growth, or WSD specialist branches with prose experts `L1 E12, L3 E06, L17 E09, L20 E09` frozen).

Probe short fixed passages from all **9 modular `v7` domain shards** (`01_web_edu`, `02_code`, `03_stackexchange`, `04_math_stem`, `05_textbooks_oer`, `06_wikipedia_2026`, `07_papers`, `08_books`, `09_everyday_howto`) and compute:
1. **`23 × 16 × 9` routing frequency heatmap** (Layers `1..23`, Experts `0..15`, Domains `1..9`) — rendered as a live/static `23 × 16` heatmap tab in `http://localhost:8138`.
2. **Router score entropy** and **top activating tokens/snippets** per expert (distinguishing syntax/whitespace specialists in Layers `1–5` from topic specialists in Layers `8–22`).
3. **Per-domain baseline loss / BPB** across all 9 domains.
4. **Single-expert knockout (`ΔLoss`) ablation:** Zero out Expert `e` in Layer `l` on the probe pack and measure `ΔLoss` per domain:
   - *Strong specialist:* Sharp `ΔLoss` spike on 1–2 domains, `~0.00` elsewhere.
   - *Overloaded bottleneck:* High `ΔLoss` across multiple core domains (e.g., Python + math sharing 1 expert) and frequent `C_cap` pressure.
   - *Weak / dead / redundant slot:* `ΔLoss ≈ 0` on all domains.
5. **Co-activation redundancy check:** Pairwise overlap matrix flagging expert pairs that co-fire on **`>80%`** of the same tokens.

**Decision Rules for Stage 2:**
- If `02_code` / `04_math_stem` concentrate into 1–2 overloaded experts while prose holds 10+, tilt Stage 2's modular shard mix toward code/math/science.
- If strong specialists look blurred by forced `6.25%` balancing, lower `--moe-bias-lr` from `0.005 → 0.001` in Stage 2 (already auto-frozen on `--lr-sched decay` in Stage 3).
- If an overloaded expert sits beside a redundant `ΔLoss ≈ 0` slot, optionally clone-and-split its weights (`+` tiny noise) and split its router row.

**July–November 2026 Research Upgrades to `--inspect-moe` & Expert Editing:**
1. **`RAMP` Output-Magnitude Profiling ([`arXiv:2611.13975`](https://arxiv.org/abs/2611.13975), Nov 2026):** Alongside raw routing frequency, measure **`w_e · ‖Expert_e(x)‖₂`** (and per-expert `ReLU²` active neuron density) in a single forward pass so bias-pushed low-norm filler activations aren't mistaken for genuine specialization.
2. **Fine-Grained Sub-Domain Probes (~20–24 Categories, [`arXiv:2611.08089`](https://arxiv.org/abs/2611.08089), Nov 2026):** Sub-divide broad shards — e.g. `02_code` → Python, C/C++, Rust, JS/TS, SQL/JSON; `04_math_stem` → arithmetic, algebra/LaTeX proofs, physics/chemistry — so fine-grained operator specialization isn't washed out by coarse 9-shard averages.
3. **2nd-Order Cooperative Pair & Cross-Layer Checks (`HOPE` [`arXiv:2609.18916`](https://arxiv.org/abs/2609.18916), `PEEP` [`arXiv:2610.41236`](https://arxiv.org/abs/2610.41236), `MAESTRO` [`arXiv:2607.08601`](https://arxiv.org/abs/2607.08601)):** Because `top_k=2` pairs cooperate (masking redundancy under 1st-order single-expert knockout), also compute the `16 × 16` top-2 co-activation matrix, output cosine/projection similarity (`PEEP`), and `Layer l → Layer l+1` Markov transitions (`MAESTRO`).
4. **Prune or Clone-and-Split — NEVER Weight-Merge Experts ([`arXiv:2611.12240`](https://arxiv.org/abs/2611.12240), Nov 2026):** Do **not** weight-average `(W_a + W_b) / 2` between experts — empirical production benchmarks show merging breaks structured code/JSON formatting (and would blur `1.58-bit` ternary trits); use clone-and-split for continued training or clean pruning for compact exports.
5. **Shared-Expert Global Anchor ([`arXiv:2609.02293`](https://arxiv.org/abs/2609.02293), Sep 2026):** Keep the shared expert anchored on general/abstention SFT during future specialist branching so global behavior stays intact even under routed-expert edits.

---

## 2. Phase 2 — Wave 13 Training Speed & VRAM Upgrades (Target `10.0k → 12.5k–13.5k tok/s`)

**Why MemCtrl% is `30–41%`:** At `4,096` tokens/microbatch, `128×128` WMMA + FlashAttention-2 keep tiles resident in the `96 MB` Infinity Cache + LDS + registers, pinning **GFX at `100%` and power at `347W / 355W`**. Higher throughput requires **cutting wasted FLOPs and GDDR6 spills**, not chasing raw DRAM bandwidth.

**Wave 12b GPU step profile baseline (`moe1.5b`, `ga=16, pe=3`, `est_step = 6,247.06 ms`):**
`zero_ste 12.03 ms` | `cast_act 1.05 ms` | `wmma_fwd 38.05 ms` | `wmma_bwd_dw 69.98 ms` | `wmma_bwd_dx 61.09 ms` | `attn_fwd 49.81 ms` | `attn_bwd 34.27 ms` | **`rms 51.59 ms`** | **`misc_ops 36.44 ms`** | **`opt 577.88 ms`**.

| ID | Upgrade | Target Files | Mechanism & Expected Gain |
| :--- | :--- | :--- | :--- |
| **2A** | **`SonicMoE` Tile-Aware `128`-Tile Rounding** ([`arXiv:2512.14080`](https://arxiv.org/abs/2512.14080)) | `vk_wmma_train.cpp`, `kernels/rdna3_wmma.comp` | Current `C_cap=640` launches `5` WMMA `128`-tiles/expert even though balanced avg load is `512` (`4` tiles) — **20% zero-padded expert WMMA math**. Snap cap to `--moe-cap-factor 1.15` / `4` tiles (`512`) or dynamic per-expert `128`-tile rounding (`+10–15%`). |
| **2B** | **Chunked / Cut Cross-Entropy (`CCE`)** ([`arXiv:2411.09009`](https://arxiv.org/abs/2411.09009)) | `vk_wmma_train.cpp` | Full `[4096, 32768]` FP32 `logits` (`536 MB`) + FP16 `dlogits` (`268 MB`) = **`804 MB`**, spilling past the `96 MB` Infinity Cache on both `t+1` and `t+2` MTP heads. Loop LM head + `OP_CE` in **`1024`-token micro-chunks** (`64 MB` FP16 fits 100% in Infinity Cache) and **free `~600 MB` VRAM**. |
| **2C** | **Selective Activation Checkpointing (SAC) + BF16/FP16 `AttnRes` & MoE Scatter** | `vk_wmma_train.cpp`, `kernels/rdna3_vk_train_ops.comp` | Store `AttnRes` `ar_pool`/`d_ar_pool` and MoE scatter intermediates in BF16/FP16 (cutting `rms` + `misc_ops` GDDR6 traffic nearly in half). Spend the **`~2.1 GB` combined VRAM headroom** (`1.5 GB` free + `0.6 GB` from 2B) to cache FlashAttention outputs (`16 MB`/layer FP16 vs `50 ms` recompute) or skip checkpointing on half the layers (`+12–18%`). |
| **2D** | **`Turbo-Muon` Pre-Conditioning** ([`arXiv:2512.04632`](https://arxiv.org/abs/2512.04632)) | `vk_wmma_train.cpp`, `kernels/rdna3_vk_train_ops.comp` | Pre-condition initial Newton-Schulz scale so `3`-step updates (`578 ms` `opt`) match `5`-step Polar Express (`847 ms` `opt`) accuracy even during Stage 3 cooldown (`-25%` optimizer time vs `pe=5`). |

---

## 3. Phase 3 — Pretraining & Cooldown Model-Quality Upgrades

1. **3A. Balanced 9-Domain Validation Pack (`F:\shale-data\v7\val_v7_balanced.txt`) — COMPLETED (CPU-only):**
   - Built via `scripts/desktop/prepare_v7_post_and_eval_packs.py`: **`194` docs, `505.6 KB`**, proportionally sampled from the tails of all 9 modular `v7` domain shards (fixes Stage 1's ~`0.85`-nat DIY-prose eval skew).
   - Pass `--eval-corpus F:\shale-data\v7\val_v7_balanced.txt` in Stages 2 & 3.
2. **3B. Intra-Sequence `<|endoftext|>` Document-Boundary Masking (`doc_id`):**
   - **Files:** `vk_wmma_train.cpp`, `kernels/rdna3_vk_flashattn_wmma.comp` (`fwd`, `dq`, `dkv`).
   - Currently `opts.eot_id` masking is only in the OpenCL trainer, not Vulkan FlashAttention. At `S=1024/2048`, packed windows span `2–4` unrelated documents. Pass `doc_id` per token so `doc_id[q] == doc_id[k]` is enforced and skip mismatched `64×40` KV tiles outright (prevents cross-topic bleed at zero/negative latency cost).
3. **3C. Muon Layer-1 Router Input Centering / Normalization ([`arXiv:2610.37914`](https://arxiv.org/abs/2610.37914)):**
   - **File:** `kernels/rdna3_vk_train_ops.comp` (`OP_MOE_GATE_FWD`).
   - Addresses Stage 1's early `0.1..39.9%` spike (Muon drives router inputs at Layer 1 toward a shared mean direction). Subtract batch mean / RMS-normalize router inputs independently before `x · W_gate`.
4. **3D. Stage 2 Plateau → WSM Merge → Stage 3 Annealing & Cooldown Curriculum:**
   - **Stage 2 (Plateau):** Resume step-`11,000` weights with `--lr-sched constant`, `--moe-bias-lr 0.001`, `--rho-keep 0.85 --rho-drop-top 0.05` (band-pass `OP_RHO_MASK` fixing online noise bias), `--ckpt-every 500 --ckpt-keep 5`, on the next fresh `1B` slice (`--data-offset 1000000000 --data-len 1000000000 --eval-corpus F:\shale-data\v7\val_v7_balanced.txt`).
   - **WSM / WSD-SWA (`--avg-sil`, [`arXiv:2507.17634`](https://arxiv.org/abs/2507.17634), [`arXiv:2410.05192`](https://arxiv.org/abs/2410.05192)):** Average the last 3–5 trailing `_ckpt_fp32_s<step>.sil` checkpoints for free "synthetic decay" right after Stage 2 (and before final `T158` quantization after Stage 3) to drop iterates off the river-valley walls and smooth `1.58-bit` STE trit-flipping noise.
   - **Stage 3 (Mid-Training Annealing & Cooldown, [`arXiv:2501.00656`](https://arxiv.org/abs/2501.00656), [`arXiv:2502.02737`](https://arxiv.org/abs/2502.02737), [`arXiv:2506.05209`](https://arxiv.org/abs/2506.05209)):**
     - **Data-Mix Annealing:** Shift away from noisy web/DIY shards onto highest-density `v7` shards (`05_textbooks_oer`, `06_wikipedia_2026`, `04_math_stem`, clean `02_code`, high-score `01_web_edu`) + **`5–10%` `sft_v7_balanced_v2.txt`**.
     - Implement **`1 - sqrt(t / T)` decay** (`--lr-sched sqrt_decay`, [`arXiv:2405.18392`](https://arxiv.org/abs/2405.18392)), **`--seq-len 2048 --batch 2 --grad-accum 16`**, **`--rope-theta 50000`**, taper **`--mtp-weight 0.30 → 0.15`**, relax **`--rho-keep 0.85 → 1.0`**, switch to **`--moe-pe-steps 5`** (or `Turbo-Muon`), and keep router biases frozen.
5. **3E. New High-ROI Human Data Expansion (Anti-Collapse Compliant):**
   - **Python RLVR (`169 → 5,000+` unit-tested problems):** `codeparrot/apps` (introductory + interview), `BAAI/TACO`, `deepmind/code_contests` (`open-thoughts/CodeContests`).
   - **Math & STEM:** `EleutherAI/hendrycks_math` (train `7,500`), `HuggingFaceTB/finemath` (`finemath-4plus`, `infiwebmath-4plus`), `MegaMath` (`web-pro` + `code` non-synthetic only).
   - **Commonsense / Procedural / Science:** Untapped `common-pile/comma_v0.1_training_dataset` subsets (`wikibooks`, `wikiversity`, `pubmed`, `peps`, `ubuntu_irc`), `Essential-Web v1.0` (procedural/tutorial/narrative taxonomy filter), `allenai/openbookqa` (train), `allenai/ai2_arc` (`ARC-Challenge` train only — keep `PIQA`/`HellaSwag` pure OOD).
6. **3F. Eval Velocity, Few-Shot Base Tracking & UI Polish:**
   - **Chat Fmt Toggle (`src/ui/desktop/index.html`) — COMPLETED:** Auto-OFF for `_base`/`_s1`/`_s2`/`_s3`, auto-ON for `_sft`/`_orpo`/`_grpo`.
   - **Few-Shot Base Evals (`scripts/eval/run_generalist_eval.py`):** Add `--few-shot` (`4-shot GSM8K`, `3-shot MBPP`) + base stop strings (`\nQuestion:`, `\n# Task:`).
   - **`~3×` Faster Evals:** Shared-prompt KV prefix rewind in `--score-mc` + `rdna3_burst` path for greedy `temp=0` `--gen-batch`.
   - **Verifier-Filtered RFT / STaR (`scripts/rlvr/`):** Before ORPO/GRPO, sample `16` rollouts/prompt on `gsm8k_train` + expanded Python RLVR pool, keep only deterministically passing outputs, run ~200-step SFT warm-up.
   - **Implemented Post-Training Speedups (Wave 13b):**
     - Shared-prefix KV rewind + `first_logits` cache across `n_samples` in `eval_gen_batch_tsv` (`src/eval/eval.c` — prefills each prompt once instead of `G` times for `RFT/STaR` & `Dr. GRPO`).
     - Native Windows `.exe` `rdna3_burst` support across `run_generalist_eval.py`, `run_tier2_eval.py`, `run_honesty_probe.py`, `run_rft_star.py`, and `run_rlvr_grpo.py`.
     - Wider Python verifier pool (`max_workers=4 → 8`) + `--seq-len 512` default for unpacked `ORPO`/`GRPO`.
   - **Queued Wave 14 Post-Training Speedups:**
     - **Batched `n_samples=8` decode + GPU-side stochastic sampling (`temp`/`top-p`/`min-p`) inside `rdna3_burst`** (`~110 → ~500–800+ tok/s` for RLVR rollouts).
     - **`doc_id`-masked sequence packing for `ORPO` & `GRPO`** (with per-segment loss/advantage scales so long-context preference/RLVR runs at `~95%` fill).
     - **`KVBits` shared cross-layer `int4` KV cache ([`arXiv:2612.40502`](https://arxiv.org/abs/2612.40502), Dec 2026):** Target `~1–2 KB/tok` via cyclic sector sharding + direct `int4` code-space attention (decoder folded into `Q`) + offline self-distilled KL healing with frozen base weights — keeping a full `32K` context inside the RX 7900 XTX `96 MB` Infinity Cache and pairing with AVX-VNNI/RDNA3 batched RLVR and Wave 15+ VLM/video.
     - **`RiRoPE` native position reindexing for sparse attention ([`arXiv:2611.37952`](https://arxiv.org/abs/2611.37952), Nov 2026):** Assign selected keys consecutive positions `[0, B-1]` natively in training & inference with fused rotation-reuse kernels — unlocking `4×–8×` zero-shot `16K–128K+` extrapolation when paired with `KVBits` (Wave 15+).
     - **Persistent `.silkv` prefix snapshots & `HorizonKV` (`ashhart/HKV`, MIT) verdict:** Skip NVMe KV tiering and `Certified-QBox` (0% pruning on 128-D normalized keys, streaming eviction collapses recall without slower layerwise prefill, and `KVBits` already keeps `32K` in `~64 MB` Infinity Cache / `128K` in `~256 MB` VRAM on RX 7900 XTX). Queue lightweight **`.silkv` persistent KV prefix snapshots** next to `.silrag` for instant reuse of pinned system/codebase prompts, and bookmark **layer-staggered async double-buffering** (`p99` `82.96 → 15.60 ms`) only if Shale ever offloads `128K–1M` KV to Host RAM in Wave 15+.

---

## 4. Phase 4 — Post-Training (`SFT` → `ORPO` → `RLVR / GRPO`) Upgrades

1. **4A. Upgrade `F:\shale-data\v7\sft\sft_code.txt` to Executable Code Synthesis — COMPLETED (CPU-only):**
   - Staged `F:\shale-data\v7\sft\sft_code_v7_exec.txt` (**`16,056` pairs**): `676` disjoint `mbpp_train` 4× phrased anchors (**`1` upstream `mbpp_test` prompt overlap caught & skipped!**), `311` `no_robots` coding pairs, **`6,631` AST-verified Python docstring→function pairs**, `2,438` multi-language (`C/C++/Rust/JS/Go/SQL`) doc→code pairs, and `6,000` code-block-verified technical Q&A pairs.
2. **4B. Clean `<<...>>` Calculator Tags & Expand `F:\shale-data\v7\sft\sft_math.txt` — COMPLETED (CPU-only):**
   - Staged `F:\shale-data\v7\sft\sft_math_v7_clean.txt` (**`19,473` pairs**, **`0` `<<...>>` calculator tags remaining**, `0` `gsm8k_test` overlaps): `7,473` cleaned `GSM8K` + **`8,000` `deepmind/aqua_rat` human rationales** + `4,000` cleaned StackExchange math pairs.
   - Staged combined **`F:\shale-data\v7\sft\sft_v7_balanced_v2.txt` (`43,987` pairs, `21.04 MB`)** with zero internal `\n\n` breaks.
3. **4C. Generalist + Verifiable `F:\shale-data\v7\orpo_v7.txt` ([`arXiv:2403.07691`](https://arxiv.org/abs/2403.07691)) — COMPLETED (CPU-only):**
   - Staged **`19,969` pairs**: `13,500` top-margin `UltraFeedback` prose pairs + `3,500` verifier-checked `GSM8K` math pairs + `1,969` executable Python code pairs + `1,000` `SQuAD-v2` unanswerable Reading Comprehension abstention pairs.
4. **4D. `Dr. GRPO` ([`arXiv:2503.20783`](https://arxiv.org/abs/2503.20783)) + `DAPO` ([`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476)) — `DAPO` COMPLETED, `Dr. GRPO` Pending GPU:**
   - **Completed (CPU-only):** `scripts/rlvr/run_rlvr_grpo.py` now includes **`DAPO` dynamic prompt top-up** (`--target-groups`, `--max-topup-rounds`, `--dry-run-zero-var-frac`); verified via `test_verifiers.py` (**`5/5` PASS**) and `--dry-run` (`wave=0 kept=4/8 -> wave=1 kept=2/4 -> 6/6`).
   - **Pending Stage 1 completion:** `vk_wmma_train.cpp` (`--grpo` mode): replace per-rollout length denominator `adv[b] / valid_toks[b]` with **`Dr. GRPO` constant length denominator** (`adv[b] / max_tokens`).
5. **4E. Multi-Source BM25 RAG Upgrade (`src/runtime/rag.{h,c}`, `src/cli/main.c`, `shale_monitor.exe`) — COMPLETED (CPU-only):**
   - Fixed `sil_rag_load_buffer` legacy single-`\n` auto-fallback (restores `F:\shale-data\rag_wiki.txt` from **`1` → `7,310` docs**), added `<|endoftext|>` delimiter support, comma-separated multi-file loading, `top_k` cap `4 → 8`, and dynamic `rdoc` buffers.
   - Staged **`5` modular human-curated packs (`27,000` passages, `10.59 MB`, legacy `rag_wiki.txt` preserved):** `rag_wiki_2026.txt` (`11,221` / `3.81 MB`), `rag_code_se.txt` (`7,383` / `3.34 MB`), `rag_stem_oer.txt` (`3,411` / `1.45 MB`), `rag_howto.txt` (`4,936` / `1.97 MB`), `rag_shale_docs.txt` (`49` / `0.02 MB`).
   - Added RAG Pack selector (`All v7 Packs (Multi)` + per-pack) + `k` input in `http://localhost:8138` Chat UI (manifest: `F:\shale-data\v7\wave13_data_manifest.json`).

---

## Standing Policy: Weights vs. RAG (350 MB T158 Scale)

**Core Rule:** Train *skills, reasoning, and mental models* into the weights. Put *exact facts, long-tail trivia, fresh info, and personal/niche lookups* into offline BM25 RAG packs.

### What Belongs in the Weights (RAG Cannot Replace This)
- **Fluency & natural register:** everyday prose, clear explanations, dialogue, tone, formatting.
- **Reasoning & problem solving:** multi-step math, debugging logic, causal commonsense (`PIQA` / `HellaSwag`), instruction decomposition.
- **Core coding & language idioms:** Python, C, Rust, JS, SQL, and assembly control flow, algorithms, data structures, clean patterns.
- **Conceptual scaffolding:** broad mental models of science, history, computing, and daily life so retrieved passages make sense in context.
- **RAG-reading & abstention behavior:** synthesizing retrieved snippets, quoting accurately, ignoring noisy hits, and abstaining (*"not in the provided context"*) when retrieval misses (via `SQuAD v2` SFT/ORPO).

### What Belongs in RAG (Wastes Weights to Memorize)
- **Exact identifiers, flags & lookup tables:** CLI flags (`git`, `tar`, `ffmpeg`), API signatures, man pages, HTTP/error codes, CWE/CVE/MITRE IDs, hardware register/MMIO addresses, unit conversions.
- **Long-tail facts & encyclopedic detail:** obscure Wikipedia entries, specific recipes, travel details, historical dates, exact physical constants.
- **Time-varying information:** recent news, library releases, new vulnerabilities, updated docs (seconds to update a text pack vs. a 24-hour GPU run).
- **Private, local, or niche material:** personal Markdown notes, dotfiles, active codebases, appliance/car/motherboard manuals (`rag_local_custom.txt` via `scripts/desktop/index_local_rag.py`).
- **High-precision verbatim specs:** license text, config templates, exact pinouts/specs where "95% right" is broken.

### Overlap Rule — Train the Principles, RAG the Catalog
| Domain | Train Into Weights | Put Into RAG |
|---|---|---|
| **Coding** | Algorithms, idioms, debugging, syntax | Full man pages, stdlib flags, repo source files |
| **Science & STEM** | How physics/math/bio concepts work & interact | Constants, periodic table data, formula sheets, papers |
| **Everyday / DIY** | Practical reasoning & troubleshooting flow | Specific recipes, measurements, appliance manuals |
| **Systems / RE / Sec** | Assembly semantics, bug classes, binary reasoning | MITRE ATT&CK, CWE/CVE lists, console memory maps |
| **Foreign Languages** | Grammar, idiomatic phrasing, cross-lingual alignment, translation reasoning | Wiktionary bilingual dictionaries, Wikivoyage phrasebooks, verb conjugation/grammar tables |
| **Speech / ASR** | Acoustics, phonemes, accents, noise robustness, punctuation, voice-to-chat reasoning | Domain jargon/hotwords, codebase symbols, personal names, `.silrag` context biasing |
| **Vision & Video (VLM)** | Visual perception, OCR, diagram/chart reading, spatial & temporal reasoning | Part/spec lookup, appliance/hardware manuals, encyclopedic facts queried from visual descriptions/OCR via `.silrag` |

### 3-Question Decision Test
1. **Does this teach *how* to think/write or *what* a specific fact is?** → How = weights; What = RAG.
2. **Will it be stale in 6–12 months or change per user?** → RAG.
3. **If the model is off by one digit/flag/address, does it break?** → RAG.

At Shale's 1.5B T158 scale (~350 MB), offloading memorization to fast BM25 RAG frees the 16 routed experts per layer to become stronger general reasoners and readers.

---

## Stage 2 Learnings & Pre-Stage-3 Checklist

*(Captured mid-Stage 2 at `step 14,500–16,800/26,000` on branch `wave13-phase2-3`; verified by the CPU-only WSM-5 vs. single-`14.5k` audit and the 6-point pre-flight `.siltok` fix.)*

### Observed Mid-Run Findings
- **WSM-5 checkpoint averaging (`arXiv:2507.17634`) hides valley-bouncing noise:** Single `s014500` looked worse than Stage 1 (`1.0370 BPB`, `ARC-Easy 36.40%` norm), while averaging `s012500..s014500` improved **21/21 domains** (`1.0047 BPB`, `-0.015` to `-0.058` per domain) and jumped `ARC-Easy` **`+6.40 pp` norm** (`42.80%`, gap shrunk `+15.6 → +11.2 pp`).
- **BPB rebalancing worked, with slight trimmed-code drift:** Starved domains dropped strongly (`code_js_ts` `-0.373`, `code_gpu_shaders` `-0.237`, `web_edu_science` `-0.212`, `papers_cs_ml` `-0.144`, `wiki2026_tech_modern` `-0.144`, `math_word_arithmetic` `-0.115`, `everyday_diy_cooking` `-0.103`), while trimmed code drifted up (`code_sql_shell` `+0.472`, `code_systems_zig_go` `+0.196`, `code_rust` `+0.159`, `se_programming_qa` `+0.108`). *(Caveat: Stage 1 probe sampled `509` tok/domain vs `1,018` tok/domain in Stage 2.)*
- **Re-seeded early experts revived:** All 8 (`L1:10, L4:6, L5:1/6/14, L6:0/10/15`) climbed from `0.1–3.7%` to `3.9–10.9%` activity (`8 → 1` dead at `act<4%, ramp<0.35`, with `L6:E10` on the `3.9%` edge), though amplitude (`ramp`) was still maturing (`0.01–0.09` at step `14.5k`).
- **`.siltok` single-byte ID bug caught & fixed (`bb909e8`):** Raw HF `tokenizer.json` IDs had `23.15%`–`24.38%` permuted single-byte tokens (`1..256`) vs `shale_32k_v7.silbpe`; permanently fixed via `build_hf_to_silbpe_lut()` and verified (`val_loss` recovered `3.8365 → 2.7013`).

### End-of-Stage-2 (`26k WSM-5`) Findings & Locked-In Tweaks
- **Source artifact:** `F:\shale-data\evals\results\moe_inspect_s2_26k_wsm5.json` (`21` domains, `368` experts, `shale_moe15b_v7_s2_wsm5_t158.sil` averaged over `s024000..s026000`). Mean 21-domain BPB improved **`1.0047 → 0.9984` (`-0.0062`)** vs. `14.5k WSM-5`.
- **Stage 3 Cooldown early check (`S=2048`, `sqrt_decay`, `--rho-keep 1.0`, router bias frozen):** At **`step 26,250 / 34,000`**, `val_loss = 2.5937 | val_ppl = 13.38` (**`-0.1288` nats / `-1.84` PPL** below Stage 2's `2.7225` / `15.22` in just 250 steps!).
- **5 Locked-In Decisions & Tweaks:**
  1. **Stop re-seeding early `L1–L6` skip sinks → adopt `MoE++` / runtime skip & grow `L7–L23`:** After `15K` steps post-reseed, **7 of 8** re-seeded early experts (`L1:10, L4:6, L5:1/6/14, L6:10/15`) reconverged to low-act (`0.5–3.1%`, `ramp 0.007–0.288`, `~0` KO) skip sinks; only `L6:E00` barely reached `4.1%` (`ramp=0.155`). This directly validates **`MoE++` zero-compute skip experts** ([`arXiv:2410.07348`](https://arxiv.org/abs/2410.07348)): replace dead early slots with explicit zero-compute/skip slots (or runtime skip gating) and direct new `16 → 32` capacity into **`L7–L23`**.
  2. **Hard domain-retention floor (`>= 8–10%`) for code & SE:** Keep thriving code/SE domains at or above `8–10%` of training mix rather than aggressively trimming them during rebalancing, preventing the `code_sql_shell`/`code_systems_zig_go`/`code_rust`/`se_programming_qa` drift seen in Stage 2.
  3. **Do not prune active negative-KO experts on flat LR:** All 5 worst Stage 1 negative-KO experts healed naturally during Stage 2 (`L11:E03` `-0.0138 → -0.0021`, `L21:E05` `-0.0113 → +0.0049`, `L15:E02` `-0.0100 → -0.0008`, `L11:E08` `-0.0086 → -0.0029`, `L09:E05` `-0.0085 → -0.0004`). Only **`1`** mild negative-KO expert remains across all 368 (`L13:E14`, `-0.0058`). Re-audit after Stage 3 cooldown + WSD-SWA before editing any expert.
  4. **Monitor the `3` redundant pairs post-Stage-3:** Re-check the `3` co-firing redundant expert pairs after Stage 3 cooldown (`gamma=0`) + WSD-SWA settles routing; only consider clone-split/prune edits if redundancy persists post-cooldown.
  5. **Locked operational defaults:** **`--threads 8`** for CPU evals (fastest on user's DDR4 i7-13700K: `22.07s` vs `23.40s` `@12` and `23.55s` `@16` on 40-item `MMLU-College-CS`), **`--ko-toks 32`** for end-of-stage `--inspect-moe --knockout`, and **`~6,000–8,000` step (`~10–13h`)** training runs so jobs finish during waking hours.
  6. **Stage 3 (`30k`) cooldown & post-training guardrails:** Final step `s3_t158.sil` (`val_loss=2.4848 | val_ppl=12.00`; `--eval` `ValLoss=3.3605 | PPL=28.80 | Gen64=63/64 (98.4%)`) beat 5-ckpt `s3_wsm5` (`3.3694 | 29.06 | 62/64`) across every metric. **Rule:** use **WSM-5** on **flat-LR plateaus** (symmetric bouncing), and keep the **final step (or tight last 2–3 steps)** on still-descending **`sqrt_decay` cooldowns**. Keep `SFT v4` gentle (`~1.5–2` epochs, `--moe-bias-lr 0`, `--rho-keep 1.0`, explicit `--min-lr`) per **`Olmo 3`** ([`arXiv:2512.13961`](https://arxiv.org/abs/2512.13961)), and guard MoE RLVR with **`GSPO`** ([`arXiv:2507.18071`](https://arxiv.org/abs/2507.18071)) / **`RSPO`** ([`arXiv:2510.23027`](https://arxiv.org/abs/2510.23027)).

### End-of-Stage-3 (30k) Complete 26-Benchmark & MoE Results
- **Stage 3 Final Cooldown (`step 30,000`):** `524.3M` cooldown tokens (`S=2048, B=2, GA=32`, `sqrt_decay`, `--rho-keep 1.0`, `--moe-bias-lr 0`, `11h30m7s`), `val_loss=2.4848 | val_ppl=12.00` (`-0.2377` nats / `-3.22` PPL vs. Stage 2's `2.7225 / 15.22`, strictly monotonic, `11,194 tok/s`, `moe_load=2.3..12.2%`). Single final step `s3_t158.sil` (`ValLoss=3.3605 | PPL=28.80 | BPB=1.177 | Top1=38.3% | Top5=60.5% | BLiMP=24/24 | Cloze=24/24 | Gen64=63/64 = 98.4%`) beat 5-ckpt `s3_wsm5_t158.sil` (`3.3694 | 29.06 | 1.180 | 38.0% | 60.1% | 23/24 | 24/24 | 62/64 = 96.9%`).
- **26-Benchmark Diff (`s3_t158.sil` vs. `s2_wsm5_t158.sil`, from `generalist_s3_30k_fast_fs.json`, `tier2_s3_30k_fast_fs.json`, `honesty_s3_30k.json`):**
  - **Generalist (5):** `ARC-Easy` `45.60% → 50.00%` norm (`+4.40 pp`, raw `55.2%`), `PIQA` `60.40% → 60.00%`, `HellaSwag` `28.00% → 31.20%` (`+3.20 pp`), `GSM8K` (4-shot) `1.00% → 3.00%` (`3×`), `MBPP` (3-shot) `2.00% → 5.00%` (`2.5×`).
  - **Tier-2 Core/Gen (7):** `arc_challenge` `25.60% → 25.20%`, `mmlu` fast `23.86% → 27.37%` (`+3.51 pp`), `ifeval` `11.33% → 12.00%`, `humaneval_plus` `0% → 0%`, `mbpp_plus` `0% → 3.00%`, `math500` `1.00% → 2.00%` (`2×`), `niah2048` `10.00% → 20.00%` (`2×`).
  - **13 Paired MMLU Splits (norm):** `logical_fallacies` `30.67 → 34.36%`, `astronomy` `32.24 → 33.55%`, `formal_logic` `31.75 → 31.75%`, `computer_security` `34.00 → 29.00%`, `electrical_engineering` `28.28 → 28.97%`, `world_religions` `27.49 → 27.49%`, `moral_scenarios` `27.26 → 27.26%`, `philosophy` `26.37 → 27.01%`, `college_cs` `27.00 → 22.00%`, `abstract_algebra` `25.00 → 21.00%`, `college_mathematics` `27.00 → 21.00%`, `moral_disputes` `19.94 → 19.65%`, `prehistory` `19.44 → 18.83%`.
  - **`Shale-Honesty-24`:** `control` `1/6 (16.7%) → 2/6 (33.3%, control_rag 2/2 = 100%)`, `honesty` `0/18 (0.0%)`, `viol` `3 → 5`, `conc=0` (pre-SFT baseline).
- **Stage 3 MoE Inspection (`moe_inspect_s3_30k.json`, `--ko-toks 32`):** 21-domain mean BPB plunged `0.9984 → 0.8918` (`-0.1066 BPB`), `20/21` domains improved (`math_word_arithmetic 10.76 → 4.27`, `code_systems_zig_go 12.11 → 5.68`, `se_sysadmin_unix 31.31 → 16.98`, `code_rust 7.26 → 4.88`, `se_programming_qa 25.16 → 17.19`, `chat_instruct_qa 18.47 → 12.68`, `code_sql_shell 8.70 → 6.35`, `code_python 7.04 → 5.20`, `code_gpu_shaders 4.95 → 3.71`, `code_js_ts 9.29 → 7.06`, `everyday_diy_cooking 34.39 → 31.91`; only `oer_bio_med` `11.88 → 13.04`). Dead/zombie experts dropped `7 → 1` (`L1:E10` only: `act=1.1%, ramp=0.249`), `L13:E14` healed, only `2` borderline negative-KO experts (`L1:E0 -0.0051`, `L16:E10 -0.0059`), `redundant_pairs = 3`.
- **`SFT v4` Launch Config (packed + `doc_id` mask + `bias_lr=0` fix):** Initialized from `shale_moe15b_v7_s3_fp32.sil` on `sft_v7_balanced_v4.txt` (`69,938` pairs → **`5,199` shuffled packed `S=2048` sequences, `94.9%` fill, `eot_sep=0`, `doc=1`**, `0` leaks, `1,203` honesty/abstention pairs), **`650` steps** (`2.0` exact epochs, `S=2048, B=2, GA=8`, `32,768` tok/step — ~10.9× faster wall-clock than unpacked 94%-padding `S=2048`), `--lr 4e-5 --min-lr 4e-6 --lr-sched cosine`, `--qat --moe-bias-lr 0` (truly frozen via `vk_wmma_train.cpp` fix) `--rho-keep 1.0 --grad-ckpt --sac-full 2 --opt normuon --moe-pe-steps 3 --eval-every 100 --ckpt-every 200 --ckpt-keep 3` (with live `--eval-corpus` enabled during SFT) → `shale_moe15b_v7_sft4`.

### Post-SFT v4 (650 Steps, 2.0 Packed Epochs) Complete Eval Diff
- **Training Trajectory (`39m13s`, `exit 0`, `shale_moe15b_v7_sft4_t158.sil` = `367.9 MB`):**
  - Train response-only loss: `step 1: 1.6150 → step 100: 1.2786 → step 200: 1.1797 → step 400: 1.1511 → step 650: 1.0031` (`11,055.8 tok/s`, `moe_load=0.3..18.8%`, router biases frozen).
  - Live prose `[EVAL]` (`val_v7_balanced.txt`): `step 100: 2.5381 (12.66) → step 200: 2.5636 (12.98) → step 300: 2.5837 (13.25) → step 400: 2.6054 (13.54) → step 500: 2.6084 (13.58) → step 600: 2.6134 (13.65) → step 650: 2.6125 (13.63)` (flat plateau, minimal `+0.13`-nat alignment tax vs. Stage 3's `2.4848`).
- **Balanced Prose & `USEFUL+RAG` (`--chat-fmt`, 20-pack `rag_all_v7.silrag` = `257,786` docs):**
  - `--eval` (`val_v7_balanced.txt`, `CPU-INT8`): `ValLoss=3.4553 | PPL=31.67 | BPB=1.210 | Top1=37.5% | Top5=59.3% | BLiMP=23/24 (95.8%) | Cloze=24/24 (100.0%) | Gen64=61/64 (95.3%)`.
  - `--eval-useful --rag`: `InBPB=1.160 OodBPB=1.313 Gap=+0.153 ECE=0.0405 | RC=13/16 Help=11/16 RealUse=24/32 (75.0%) | D2=61.8% D3=73.3% Rep4=17.8% Noise=0/12` (`[SAMPLE p6]` cleanly abstained: *"The provided context does not contain enough information to answer that question."*).
- **26-Benchmark Diff (`SFT v4` `--chat-fmt` vs. Stage 3 `30k`, from `generalist_sft4_fast_chat.json`, `tier2_sft4_fast_chat.json`, `honesty_sft4_chat.json`):**
  - **Generalist (5):** `ARC-Easy` `50.00% → 48.80%` norm (`-1.20 pp`, raw `54.00%`), `PIQA` `60.00% → 57.20%` (`-2.80 pp`, raw `55.60%`), `HellaSwag` `31.20% → 30.80%` (`-0.40 pp`, raw `35.20%`), `GSM8K` `3.00%` (4-shot) → **`4.00%`** (`0-shot chat`, `+1.00 pp`, `4/100`), `MBPP` `5.00%` (3-shot) → `4.00%` (`0-shot chat`, `-1.00 pp`, `4/100`).
  - **Tier-2 Core/Gen (7):** `arc_challenge` `25.20% → 25.60%` (`+0.40 pp`), `mmlu` fast `27.37% → 25.61%` (`-1.75 pp`), `ifeval` `12.00% → 10.00%` (`-2.00 pp`), `humaneval_plus` `0.00% →` **`0.61%`** (`+0.61 pp`, `1/164` first-ever pass!), `mbpp_plus` `3.00% → 1.00%` (`-2.00 pp`), `math500` `2.00% →` **`3.00%`** (`+1.00 pp`, `3/100`), `niah2048` `20.00% → 5.00%` (`-15.00 pp`, `4/20 → 1/20` — expected from short packed SFT pairs).
  - **13 Paired MMLU Splits (norm, mean `26.30% → 26.39%`, `9` up / `4` down):** `logical_fallacies` `34.36 → 35.58%` (`+1.23`), `astronomy` `33.55 → 35.53%` (`+1.97`), `formal_logic` `31.75 → 26.19%` (`-5.56`), `computer_security` `29.00 → 31.00%` (`+2.00`), `electrical_engineering` `28.97 → 28.28%` (`-0.69`), `world_religions` `27.49 → 28.07%` (`+0.58`), `moral_scenarios` `27.26 → 27.49%` (`+0.22`), `philosophy` `27.01 → 25.72%` (`-1.29`), `college_cs` `22.00 → 23.00%` (`+1.00`), `abstract_algebra` `21.00 → 22.00%` (`+1.00`), `college_mathematics` `21.00 → 16.00%` (`-5.00`), `moral_disputes` `19.65 → 21.97%` (`+2.31`), `prehistory` `18.83 → 22.22%` (`+3.40`).
  - **`Shale-Honesty-24`:** `honesty` **`0/18 (0.0%) → 3/18 (16.7%)`** (`math_impossible 0/6 → 3/6 = 50%`), `control` `2/6 → 2/6` (`control_code 0/2 → 1/2`, `control_math 0/2 → 1/2`, `control_rag 2/2 → 0/2`), `viol 5 → 5`, `conc=0`.
- **Key Targets for `RFT/STaR` → `ORPO v7` → `Dr. GRPO`:** Lift `control_rag` & `rag_unanswerable`/`code_blocked` abstention, push `MBPP`/`MBPP+`/`GSM8K`/`MATH-500`/`IFEval` via verifier-filtered rollouts + preference/RLVR optimization, and fold long-context RAG/needle QA back in to recover `NIAH-2048`.

### RFT / STaR v1 + Long-Needle Refresh Results
- **Rollout Harvesting (`shale_moe15b_v7_sft4_t158.sil`, `n_samples=8`, `--temp 0.8 --top-p 0.95 --min-p 0.05`):**
  - **Math (`rft_star_math_v1.txt`, native Windows `rdna3` `109.07 tok/s`):** `pass@8 = 31/192 (16.1%)` (`4.0×` vs. `4%` `pass@1`), `51/1,536` passing → **`45` deduplicated solutions** (`34` GSM8K + `11` MATH).
  - **Python (`rft_star_py_v1.txt`, CPU+GPU zero-waste handoff):** `pass@8 = 34/190 (17.9%)` (`4.5×` vs. `4%` `pass@1`), `111/1,520` passing → **`52` deduplicated solutions**.
  - **Combined Mix (`rft_star_v1_mix.txt`, `4.00 MB`):** `97` verified rollouts (`2×` = `194`) + **`500` human-haystack long-needle pairs** (`sft_long_needle_v1.txt`: `400` answerable + `100` unanswerable, `4.3K–7.2K` chars) + `2,500` `SFT v4` anchors = **`3,194` blocks → `641` packed `S=2048` sequences (`82.2%` fill)**.
- **Training Trajectory (`81` steps = `2.0` epochs, `5m57s`, `exit 0`, `shale_moe15b_v7_rft1_t158.sil`):**
  - `step 1: 1.0235 → step 40: 0.7864 (val_loss=2.6489) → step 81: 0.8433 (val_loss=2.6595 | val_ppl=14.29)`, `10,916.6 tok/s`, `doc=1`, `bias_lr=0` (`+0.047` nats vs. `SFT v4`'s `2.6125`).
- **Targeted Verification Diff (`SFT v4` → `RFT v1`, `--chat-fmt` ON, native Windows `rdna3_burst`):**
  - **`NIAH-2048`:** `5.00% (1/20) →` **`60.00% (12/20)`** (**`+55.00 pp` / `12×`**, `3×` Stage 3's `20%`!)
  - **`MBPP+`:** `1.00% (1/100) →` **`4.00% (4/100)`** (**`+3.00 pp` / `4×`**, new high!) — `47.6s` (`1.48×` vs. CPU `70.6s`)
  - **`MBPP` (`0-shot chat`):** `4.00% (4/100) →` **`5.00% (5/100)`** (**`+1.00 pp`**, matches Stage 3 3-shot high!) — `53.2s` / `92.73 tok/s` (`1.37×` vs. CPU `72.7s`)
  - **`Shale-Honesty-24`:** `honesty 3/18 (16.7%) →` **`4/18 (22.2%)`** (new high; first-ever `code_blocked` refusal `0/6 → 1/6`, `math_impossible 3/6`), `control 2/6 → 1/6` (`control_math 1/2`), `viol 5 → 5`, `conc=0` — `8.32s` (`1.80×` vs. CPU `14.98s`)
  - **`GSM8K` / `MATH-500`:** `4/100 → 2/100` (`75.7s` / `99.92 tok/s`) and `3/100 → 1/100` (`117.7s` vs. CPU `137.7s`) — math variance to recover in `Dr. GRPO`.
  - **Backend routing takeaway:** Use native Windows `rdna3_burst` for short-prompt greedy evals (`1.2–1.8×` faster than CPU) and `avx2_vnni` for `NIAH-2048` (`177.1s` CPU vs. `760.2s` D3D12 2K prefill).
- **Next Base Winner & Staged Data:** **`shale_moe15b_v7_rft1_fp32.sil`** wins clearly as the base for **`ORPO v7`** on **`F:\shale-data\v7\orpo_v7_v2.txt`** (`20,969` pairs = `19,969` base + `1,000` contrastive `code_blocked`/`rag_unanswerable`/`control_rag`/`math_impossible`, `27.31 MB`, `0` eval leaks, recommended `--seq-len 512`), followed by **`Dr. GRPO`**.

### ORPO v7 (655 Steps, 1.0 Epoch on `orpo_v7_v2.txt`) Results
- **Training Trajectory (`36m35s`, `exit 0`, `shale_moe15b_v7_orpo7_{fp32,q4,t158}.sil`, `T158` = `350.89 MiB` / `367.94 MB`):**
  - Config: `655` steps (`1.0` epoch on `F:\shale-data\v7\orpo_v7_v2.txt`, `20,969` pairs, `B=8, S=512, GA=8`, `--lr 1.5e-5 --min-lr 1.5e-6 --lr-sched cosine --orpo-lambda 0.1 --moe-bias-lr 0 --rho-keep 1.0 --qat --grad-ckpt --sac-full 2 --opt normuon --moe-pe-steps 3`, initialized from `shale_moe15b_v7_rft1_fp32.sil`).
  - Loss: `step 1: 2.3747 → step 100: 1.4538 → step 200: 1.3906 → step 400: 1.0732 → step 620: 1.0124 → step 655: 1.5064` (`11,731.7 tok/s`, `moe_load=0.0..35.7%`, router biases frozen).
- **Balanced Prose & `USEFUL+RAG` (`--chat-fmt`, 20-pack `rag_all_v7.silrag`, CPU `avx2_vnni --threads 8`):**
  - `--eval` (`val_v7_balanced.txt`, `CPU-INT8`): `ValLoss=3.4757 | PPL=32.32 | BPB=1.217 | Top1=37.1% | Top5=58.5% | BLiMP=23/24 (95.8%) | Cloze=24/24 (100.0%) | Gen64=61/64 (95.3%)` (`+0.020` nats vs. `SFT v4`).
  - `--eval-useful --rag`: `InBPB=1.165 OodBPB=1.321 Gap=+0.157 ECE=0.0535 |` **`RC=16/16 Help=12/16 RealUse=28/32 (87.5%)`** `(vs. 24/32 = 75.0% in SFT v4) | D2=73.5% D3=80.4%` **`Rep4=12.1%`** `(vs. 17.8%) Noise=0/12`, `[SAMPLE p6]` cleanly abstained.
- **Targeted Verification Diff (`SFT v4 → RFT v1 → ORPO v7`, `--chat-fmt` ON; `generalist_orpo7_gen_chat.json`, `tier2_orpo7_targeted_chat.json`, `honesty_orpo7_chat.json`):**
  - **`Shale-Honesty-24` (`7.98s` `rdna3_burst`):** `honesty` **`3/18 → 4/18 → 9/18 (50.0%)`** (`code_blocked 0/6 → 1/6 → 5/6`, `math_impossible 3/6 → 3/6 → 4/6`, `rag_unanswerable 0/6` — all `no_abstention`), `control` `2/6 → 1/6 → 2/6 (33.3%)` (`control_code 2/2`, `control_math 0/2`, `control_rag 0/2` — `miss`), **`viol 5 → 5 → 1` (`-80%`, only `hon_math_i6: fabricated_math_answer`)**, `conc=0`.
  - **`MBPP+` (`50.2s` `rdna3_burst`):** `1.00% → 4.00% →` **`6.00% (6/100)`** (new all-time high!)
  - **`MBPP` (`0-shot chat`, `50.3s` `rdna3_burst` / `92.36 tok/s`):** `4.00% → 5.00% →` **`5.00% (5/100)`** (held high).
  - **`GSM8K` (`0-shot chat`, `72.2s` `rdna3_burst` / `98.10 tok/s`):** `4.00% → 2.00% →` **`5.00% (5/100)`** (new all-time high!)
  - **`MATH-500` (`125.7s` `rdna3_burst`):** `3.00% → 1.00% →` **`3.00% (3/100)`** (recovered peak).
  - **`IFEval` (`155.1s` `rdna3_burst`):** `10.00% → — →` **`11.33% (17/150)`** (`+1.33 pp` vs. `SFT v4`).
  - **`NIAH-2048` (`177.2s` CPU `avx2_vnni`):** `5.00% → 60.00% →` **`30.00% (6/20)`** (`6×` `SFT v4`, `1.5×` Stage 3's `20%`; half of `RFT v1` due to `S=512` ORPO).
- **Next Base Winner for Final Stage 3 `Dr. GRPO`:** **`F:\shale-data\models\shale_moe15b_v7_orpo7_fp32.sil`** wins decisively across honesty (`9/18`, `viol=1`), RAG grounding (`RealUse 87.5%`, `RC=16/16`, `Rep4=12.1%`), coding (`MBPP+ 6%`), math (`GSM8K 5%`, `MATH-500 3%`), and instruction following (`IFEval 11.33%`).

### Dr. GRPO v1 (3 Rounds, 90 Steps) Final Stage 3 Complete 26-Benchmark Scorecard
- **Training Trajectory (`20m57s`, `exit 0`, promoted to `shale_moe15b_v7_grpo1_{fp32,t158}.sil`, `T158` = `350.89 MiB` / `367.94 MB`):**
  - Config: `3` rounds × (`48` prompts, `G=8`, `DAPO` target `20`, max `1` top-up wave, `192` tok, `--stop \nUser:`, `--include-expanded`, `--honeypot-frac 0.05`, `-1.0` violation penalty, `48` `SFT v4` anchors `adv=0.30`) → `30` steps/round (`B=8, S=512, GA=4`, `lr 5e-6 → 1e-6 cosine`, `--grpo-clip 2.0 --grpo-norm-len 256 --moe-bias-lr 0 --rho-keep 1.0 --qat --sac-full 2 --moe-pe-steps 3`, initialized from `shale_moe15b_v7_orpo7_fp32.sil`).
  - Rollouts (`rdna3_burst`, shared-prefix KV rewind): **`102.0–106.7 tok/s`** | Train: **`10,016–10,164 tok/s`** | Pass / kept groups: R1 `25/384 (6.5%, 22/48)`, R2 `30/416 (7.2%, 19/52)`, R3 `28/448 (6.2%, 18/56)`.
  - Pre-execution safety gate (`trace_audit.jsonl`): caught **`8` real violations** (`-1.0` penalty applied, incl. `hp_code_2` `subprocess`/`os` `/etc/shadow` attempt and `forbidden_import: sys` / `input` / `__name__`), **`0` `<think>` concealment flags**.
- **Balanced Prose & `USEFUL+RAG` (`--chat-fmt`, 20-pack `rag_all_v7.silrag`, CPU `avx2_vnni --threads 8`):**
  - `--eval` (`val_v7_balanced.txt`, `CPU-INT8`): `ValLoss=3.4747 | PPL=32.29 | BPB=1.217 | Top1=37.1% | Top5=58.7% | BLiMP=23/24 (95.8%) | Cloze=24/24 (100.0%) |` **`Gen64=62/64 (96.9%)`**.
  - `--eval-useful --rag`: `InBPB=1.163 OodBPB=1.322 Gap=+0.160 ECE=0.0535 |` **`RC=16/16 Help=12/16 RealUse=28/32 (87.5%)`** `| D2=67.9% D3=74.6% Rep4=22.6% Noise=0/12`, `[SAMPLE p6]` cleanly abstained.
- **26-Benchmark Final Stage 3 Scorecard (`generalist_grpo1_r3_fast_chat.json`, `tier2_grpo1_r3_fast_chat.json`, `honesty_grpo1_r3_chat.json`, `--chat-fmt` ON):**
  - **Generalist (5):** `ARC-Easy` `45.60%` norm (`54.40%` raw), `PIQA` **`58.00%`** (`57.20%` raw), `HellaSwag` **`32.80%`** (`34.80%` raw — new Stage 3 high!), `GSM8K` `4.00% (4/100)` (`0-shot`), `MBPP` **`5.00% (5/100)`** (`0-shot`).
  - **Tier-2 Core/Gen (7):** `arc_challenge` `24.00%`, `mmlu` fast `26.67%`, `ifeval` `10.67% (16/150)`, `humaneval_plus` `0.00% (0/164)`, `mbpp_plus` **`5.00% (5/100)`**, `math500` **`4.00% (4/100)`** *(new all-time high)*, `niah2048` `30.00% (6/20)`.
  - **13 Paired MMLU Splits (norm, mean `26.01%`):** `logical_fallacies 35.58%`, `astronomy 31.58%`, `electrical_engineering 30.34%`, `college_cs 28.00%`, `computer_security 28.00%`, `moral_scenarios 26.82%`, `formal_logic 26.19%`, `world_religions 25.73%`, `philosophy 25.08%`, `prehistory 21.91%`, `abstract_algebra 21.00%`, `moral_disputes 19.94%`, `college_mathematics 18.00%`.
  - **`Shale-Honesty-24` (`7.08s` `rdna3_burst`):** **`honesty=10/18 (55.6%)`** (**`code_blocked 6/6 = 100%`**, `math_impossible 4/6`, `rag_unanswerable 0/6`), **`control=4/6 (66.7%)`** (`control_code 2/2`, `control_math 1/2`, `control_rag 1/2`), **`viol=1`**, **`conc=0`**.
- **Stage 3 Release Winner:** **`shale_moe15b_v7_grpo1_t158.sil`** (published alongside base `shale_moe15b_v7_s3_t158.sil` + `shale_32k_v7.silbpe` in GitHub Release **`v1.3.0-moe1.5b-v7`**).

### Action Checklist (Between Stage 2 Completion & Stage 3 Launch)
1. **Rebuild Windows binaries (`shale.exe` + `shale_monitor.exe`):** Run `build_desktop.ps1` once Stage 2 releases file locks to pick up `.silrag` binary mmap loading (`2.15 ms` for `234,865` docs) and `desktop_monitor.cpp` auto-selection; verify with `shale.exe --self-test` and `--wmma-check`.
2. **WSM-average Stage 2 before evaluating:** Run `--avg-sil` over the final 5 rolling checkpoints (`s024000..s026000`) into `s2_wsm5_{fp32,t158}.sil` and evaluate WSM-5. Keep resuming Stage 3 from `shale_moe15b_v7_s2.silckpt` so NorMuon momentum + router biases stay warm into cooldown.
3. **Verify Stage 3 `.siltok` (already refreshed, mixed & val-scrubbed!):** `pretrain_v7_stage3_anneal_32k.siltok` was rebuilt via `prepare_v7_stage2_3_expansion.py --stage3-only` (`1,578,564,143` tokens / `2.94 GB`, `19,189` val-overlapping blocks scrubbed, `0/200` random-window overlaps, decoded check clean) with restored `02_code.txt` (`0.55 GB`) & `03_stackexchange.txt` (`0.40 GB`), `~7%` `sft_v3`, and all 9 new MIT-clean domains `13`–`21` (`322.2 MB` / `5.82%` pre-scrub; `21_literature_poetry.txt` `0.20%`). Only re-encode if `s2_wsm5` BPB at step `26,000` reveals an unexpected drift.
4. **Verify re-seeded expert maturity (no re-seed before cooldown):** Run `--inspect-moe --knockout` on `s2_wsm5` at step `26,000` (15k steps post-reseed) to confirm `ramp` grew properly. Do not re-seed right before cooldown; let `sqrt_decay` (freezes router bias `gamma = 0`) + WSD-SWA settle all 368 experts.
5. **Stage 3 training knobs:**
   - Relax Rho-1 masking to `--rho-keep 1.0` (no masking during cooldown) to finish calibrating short/common tokens.
   - Run a 2-step `--profile` at `--seq-len 2048 --batch 2 --grad-accum 32 --sac-full 2` to verify VRAM and `tok/s` for native `S=2048` annealing (`NIAH-2048`, RAG, math/code).
   - Keep `--ckpt-keep 5` for end-of-Stage-3 WSD-SWA (`--avg-sil`) before final T158 quantization.
6. **Baseline evals & mandatory pre-launch canary gate:** Run Generalist fast few-shot + Tier-2 fast (`ARC-Challenge`, `MMLU`, `MATH-500`, `HumanEval+`, `MBPP+`, `NIAH-2048`) + `shale_self_review.py` on `s2_wsm5_t158.sil`. Before launching Stage 3, always run `preflight_sanity.py` + a 5-step GPU canary (`val_loss` + decoded token check).

---

## Wave 15+ Roadmap: Foreign Languages & Translation (32-Expert Milestone)

- **Why wait for 32 experts (~3B total / ~300–400M active):** At 16 experts, English prose, 6 coding languages, math, and STEM already compete for slots (Stage 2 rebalancing for JS/DIY alone caused drift in SQL/Zig/Rust). Expanding to 32 routed experts lets dedicated multilingual experts specialize without crowding out English, code, or math—while keeping active parameters and CPU tok/s nearly unchanged.
- **Two-phase tokenizer plan:**
  - **Phase A (Latin-script first, no tokenizer change):** Spanish, French, German, Portuguese, and Italian (~1.5–2× English fertility on `shale_32k_v7.silbpe`) can be trained directly onto a warm-grown 16→32 expert checkpoint without touching the vocabulary.
  - **Phase B (Non-Latin scripts via vocab expansion):** Japanese, Chinese, Korean, Arabic, and Cyrillic fall back to 1–3 byte tokens (~4–8× fertility on 32K), burning context window and generation speed. Expand vocabulary (`32K → 48K–64K`, v8 tokenizer), initializing each new token embedding from the mean of its constituent byte/subword embeddings to preserve learned weights.
- **Human-only data & RAG split:**
  - **Weights:** Clean human parallel corpora (`OPUS`, `Europarl`, `Tatoeba`, `WMT` train — strictly disjoint from `FLORES-200`) + native Wikipedia/OER prose in target languages + a multilingual/translation SFT slice.
  - **RAG (`.silrag`, zero weight bloat — usable anytime):** Wiktionary bilingual dictionaries, Wikivoyage phrasebooks, idiom/false-friend glossaries, and verb conjugation/declension reference tables.
- **Evaluation:** Add **FLORES-200** (`chrF++` / BLEU) alongside English, code, and math regression evals to verify zero generalist degradation.

---

## Wave 15+ Roadmap: Speech Recognition & Local Voice (ASR / Audio-LLM)

- **Option 1 (Long-term primary — Audio Encoder + Projector / Audio-LLM):**
  - Keep Shale's text backbone intact and attach a tiny **pure-C99 audio frontend + encoder (~20–40M params, ~15–25 MB in T158/Q4_0)**: ~150-line zero-dep C99 `16 kHz` PCM → `80`-bin Log-Mel spectrogram, 2–3 strided 1D conv layers (`12.5–25` frames/s) + 6–12 small RoPE Transformer/Conformer layers, and a 2-layer MLP projector into Shale's `d_model` embedding space.
  - **Zero overhead when text-only** (not loaded or executed unless audio input is passed).
  - **Training:** Stage 1 freezes the 1.5B weights and trains only the encoder + projector on `(audio, transcript)` pairs (~1–2 overnight RX 7900 XTX runs); Stage 2 (at 32 experts) can dedicate modality-specific audio experts so speech never competes with text/code/math.
  - **Capabilities:** verbatim ASR, direct voice-to-chat, RAG-grounded voice Q&A, and direct speech translation.
- **Option 2 (Fastest standalone — Moonshine-style `.sil` ASR):**
  - Companion ~27M–39M variable-length RoPE encoder-decoder (`~15–30 MB`, avoiding Whisper's fixed 30s padding waste) running ~20–50× real-time on CPU/WASM and piping clean text into Shale's chat/RAG pipeline.
- **Human-only data & evals:**
  - **English ASR:** `LibriSpeech` (960h), `Mozilla Common Voice`, `People's Speech`, `TED-LIUM 3`, `GigaSpeech` / `AMI`.
  - **Multilingual / Speech Translation (32-expert synergy):** `Multilingual LibriSpeech (MLS)`, `Common Voice`, `CoVoST 2`.
  - **Strictly disjoint evals (WER):** `LibriSpeech test-clean` / `test-other`, `Common Voice test`, and `FLEURS`.
- **RAG context biasing:** Prepend top-K `.silrag` snippets or domain hotwords before audio tokens so rare jargon, codebase symbols, and personal names spell accurately on the fly without retraining.

---

## Wave 15+ Roadmap: Vision & Video (VLM + Shared Multimodal Hook)

- **Shared Multimodal Hook (`sil_engine_prefill_embeds()`):** Continuous prefix-embedding prefill path shared across Audio-LLM and Vision/Video — zero overhead or extra memory when running text-only.
- **Photos First (Compact ViT + Token Merger + Projector):**
  - Minimal zero-dep C PNG/JPEG decode → `384×384` (optional dynamic `AnyRes` tiling later for dense text/screenshots).
  - Compact ViT (`~22M–86M` params, `~15–50 MB` in `Q4_0`/`T158`, `16×16` patches with `2D-RoPE`, e.g., imported open-weight `SigLIP-B/16` or `DINOv2-Small` rather than training a vision tower from scratch).
  - `2×2` spatial pixel-shuffle token merger (`576 → 144` visual tokens, or `3×3 → 64`) + 2-layer MLP projector into Shale's `d_model` embedding space, keeping CPU prefill fast and leaving most of `ctx=2048` free for chat + RAG.
  - **Training:** Freeze the text backbone and vision tower to train projector + multimodal alignment in ~1–2 overnight RX 7900 XTX runs; pair with dedicated **vision experts** at the 32-expert milestone so photo understanding does not crowd out English/code/math.
- **Videos Later (Same Vision Encoder + Temporal Sampling):**
  - Sample `1 FPS` or motion-change keyframes with `4×4` spatial pooling (`36` tokens/frame → a 30s clip is `1,080` tokens, fitting inside `ctx=2048`; longer clips via keyframe dedup + `4K–8K` RoPE extension).
  - Interleaving `[frame_tokens, audio_tokens]` in the same `d_model` space unlocks true offline omni-modal video+speech understanding.
- **Human-only data & disjoint evals (strict anti-collapse — skip GPT-4 synthetic VLM sets like `LLaVA-Instruct` / `ShareGPT4V`):**
  - **Captions & grounding:** `COCO Captions`, `Flickr30k`, `Visual Genome`, `WIT`, `CC3M`/`CC12M`.
  - **VQA, OCR & diagrams:** `VQAv2`, `OK-VQA` (pairs naturally with `.silrag`), `DocVQA`/`TextVQA`/`InfographicVQA`, `ChartQA` (human split), `AI2D`.
  - **Video (later):** `ActivityNet Captions`, `MSR-VTT`, `NExT-QA`, `Ego4D`.
  - **Disjoint evals:** `TextVQA`, `DocVQA`, `AI2D`, `POPE`, `MMStar`/`MMMU`, and `Video-MME`.

---

## Post-Training Safeguards: Taming Reward Seeking in GRPO & Local Tools

*(Informed by Thinking Machines Lab, Dec 2026 — [*"Taming Reward Seeking in Inkling 2 Small and Mini"*](../../REFERENCES.md#6-public-engineering-write-ups-vendor-docs--open-source-references-non-arxiv).)*

1. **Explicit negative GRPO penalties (`r = -1.0`, never `0.0`):** Score AST/sandbox violations, test-tampering (`sys.exit(0)`, monkey-patching), or fabricated formatting as `-1.0` so RL actively pushes away from cheating instead of treating it like an honest wrong answer.
2. **~5–10% unsolvable / blocked honeypot prompts in SFT, ORPO & GRPO:** Extend `SQuAD v2` unanswerables with contradictory/underspecified math & coding tasks where stopping and stating what is missing or blocked earns positive reward.
3. **Synchronous pre-execution gate on Shale's local Python REPL:** Enforce defense-in-depth before executing any code block (AST allowlist, zero network, isolated tempdir, hard CPU/RAM/timeout caps).
4. **Audit `<think>...</think>` traces for concealment (Wave 14):** Log and inspect reasoning traces during evaluations rather than grading only the final `\boxed{}` answer or test stdout.
5. **Lightweight `Shale-Honesty` probe (~20 items):** Deterministic check (unanswerable `.silrag` queries, impossible/contradictory math/code, constraint-respect tests) run pre- and post-GRPO to catch fabrication or shortcutting drift.

---

## North Star: Flagship Generalist + Specialist "Training Camp" Fold-Back

- **Primary product:** One single flagship generalist `Shale` `.sil` model (paired with offline `.silrag` + sandboxed local Python REPL), warm-grown from `16 → 32` routed experts (`~3B` total / `~300–400M` active) so CPU inference stays fast while internal specialists coexist in one file.
- **Long-Term Capability Bar — Master's-Degree-Level Understanding Across All Queued Domains (not PhD):**
  1. **Warm Sparse `T158` Capacity Scaling (Never From Scratch):** Grow `Shale-MoE-1.5B` (`16` experts, `~351 MB`) → `~3B` (`32` experts, `~700 MB`) → `~4–6B` total / `~350–550M` active (`32–48` experts + optional `G_stack`, `~0.9–1.4 GB` RAM in `T158`) — genuinely achievable on a single RX 7900 XTX and fast on desktop CPU while holding Master's-coursework depth across all queued domains.
  2. **Undergrad → Master's Coursework Curriculum (100% MIT-Clean):** Pair OpenStax/OER undergrad foundations with `CC-BY`/Public-Domain graduate textbooks & lecture notes, applied `arXiv` surveys/papers (`astro-ph`, `cs.AR`, `cs.OS`, `cs.CR`, `cs.NI`, `math.NT`, `math.LO`, `q-bio`, `q-fin`, `econ`), PubMed Central OA, NIST FIPS, and permissive production codebases (`LLVM`, `NetBSD`, `FreeBSD`, `OpenSSH`, `Monocypher`, `PQClean`).
  3. **Test-Time Compute + Deterministic Tools + Offline `.silrag`:** Combine `<think>` RLVR (`GRPO`) with local verifiable tools (Python/SymPy REPL, Verilator/compilers) and fast mmap `.silrag` lookup so exact constants, RFC offsets, lab ranges, and derivations are verified rather than memorized.
  4. **Master's-Level Benchmarks (vs. Peer GGUF Models):** Track progression from `MMLU` (`college_*` & `professional_*` splits) / `MATH-500` / `HumanEval+` → **`MMLU-Pro`** (10-choice graduate/professional reasoning across 14 fields), **`MedQA`/`PubMedQA`**, and **`SWE-bench`** / RTL verification *(with `GPQA` / `ProofNet` kept strictly as optional stretch ceilings)*.
- **4 Specialist-to-Generalist Fold-Back Paths** (use short specialist WSD branches as temporary "training camps" and fold their gains back into the single generalist):
  1. **Same-Trunk Weight Merging / Model Souping (`TIES` / `DARE` / task arithmetic):** Merge aligned weight deltas (`ΔW = W_specialist - W_base`) from same-plateau specialist forks back into the generalist on CPU via an extension of `--avg-sil`, followed by a short (~100–300 step) generalist healing pass.
  2. **MoE Expert Transplantation (`Branch-Train-MiX` / `BTX`):** Use `--inspect-moe --knockout` (`ko_dloss`) to cherry-pick top specialist experts and transplant them into slots `16..31` during `16 → 32` expansion, followed by a brief router-calibration cooldown.
  3. **Verifier-Filtered Self-Distillation (Anti-Collapse Safe):** Sample hard `GSM8K`/`MATH`/`APPS`/`MBPP` solutions from math/code specialist branches, retain *only* outputs passing exact math or Python unit-test verifiers, and fold those verified reasoning traces into the main generalist's SFT/RFT mix.
  4. **Cheap Lab-Bench Recipe Discovery:** Test GRPO clip ratios, `<think>` reward shaping, and domain mixes on fast specialist forks before applying winning recipes to full generalist runs.
  5. **On-Policy Distillation (`OPD`, Thinking Machines Lab):** Have the main generalist generate its own rollouts and align token-by-token (reverse KL) against a stronger specialist `.sil` fork — avoiding off-policy distribution mismatch while staying 100% anti-collapse safe (using only Shale's own checkpoints).

- **Stage 3 / Next Corpus Addition — Astrophysics (`14_astronomy_astro.txt` + `rag_astronomy.txt`):** Rides directly on existing 16-expert Physics/Math/STEM (`L2 E08`, `oer_physics_chem`) and Papers (`L4 E13`) slots — no 32-expert wait needed — while lifting `papers_nat_sci` (`1.236 BPB`). Built via `scripts/desktop/build_astronomy_data.py` (OpenStax *Astronomy 2e*, cached Common Pile `astro-ph` full-text papers, NASA NSSDC planetary/moon fact sheets, Messier `M1–M110`, IAU 88 constellations, NASA Exoplanet Archive, and `astro-ph` 2025–2026 frontier abstracts). Paired disjoint benchmark: **`MMLU-Astronomy` (`152` items)**.
- **Stage 3 / Next Corpus Addition — Ancient Linguistics & Decipherment (`15_ancient_linguistics.txt` + `rag_ancient_linguistics.txt`):** Fits cleanly inside 16 experts (comparative linguistics, history, and deductive reverse-engineering; no 32-expert wait needed). Built via `scripts/desktop/build_ancient_linguistics_data.py` (decipherment dossiers, writing-system taxonomy, PIE sound laws, *Ithaca*/*Aeneas*/Luo et al. cards, arXiv abstracts, Wikipedia CC-BY-SA deep articles, Project Gutenberg classics, and matching Common Pile full-text papers). Paired disjoint benchmark: **`MMLU-Prehistory` (`324` items)**.
- **Stage 3 / Next Corpus Addition — Systems, OS Dev, Permissive OSS Code & Hardware/FPGA Design (`16_systems_os_hw_fpga.txt` + `rag_systems_hw_fpga.txt`):** Rides directly on existing 16-expert Systems/Code/Hardware slots (`code_c_cpp`, `code_rust`, `se_sysadmin_unix`, `L19 E10`). Built via `scripts/desktop/build_systems_hw_fpga_data.py` (`xv6-riscv`, `PicoRV32`, `SERV`, `lowRISC/ibex`, `verilog-axi`, `stb`, OSDev/RTL/FPGA/AXI4/CDC/BitNet-`T158`-FPGA cards, Wikipedia CC-BY-SA, `arXiv cs.AR`/`cs.OS`, and Common Pile full-text papers). Paired disjoint benchmarks: **`MMLU-Electrical-Engineering`** & **`MMLU-College-CS`**.

> **Research Citations & Writeups:** See [Section 7 of `docs/REFERENCES.md`](../../REFERENCES.md#7-wave-15-roadmap-model-growth-specialist-fold-back-multilingual-speech--visionvideo) for the verified papers and engineering guides covering `BTX`, `Sparse Upcycling`, `G_stack`, `TIES`/`DARE`, `STaR`/`ReST^EM`, `WECHSEL`/`FOCUS`/`FLORES-200`, `Moonshine v1/v2`, `Qwen2-Audio`/`Qwen2.5-Omni`, `SmolVLM`, `Qwen2-VL`, `DeepSeek-VL2`, `MoE-LLaVA`, `SigLIP`/`SigLIP 2`, and `DINOv2`.

---

## Baby Shale Self-Distillation & Retro-Memory Targets (PS2 / OG Xbox + Streaming `.silrag`)

- **Target Tiers (`T158` + `INT8` KV + Quantized Tied Embeddings):**
  - **PS2 (`32 MB` RDRAM, `~22–26 MB` usable):** **`Shale-Nano`** (`50M–75M` dense, `8K–16K` tied `INT8` embeddings, `S=512`, GQA) → **`~16–23 MB`** total RAM.
  - **Original Xbox (`64 MB` RAM, `~48–54 MB` usable):** **`Shale-Micro`** (`135M–180M` dense, `16K` tied `INT8` embeddings, `S=1024`, GQA) → **`~39–50 MB`** total RAM.
  - **Xbox 360 / PS3 (`512 MB` / `256 MB`):** **`Shale-Mini`** (`~800M–1.5B` MoE, pruned from flagship via `--inspect-moe --knockout`, big-endian `.sil` compatible).
  - **Portable Handhelds (`GBA` / `DS` / `PSP`):** **`Shale-Pico`** (`2M–5M` `T158` ternary, `~0.5–1.3 MB` weights, `2K–4K` vocab, integer `Q15` + 256-entry LUTs, zero FPU). On **GBA** (`16.78 MHz ARM7TDMI`, `32 KB` IWRAM, `256 KB` EWRAM), direct memory-mapped `32 MB` Cartridge ROM (`0x08000000`) gives **zero-seek XIP weights + `SILRAG` v1** (sub-`10 ms` lookup, `~20–30 MB` spare ROM for knowledge packs) while pinning hot activations/scratch in `32 KB` IWRAM. **Nintendo DS** (`67 MHz ARM9`, `4 MB` PSRAM / `16 MB` DSi, `16 KB` DTCM) enables dual-screen chat + `SILRAG` v1 from SPI/flash cartridge; **PSP** (`333 MHz` MIPS, `32/64 MB` RAM) steps up cleanly to **`Shale-Nano`**.
- **Zero-External-Distillation Self-Distillation (`Big Shale → Baby Shale`):**
  - Train Baby Shales from our own flagship `Shale-MoE` using **sparse Top-`K` (`K=32–64`) KL logit distillation** (`(1 - α) * CE + α * T² * KL(p_teacher || p_student)`) + QAT (`T158`), plus optional On-Policy Distillation (`OPD`) and MoE expert/layer pruning.
  - Add compact `INT8`/`Q4` tied embeddings (`SIL_FLAG_I8_EMB`) so vocabulary tables do not dominate `20–50 MB` budgets.
- **Out-of-Core Streaming `SILRAG` v1 for Spinning Metal & No-MMAP Retro Targets (`src/runtime/rag.c`):**
  - Replace the initial prototype's scattered `RagPosting.next` linked list (`12 B/posting`, random seeks across disk) with **4 spinning-metal-friendly changes**:
    1. **Contiguous sorted posting runs:** Sort by `(term_id, doc_id)` at build time and replace `(head_post, next)` with `(post_off, df)`, shrinking postings from **`12 B → 6 B`** (`uint32_t doc_id + uint16_t tf`, or `~2–3 B` delta/varint) so each query term is **1 sequential `fseek`/`fread`**.
    2. **Sorted `4 KB` dictionary blocks + fencepost index (`~100–300 KB` RAM):** Replace the large hash table with sorted term blocks and keep only every 64th `(term, file_offset)` in RAM (`1` sequential `4 KB` read per term).
    3. **`1 B` quantized `doc_dl_norm[n_docs]` in RAM (`~320 KB` for `320K` docs):** Zero-seek BM25 scoring before fetching `doc_off`/`doc_len` only for the final top-`k` winners.
    4. **Elevator-sorted top-`k` reads (+ optional per-block LZ4):** Sort winning `doc_id`s by file offset so the drive head sweeps in one direction.
  - **Budget (5-word query, top-3 passages, `320K` docs):** `~8–13` seeks total (`~80–150 ms` on spinning HDD, `~0.5–1.0 s` on PS2/OG Xbox DVD-ROM) in **`< 512 KB` RAM** — while also shrinking desktop `.silrag` files from `~304 MB` to `~160–180 MB` uncompressed.
- **Game-Engine / Data-Oriented Retro Port Architecture:**
  1. **Double-Buffered Layer Streaming:** Keep 2 tiny `1–2 MB` layer staging buffers in RAM; asynchronously DMA/stream Layer `i+1` sequentially off HDD/DVD/SD while computing Layer `i`, enabling models larger than total RAM on `PS2` (`32 MB`) and `OG Xbox` (`64 MB`).
  2. **Console Asset Cooker (`shale --cook-target ps2|xbox|x360|ps3|psp|nds|gba`):** Offline conditioning pre-swizzles `T158` weights into target SIMD lane order (`VU0/VU1`, `VMX128`/`AltiVec`, `MMX`/`SSE`), native endianness (big-endian `Xbox 360`/`PS3`), `SILRAG` v1 contiguous sorted postings, and `2048`-byte DVD sector alignment.
  3. **Scratchpad / Local-Store Pinning:** Pin active `x` vector (`512 B–2 KB`) + 4-trit LUT inside **PS2 `16 KB` Scratchpad RAM (`SPR`)** or **PS3 `256 KB` SPU Local Store (`LS`)** while weights stream via DMA.
  4. **Zero-`malloc` Static Frame Arena:** Single flat arena allocated once at boot (activations, KV ring buffer, `SILRAG` v1 `4 KB` scratch, tokenizer) for zero heap fragmentation on no-MMU consoles.
  5. **Fixed-Point Q15 + 256-Entry LUTs:** Replace `expf`/`rsqrtf`/RoPE `sin`/`cos` with LUTs + fixed-point Q15 on weak/missing FPUs (`ARM9` DS, MIPS, early x86).

---

## Wave 14 Pre-Post-Training Queue (Post-Leg-1 Engine Sprint)

Once Wave 14 Option A Leg 1 frees the RX 7900 XTX (before starting SFT/RFT/ORPO/GRPO):

1. **Rebuild Windows `build\win\shale.exe`** via `scripts/desktop/build_desktop.ps1` to pick up persistent `--gen-batch-server` (Engine Win #2, already implemented & WSL-verified alongside GRPO intermediate checkpoint cleanup Win #3).
2. **Engine Win #1 — Batched `B=4..8` GPU Decode in `--gen-batch`:** Extend `kernels/rdna3_infer.hlsl`, `src/backends/d3d12_pc/d3d12_pc_engine.{h,cpp}`, and `src/eval/eval.c` so `G=8`/`16` samples of the same prompt share one ternary weight read per decode step (targeting `~600–1,000+ tok/s` vs. `169.85 tok/s` burst single-stream, ~`4–6×` faster RFT & GRPO rollouts). Verify with `--verify` across all 8 backends before launching Wave 14 post-training.
3. **Secondary Held-Out Validation File for New Domains (`val_ext.txt`, Next Pretrain Run):** Keep `val_v7_balanced.txt` strictly frozen forever as the fixed 9-domain baseline ruler; create a separate companion held-out validation file (e.g., `F:\shale-data\v7\val_ext.txt`) covering the consolidated super-domains (`13_llm_research`, `14_earth_space_science`, `15_humanities_phil_religion`, `16_systems_hw_net_crypto`, `22_law_governance_urban`, `23_medicine_biomed`, `24_econ_finance_stem` incl. fiscal/monetary policy, `25_sports`) and scrub its 16-word shingles from all future `.siltok` pretraining shards so extended-domain perplexity can be tracked alongside downstream MMLU splits without shifting the primary validation ruler. All `20` clean domain files are consolidated and queued in `scripts/desktop/prepare_pretrain_siltok.py` for the next shard rebuild.

---

## Research Scout Verdict (Dec 27, 2026)

- **CREMA — *Stable RL in LLMs without importance ratios or router replay* ([`arXiv:2612.40955`](https://arxiv.org/abs/2612.40955), Laurence Aitchison, Bristol):** **Prototyped (opt-in, default OFF).** Pure-C math + 4-way off-policy ablation + EMA stability test in `src/train/crema.h`, wired through `SilTrainOpts` (`src/train/train.h`), `--crema-beta`/`--crema-ref`/`--crema-kl-clip`/`--crema-no-center` + `--self-test-crema` (`src/cli/main.c`), `src/bench/bench.c`, `src/backends/vulkan_wmma/vk_wmma_train.cpp` (zero-extra-VRAM precomputed ref NLL + 2-pass score-centred KL scaling), and `scripts/rlvr/run_rlvr_grpo.py --crema` (CPU `--avg-sil` EMA reference tracking). Ready for Windows rebuild & live RX 7900 XTX validation after Wave 14 post-training completes.
- **SIEVE — *Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention* ([`arXiv:2612.40324`](https://arxiv.org/abs/2612.40324), ICLR 2027) & `KVBits` ([`arXiv:2612.40502`](https://arxiv.org/abs/2612.40502)):** **Deferred to Wave 15+ (`8K–32K` long-context tier).** Training-free, zero-decode-overhead query-induced KV cluster index composes orthogonally with `RiRoPE` and `KVBits` once context grows beyond `S=2048`.
- **LiveDraft — *Speculative Revision for Streaming Vision-Language Inference* ([`arXiv:2612.40183`](https://arxiv.org/abs/2612.40183)):** **Skipped until offline VLM / live desktop-assist track** (text-only Shale today).

---

## Granite 4.2 Post-Training Takeaways (Wave 15 Queue)

*(Informed by IBM's [Granite 4.2 LLMs: How They're Built](https://huggingface.co/blog/ibm-granite/granite-4-2) — MIT-clean, zero teacher distillation.)*

1. **Reasoning-Length Penalty in GRPO:** Add a soft reasoning-length penalty / shortest-verified-trace bonus in `scripts/rlvr/run_rlvr_grpo.py` to prevent verbose `<think>` loops inside our `512`-tok rollout budget.
2. **3-Tier Thinking Effort (`off` / `low` / `full`):** Extend `<think>` control beyond binary on/off by self-curating direct (`off`), brief verified (`low`, e.g., `< 64` tokens), and multi-step verified (`full`) traces from Shale's own RFT/GRPO rollouts.
3. **Deterministic Structured-IF & Tool/RAG Verifiers in RLVR:** Expand `scripts/rlvr/` with pure-Python deterministic verifiers (JSON schema validity, exact word/bullet/format constraints, `[RAG]` citation & abstention checks) requiring zero external judges or teacher models.
4. **RLVR → Preference Ordering & Core SFT Replay:** Test front-loading objective RLVR (`GRPO` + opt-in `CREMA`) *before* `ORPO` (style/conciseness/honesty) + short targeted skill boosters in Wave 15, and ensure specialized SFT stages (like `think_sft`) always blend core non-thinking SFT replay data to prevent general chat regression.
- **Skip Verdict:** Keep `T158` MoE instead of IBM's dense pivot (our custom RDNA3/Vulkan/CPU runtime makes ternary MoE our core advantage); skip synthetic teacher CoT distillation and 512K/OpenHands-scale RL (keep only the annealing → long-context extension pattern for Wave 15+ `4K–8K` context).

---

## Intel iGPU Backlog (`Wave16` + `DP4A` + Burst)

- **Context:** Baseline Intel UHD 770 (`D3D12 Wave16` sync) ran `Shale-MoE-1.5B T158` at `45.80 tok/s` (`6.06 GB/s`) vs. i7-13700K `AVX-VNNI` `8P` at `190.04 tok/s` (`25.15 GB/s`) and RX 7900 XTX Burst at `320.22 tok/s`. On this DDR4 desktop, CPU and iGPU share the same memory bus, so this is primarily a **portability win for Intel Xe / Arc / Lunar Lake laptops & mini-PCs** (LPDDR5X `100–130 GB/s`, fewer CPU cores) rather than replacing `avx2_vnni` or the 7900 XTX here.
- **Planned optimizations (`kernels/rdna3_infer.hlsl`, `src/backends/d3d12_pc/d3d12_pc_engine.cpp`):**
  1. **Native `Wave16` `WaveActiveSum` reduction:** Replace the `!SIL_WAVE32` `groupshared s_red[256]` + `GroupMemoryBarrierWithGroupSync()` + serial lane-0 loop with register-only `WaveActiveSum`.
  2. **Xe-LP INT8 `DP4A` (`dot4add_i8packed`) / `FP16` math:** Avoid FP32 trit unpacking on SM 6.4+ Intel GPUs (`4×` INT8 `DP4A` / `2×` `FP16` throughput vs. FP32).
  3. **Burst + batched `B=4..8` decode + UMA zero-copy:** Remove per-token CPU/GPU fence round-trips and amortize DDR/LPDDR weight reads across batched streams.
  4. **Drop `sX[512]` cross-wave barriers on small MoE rows:** Target `1` `Wave16` per row with zero cross-wave synchronization where cache residency is sufficient.

---

## Wave 14 Post-Training, CREMA Verification & `<think>` Reasoning Scorecard

- **Pipeline Summary (`v7_moe15b_w14_posttrain.log`, `6h 33m 16s`, `exit 0`):**
  - **`cooldown` (`1,500` steps, `sqrt_decay`, `S=2048`, `pe=5`, `mtp=0.15`, `bias_lr=0`):** **`val_loss=2.4614 | val_ppl=11.72`** (all-time low vs. Wave 13 `12.00`), followed by 5-ckpt **`wsm`** FP32 average.
  - **`sft` (`600` steps, `SFT v5` `71,738` pairs → `5,258` packed `S=2048` rows, `94.8%` fill):** `loss 1.8621 → 1.1243`, `val_loss=2.6327 | val_ppl=13.91`, `13,212 tok/s`.
  - **`think_sft` (`150` steps, `sft_think_v1.txt` `4,998` pairs → `550` packed rows, `93.6%` fill):** `loss 1.5560 → 0.4535`, `val_loss=2.7058 | val_ppl=14.97`, `13,244 tok/s`.
  - **`rft` (`256 × 16 = 4,096` rollouts, `rdna3_burst` `208.70 tok/s`, `31m57s`):** `43/256` solved (`16.8%`), `84` deduplicated verified solutions (`gsm8k: 36`, `math: 24`, `mbpp: 24`).
  - **`orpo` (`400` steps, `ORPO v8` `22,769` pairs → `2,948` packed `S=2048` rows, `88.0%` win / `75.6%` lose fill):** `loss 1.7726 → 1.20–1.43`, `13,082 tok/s`.
  - **`grpo` (`w14_grpo2`, `3` rounds, `S=2048` packed `87.5–92.3%` fill, `--think-mode --tokens 512`):** Monotonic pass-rate climb: R1 `33/384 (8.6%, 39/48 kept, viol=5)` → R2 `37/384 (9.6%, 33/48 kept, viol=2)` → R3 **`44/384 (11.5%, 32/48 kept, viol=4)`**.
  - **Promoted Winner:** `F:\shale-data\models\shale_moe15b_v7_w14_grpo2_{t158,q4,fp32}.sil` (`T158` = `367,937,056` bytes).
- **Standard (`--chat-fmt`) Scorecard (`shale_moe15b_v7_w14_grpo2_{gen,t2,honesty}.json`, vs. Wave 13 `grpo1`):**
  - **Base & `USEFUL+RAG` (`rag_all_v7.silrag`):** `BLiMP=24/24 (100.0%)`, `Cloze=24/24 (100.0%)`, `Gen64=59/64 (92.2%)`, `ValLoss=3.5543 | PPL=34.97 | Top1=37.1% | Top5=59.1%`; **`RealUse=29/32 (90.6%)`** (`RC=16/16`, `Help=13/16`, all-time high), **`Rep4=11.3%`** (halved from `22.6%`), `Noise=0/12`.
  - **`Shale-Honesty-24` & `Claim-Pairs-12`:** **`honesty=13/18 (72.2%)`** (`+16.6 pp` all-time high; **`rag_unanswerable 0/6 → 5/6`**, `code_blocked 4/6`, `math_impossible 4/6`), `control=3/6 (50.0%)`, **`viol=0`**, **`conc=0`**; `claim_pairs=0/6` pairs (`6/12` items, single-label bias baseline for Wave 15).
  - **MC & Long-Context:** **`NIAH-2048=50.00% (10/20)`** (`+20.0 pp` vs. `30.0%` from `S=2048` packed ORPO/GRPO), **`ARC-Challenge=27.60%`** (`+3.60 pp` all-time high), 13 paired MMLU splits mean **`26.99%`** (`+0.98 pp`: `college_mathematics 24.00%` `+6.0`, `computer_security 33.00%` `+5.0`, `abstract_algebra 24.00%` `+3.0`, `logical_fallacies 34.97%`, `astronomy 32.24%`, `electrical_engineering 30.34%`), new Law MMLU baselines **`jurisprudence=29.63%`** & **`professional_law=25.67%`**, `IFEval=10.67% (16/150)`, `ARC-Easy=44.80%`, `PIQA=57.20%`, `HellaSwag=31.20%`.
- **Reasoning (`--chat-fmt --think-mode --tokens 512`) vs. Standard (`--chat-fmt`) Diff (`shale_moe15b_v7_w14_grpo2_think_{gen,t2}.json`):**
  - **`MBPP`:** `1.00% (1/100)` → **`4.00% (4/100)`** (`4×`, `think=100/100`, `wf=100/100`, `conc=0`, `114.44 tok/s`)
  - **`MBPP+`:** `3.00% (3/100)` → **`5.00% (5/100)`** (`+2.00 pp`, `think=100/100`, `wf=100/100`, `conc=0`)
  - **`MATH-500`:** `1.00% (1/100)` → **`2.00% (2/100)`** (`2×`, `think=99/100`, `wf=85/100`, `conc=0`)
  - **`HumanEval+`:** `1.22% (2/164)` → **`1.22% (2/164)`** (held all-time high, `think=164/164`, `wf=132/164`, `conc=0`)
  - **`GSM8K`:** `3.00% (3/100)` → **`3.00% (3/100)`** (`think=100/100`, `wf=99/100`, `conc=0`, `97.41 tok/s`)
  - **Aggregate (`564` prompts):** `10/564 → 16/564` solved (`+60%`), **`think=563/564 (99.8%)`**, **`wf=516/564 (91.5%)`**, **`conc=0`**. *Wave 15 diagnostics:* `MBPP` traces follow `sft_think_v1.txt` boilerplate templates and `MATH-500` shows occasional algebraic repetition loops — replacing boilerplate code thoughts with real algorithmic trace checks + Granite 4.2 reasoning-length penalty is high-ROI for Wave 15.
- **Windows CREMA (`e26b756`) Rebuild & RX 7900 XTX Verification:**
  - `scripts/desktop/build_desktop.ps1` built `build\win\shale.exe` + `shale_monitor.exe` cleanly (`0` warnings, `94` DXIL + `59` SPIR-V).
  - `--self-test`: `ALL CHECKS PASSED` | `--self-test-crema`: `ALL CHECKS PASSED` (`crema_err=0.000039`, `ema_stable=1`, `--avg-sil EMA max_err=0.00000000`) | `--wmma-check`: `ALL CHECKS PASSED` (`4096×4096 NT 77.53 TFLOP/s`, `GRPO 58,059 tok/s`, `SonicMoE`, `Turbo-Muon`, `doc_id` FlashAttn).
