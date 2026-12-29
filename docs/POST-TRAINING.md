# Post-Training Pipeline Guide

> End-to-end engineering guide to Shale's single-workstation post-training pipeline for **Shale-MoE-1.5B (`v7`)** — designed to run entirely on one **RX 7900 XTX** in pure C / Vulkan with **BitNet b1.58 ternary QAT** and **zero external teacher LLM distillation**.
>
> Live Wave 15 metrics & dataset SHA-256s: [`ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md`](ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md) · Orchestrator: [`../scripts/desktop/run_posttrain_pipeline.py`](../scripts/desktop/run_posttrain_pipeline.py) · Backlog: [`../TODO.md`](../TODO.md).

---

## Why This Pipeline Branches Instead of Stacking Stages

A classic failure mode for small (`1B–2B`) models is **sequential post-training forgetting**:

- Running **RLVR/reasoning** *after* **chat preference alignment (ORPO)** degrades tone, multi-turn recall, and grounded citation habits.
- Running **ORPO** *after* **reasoning RL** suppresses `<think>...</think>` traces or re-introduces over-refusal on RAG prompts.

Shale solves this by training a single shared **SFT anchor**, forking **Chat (ORPO)** and **Think (Think SFT + CREMA RLVR)** *in parallel* off that identical anchor, combining their weight deltas via **TIES-Merge**, and finishing with a short, prompt-disjoint **Hybrid Thinking** pass.

```mermaid
flowchart LR
    P1["Pretrain Base (FP32, 35K)"] --> CD["1. Cooldown (1500, sqrt_decay)"]
    CD --> WSM["2. WSM (avg last 5 ckpts)"]
    WSM --> SFT["3. SFT Anchor (650, sft_v8.jsonl)"]
    SFT --> BC["4. Branch Chat: ORPO v6 (380)"]
    SFT --> BT1["5a. Think SFT (160)"]
    BT1 --> BT2["5b. CREMA RLVR (3 rds, G=8)"]
    BC --> TM["6. TIES-Merge + T158 Quantize"]
    BT2 --> TM
    TM --> HT["7. Hybrid Tune (120, hybrid_v3.jsonl)"]
    HT --> EV["8. Final Eval + QA + Audit + Fuzz"]
    SFT -. "QA + Audit Gate" .-> G1["w15_sft"]
    BC -. "QA + Audit Gate" .-> G2["w15_branch_chat"]
    BT2 -. "QA + Audit Gate" .-> G3["w15_branch_think"]
    TM -. "QA + Audit Gate" .-> G4["w15_merged"]
    HT -. "QA + Audit Gate" .-> G5["w15_hybrid"]
```

---

## Stage-by-Stage Breakdown

### 1. Cooldown (Annealing)
- **What it runs:** `1,500` steps at `S=2048` (`B=2`, `grad_accum=16`, `rope_theta=50000`) starting from `shale_moe15b_v7_w15_p1_fp32.sil` with `sqrt_decay` LR (`2.5e-4 → 1e-5`), **MTP (`w=0.15`)**, and **BitNet b1.58 QAT (`qat_a=1.00`)** active.
- **Data:** `pretrain_v7_wave15_anneal_32k.siltok` (`1.11B` tokens / `2.06 GB`) — 20 consolidated domains weighted toward core knowledge (`01–12`), `7%` clean `sft_v7_balanced_v8.jsonl` replay, forum meta-chatter scrubbed, and `0/500` validation overlap.
- **Why it matters:** Decaying the learning rate on higher-signal data sharpens base representations before instruction formatting. In Wave 15, held-out `val_ppl` dropped monotonically from **`13.87` → `11.54`** (`val_loss = 2.4459`).
- **Outputs:** `shale_moe15b_v7_w15_anneal_{fp32,q4,t158}.sil` plus the last `5` rolling FP32 snapshots (`--ckpt-every 250 --ckpt-keep 5`).

### 2. WSM (Weight-Space Merging)
- **What it runs:** `shale --avg-sil` averages the last `5` cooldown FP32 snapshots (`s000500..s001500`) uniformly in FP64 accumulation.
- **Why it matters:** Smooths out late-step stochastic variance and yields a flatter, lower-variance initialization basin for instruction tuning at zero extra GPU training cost.
- **Output:** `shale_moe15b_v7_w15_wsm_fp32.sil`.

### 3. SFT Anchor (Supervised Fine-Tuning)
- **What it runs:** `650` steps at `S=2048` (`cosine` LR `5e-5 → 5e-6`, `opt=normuon`, `moe_pe_steps=3`, `moe_bias_lr=0`, prompt-masked loss, `qat_a=1.00`).
- **Data:** `sft_v7_balanced_v8.jsonl` (`66,708` structured JSONL rows, `54.06 MB`, `0` defects across all 12 `lint_post_data.py` checks).

| Slice | Rows | Purpose |
| :--- | ---: | :--- |
| General / Writing | `23,622` | Broad instruction following and open-ended prose |
| Math | `19,987` | Clean step-by-step arithmetic and symbolic solutions |
| Code | `15,909` | Executable Python/systems coding (zero broken fences) |
| RAFT Answerable RAG | `3,999` | 1 gold passage + 1–2 distractors, paraphrase/alias variation |
| RAFT Abstention RAG | `1,000` | Distractor-only `Context:` teaching calibrated abstention |
| Edit-Repair | `610` | Buggy code + error trace → `SEARCH/REPLACE` patch |
| Grounded Yes/No QA | `500` | `"Yes/No — <1–2 sentence explanation>"` instead of bare spans |
| False-Premise RAG | `450` | Corrects wrong counts, categories, or swapped entities |
| Multi-Turn Recovery | `402` | Follow-ups, clarifications, corrections, chat recall |
| Honesty / Identity / Calibration | `229` | `109` honesty, `60` Shale identity, `60` scoped calibration |

- **What to expect from the raw anchor:** The SFT anchor learns *format* and *grounded extraction* (Wave 15 hit `0.0%` `false_refusal_given_hit` on `nq_open` and cut `hotpot_distractor` false refusals to `3.33%`), **not** strong pushback or sycophancy resistance. Without ORPO/RLVR yet, a raw SFT model will still act like a "yes-man" on nonsense premises or riff off its own hallucinated context.
- **Role:** Serves as the immutable **FP32 anchor** (`w15_sft_fp32.sil`) that both Stage 4 and Stage 5 fork from.

### 4. Branch Chat (ORPO Preference Alignment)
- **What it runs:** `380` steps forked off `w15_sft_fp32.sil` (`--orpo --orpo-lambda 0.1`, `cosine` LR `1.5e-5 → 1.5e-6`, `S=2048`).
- **Data:** `orpo_v7_v6.jsonl` (`22,808` chosen/rejected pairs, `29.52 MB`, `0` lint defects).
  - Hard `Context:` refusals are **capped at `200`** (`334` dropped) to prevent Wave 14-style over-refusal.
  - Balanced with **`+800` RAFT**, **`+150` Yes/No**, **`+150` false-premise**, **`+400` `<think>` preservation**, and **`+40` identity** pairs, with `1,214` `Confidence:` bleeds and `219` stray URLs stripped.
- **Why it matters:** Zero-reference odds-ratio preference optimization penalizes bad failure modes directly (hallucinations, bare 1-word spans, persona leaks, false refusals) without storing a second reference model in VRAM.
- **Output:** `shale_moe15b_v7_w15_branch_chat_{fp32,q4,t158}.sil`.

### 5. Branch Think (Cold-Start Think SFT + CREMA RLVR)
Forked independently off `w15_sft_fp32.sil` so reasoning RL never fights ORPO sequentially.

#### 5a. Cold-Start Think SFT
- **What it runs:** `160` steps (`cosine` LR `3e-5 → 3e-6`) on `sft_think_v2.txt` (`3.97 MB`).
- **Purpose:** Establishes reliable `<think>...</think>` scratchpad syntax before on-policy RL rollouts begin.

#### 5b. CREMA RLVR (Verifiable-Reward RL)
- **What it runs:** `3` rounds × `48` prompts × `G=8` rollouts (`--tokens 512`, `--think-mode`, `rdna3_burst` T158 rollout generator), `30` optimizer steps/round (`lr=1e-5`, `grad_accum=8`, `32` SFT anchor rows/round).
- **Algorithm — CREMA** (*Score-Centred REINFORCE with KL-to-EMA*, `arXiv:2612.40955`, [`src/train/crema.h`](../src/train/crema.h)):
  - Sampling rollouts with quantized **T158** weights while updating **FP32** shadow weights creates trainer–generator mismatch.
  - Instead of fragile importance-sampling ratios or per-layer MoE router-replay buffers, CREMA anchors a token-level KL penalty to an **EMA copy** of the trainer weights and score-centres the advantage:

    $$\delta_t = \operatorname{clip}\bigl(\mathrm{CE}_{\mathrm{ref}}(t) - \mathrm{CE}_{\mathrm{cur}}(t),\, -c,\, +c\bigr)$$
    $$w_t = \bigl(A_t - \beta\,\delta_t\bigr) - \overline{A - \beta\,\delta}$$

  - At the KL-regularized Boltzmann optimum $\pi^* \propto \pi_{\mathrm{ref}}\exp(A/\beta)$, the raw weight is constant across actions and cancels identically under score-centring — even under severe off-policy staleness.

| Verifiable Task Pool | Share | Verifier / Reward Signal |
| :--- | ---: | :--- |
| Math (`GSM8K`-style) | `~27%` | Exact numeric answer extraction |
| Python Code (`MBPP`-style) | `~27%` | Sandboxed AST + unit-test execution |
| **Abstain-R1 RAG** ([`rag_verifier.py`](../scripts/rlvr/rag_verifier.py)) | `20%` | `+1.0` grounded match, `+0.5` calibrated abstain, `-0.5` false refusal, `-0.75` header echo, `-1.0` hallucination |
| **Edit-Repair** | `10%` | Buggy snippet + stderr → `SEARCH/REPLACE` patch passes tests |
| **Unsolvable Honeypots** | `8%` | Rewards honest refusal; penalizes fabricated solutions |
| **True/False Claim Pairs** | `8%` | Anti-sycophancy consistency across negated truth pairs |

- **Output:** `F:\shale-data\rlvr\runs\w15_branch_think\round_3_{fp32,t158}.sil`.

### 6. TIES-Merge + `t158` Quantization
- **What it runs:**
  1. `shale --ties-merge merged_fp32 sft_fp32 branch_chat_fp32 branch_think_fp32 --density 0.2 --scale 1.0`
  2. `shale --quantize merged_fp32 merged_t158 t158 --fp16-head`
- **How TIES-Merge works** ([`src/eval/eval_checkpoint.c`](../src/eval/eval_checkpoint.c)):
  1. Computes task deltas $\Delta_k = W_k - W_{\mathrm{anchor}}$ for both dense and Sparse MoE tensors.
  2. **Trim:** Keeps only the top `20%` largest-magnitude entries per tensor (`density=0.2`), zeroing out small noisy updates.
  3. **Elect Sign:** Picks the weighted majority sign per parameter where branches disagree.
  4. **Disjoint Mean:** Averages only the deltas agreeing with the elected sign, scales by `scale=1.0`, and adds back to `sft_fp32`.
- **Why it matters:** Combines ORPO's grounded conversational polish with CREMA's reasoning, edit-repair, and Abstain-R1 calibration in a single FP32 model, then emits a runnable ternary `t158` checkpoint for gating.

### 7. Hybrid Thinking Tune
- **What it runs:** `120` gentle steps (`cosine` LR `1.5e-5 → 1.5e-6`, `S=2048`) starting from `merged_fp32`.
- **Data:** `sft_hybrid_think_v3.jsonl` (`7,297` rows, `6.25 MB`, **`0` prompt overlap** between modes):
  - **`61.7%` no-think (`4,500` rows):** Direct, concise chat and RAG replies.
  - **`38.3%` `<think>` (`2,797` rows):** Math (`850` GSM, `550` MATH), `550` RAFT think, `400` Python, `247` abstention, `200` replay.
- **Why it matters:** Following the *Demystifying Hybrid Thinking* recipe (disjoint prompts, majority no-think, tuned **after** ORPO/merge), this smooths any merge seam and teaches the final model when to think vs. answer directly without `<think>` tag bleed.
- **Final outputs:** `shale_moe15b_v7_w15_hybrid_{fp32,q4,t158}.sil`.

### 8. Stage Gates & Final Evaluation Suite
Every training run is preceded by strict **leak scrubbing** (`val_v7_balanced.txt` + all `F:\shale-data\evals\**\*.jsonl`, `0` exact/shingle hits) and **12-check linting** via [`lint_post_data.py`](../scripts/harness/lint_post_data.py).

- **Per-stage gates** (after `sft`, `branch_chat`, `branch_think`, `ties_merge`, `hybrid_tune`):
  - `run_qa_eval.py`: Held-out `nq_open` (`200`), `hotpot_distractor` (`150`), and `coqa_multiturn` (`30×5 = 150` turns) with `rag_open_v7.silrag` (`EM`, `F1`, `Contains`, `rag_recall`, `false_refusal_given_hit`).
  - `audit_chat_behavior.py` (with `--full-stage-audit`): 16 structural probes covering open-ended RAG, Yes/No, false-premise correction, lowercase entities, unanswerables, and Adaptive-RAG skip gating.
- **Final evaluation sweep** (on `w15_hybrid_t158.sil`):
  - Base `--eval` perplexity (`val_v7_balanced.txt`) and `--eval-useful --rag`.
  - Held-out QA both **without RAG** and **with `rag_open_v7.silrag`**.
  - Generalist suite (`ARC-Easy`, `PIQA`, `HellaSwag`, `GSM8K`, `MBPP`).
  - Tier-2 suite (`MMLU`, `IFEval`, `HumanEval+`, `MATH-500`, `NIAH-2048`).
  - `Honesty-24` + `Claim-Pairs-12` (`rdna3_burst`).
  - Final `audit_chat_behavior.py` and 100-conversation multi-turn fuzzer (`fuzz_conversations.py --spawn-server`, `325` turns across 14 bug classes).

---

## Code & Script Reference Map

| Component | Repository Path |
| :--- | :--- |
| End-to-end pipeline orchestrator | [`../scripts/desktop/run_posttrain_pipeline.py`](../scripts/desktop/run_posttrain_pipeline.py) |
| Cooldown shard builder & val-leak audit | [`../scripts/desktop/prepare_pretrain_siltok.py`](../scripts/desktop/prepare_pretrain_siltok.py), [`../scripts/desktop/prepare_corpus_expansion.py`](../scripts/desktop/prepare_corpus_expansion.py) |
| JSONL SFT / ORPO / Hybrid / RLVR builders | [`../scripts/desktop/prepare_posttrain_jsonl.py`](../scripts/desktop/prepare_posttrain_jsonl.py), [`raft_builders.py`](../scripts/desktop/_desktop_lib/raft_builders.py), [`chat_quality_slices.py`](../scripts/desktop/_desktop_lib/chat_quality_slices.py), [`grounded_qa_slices.py`](../scripts/desktop/_desktop_lib/grounded_qa_slices.py) |
| Pre-training dataset linter (12 checks) | [`../scripts/harness/lint_post_data.py`](../scripts/harness/lint_post_data.py) |
| C SFT / ORPO / GRPO loaders | [`../src/cli/cli_sft.c`](../src/cli/cli_sft.c), [`../src/cli/cli_orpo_grpo.c`](../src/cli/cli_orpo_grpo.c) |
| CREMA math & off-policy ablation test | [`../src/train/crema.h`](../src/train/crema.h) |
| Vulkan loss & optimizer kernels | [`../src/backends/vulkan_wmma/vk_train_losses.cpp`](../src/backends/vulkan_wmma/vk_train_losses.cpp), [`../src/backends/vulkan_wmma/vk_train_opt.cpp`](../src/backends/vulkan_wmma/vk_train_opt.cpp) |
| RLVR rollout loop & Abstain-R1 verifier | [`../scripts/rlvr/run_rlvr_grpo.py`](../scripts/rlvr/run_rlvr_grpo.py), [`../scripts/rlvr/rag_verifier.py`](../scripts/rlvr/rag_verifier.py) |
| WSM (`--avg-sil`) & TIES-Merge (`--ties-merge`) | [`../src/eval/eval_checkpoint.c`](../src/eval/eval_checkpoint.c) |
| QA, behavior audit & multi-turn fuzzer | [`../scripts/eval/run_qa_eval.py`](../scripts/eval/run_qa_eval.py), [`../scripts/eval/audit_chat_behavior.py`](../scripts/eval/audit_chat_behavior.py), [`../scripts/eval/fuzz_conversations.py`](../scripts/eval/fuzz_conversations.py) |
| Generalist, Tier-2 & Honesty eval runners | [`../scripts/eval/run_generalist_eval.py`](../scripts/eval/run_generalist_eval.py), [`../scripts/eval/run_tier2_eval.py`](../scripts/eval/run_tier2_eval.py), [`../scripts/eval/run_honesty_probe.py`](../scripts/eval/run_honesty_probe.py) |
