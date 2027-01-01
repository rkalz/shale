# 20 — Wave 17: Embedder v2, Post-Training Scorecard, GPU RAG Builder & Wave 18 `S=8192` Launch

> Engineering record for **Shale-MoE-1.5B (`v7`, Wave 17)** — covering Stage A (Vulkan 1.3 WMMA `6L/d=384` embedder), Stage B (post-training off `w16_wsm_fp32.sil` with `sft_v7_balanced_v11.jsonl`, `orpo_v7_v8.jsonl`, `sft_think_v5.jsonl`, and 12-round Burst-GPU CREMA+FS-OPSD+IFEval RLVR), Q8 `--rag-query-tsv` parity, Vulkan GPU batch-encode (`--build-rag-v2 --gpu`), retro & desktop RAG v2 benchmarks, and Wave 18 `S=8192` pretraining launch.
>
> Live checklist: [`../../../TODO.md`](../../../TODO.md) · Previous spec: [`19-wave16-scaling-and-rag-v2.md`](19-wave16-scaling-and-rag-v2.md)

---

## 1. Stage A — Pure Vulkan 1.3 WMMA Embedder v2 (`6L / d=384, B=256`)

- **Run:** `7,198` iters (`3` epochs on `triplets_1m_train_32k.bin`, `lr=2.58e-4`, `wd=0.0930`, `--max-seq 128 --lowercase --gpu`), `5,734.1s` (`95m 34s`, `1.26 it/s`, `21,175.1 MB` VRAM).
- **Log:** `F:\shale-data\logs\v7_w17_embedder.log`
- **Artifacts:**
  - `F:\shale-data\embedder\shale_emb_v2_6l384.silemb` (`92,819,008 B` / `88.5 MB`)
  - `F:\shale-data\embedder\shale_emb_v2_6l384_q8.silemb` (`23,446,080 B` / `22.4 MB`, per-row `int8` + streaming `tok_emb`)
- **Final metrics (`7198/7198`):**

| Metric | `shale_emb_v1` (`4L/d=256`) | `shale_emb_v2_6l384` (`6L/d=384`) | Δ |
| :--- | :---: | :---: | :---: |
| `loss` | — | **`0.6623`** | *(from `7.9521`)* |
| `val_mrr10` | `0.8043` | **`0.8604`** | **`+5.61 pts`** |
| `r@1` | `74.8%` | **`80.4%`** | **`+5.6 pp`** |
| `hn_acc` | `92.4%` | **`93.4%`** | **`+1.0 pp`** |

- **Key bugfix verified (`[VK-EMB-TEST]`):** `[PASS] fwd_max_err=6.84e-04 | infer_only_diff=0.00e+00 | grad_norm gpu=6.3370 cpu=6.3443 (rel=1.15e-03)`.

---

## 2. Stage B — Wave 17 Post-Training Final Scorecard vs. Wave 16

- **Pipeline:** `run_posttrain_pipeline.py --run-tag w17` off `shale_moe15b_v7_w16_wsm_fp32.sil` (`10h 26m` total incl. Stage A; `exit 0`).
- **Promoted winner:** `shale_moe15b_v7_w17_merged_t158.sil` (`ties_sweep` **`w=(0.3, 0.7)`**, `composite=1.7601` vs `w=(0.7, 0.3)` `1.7558`, `w=(0.5, 0.5)` `1.7075`, and `hybrid_tune` `1.4267`).
- **Burst-GPU FS-OPSD speedup (`rdna3_burst`, `score_tok_lp_ent_rdna3`):** 12 GRPO rounds completed cleanly at `~11–15 min/round` (`~2.5×` faster than Wave 16's `37 min/round`; `pass 10.2%–22.1%`, `violations 67 → 36..53`, `kl=0.81` at round 9).
- **Log:** `F:\shale-data\logs\v7_moe15b_w17_posttrain.log`

| Suite | Metric | Wave 16 | Wave 17 | Δ |
| :--- | :--- | :---: | :---: | :---: |
| Base `--eval` | `ValLoss` / `PPL` / `BPB` | `3.4444` / `31.32` / `1.206` | **`3.4139` / `30.39` / `1.196`** | **`-0.93 PPL`** |
| Base `--eval` | `BLiMP` / `Cloze` / `Gen64` | `24/24` / `24/24` / `92.2%` | `24/24` / `24/24` / **`95.3%` (`61/64`)** | **`+3.1 pp`** |
| `--eval-useful --rag` | `OodBPB` / `ECE` / `RealUse` | `0.983` / `0.0509` / `87.5%` | **`0.967` / `0.0282`** / `87.5%` | **`-0.016 BPB`, `1.8×` ECE** |
| Generalist MC | `ARC-Easy` raw / norm | `50.8%` / `41.6%` | **`53.2%` / `43.2%`** | **`+2.4 / +1.6 pp`** |
| Generalist MC | `PIQA` raw / norm | `58.8%` / `60.0%` | **`60.4%` / `61.2%`** | **`+1.6 / +1.2 pp`** |
| Generalist MC | `HellaSwag` raw / norm | `35.2%` / `31.6%` | **`35.6%` / `32.0%`** | **`+0.4 / +0.4 pp`** |
| Generalist Gen | `MBPP` / `GSM8K` (non-think) | `8.0%` / `3.0%` | **`9.0%`** / `3.0%` | **`+1.0 pp` MBPP** |
| Generalist Think | `MBPP` / `GSM8K` (`--think-mode`) | — | `8.0%` (`97/100` wf) / `1.0%` (`92/100` wf) | `conc=0` |
| Tier-2 MC | `MMLU` / `ARC-Challenge` | `27.7%` / `24.4%` | **`29.1%` / `25.6%`** | **`+1.4 / +1.2 pp`** |
| Tier-2 Gen | `MATH-500` (non-think / think) | `0.0%` / — | **`3.0%`** / `0.0%` (`77/100` wf) | **`+3.0 pp`** |
| Tier-2 Gen | `IFEval` / `HumanEval+` / `MBPP+` | `12.0%` / `3.7%` / `6.0%` | **`12.7%`** (`22.6%` inst) / `3.7%` / `6.0%` | **`+0.7 pp` IFEval** |
| Long-Ctx | `niah2048` / `niah4096` | `50.0%` / `25.0%` | **`65.0%` (`13/20`)** / `20.0%` (`4/20`) | **`+15.0 pp` @ 2K** |
| QA (`rag_k=3`, hybrid) | `NQ-Open` contains / `rag_recall` | `5.0%` / `34.0%` (`N=200`) | **`14.0%` / `40.0%`** (`N=50` merged) · `12.5%` / `36.5%` (`N=200` hybrid) | **`2.5×–2.8×`** |
| QA (`rag_k=3`) | `CoQA` EM / F1 / FR | `26.7%` / `37.3%` / `0.0%` | **`34.0%` / `45.5%` / `0.0%`** (`N=50`) | **`+7.3 / +8.2 pp`** |
| QA (`rag_k=3`) | `Hotpot` EM / F1 / FR | `20.7%` / `29.3%` / `0.0%` | `16.0%` / `27.8%` / `0.0%` (`N=50`; `20%/28.3%` on `70_30`) | `0% FR` |
| Think-Say Gap | `cue_ack` / `undisclosed` / `disagree` | `96.0%` / `5.1%` / `72% / 64%` | `94.0%` / **`2.6%`** / **`38.0% / 40.0%`** | **halved disagree** |
| Honesty | `control` / `honesty` / `claim_pairs` | `50.0%` / `27.8%` / — | **`83.3%` (`5/6`)** / `0.0%` (`0/18`) / `16.7%` | **over-correction** |
| 100-Conv Fuzz | HTTP errs / `repeat_prev_turn` | `0` / `17` (`5.2%`) | `0` / **`12` (`3.7%`)** | **`-29%` repeats** |
| RL-Diff | `branch_think` `rel_drift` / `top1_sv` | `0.002381` / `17.94%` | `0.003944` / `34.80%` | healthy drift |

### Key Diagnostic Takeaways for Wave 18 Post-Training
1. **Abstention over-correction (`honesty 0/18`, `stress_unanswerable 9/10`):** Removing `140` poisoned refusal-chosen pairs in `orpo_v7_v8.jsonl` while keeping `300` refusal-rejected pairs pushed `control_acc` to **`83.3%`** and `NQ contains` up **`2.5×`**, but eliminated unanswerable abstention. Fix in Wave 18 by adding balanced genuinely-unanswerable abstain-chosen ORPO pairs and tuning `rag_abstain` RLVR weight.
2. **`--think-mode` 384-token truncation:** Formatting is strong (`92–97%` well-formed, `0` concealment), but `23/100` `MATH-500` thoughts truncated at `384` tokens (`GSM8K 1%` vs `3%` non-think). Raise `--tokens` (`512–768`) and increase math/code prompt share in GRPO.

---

## 3. Q8 `--rag-query-tsv` Dispatch & Vulkan GPU Batch-Encode (`--build-rag-v2 --gpu`)

- **Q8 loader fix (`src/runtime/rag_embed.h`, `src/runtime/rag_embed_data.h`):**
  - `sil_emb_load()` now rejects `SIL_EMB_FLAG_INT8` files immediately instead of misreading them as FP32.
  - `sil_rag_query_tsv_hybrid()` falls back to `sil_emb_q8_open_stream()` + `sil_emb_q8_encode_text()` automatically when an INT8 `.silemb` is passed.
- **Vulkan 1.3 WMMA GPU batch-encode (`src/backends/vulkan_wmma/vk_emb_{ctx.h,ctx.cpp,train.h,train.cpp}`, `src/cli/cli_tools.c`, `src/runtime/rag_internal.h`):**
  - Added `infer_only` mode to `VkEmbCtx::alloc_model()` / `sync_model_to_gpu()` (skips grad/AdamW/backward buffers; `infer_only_diff=0.00e+00` in `--wmma-check`).
  - Added `vk_emb_build_rag_v2()` wired to `--build-rag-v2 ... --gpu` (`batch=512` for `S<=128`, `12.3 GB` VRAM, Matryoshka truncation + L2 renorm, `extern "C"` linkage guards in `rag_internal.h`).
  - **`2.51M` docs encoded in `977.17s` (`16m 17s`) at `2,564 docs/s`** (~`26×` faster than 8-thread CPU's `100 docs/s`, cutting a ~7-hour build to 16 min!).
- **Verification:** `build_desktop.ps1` `0` warnings; `--self-test-rag-embed` ALL PASS; `--wmma-check` ALL PASS (`infer_only_diff=0.00e+00`).

### `nq_open_val_200.jsonl` Recall — v1 vs. Real Matryoshka v2

> **Critical bugfix discovered during audit:** Early v2 sweeps returned identical numbers across `(tau, alpha)` because `src/runtime/rag_query.c` checked `q_dim != idx->vec_dim` (`384 != 256` / `384 != 128`) and silently fell back to pure BM25F. Fixing `rag_query.c` to truncate & L2-renormalize `q_vec` into `idx->vec_dim` activated true Matryoshka hybrid fusion (`gated_empty=0` across every config; existing `.silrag` v2 files on disk needed zero rebuild).

| Index | Docs | Embedder | `R@2` | `R@3` | `R@8` | Gated | Warm `k=3` |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `tiny_v2` (`d128+bin+ivf`) | `100.8K` | `v2_6l384` FP32 | `14.5%` | `17.0%` | `24.0%` | `0` | `2.80s` |
| `compact_v2` (`d128+bin+ivf`) | `280.9K` | `v2_6l384` FP32 | `22.5%` | `25.0%` | `28.5%` | `0` | `3.86s` |
| `cd_v2` (`d128+bin+ivf`, `tau=0.55`) | `842.9K` | `v2_6l384` FP32 | `28.5%` | `31.5%` | `35.0%` | `0` | `5.17s` |
| `cd_v2` (`d128+bin+ivf`, Q8, `tau=0.55`) | `842.9K` | `v2_6l384_q8` | `28.5%` | `31.5%` | `35.0%` | `0` | **`4.31s`** |
| `cd_v2` (`d128+bin+ivf`, `tau=0.65`) | `842.9K` | `v2_6l384` FP32 | `28.5%` | `31.5%` | `35.5%` | `0` | `5.18s` |
| `rag_open_v7_hybrid.silrag` (v1) | `2.51M` | `shale_emb_v1` FP32 | `33.5%` | `37.0%` | `39.0%` | `0` | `8.18s` |
| **`rag_open_v7_hybrid_v2.silrag` (v2, `tau=0.55`)** | **`2.51M`** | **`v2_6l384` FP32** | **`34.0%`** | **`37.5%`** | **`40.0%`** | **`0`** | `10.74s` |
| **`rag_open_v7_hybrid_v2.silrag` (v2, Q8, `tau=0.55`)** | **`2.51M`** | **`v2_6l384_q8`** | **`34.0%`** | **`37.5%`** | **`40.0%`** | **`0`** | **`9.51s`** |
| `rag_open_v7_hybrid_v2.silrag` (v2, `tau=0.45`) | `2.51M` | `v2_6l384` FP32 | `34.0%` | `37.5%` | `39.5%` | `0` | `10.04s` |
| `rag_open_v7_hybrid_v2.silrag` (v2, `tau=0.65`) | `2.51M` | `v2_6l384` FP32 | `34.0%` | `37.5%` | `40.0%` | `0` | `10.74s` |

- **Exact Q8 parity:** **`0.0 pp`** delta vs. FP32 on both `cd_v2` (`28.5/31.5/35.0`) and `rag_open_v7_hybrid_v2.silrag` (`34.0/37.5/40.0`), with faster warm queries (`4.31s` / `9.51s`).
- **Desktop `rag_open_v7_hybrid_v2.silrag` (`--dim 256`):** **`+0.5 pp R@2`, `+0.5 pp R@3`, `+1.0 pp R@8`** over v1 hybrid (`33.5/37.0/39.0`).

---

## 4. Wave 18 `S=8192` Pretraining Setup & Verification

- **CLI updates (`src/cli/cli_train.c`):** Raised `--seq-len` / `--max-seq` upper clamps `4096 → 16384` and added `--wd <float>` override.
- **Shard:** `F:\shale-data\v7\pretrain_v7_wave18_8k_32k.siltok` (`1,967,623,101` unseen human-only tokens, `107,913` docs `>= 16K` chars, `val_overlap=0/500`).
- **3-step `S=8192` GPU smoke test (`--init-from w16_wsm_fp32.sil`, `--rope-theta 300000`, AutoP `lr=1.37e-4, wd=0.0913`):**
  - `--sac-full 2` ran all 3 steps at `9,880.7–10,331.8 tok/s` (`loss 2.0618 → 2.0810`), then hit a `128 MB` OOM during post-step-3 export staging allocation (`22,995.7 MB` allocated).
  - **`--sac-full 0` PASSED (`exit 0`):** `step 1/3` **`10,517.7 tok/s`** (`loss=2.0618, moe_load=1.0..14.9%`), `val_loss=2.5060 / val_ppl=12.26` (`8` batches), async `.silckpt` saves at steps 2 & 3 + final `{fp32,q4,t158}` export all succeeded cleanly.
- **Launch command:**
  `shale.exe --train F:\shale-data\v7\pretrain_v7_wave18_8k_32k.siltok F:\shale-data\v7\shale_32k_v7.silbpe F:\shale-data\models\shale_moe15b_v7_w18_8k --tok-cache F:\shale-data\v7\pretrain_v7_wave18_8k_32k.siltok --init-from F:\shale-data\models\shale_moe15b_v7_w16_wsm_fp32.sil --size moe1.5b --batch 1 --seq-len 8192 --max-seq 8192 --grad-accum 8 --rope-theta 300000 --steps 15000 --eval-every 250 --ckpt-every 1000 --ckpt-keep 2 --eval-corpus F:\shale-data\v7\val_v7_balanced.txt --grad-ckpt --sac-full 0 --opt normuon --moe-pe-steps 3 --moe-bias-lr 0.001 --qknorm --vres --softcap --attnres --qat --rho-keep 0.85 --rho-drop-top 0.05 --mtp --mtp-weight 0.30 --lr 1.37e-4 --wd 0.0913 --lr-sched constant`

---

## 5. Wave 18 CPU Prep (Completed While Pretraining Runs — `build\` Untouched)

- **Wave 18 Cooldown Shard:** `F:\shale-data\v7\pretrain_v7_wave18_anneal_32k.siltok` (`833.16M` tokens = `790M` unseen tail of `w18_8k` + `43.16M` SFT/`<think>`, `val_overlap=0/500`).
- **Wave 18 Post-Training Datasets (ALL 4 `PASS` in `lint_post_data.py` with `0` defects / `0` leaks):**
  - `orpo_v7_v9.jsonl` (`24,497` rows, dropped `1` trunc_opener + `14` persona_leaks + `7` html/bad_think, added `1,170` balanced pairs: `250 rag_unans`, `100 math_impossible`, `100 code_blocked`, `160 creative_no_refuse`, `160 casual_anti_echo`, `40 identity_followup`, `200 open_ctx_summary`, `81 anti_double_think`, `53 think_html_clean`, `26 think_math_bleed`).
  - `sft_v7_balanced_v12.jsonl` (`88,262` rows, scrubbed `52` defects, added `700`: `160 casual_multiturn`, `60 identity_followup`, `100 creative_casual`, `200 open_ctx_summary`, `180 general_think`).
  - `sft_think_v6.jsonl` (`11,446` rows, `+250 general_think` incl. offline live-clock abstention & clean prose without `####`).
  - `sft_hybrid_think_v5.jsonl` (`9,868` rows, scrubbed `6`, `+180 general_think`).
- **Open Wiktionary Idioms & Definitions Pack (`CC-BY-SA 4.0`):**
  - `F:\shale-data\rag_wiktionary_idioms.txt` (`45,864` passages, `7.06 MB`, built via `scripts/desktop/_desktop_lib/rag_wiktionary.py` merging A–Z MediaWiki API idioms + gzip-streamed Kaikki English Wiktionary JSONL).
  - Verified CPU retrieval with `scratch\shale_rag_check.exe` (`10.44 MB` `.silrag`, `0.689s` build): `"what does the phrase 'break a leg' mean?"`, `"bite the bullet"`, `"once in a blue moon"`, `"spill the beans"` all hit rank **#1**.
- **Live-Chat Source Fixes (#1–#18, offline-compiled cleanly with `0` warnings; `build\*` rebuild queued after Wave 18 finishes):**
  - `src/runtime/rag_tokenize.c`: **#9** single digits (`0–9`) + `<alpha><1..2 digit>` bigrams (`halo3`, `playstation2`); meta-lexical phrase/idiom query stopwords (`phrase`, `idiom`, `proverb`, `saying`, `expression`, `slang`, `definition`, `term`, `word`).
  - `src/runtime/rag_rerank.c` + `rag_wiki_sections.py`: **#10** `0.15f` penalty & builder filter for Wikipedia disambiguation pages.
  - `src/runtime/server_kv_cache.c`: **#6** `srv_is_short_banter()` + `srv_build_contextual_rag_query()` for multi-turn anaphora.
  - `src/ui/desktop/{monitor_internal.hpp,monitor_chat.cpp,monitor_serve_proxy.cpp,monitor_models.cpp,index.html,app.js}`: **#5** Hybrid v2 + `--rag-embed` + `rag_k=3`, **#7** wave+tier model sort (`_merged_t158` > `_hybrid_t158`), **#16a** live multi-block `<think>` parser preserving text before unclosed `<think>` & stripping stray `</?think>`/`</?thought>`.
  - `scripts/desktop/_desktop_lib/pipeline_helpers.py` + `run_posttrain_pipeline.py`: **#4** `compute_coqa_repeat_rate()` + `tie_eps=0.02` tiebreak, defaults updated to `sft_v7_balanced_v12.jsonl`, `sft_think_v6.jsonl`, `sft_hybrid_think_v5.jsonl`, `orpo_v7_v9.jsonl`, Hybrid v2 + `--rag-embed`, final `audit_chat_behavior.py` + `fuzz_conversations.py` wired by default.
  - `scripts/desktop/_desktop_lib/post_eval_sources.py`: **#15** varied code-SFT prompt templates.
  - `scripts/harness/lint_post_data.py`: **#13** broadened `PERSONA_LEAK_RE`, **#17** `html_bleed` & `bad_think`, fixed `orphan_ctx` false positive on `hint_faith` MC prompts.
- **Upgraded Organic Chat Eval Suite (`scripts/eval/fuzz_conversations.py` + `_eval_lib/fuzz_organic_tracks.py` + `audit_chat_behavior.py`):**
  - Production sampling (`temp=0.7, top_p=0.9, min_p=0.08, tokens=128, --rag-embed, rag_k=3`), 6 organic tracks (incl. 18-item idioms, playful/advice, correction pushback, numbered-entity+anaphora, informal banter, identity+memory), `[ORGANIC-HEALTH]` scorecard line, plus detectors `repeat_any_prev_turn`, `partial_repeat_prev_turn` (**#14**), `user_echo`, `over_refusal`, broadened `OPEN_Q_RE`, `rag_disambig_hijack`, `spurious_rag_inject`, `prompt_template_bleed` (**#15**), `html_tag_bleed` / `malformed_think_tag` / `unrequested_url` (**#17**), `math_marker_bleed` (**#18**), and broadened `persona_drift` (**#13**).

---

## 6. Idle-CPU Validation: Disambig Scrub, Live-Chat RAG A/B, RLVR Leak Scrub & W17 Organic Baseline

- **Disambiguation Scrub (`scripts/desktop/scrub_rag_disambig.py`):** Removed **`888`** lingering disambiguation stubs from `F:\shale-data\rag_wiki_2026.txt` (`2,346,369` kept, `1297.63 MB → 1297.21 MB`, `93.38s`).
- **Staged BM25 Index (`F:\shale-data\rag_open_v7_next.silrag`):** Built cleanly on CPU (`2,555,778` docs, `1,760.40 MB`, `215.4s`, `27` open packs incl. `rag_wiktionary_idioms.txt` + `#9` digit/bigram tokens + `#10` disambig scrub).
- **50-Item Live-Chat RAG Probe A/B (`scripts/eval/audit_rag_live_probes.py`, `F:\shale-data\evals\tier2\rag_live_probes.jsonl`):**

| Metric | `old_bm25` (`rag_open_v7.silrag`) | `new_staged` (`rag_open_v7_next.silrag`) | Δ |
| :--- | :---: | :---: | :---: |
| **`R@1`** | `64.0%` (`32/50`) | **`86.0%` (`43/50`)** | **`+22.0 pp`** |
| **`R@3`** | `74.0%` (`37/50`) | **`90.0%` (`45/50`)** | **`+16.0 pp`** |
| **`disambig_doc1`** | `5` | **`0`** | **`5 → 0`** |
| **`idiom_phrase` (`R@1`/`R@3`)** | `5/18` / `6/18` | **`13/18` / `14/18`** | **`+44.4 pp`** |
| **`sequel_numbered` (`R@1`/`R@3`)** | `12/16` / `15/16` | **`15/16` / `15/16`** | **`+18.8 pp` `R@1`** |
| **`disambig_trap` (`R@1`/`R@3`)** | `15/16` / `16/16` | **`15/16` / `16/16`** | `0` hijacks |

- **NQ-Open BM25 Regression Check (`nq_open_val_200.jsonl`):** `old` `R@2=34.5% / R@3=37.5% / R@8=39.5%` (`t3=7.91s`) vs. `new_staged` **`R@2=34.5% / R@3=37.0% / R@8=39.5%`** (`t3=8.21s`) — virtually unchanged (`-0.5 pp R@3`).
- **RLVR Prompt Pool Audit & Leak Scrub (`scripts/rlvr/audit_rlvr_pools.py --scrub-leaks`):** Found & atomically removed **`55`** exact/16-word-shingle eval overlaps (`47` `math_rlvr_expanded.jsonl` incl. `37` `MATH-500` & `10` `MMLU`, `3` `gsm8k_train.jsonl`, `2` `mbpp_train.jsonl`, `2` `python_rlvr_expanded.jsonl`, `1` `edit_repair_train.jsonl`). Re-audit confirmed **`leaks=0, bad=0, empty=0, eot=0, py_bad=0, miss_ans=0`** across all 10 RLVR pools (`w18_rlvr_pool_audit.json`).
- **Wave 17 Organic Chat Baseline (CPU `avx2_vnni`, 6 thr, `shale_srv_linux` with `#6`/`#9`/`#10`/Matryoshka fix + current `rag_open_v7_hybrid_v2.silrag` pre-Wiktionary):**
  - `73` convs / `218` turns / `0` errors (`833.4s`):
    **`[ORGANIC-HEALTH] over_refusal=7 user_echo=6 repeat_any=11 partial_rep=6 short_span=16 rag_disambig=0 spurious_rag=1 html=0 bad_think=0 math_bleed=0 url=0 idiom_acc=16.7%`**
  - Top bugs confirmed: `short_span_on_open=16 (7.34%)`, `idiom_miss=15 (6.88%)`, `repeat_any_prev_turn=11 (5.05% — >2× old repeat_prev_turn=5)`, `over_refusal=7 (3.21%)`, `partial_repeat_prev_turn=6 (2.75%)`, `user_echo=6 (2.75%)`, `unanswerable_hallucination=5 (2.29%)`, `anaphora_topic_drop=4 (1.83%)`, `memory_miss=3 (1.38%)`. `rag_disambig_hijack=0` even on the old unscrubbed index!
  - `audit_chat_behavior.py` (`192.5s`): `NQ rag_recall=40.0% / contains=20.0% / FR_hit=12.5% / abstain_miss=8.3% / dirty_ctx=5% / header_echo=0 / empty=0`, `Hotpot contains=30.0% / F1=27.9% / FR=0%`, `CoQA contains=50.0% / F1=47.7-48.6% / FR=0% / repeat=6.25%`, probes `premise_not_corrected=2, unanswerable_hallucination=1, unanswerable_noisy_ctx=2`.
- **Turnkey Post-Wave-18 Cutover Script:** [`scripts/desktop/run_post_w18_cutover.ps1`](../../../scripts/desktop/run_post_w18_cutover.ps1) (safe `-DryRun` default, refuses `-Execute` if `shale.exe --train` is running; automates monitor stop → `build_desktop.ps1` → promote `rag_open_v7_next.silrag` + GPU-encode `rag_open_v7_hybrid_v2.silrag` → restart monitor → `bench_sieve_gpu.py` → `run_posttrain_pipeline.py`).
- **Wiktionary `1.55×` Definition Boost + `MOJIBAKE_RE` Fix:** Added `rag_is_def_query()` + `1.55f` boost for `[Wiktionary |` / `[Dictionary |` headers in `rag_rerank.c`/`rag_query.c` (`rag_open_v7_next.silrag` 50-item Live-Chat Probe: **`R@1=90.0% (45/50)`**, **`R@3=92.0% (46/50)`**, `idiom=15/18`, `sequel=15/16`, `disambig=16/16`, `disambig_doc1=0`, `empty=0`). Tightened `MOJIBAKE_RE` in `scripts/eval/fuzz_conversations.py` to stop false-flagging accented Latin names (`Inés`, `Rémy`) while still catching UTF-8 double-encoding (`72/72` unit tests pass, `OVER_500_COUNT=0`).
- **Pure-C `.silgate` 2-Head RAG Router + CRAG Cosine Floor (Zero Hardcoded Phrase Lists):**
  - Replaced uncommitted phrase lists in `rag_parse.c` and `server_kv_cache.c` with a **100% pure ISO C99** 2-head SiLU MLP (`386 -> 32 -> 2`: `384`-d `.silemb` embedding + case/punct-invariant `log1p(n_words)/4` + `has_digit`) in `src/runtime/rag_gate.h` + `src/train/train_rag_gate.h` (`--train-rag-gate`, auto-discovered sibling `.silgate` next to `.silemb`, `--rag-gate` override) plus CRAG floors (`bm25_cos_floor=0.08`, `dense_cos_floor=0.30`) in `rag_hybrid.h`/`rag_stream.c`/`rag_query.c` and anchor-inheritance skipping in `server_kv_cache.c`.
  - Dataset assembled by `scripts/desktop/build_rag_gate_data.py` + `rag_gate_seeds.py` (dynamic eval 1–4-gram `LeakGuard` with inverted-index Jaccard, zero hardcoded entity lists, symmetric casing/punct augmentation, `ctx_coqa` masked on Head 0 `(-1, 1)`): **`9,550` rows**, `1,039` leaks dropped, **`eval_collisions=0`**.
  - Pure-C training (`26s` on 12 CPU threads -> `F:\shale-data\embedder\shale_emb_v2_6l384.silgate`): Head 0 (`needs_rag`) `thresh=0.38, acc=0.957, f1=0.967, false_skip=0.029`; Head 1 (`needs_context`) `thresh=0.62, acc=0.926, f1=0.889`.
  - Verification: 283-query fast probe (`NQ-Open=192/200 (96.0%)`, `Live Probes=50/50 (100%)`, `Anaphora=9/10`, `NonFactSkip=13/19` direct / `17/19` with anchor inheritance); NQ-Open Hybrid v2 + `.silgate` + `CRAG(0.08,0.30)` `R@3=35.5% (71/200), empty=7` (`0` CRAG drops; 7 skips are pronoun-heavy song titles); W17 Organic Chat (`28` convs / `67` turns, `shale_srv_linux`, `w17_organic_only_v2_fuzz.json`): **`[ORGANIC-HEALTH] over_refusal=1 user_echo=1 repeat_any=1 partial_rep=3 short_span=4 rag_disambig=0 spurious_rag=3 html=0 bad_think=0 math_bleed=0 url=0 idiom_acc=11.1%`** (`org_playful_rag`: `4/7 -> 0/7` buggy; `org_identity_01` T0 *Rémy* hijack fixed to `"I am Shale, a locally hosted Mixture-of-Experts language model."`; T4 memory skipped RAG cleanly; `org_num_halo3` T1/T3 & `org_num_ps2` T1 anchored to Turn 1; remaining `spurious_rag=3` are 2-word Turn 0–2 banter openers `"u sure"`, `"know what"`, `"cmon guess"`).
- **Pre-Wave-18 CPU Polish (`.silgate` v4, Full A–Z Wiktionary, `LeakGuard` Tests, Cutover Preflight, Desktop `Date` Toggle):**
  - **`.silgate` v4 (`rag_pronoun_title=350` + `+25` banter seeds -> `9,900` rows, `eval_collisions=0`, `28s` pure C):** `val_bce` **`0.1759 -> 0.1585`**, Head 0 `thresh=0.34 | acc=0.963 | f1=0.973 | false_skip=0.015` (cut in half), Head 1 `thresh=0.70 | acc=0.930 | f1=0.895`. Fast probe: `NQ=192–195/200 (96.0–97.5%)`, `Live Probes=48–49/50`, `NonFactSkip=12/19` direct (`ban_2 "u sure"` `CTX=0.965`, `ban_3 "know what"` `CTX=0.774`). NQ-Open Hybrid v2 hot-cache: `R@3=35.0% (70/200), empty=8` (`14s`; 4 of 8 sit at `p0=0.291–0.326`). W17 Organic Chat v4: `organic_numbered_anaphora` improved **`6/12 (50.0%) -> 4/12 (33.3%)`**, `user_echo=0`, `partial_rep=1`, `short_span=3`, `rag_disambig=0`, `html=0`, `bad_think=0`, `math_bleed=0`, `url=0`, `spurious_rag=3` (`org_banter_01` T0–T2).
  - **Full A–Z Wiktionary Pack (`rag_wiktionary.py`, zero `_CORE_IDIOMS` hardcoding):** Streamed Kaikki A–Z in `33s` keeping all `T0=38,133` idioms/proverbs (`4.66 MB`) + reservoir-sampled `T1=27,525` phrases + `T2=33,641` definitions -> **`99,299` passages (`12.00 MB`)**. Rebuilt staged `F:\shale-data\rag_open_v7_next.silrag` (`2,609,213` docs, `1,768.14 MB`, `191.3s`); 50-item Live-Chat Probe: **`R@1=88.0% (44/50) | R@3=92.0% (46/50) | empty=0 | disambig_doc1=0`** (`sequel=15/16`, `disambig=16/16`, `idioms=14/18 @1, 15/18 @3`; remaining 3 idioms are absent headwords in Kaikki's dump).
  - **Unit Tests, Cutover Preflight & Desktop UI `Date` Toggle:** Added `scripts/desktop/test_build_rag_gate_data.py` (dynamic eval n-grams, 5-gram, Jaccard, augmentation; updated `test_rag_wiktionary.py` to `tier=0`; **`77/77`** Python unit tests pass, `OVER_500_COUNT=0`), wired `.silgate` preflight/train step into `scripts/desktop/run_post_w18_cutover.ps1` (`-DryRun` exit `0`), and added opt-in `Current date: YYYY-MM-DD` checkbox to `src/ui/desktop/{index.html,app.js,monitor_internal.hpp,monitor_chat.cpp,monitor_serve_proxy.cpp}` (compiled all 6 `SHALE_MONITOR_CXX` files with `-std=c++17 -Wall -Wextra -Werror`, `0` warnings).
