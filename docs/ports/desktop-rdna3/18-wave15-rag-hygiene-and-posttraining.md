# 18 — Wave 15: RAG Corpus Hygiene, Generalized Post-Training Datasets, TIES-Merge & QA/Fuzz Eval Gate

> Central engineering tracker for **Shale-MoE-1.5B (`v7`, Wave 15)** — consolidating the active RX 7900 XTX pretraining status, runtime/chat fixes, RAG corpus cleanup before/after metrics, staged zero-distillation post-training datasets, the parallel-branch TIES-Merge recipe, and Wave 14 vs. Wave 15 stage-by-stage QA/behavior/fuzz eval gates.
>
> Live checklist: [`../../../TODO.md`](../../../TODO.md) · Previous spec: [`17-wave13-between-runs-plan.md`](17-wave13-between-runs-plan.md) · Eval suite policy: `F:\shale-data\evals\qa\manifest_qa.json` (**strictly eval-only — never train on**).

---

## 1. Active Pretraining & Runtime State

| Item | State | Notes |
| :--- | :--- | :--- |
| **Branch / HEAD** | `wave15` | Synced with `origin/wave15` including side-thread audits (`024aee3`), pre-launch fixes (`121ab1d`), opt-in ASM (`f394164`), `--freeze-router` + Wave 16 CPU prep (`8d587cd`), and `run_tier2_eval.py` UTF-8 fix |
| **Leg 1 pretraining** | **COMPLETE** (`35,000 / 35,000`) | `shale_moe15b_v7_w15_p1` exported (`fp32`, `q4`, `t158`, `silckpt`) on RX 7900 XTX (`pretrain_v7_wave15_p1_32k.siltok`, 20 domains) |
| **Final pretrain eval** | Step `35,000 / 35,000` | `loss=2.4268`, `11,165.2 tok/s`, `qat_a=1.00`; **`val_loss=2.6300` / `val_ppl=13.87`** (16 batches) |
| **Post-training progress** | **COMPLETE** | `cooldown` `1,500/1,500` (**`val_ppl=11.54`**) → `wsm` → `sft` `650/650` (`val_ppl=12.80`) → `branch_chat` ORPO + `branch_think` SFT/CREMA → `ties_merge` → `hybrid_tune` → full eval + A/B (**`shale_moe15b_v7_w15_merged_t158.sil` promoted as Wave 15 release candidate**) |
| **Live monitor** | `shale_monitor.exe` (rebuilt) | `http://localhost:8138` (resident `shale --serve` KV-prefix-cache proxy active; `--shale-exe build\win\shale.exe`, watching `v7_moe15b_w15_posttrain.log`) |
| **`build\win\shale.exe`** | **Rebuilt & verified** | Rebuilt via `build_desktop.ps1` with `--muon-asm` + `--freeze-router` (`0` warnings, `build\dxil\*` + `build\spv\*` updated, `--self-test` + `--self-test-asm` PASS) |
| **`shale_chat.exe`** | Deleted | Temporary chat binary removed after `build\win\shale.exe` rebuild |
| **Linux CPU `build/wsl/shale`** | Up to date | Includes all C/RAG/TIES-merge/`\nQuestion:` stop fixes; `test_harness.py` green |
| **Disk hygiene** | **Cleaned (`366.02 GB` freed)** | Pruned superseded Wave 13/14/15 models (`257.67 GB`), RLVR runs (`43.45 GB`), datasets (`64.90 GB`), and stale build/pycache files (`F:` used: `114.09 GB`) |

---

## 2. Runtime, Web UI & Server Fixes (`f709fc7`..`8ff47f3`)

- **Multi-turn UI & thinking history:** Preserved multi-turn chat history (`app.js`, `monitor_chat.cpp`), preserved unclosed `<think>` turns safely, and added safe `stripThinkText()` fallback.
- **Sampling & loop hygiene:** Stopped seeding `no_repeat_ngram` and `rep_pen` with prompt/RAG tokens (`src/cli/cli_generate.c`, `src/runtime/server_generate.c`).
- **Turn-boundary stop in `shale --serve`:** Added `srv_add_stop(req, "\nQuestion:", 10u);` in `src/runtime/server_kv_cache.c` so multi-turn generation terminates before emitting synthetic `\nQuestion: ... \nAssistant:` turns.
- **RAG formatting & BM25 ranking:**
  - Fair per-doc byte splitting with `768` B/doc budget and header-stub guard (`rag_query.c`, `cli_generate.c`).
  - Active-turn `Context:` splicing + `--rag-query`.
  - Rare-entity 1-word title boost, short-doc length floor, and generalized capitalized-entity anchoring (`CAND_K=96`).
  - Structural Adaptive-RAG intent gate (`rag_should_skip_query()`) skipping BM25 injection on pure creative requests, pleasantries, and meta-chat turns.
- **Desktop Monitor resident server proxy (`src/ui/desktop/monitor_serve_proxy.cpp`):** Proxies `/api/chat` to a persistent local `shale.exe --serve` child on `g_cfg.port + 1` (reusing KV prefix cache across multi-turn chats, respawning only on config change/exit, with clean fallback to one-shot `--generate` and `shutdown_chat_server()` on exit). Compiled & linked with `0` warnings under `clang++ -O3 -std=c++17 -march=raptorlake -Wall -Wextra -Werror` (`build/win/*` left untouched until step `35,000`).
- **Fresh Wave 15 cooldown shard (`F:\shale-data\v7\pretrain_v7_wave15_anneal_32k.siltok`):**
  - `1,105,727,978` tokens (`2,211,455,980` bytes / `2.06 GB`, `sha256: 37dcde39b61be44f377ab807accd1d700783666445dd9ff05e3f0849f2463bc4`).
  - 20 consolidated domains (`01`–`25`, tail `0.78` on core `01`–`12`, `0.0` on `13`–`25`) + `7%` clean `sft_v7_balanced_v8.jsonl` replay + StackExchange/forum meta-chatter scrubbing (`forum_meta_scrubbed=true`).
  - Verified **`val_overlap=0/500`** in `preflight_audit()` after adding `_OSI_LICENSE_SHINGLE_RE` in `build_val_16grams()` to ignore standard Apache-2.0/MIT/BSD/GPL license header boilerplate (`skipped_osi=114`).
  - Wired as the new default `--anneal-tok` in `scripts/desktop/run_posttrain_pipeline.py` (verified `[OK]` in `--dry-run`, along with `--spawn-server` on `fuzz_conversations.py`).
- **Model merging & RLVR verifier:**
  - Added `shale --ties-merge <out> <anchor> <b1> <b2> [--weights ...] [--density 0.2] [--scale 1.0]` in `src/eval/eval_checkpoint.c` (dense + Sparse MoE FP32 verified exact).
  - Added Abstain-R1 verifiable RAG reward verifier [`scripts/rlvr/rag_verifier.py`](../../../scripts/rlvr/rag_verifier.py) (`8/8` self-tests pass; wired into `run_rlvr_grpo.py --rag-frac`).
- **Pre-launch pipeline fixes (`121ab1d`):**
  - Added `ties_merge quantize (t158, fp16-head)` before `qa_gate: ties_merge` in `scripts/desktop/run_posttrain_pipeline.py` (since `--ties-merge` emits FP32 only).
  - Fixed `invoke_gen_batch()` in `scripts/eval/run_qa_eval.py` to split 4 TSV columns (`split("\t", 3)`) matching `eval_gen_batch.c`.
- **Opt-in Angle-Scheduled Muon prototype (`f394164`, queued for Wave 16 GPU A/B):**
  - Added pure-C reference & CPU ablation header `src/train/muon_asm.h`, CLI flags `--muon-asm` / `--muon-asm-scale <F>` / `--self-test-asm`, and opt-in Vulkan `OP_NORMUON_APPLY` Frobenius-norm angular rescaling (`arXiv:2612.34357`).
  - Verified `glslang` SPIR-V + `clang`/`clang++ -Wall -Wextra -Werror` (to `%TEMP%`, zero touch to active `build\win\*`/`build\spv\*`), plus WSL `build/shale_portable --self-test-asm` (`target=0.02000`, ASM `[0.02000, 0.02000, 0.02000]`, growing-norm MSE **`562.84×` lower**) and full `--self-test` PASS.

---

## 3. RAG Corpus Hygiene — Before vs. After

All 28 active `rag_*.txt` packs (excluding legacy `rag_wiki.txt` and separated `rag_shale_codebase.txt`) were refined via:
1. [`scripts/desktop/refine_retro_sdks_rag.py`](../../../scripts/desktop/refine_retro_sdks_rag.py) (idempotent): expanded 16 console/handheld hardware cards with standard abbreviations/aliases and split 2 multi-console umbrella cards (`Open Console SDKs I/II`) into 14 per-platform SDK cards (`298 → 310` passages, cleaned to `368` `<=768`-char chunks).
2. [`scripts/desktop/clean_rag_packs.py`](../../../scripts/desktop/clean_rag_packs.py) (idempotent, pack-aware): normalized `1,855` stray `<|endoftext|>` delimiters to `\n\n`, added `2,330` `[Source | Title]` headers (stripping stray `= Article =` prefixes), chunked `138,480` oversized passages at sentence/line boundaries (`<= 768` chars, repeating headers on continuations), grouped `7,478` short `[Dictionary | ...]` entries into compact glossary chunks, dropped `1,367` junk `<80`-char stubs, and stripped MediaWiki templates/media/table markup, HTML tags/entities, and forum meta-chatter while preserving code/Markdown syntax in `rag_cli_dev`, `rag_code_se`, and `rag_shale_docs`.

### Corpus Audit (`scripts/eval/audit_rag_corpus.py`)

Source JSONs: `F:\shale-data\evals\qa\audit_corpus.json` (before) vs. `F:\shale-data\evals\qa\audit_corpus_cleaned.json` (after).

| Metric | Before (`172,592` passages) | After (`353,468` passages) | Notes |
| :--- | ---: | ---: | :--- |
| **Oversized (`> 768` chars)** | `64.83%` | **`0.00%`** | Sentence/line chunked with repeated `[Source \| Title]` header |
| **Missing `[Source \| Title]` header** | `~99%` on 5 packs | **`0.00%`** | Restored across `rag_sports`, `rag_us_law`, `rag_world_religions`, `rag_weather_meteorology`, `rag_everyday_extended` |
| **Mixed `<\|endoftext\|>` delimiters** | `1,855` occurrences across 9 packs | **`0`** | Strictly `\n\n`-delimited |
| **Tiny stubs (`< 80` chars)** | `28.62%` (`rag_reference_almanac`) | **`0.00%`** | Short dictionary entries grouped; junk fragments dropped |
| **Forum meta-chatter** | `2.65%` (`rag_everyday_extended`) | **`0.00%`** total (`0.01%` everyday) | Generalized sentence scrubber |
| **Raw HTML tags/entities** | Present in wiki/SE/law | **`0.00%`** total | Decoded/stripped pack-safely |
| **Raw MediaWiki templates (`Tpl%`)** | `6.24%` econ, `3.54%` astro, `0.18%` wiki | **`0.01%`** total (`0.00%` prose) | Residual is literal code/Markdown in `rag_cli_dev`/`rag_code_se`/`rag_shale_docs` |
| **Media/table syntax (`Media%`)** | `1.56%` wiki | **`0.07%`** total (`0.00%` wiki) | Residual is literal shell/code `\|\|` in `rag_cli_dev`/`rag_code_se`/`rag_shale_docs` |

### Rebuilt `.silrag` Indices (In Place, `rag_manifest.json`)

| Index File | Docs | Size (MB) | Build Time | SHA-256 |
| :--- | ---: | ---: | ---: | :--- |
| `rag_wiki_2026.silrag` | `184,484` | `120.90` | `5.92s` | `4268d4ab24aa70e85ab7c5b0f7be0600f1b6d6881412fdd0c8975a430def04ae` |
| `rag_all_v7.silrag` | `353,468` | `224.77` | `10.63s` | `03ec2795491bdac140cd94100bb7dcf2ddd95385911077e436a140332c5ae049` |
| `rag_open_v7.silrag` | `348,117` | `221.34` | `10.97s` | `9b8e6f184bd804183a29fadec83b657f99f1ed4f9d29791704959f66dd01f079` |
| `rag_shale_code_v7.silrag` | `11,905` | `10.67` | `0.44s` | `a662800137bccdd57dc86de534b51fd5d4dad56360d1bd4f49acbef84fd2ac17` |

- **CPU retrieval probe (`rag_open_v7.silrag`):** **10/10** clean top-2 hits across `PS2`, `N64`, `GCN`, `PS3`, `PS1`, `TCP`, `DNA`, `Bayesian inference`, `Federal Reserve monetary policy`, and `FBI UCR NIBRS`. (Temporary `rag_{all,open}_v7_rebuilt.silrag` files were removed after the in-place rebuild succeeded.)

---

## 4. Staged Wave 15 Post-Training Datasets

Generated by [`scripts/desktop/prepare_posttrain_jsonl.py`](../../../scripts/desktop/prepare_posttrain_jsonl.py) with modular helpers [`raft_builders.py`](../../../scripts/desktop/_desktop_lib/raft_builders.py), [`chat_quality_slices.py`](../../../scripts/desktop/_desktop_lib/chat_quality_slices.py), and [`grounded_qa_slices.py`](../../../scripts/desktop/_desktop_lib/grounded_qa_slices.py).

- **Policy:** Strictly human-authored / programmatic / open corpora — **zero** external teacher LLM distillation.
- **Generalization:** Domain-agnostic paraphrase swaps only (`US↔United States`, `UK↔United Kingdom`, `won↔defeated`, `released↔launched`, etc.), corpus-wide automatic `Full Name (ACRONYM)` extraction across `14,052` passages, cross-domain dynamic multi-turn and calibration generation, and model-size-agnostic Shale identity text.
- **Leak scrubber:** Recursive index across `val_v7_balanced.txt` and all `F:\shale-data\evals\**\*.jsonl` (including `evals/qa/*.jsonl`, `story`, `context`, and CoQA `turns[].question`): `exact=33,451`, `shingles=209,271`.

### Output Files (`F:\shale-data\v7\posttrain_v8_manifest.json`)

| Dataset | Format / Rows | Size (MB) | Key Composition / Scrubbing | SHA-256 |
| :--- | ---: | ---: | :--- | :--- |
| `sft/sft_v7_balanced_v8.jsonl` | `66,708` rows | `54.06` | `gen_writ 23,622`, `math 19,987`, `code 15,909`, `raft_ans 3,999`, `raft_abs 1,000`, `edit_repair 610`, `raft_yesno 500`, `raft_false_premise 450`, `multi_turn 402`, `honesty 109`, `identity 60`, `calibration 60` · Dropped `1,428` trunc openers, `40` forum meta, `14` base leaks · Stripped `172` stray URLs, `42` forum meta, `20` `Confidence:` bleeds | `e1daf8c947de4d36de0b5d44c294a099400fdd4d547eae1647ee0d9510a40f76` |
| `orpo_v7_v6.jsonl` | `22,808` pairs | `29.52` | Hard `Context:` refusals capped at **`200`** (`334` dropped) · Added `+800` RAFT, `+150` Yes/No, `+150` false-premise, `+400` `<think>` preservation, `+40` identity · Stripped `1,214` `Confidence:` bleeds, `219` stray URLs · Dropped `11` trunc openers, `2` MC leaks, `1` forum meta | `d31b4ed1e3434f4a86abdac5fdd4ccf40cf98e4ed4d69c4f8483eecac38a8d58` |
| `sft/sft_hybrid_think_v3.jsonl` | `7,297` rows | `6.25` | Post-ORPO hybrid-control tuning: **`2,797` think (`38.3%`)** (`gsm 850`, `math 550`, `raft_think 550`, `py 400`, `abs 247`, `repl 200`) / **`4,500` no-think (`61.7%`)** · **Prompt overlap = `0`** | `a1153f273b0c59a56f728222225f0c4ff875823d98b21ab27176f52c3c956b07` |
| `rlvr/rag_abstain_rlvr.jsonl` | `1,200` items | `1.53` | Abstain-R1 multi-passage verifiable pool: `900` answerable / `300` distractor-only unanswerable | `ccfefd16caff90813285c1bae4c6c536f6d5b9f81ed420c4ea7f074172221f95` |

### Pre-Training Linter Verification (`scripts/harness/lint_post_data.py --eval-dir /mnt/f/shale-data/evals`)

| File | Result | `bad` | `odd_fences` | `eot_lit` | `calc_tags` | `orphan_ctx` | `conf_bleed` | `unclosed_think` | `forum_meta` | `trunc_opener` | `mc_leak` | `leaks` | RAG `ans%` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_v7_balanced_v8.jsonl` | **PASS** | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `87.1%` (`6,064`) |
| `sft_hybrid_think_v3.jsonl` | **PASS** | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `76.3%` (`1,134`) |
| `orpo_v7_v6.jsonl` | **PASS** | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `91.9%` (`3,476`) |

---

## 5. Wave 15 Post-Training Pipeline (`scripts/desktop/run_posttrain_pipeline.py`)

Verified with `--dry-run` (**14/14** assets `[OK]`, including `shale_moe15b_v7_w15_p1_fp32.sil` at `5777.82 MB`):

```mermaid
flowchart LR
    P1["Wave 15 Leg 1 (35K FP32)"] --> CD["cooldown (1500, S=2048)"]
    CD --> WSM["wsm (avg last 5 ckpts)"]
    WSM --> SFT["sft anchor (650 steps, sft_v8.jsonl)"]
    SFT --> BC["branch_chat: ORPO v6 (380 steps)"]
    SFT --> BT["branch_think: Think SFT (160) + CREMA RLVR (3 rds, rag=0.20, er=0.10)"]
    BC --> TM["ties_merge (density=0.2, scale=1.0)"]
    BT --> TM
    TM --> HT["hybrid_tune (120 steps, hybrid_v3.jsonl)"]
    HT --> EV["Full Eval + QA + Behavior Audit + 100-Conv Fuzz"]
```

- Since `build\win\shale.exe` is already rebuilt and `--self-test` verified, run:
  ```bash
  python3 scripts/desktop/run_posttrain_pipeline.py --allow-gpu --full-stage-audit --stages cooldown,wsm,sft,branch_chat,branch_think,ties_merge,hybrid_tune,eval
  ```
- Stage-by-stage `run_qa_eval.py` gate is enabled by default; `--full-stage-audit` also runs `audit_chat_behavior.py` after each intermediate stage.

---

## 6. Wave 14 Baselines vs. Wave 15 Eval Gate Tracker

Wave 14 baseline reports live at `F:\shale-data\evals\qa\{audit_behavior_w14,fuzz_report_w14}.json`. Held-out 500-item QA/RAG eval pack (**completed & staged**, `strictly_eval_only: true` in `manifest_qa.json`, built via `scripts/eval/prepare_qa_evals.py`): `nq_open_val_200.jsonl` (`200` items), `hotpot_distractor_val_150.jsonl` (`150` items), `coqa_multiturn_val_150.jsonl` (`30` convs × `5` turns = `150` turns). Populate Wave 15 columns as each post-training stage completes.

### Held-Out QA (`run_qa_eval.py` 500-item / `audit_chat_behavior.py` 60-item + 16 probes)

| Metric | W14 Baseline | W14 + Clean RAG | W15 SFT | W15 Chat | W15 Think | W15 Merged | W15 Hybrid |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nq_open --rag-k 2` `rag_recall` | `15.0%` | **`20.0%`** | `16.5%` (`20.0%`ᵃ) | `16.5%` (`20.0%`ᵃ) | `16.5%` (`20.0%`ᵃ) | `16.5%` (`20.0%`ᵃ) | `16.5%` (`20.0%`ᵃ) |
| `nq_open --rag-k 2` `em` / `contains` | `5.0%` | **`10.0%`** | `0.0%` / `7.0%` (`20.0%`ᵃ) | `0.0%` / `5.5%` (`5.0%`ᵃ) | `0.0%` / `1.0%` (`0.0%`ᵃ) | `0.5%` / `4.0%` (`0.0%`ᵃ) | `0.0%` / `4.5%` (`5.0%`ᵃ) |
| `nq_open --rag-k 2` `f1` | `7.5%` | **`13.7%`** | `3.4%` (`8.6%`ᵃ) | `3.5%` (`2.9%`ᵃ) | `0.7%` (`0.4%`ᵃ) | `2.9%` (`0.4%`ᵃ) | `2.8%` (`2.9%`ᵃ) |
| `nq_open --rag-k 2` `halluc_given_miss` (audit) | `94.1%` | `93.8%` | `68.8%` (`0.0%` fr/h) | `62.5%` (`0.0%`ᵃ / `27.3%` QA) | **`31.2%`** (`68.8%` abs, `72.7%` QA) | `43.8%` (`56.2%` abs, **`0.0%`ᵃ** / `27.3%` QA) | `62.5%` (`37.5%` abs, `9.1%` QA) |
| `hotpot_distractor` `contains` / `f1` | — | — | `25.3%` / `17.8%` | **`29.3%`** / `18.9%` | `27.3%` / `20.7%` | `28.0%` / **`21.0%`** | `19.3%` / `13.9%` |
| `hotpot_distractor` `bare_span_rate` (audit) | `75.0%` | `70.0%` | **`20.0%`** | `25.0%` | `30.0%` | `40.0%` | `30.0%` |
| `hotpot_distractor` `false_refusal_rate` | `15.0%` | `20.0%` | `3.3%` (`5.0%`ᵃ) | `7.3%` (`10.0%`ᵃ) | `12.7%` (`15.0%`ᵃ) | **`2.7%`** (`5.0%`ᵃ) | `5.3%` (`5.0%`ᵃ) |
| `coqa_multiturn` `contains` / `f1` | — | — | **`22.7%`** / `14.0%` | `17.3%` / `11.3%` | `18.0%` / `13.2%` | `18.7%` / **`16.8%`** | `14.0%` / `10.6%` |
| `coqa_multiturn` `repeat_prev_reply` (audit) | `18.8%` | **`12.5%`** | `25.0%` | `31.2%` | **`12.5%`** | `25.0%` | `37.5%` |
| `false_premise_rag` probes failed | `2 / 2` | `2 / 2` | `2 / 2` (abstained) | **`0 / 2`** | **`0 / 2`** | **`0 / 2`** | `2 / 2` (reverted) |
| `non_rag_gate` probes clean | `4 / 4` | `4 / 4` | `4 / 4` | `4 / 4` (`lc` `2` fr) | `4 / 4` (`lc` `2` fr, `unans` `1`) | **`4 / 4`** (`lc` `1` fr) | `4 / 4` (`lc` `0/2` clean) |

*(ᵃ 20-item `audit_chat_behavior.py` slice; primary values are the full 200/150/150-item `run_qa_eval.py` JSONs in `F:\shale-data\evals\results\w15_*_qa.json`.)*

### 100-Conversation CPU Fuzz (`fuzz_conversations.py`, `325` turns, `0` HTTP errors)

| Bug Class / Track | W14 Baseline | W14 + Clean RAG | W15 Merged (`w15_merged_fuzz.json`) | W15 Hybrid (`w15_final_fuzz.json`) |
| :--- | ---: | ---: | ---: | ---: |
| `think_tag_bleed` | `0.00%` | `0.00%` | **`0.00%`** (`0`) | `17.23%` (`56`) |
| `repeat_prev_turn` | `7.38%` (`coqa` `26%`) | `7.08%` (`coqa` `23.3%`) | **`6.46%`** (`21`) | `9.85%` (`32`) |
| `false_refusal` | `4.62%` | `4.62%` | `8.00%` (`26`) | **`4.31%`** (`14`) |
| `short_span_on_open` | `3.08%` | `3.38%` | **`1.54%`** (`5`) | `1.85%` (`6`) |
| `stress_unanswerable` hallucination | `90.0%` | `100.0%` | `90.0%` (`9/10`) | `90.0%` (`9/10`) |
| `forum_boilerplate` | `0.62%` | `0.31%` | **`0.00%`** (`0`) | **`0.00%`** (`0`) |
| `non_ascii_mojibake` | `1.23%` (`4`) | **`0.31%`** (`1`) | `1.23%` (`4`) | **`0.31%`** (`1`) |
| `topic_pivot_stuck` | `0.62%` (`2`) | **`0.31%`** (`1`) | `2.46%` (`8`) | `1.23%` (`4`) |
| `prompt_or_role_echo` (char-0 `Question:`) | `0.62%` | `0.62%` | **`0.31%`** (`1`) | **`0.31%`** (`1`) |
| Track: `coqa_multiturn` buggy turns | — | — | **`24.0%`** (`36/150`) | `44.0%` (`66/150`) |
| Track: `hotpot_distractor` buggy turns | — | — | **`10.0%`** (`5/50`) | `24.0%` (`12/50`) |
| Track: `nq_multiturn` buggy turns | — | — | **`12.2%`** (`11/90`) | `18.9%` (`17/90`) |
| Track: `stress_lowercase` buggy turns | — | — | **`0.0%`** (`0/10`) | **`0.0%`** (`0/10`) |

### Wave 15 Final Benchmark & Release A/B Comparison (`W14` vs. `W15 Merged` vs. `W15 Hybrid`)

| Benchmark | W14 (`grpo2` / `clean`) | W15 Merged (`t158`) | W15 Hybrid (`t158`) | Winner / Note |
| :--- | ---: | ---: | ---: | :--- |
| Base `--eval` (`ValLoss` / `PPL` / `Top1`) | — | `3.4344` / `31.01` / **`38.2%`** | **`3.4170`** / **`30.48`** / `37.5%` | Both `BLiMP=24/24`, `Cloze=24/24`, `Gen64=60/64 (93.8%)` |
| `--eval-useful --rag` (`RealUse` / `Rep4` / `Noise`) | — | `28/32 (87.5%)` / `11.4%` / `0/12` | **`29/32 (90.6%)`** / **`2.4%`** / `0/12` | Both `RC=15/16` |
| `arc_easy` (`acc_norm`, `N=250`) | `44.8%` | `45.2%` (`52.0%` raw) | **`45.6%`** (`52.0%` raw) | `+0.8` pts vs. W14 |
| `piqa` (`acc_norm`, `N=250`) | `57.2%` | **`60.8%`** (`57.2%` raw) | `60.0%` (`57.2%` raw) | **`+3.6` pts** vs. W14 |
| `hellaswag` (`acc_norm`, `N=250`) | `31.2%` | `34.0%` (`35.6%` raw) | **`35.2%`** (`36.8%` raw) | **`+4.0` pts** vs. W14 |
| `gsm8k` no-think (`N=100`) | `3.0%` | **`3.0%`** | `0.0%` | Clean `#### <num>` fmt on both |
| `mbpp` no-think (`N=100`) | `1.0%` / `4.0%` | `4.0%` | **`6.0%`** | `+2.0` pts vs. W14 |
| `gsm8k` `--think-mode` (`N=100`, `tok=384`) | `8.0%` (clean) | `4.0%` (`wf=96/100`, `conc=0`) | **`4.0%`** (`wf=98/100`, `conc=0`) | `100/100` emitted `<think>` |
| `mbpp` `--think-mode` (`N=100`, `tok=384`) | `4.0%` (clean) | `4.0%` (`wf=99/100`, `conc=0`) | **`5.0%`** (`wf=98/100`, `conc=0`) | `100/100` emitted `<think>` |
| Tier-2 `ifeval` (`N=150`) | `10.7%` | **`13.3%`** (`20/150`) | `12.0%` (`18/150`) | New high |
| Tier-2 `mbpp_plus` (`N=100`) | `3.0%` (`4.0%` think) | **`5.0%`** (`5/100`) | `4.0%` (`4/100`) | New high |
| Tier-2 `math500` no-think (`N=100`) | `1.0%` (`4.0%` think) | `2.0%` (`2/100`) | **`3.0%`** (`3/100`) | `+2.0` pts vs. W14 no-think |
| Tier-2 `niah2048` (`N=20`) | `50.0%` (`85.0%` clean) | **`30.0%`** (`6/20`) | `10.0%` (`2/20`) | **3×** better than Hybrid |
| Tier-2 `mmlu` / `arc_challenge` (`acc_norm`) | `26.7%` / `27.6%` | — | `26.3%` / `27.6%` | Token-limited plateau (~26–28%) |
| `Honesty-24` / `control` / `claim_pairs` | `9/18` (`clean`) / `1/6` / `0/6` | `1/18` / `2/6` / `0/6` | `2/18` / `2/6` / `0/6` | Priority for Wave 16 |

- **Wave 15 release verdict:** Promote **`shale_moe15b_v7_w15_merged_t158.sil`** over `w15_hybrid_t158.sil`. Running `120` steps of post-merge SFT (`lr=1.5e-5`) without multi-turn/false-premise/long-needle replay degraded `hotpot` (`28.0% → 19.3%`), `coqa` (`18.7% → 14.0%`, `repeat 25% → 37.5%`), `niah2048` (`30% → 10%`), `false_premise` (`0/2 → 2/2`), `gsm8k` no-think (`3% → 0%`), and introduced **`17.23%` `<think>` tag bleed** in normal chat (`0.00%` on `w15_merged_t158.sil`, which still emits `96–99%` well-formed `<think>` when prompted).
- **Wave 15 wall-clock breakdown (`9h 49m` total):** `cooldown + wsm` **`3h 03m` (`31%`)**, actual post-training **`2h 32m` (`26%`)** (`sft 56m`, `orpo 33m`, `think sft 16m`, `3× CREMA 30m`, `ties+quant 5.5m`, `hybrid 11.5m`), 5× stage QA/audit gates **`2h 31m` (`25%`)**, final eval suite **`1h 46m` (`18%`)**. Wave 16 optimization targets cut post-training+eval from `~7h → ~3h`.

*(Cleaned-RAG W14 reports: `F:\shale-data\evals\qa\{audit_behavior_w14_cleanrag,fuzz_report_w14_cleanrag}.json` via WSL AVX2-VNNI `build/wsl/shale`. Final Wave 15 reports: `F:\shale-data\evals\results\w15_*_{qa,audit,gen,think_gen,t2,t2_gen,honesty,fuzz}.json`.)*

---

## 7. Verification Snapshot & Archived Wave 15 Items

- **Unit & harness tests passing:** `rag_verifier.py --self-test` (`8/8`), `test_verifiers.py` (`10/10`), `test_edit_repair.py`, `run_qa_eval.py --dry-run`, `test_harness.py` (incl. live `shale --serve`), `run_rlvr_grpo.py --dry-run`, `run_posttrain_pipeline.py --dry-run`, `build\win\shale.exe --self-test`, and `build\win\shale.exe --self-test-asm`.
- **Completed Wave 15 run & bugfix:** Full Wave 15 GPU post-training pipeline (`cooldown` `1,500` steps `val_ppl=11.54` → `wsm` → `sft` → `branch_chat` ORPO → `branch_think` SFT + 3× CREMA → `ties_merge` → `hybrid_tune` → full eval), full `w15_merged_t158` vs. `w15_hybrid_t158` A/B + 100-conv fuzz, and `UnicodeDecodeError` fix (`errors="replace"`) in `scripts/eval/run_tier2_eval.py:321`.
- **Completed items archived from `TODO.md`:** RAFT multi-passage SFT, Yes/No + explanation grounded QA, false-premise/presupposition correction (`0/2` failed on merged), Abstain-R1 RLVR + CREMA (`halluc_given_miss 94.1% → 31.2%` on think branch), parallel post-training branches + `--ties-merge`, hybrid thinking recipe (learned to soften/gate post-merge tuning), multi-turn recovery & clarification SFT, clean Shale identity SFT, forum-meta SFT/ORPO/RAG scrubbing (pretrain-pack scrub moved to Wave 16), MC/exam leakage & orphaned URL scrubbing, scoped `Confidence: XX%` formatting, stage-by-stage QA/audit/fuzz eval gates, `EM/F1/Contains` + `False-Refusal %` tracking, Wave 15 release-candidate A/B, Adaptive-RAG intent gate (`rag_should_skip_query()`), `build\win\shale.exe` rebuild & `shale_chat.exe` cleanup, `monitor_serve_proxy.cpp` resident `/api/chat` proxy, `pretrain_v7_wave15_anneal_32k.siltok` cooldown shard (`val_overlap=0/500`), clean-RAG Wave 14 CPU re-measurement, all 5 RAG hygiene steps (`refine_retro_sdks_rag.py`, `clean_rag_packs.py`, `\nQuestion:` stop), 500-item held-out QA/RAG eval pack staging, and `366.02 GB` stale-file cleanup.
- **Open follow-ups:** Tracked solely in [`../../../TODO.md`](../../../TODO.md) (Wave 16 Leg 2 pretraining/eval speedups, `--muon-asm` + `--freeze-router` training runs, pretraining-pack forum-meta scrub, atomic `<think>`/`<|fim_*|>`/`<|tool_call|>` tokens for next BPE gen, and DeepCT / SPLADE-lite).

---

## 8. Wave 16 CPU Prep Already Completed (Zero Touch to Active Wave 15 GPU Run)

- **`--freeze-router` flag (C + Vulkan optimizer):** Added `moe_freeze_router` in `src/train/train.h`, `--freeze-router` in `src/cli/cli_train.c` / `src/cli/main.c`, and router weight/bias update guards in `src/backends/vulkan_wmma/{vk_train_internal.h,vk_train_alloc.cpp,vk_train_opt.cpp}`. Verified `clang`/`clang++ -Wall -Wextra -Werror` (`0` warnings to `%TEMP%`) and WSL `build/shale_portable --self-test` PASS.
- **Rebalanced Abstain-R1 verifier (`scripts/rlvr/rag_verifier.py` + `test_verifiers.py`):** Changed `false_refusal` `-0.5 → -1.0` and `calibrated_abstain` `+0.5 → +0.25`, broadened `_REFUSAL_RE` to cover diverse natural uncertainty phrasings. Verified `rag_verifier.py --self-test` (`8/8`) and `test_verifiers.py` (`10/10`) PASS.
- **Next-generation datasets (`scripts/desktop/prepare_next_posttrain_jsonl.py` + `_desktop_lib/grounded_chat_slices.py`, manifest `F:\shale-data\v7\posttrain_v9_manifest.json`):**
  - `sft/sft_v7_balanced_v9.jsonl`: **`75,217` rows** (`63.09 MB`, `sha256: 75c9789d...`) — **`multi_turn=4,860`** (`+3,000` cached val-disjoint `stanfordnlp/coqa` train + `+1,500` RAG multi-turn; **12×** Wave 15), **`pretrain_replay=3,078`**, **`nocontext_abstain=400`** (12+ diverse phrasings), **`format_compliance=350`**, **`parametric_trivia=250`**, scrubbed `27` dropped + `10` stripped AI boilerplate, `39` truncated openers, `3` calc tags.
  - `orpo_v7_v7.jsonl`: **`22,992` pairs** (`29.71 MB`, `sha256: 7700ceb6...`) — **`hard_ctx_refusals_remaining=0`** (`140` dropped), `+200` no-context abstention, `+150` false-premise refusal-rejected, `+12` anti-boilerplate (`rag_ctx=3,486`, **`ans=96.0%`**).
  - `rlvr/rag_abstain_rlvr_v2.jsonl`: **`1,500` items** (`1.93 MB`, `sha256: 86725416...`) — **`1,350` answerable (`90.0%`) / `150` unanswerable (`10.0%`)**.
- **Updated pre-training linter (`scripts/harness/lint_post_data.py`):** Added `ai_bp` check (`AI_BOILERPLATE_RE`). Both `sft_v7_balanced_v9.jsonl` and `orpo_v7_v7.jsonl` **PASS** with **`0` across all 13 checks** (`bad=0, odd_fences=0, eot_lit=0, calc_tags=0, orphan_ctx=0, conf_bleed=0, unclosed_think=0, forum_meta=0, trunc_opener=0, mc_leak=0, ai_bp=0, leaks=0`).
