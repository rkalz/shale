# Shale TODO

## Wave 15 Post-Training Research Roadmap

- [ ] **RAFT multi-passage SFT** (*Zhang et al.*) — Pair 80% of RAG SFT examples with 1 gold passage + 1–2 distractors and 20% with distractors only; include open-ended summaries (`"Tell me about X"`, `"What can you tell me about X?"`) and paraphrase/abbreviation variations (data staged in `sft_v7_balanced_v8.jsonl`; ready for Wave 15 GPU run).
- [ ] **Yes/No + explanation grounded QA SFT** (e.g., BoolQ-style `"Is X a Y?"` / `"Does X...?"`) — Answer `"Yes/No — <1–2 sentence grounded explanation>"` instead of copying a bare noun span from `Context:` (500 SFT + 150 ORPO pairs staged; ready for Wave 15 GPU run).
- [ ] **False-premise / presupposition-correction RAG SFT** (*FalseQA / FreshQA* pattern) — Include questions with wrong counts, categories, or swapped entities over `Context:` so the model corrects the premise from the passage instead of forcing a broken answer or refusing (450 SFT + 150 ORPO pairs staged; ready for Wave 15 GPU run).
- [ ] **Abstain-R1 RLVR** — Train calibrated RAG abstention with CREMA using [rag_verifier.py](scripts/rlvr/rag_verifier.py) (`+1.0` grounded match, `+0.5` calibrated abstain, `-0.5` false refusal, `-0.75` header echo, `-1.0` hallucination/wrong answer) and dial down hard SQuAD-v2 unanswerable ORPO pressure (`rag_abstain_rlvr.jsonl` 1,200 items + `run_rlvr_grpo.py --rag-frac` wired, ORPO refusals capped at 200; ready for Wave 15 GPU run).
- [ ] **Parallel post-training branches + TIES-Merging (`--ties-merge`)** — Branch `Chat+RAFT+ORPO` and `Think+Math/Code RLVR` off the same Wave 15 FP32 SFT anchor and merge deltas with `shale --ties-merge <out> <anchor> <b1> <b2> --density 0.2 --scale 1.0` to prevent cross-stage forgetting (orchestrator staged in `run_posttrain_pipeline.py`; ready for Wave 15 GPU run).
- [ ] **Hybrid thinking recipe** (*Demystifying Hybrid Thinking*, Sui et al.) — Keep think vs. no-think prompts disjoint, use a majority of clean no-think data, run hybrid-control tuning **after** ORPO, and reserve atomic `<think>`/`</think>` special tokens in the next BPE generation (`sft_hybrid_think_v3.jsonl` 7,297 rows, 61.7% no-think / 38.3% think, 0 overlap + 400 `<think>` ORPO pairs staged; ready for Wave 15 GPU run).
- [ ] **Multi-turn recovery & clarification SFT** (*LLMs Get Lost in Multi-Turn*, Laban et al.) — Add 2–4 turn conversations covering follow-ups, clarifications, corrections, and chat recall/summarization (`"What have we talked about?"`, `"Tell me more"`) (402 rows staged in `sft_v7_balanced_v8.jsonl`; ready for Wave 15 GPU run).
- [ ] **Clean Shale identity SFT (50–100 pairs)** — Eliminate web-writer persona leakage on `"Who are you?"` and clearly state offline local capabilities (60 SFT + 40 ORPO pairs staged; ready for Wave 15 GPU run).
- [ ] **Filter StackExchange / forum meta-chatter** — Strip boilerplate like *"don't have the reputation"*, *"not sure my title is ideal"*, *"marked as duplicate"*, *"upvote"*, and *"accepted answer"* from SFT/pretraining packs so forum noise stops leaking into chat (filtered & linted to `forum_meta=0` in SFT v8 / ORPO v6 / Hybrid v3; pretraining pack scrub pending next corpus rebuild; caught in 100-conv fuzz: `nq_23 T2`, `coqa_25 T2`, `un_00 T2`; `2.65%` of `rag_everyday_extended.txt`).
- [ ] **Strip MC / exam option leakage (`"Option A."`) & orphaned URL fragments** — Scrub bare exam labels and stray URLs from open-ended SFT (100-conv fuzz caught `nq_14 T2` → `"Option A."`, `nq_17/26 T2` → `"ISE"`, `nq_23 T2` → stray blog URL).
- [ ] **Scope `Confidence: XX%` calibration formatting** — Restrict confidence suffixes strictly to uncertainty/QA prompts so they do not bleed into creative/general chat (stripped 1,214 ORPO / 20 SFT bleeds, added 60 scoped calibration rows, linted `conf_bleed=0`).
- [ ] **Stage-by-stage eval gate** — Run `scripts/eval/run_qa_eval.py`, `scripts/eval/audit_chat_behavior.py`, and `scripts/eval/fuzz_conversations.py` after every post-training stage (wired into `run_posttrain_pipeline.py`). Wave 14 baselines: `nq_open` `rag_recall=15%`, `hallucination_given_miss=94.1%`; `hotpot` `bare_span_rate=75%`, `false_refusal=15%`; `coqa` `repeat_prev_reply=18.8%`; 100-conv fuzz (`325` turns, `0` HTTP errors) `repeat_prev_turn=7.38%`, `false_refusal=4.62%`, `short_span_on_open=3.08%`, `stress_unanswerable=90.0%` hallucination.

## Runtime / Monitor Follow-Ups

- [x] **Adaptive-RAG intent gate** — Added `rag_should_skip_query()` in `src/cli/cli_generate.c` to skip BM25 injection on pure creative requests, pleasantries, and meta-chat turns.
- [ ] **Rebuild `build\win\shale.exe` after Wave 15 training finishes** — Fold the RAG/n-gram/multi-turn fixes, BM25 rare-entity title boost, Adaptive-RAG gate, and `--ties-merge` into the main binary and drop temporary `build\win\shale_chat.exe`.
- [ ] **Optional: Proxy Desktop Monitor `/api/chat` to resident `shale --serve`** — Reuse KV prefix cache across multi-turn chats instead of re-prefilling via `shale.exe --generate`.

## RAG Pack Hygiene (Next `.silrag` Rebuild)

- [x] **Index-time alias expansion (*Doc2Query* lite) in `rag_retro_sdks.txt`** — Expanded 16 console/handheld cards via `scripts/desktop/refine_retro_sdks_rag.py` (idempotent; staged in `rag_open_v7_rebuilt.silrag` & `rag_all_v7_rebuilt.silrag` pending rename once `shale_chat.exe` releases its lock).
- [x] **Split multi-console umbrella cards (`Open Console SDKs I/II`)** — Split 2 umbrella cards into 14 per-platform SDK cards (`298 -> 310` passages); verified 5/5 `@1/@2` hits across shorthand console/SDK queries on CPU.
- [ ] **Fix oversized passages & mixed delimiters (`audit_rag_corpus.py`, `172,592` passages / `28` packs)** — **`64.83%`** exceed `768` chars (truncating mid-passage even at `rag_k=2`), `rag_urban_crime_homelessness.txt` (`7` docs) and `rag_zoning_construction.txt` (`8` docs) mix `\n\n` with `<|endoftext|>`, `rag_sports`/`rag_us_law`/`rag_world_religions`/`rag_weather_meteorology`/`rag_everyday_extended` have `~99%` missing `[Source | Title]` headers, and `rag_reference_almanac.txt` has `28.62%` `<80`-char stubs.
- [ ] **Strip raw MediaWiki templates & HTML/table markup** — `rag_econ_finance.txt` (`6.24%`), `rag_astronomy.txt` (`3.54%`), `rag_wiki_2026.txt` (`0.18%` templates + `1.56%` `thumb|`/`File:`/`''` markup), and `rag_shale_docs.txt` (`6.45%` templates, `22.58%` media/table tokens).
- [ ] **Optional: Stop `shale --serve` on `\nQuestion:`** — 100-conv fuzz caught `coqa_01 T5` breaking turn boundary to generate `\nQuestion: ... \nAssistant:`.
- [ ] **Optional future IR upgrade: Learned Sparse Retrieval (DeepCT / SPLADE-lite)** — Offline neural term weighting & synonym expansion compiled straight into `.silrag`'s inverted index (preserves zero-GPU, spinning-metal-friendly runtime while fixing BM25 term-importance blind spots).

## Held-Out QA / RAG Eval Suite (Strictly Eval-Only — NEVER Train On)

- [x] **Stage 500-item held-out QA/RAG eval pack** in `F:\shale-data\evals\qa\` via `scripts/eval/prepare_qa_evals.py` (`strictly_eval_only: true` in `manifest_qa.json`):
  - `nq_open_val_200.jsonl` (`200` items, `google-research-datasets/nq_open` validation)
  - `hotpot_distractor_val_150.jsonl` (`150` items, `hotpotqa/hotpot_qa` distractor validation)
  - `coqa_multiturn_val_150.jsonl` (`30` conversations × `5` turns = `150` turns, `stanfordnlp/coqa` validation)
- [ ] **Track `EM / F1 / Contains` + `False-Refusal %` on Wave 15 checkpoints** via `scripts/eval/run_qa_eval.py` (with and without `--rag`).
