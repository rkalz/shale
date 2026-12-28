# Shale TODO

## Wave 15 Post-Training Research Roadmap

- [ ] **RAFT multi-passage SFT** (*Zhang et al.*) — Pair 80% of RAG SFT examples with 1 gold passage + 1–2 distractors and 20% with distractors only; include open-ended summaries (`"Tell me about X"`, `"What can you tell me about X?"`) and paraphrase/abbreviation variations (`"US"` ↔ `"United States"`, `"PS2"` ↔ `"PlayStation 2"`, `"won"` ↔ `"defeated"`, `"released"` ↔ `"launched"`).
- [ ] **Yes/No + explanation grounded QA SFT** (e.g., BoolQ-style `"Is X a Y?"` / `"Does X...?"`) — Answer `"Yes/No — <1–2 sentence grounded explanation>"` instead of copying a bare noun span from `Context:`.
- [ ] **False-premise / presupposition-correction RAG SFT** (*FalseQA / FreshQA* pattern) — Include questions with wrong counts, categories, or swapped entities over `Context:` so the model corrects the premise from the passage instead of forcing a broken answer or refusing.
- [ ] **Abstain-R1 RLVR** — Train calibrated RAG abstention with CREMA using [rag_verifier.py](scripts/rlvr/rag_verifier.py) (`+1.0` grounded match, `+0.5` calibrated abstain, `-0.5` false refusal, `-0.75` header echo, `-1.0` hallucination/wrong answer) and dial down hard SQuAD-v2 unanswerable ORPO pressure.
- [ ] **Parallel post-training branches + TIES-Merging (`--ties-merge`)** — Branch `Chat+RAFT+ORPO` and `Think+Math/Code RLVR` off the same Wave 15 FP32 SFT anchor and merge deltas with `shale --ties-merge <out> <anchor> <b1> <b2> --density 0.2 --scale 1.0` to prevent cross-stage forgetting.
- [ ] **Hybrid thinking recipe** (*Demystifying Hybrid Thinking*, Sui et al.) — Keep think vs. no-think prompts disjoint, use a majority of clean no-think data, run hybrid-control tuning **after** ORPO, and reserve atomic `<think>`/`</think>` special tokens in the next BPE generation.
- [ ] **Multi-turn recovery & clarification SFT** (*LLMs Get Lost in Multi-Turn*, Laban et al.) — Add 2–4 turn conversations covering follow-ups, clarifications, corrections, and chat recall/summarization (`"What have we talked about?"`, `"Tell me more"`).
- [ ] **Clean Shale identity SFT (50–100 pairs)** — Eliminate web-writer persona leakage on `"Who are you?"` and clearly state offline local capabilities.
- [ ] **Filter StackExchange / forum meta-chatter** — Strip boilerplate like *"don't have the reputation"*, *"marked as duplicate"*, *"upvote"*, and *"accepted answer"* from SFT/pretraining packs so forum noise stops leaking into chat.
- [ ] **Scope `Confidence: XX%` calibration formatting** — Restrict confidence suffixes strictly to uncertainty/QA prompts so they do not bleed into creative/general chat.
- [ ] **Stage-by-stage eval gate** — Run `scripts/eval/run_qa_eval.py` (tracking `EM / F1 / Contains`, `False-Refusal %`, and CoQA `followup`) after every post-training stage.

## Runtime / Monitor Follow-Ups

- [x] **Adaptive-RAG intent gate** — Added `rag_should_skip_query()` in `src/cli/cli_generate.c` to skip BM25 injection on pure creative requests, pleasantries, and meta-chat turns.
- [ ] **Rebuild `build\win\shale.exe` after Wave 15 training finishes** — Fold the RAG/n-gram/multi-turn fixes, BM25 rare-entity title boost, Adaptive-RAG gate, and `--ties-merge` into the main binary and drop temporary `build\win\shale_chat.exe`.
- [ ] **Optional: Proxy Desktop Monitor `/api/chat` to resident `shale --serve`** — Reuse KV prefix cache across multi-turn chats instead of re-prefilling via `shale.exe --generate`.

## RAG Pack Hygiene (Next `.silrag` Rebuild)

- [ ] **Index-time alias expansion (*Doc2Query* lite) in `rag_retro_sdks.txt`** — Include standard abbreviations (`PlayStation 2 (PS2)`, `PlayStation 1 (PS1)`, `GameCube (GCN)`, `PS3`, `N64`) and core terms (`hardware`, `libraries`, `SDK`) so abbreviation queries hit the dedicated console card instead of off-topic docs.
- [ ] **Split multi-console umbrella cards (`Open Console SDKs I/II`)** — Break them into per-console cards (or concise entries) so no console sits past the per-doc retrieval cutoff.
- [ ] **Optional future IR upgrade: Learned Sparse Retrieval (DeepCT / SPLADE-lite)** — Offline neural term weighting & synonym expansion compiled straight into `.silrag`'s inverted index (preserves zero-GPU, spinning-metal-friendly runtime while fixing BM25 term-importance blind spots).

## Held-Out QA / RAG Eval Suite (Strictly Eval-Only — NEVER Train On)

- [x] **Stage 500-item held-out QA/RAG eval pack** in `F:\shale-data\evals\qa\` via `scripts/eval/prepare_qa_evals.py` (`strictly_eval_only: true` in `manifest_qa.json`):
  - `nq_open_val_200.jsonl` (`200` items, `google-research-datasets/nq_open` validation)
  - `hotpot_distractor_val_150.jsonl` (`150` items, `hotpotqa/hotpot_qa` distractor validation)
  - `coqa_multiturn_val_150.jsonl` (`30` conversations × `5` turns = `150` turns, `stanfordnlp/coqa` validation)
- [ ] **Track `EM / F1 / Contains` + `False-Refusal %` on Wave 15 checkpoints** via `scripts/eval/run_qa_eval.py` (with and without `--rag`).
