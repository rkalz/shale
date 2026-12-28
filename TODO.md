# Shale TODO

## Wave 15 Post-Training (SFT / ORPO / Chat UX)

- [ ] **Open-ended / abstractive RAG SFT + ORPO pairs** — Add `"What can you tell me about X?"`, `"Tell me about X"`, and `"Summarize X"` paired with `Context: [Wiki | X] ...` (**chosen:** 2–4 sentence grounded summary; **rejected:** false refusal or bare `[Wiki]` tag) to fix Wave 14 SQuAD short-span / refusal bias.
- [ ] **Paraphrase & abbreviation RAG SFT + ORPO pairs** — Include wording variations (`"US"` ↔ `"United States"`, `"PS2"` ↔ `"PlayStation 2"`, `"won"` ↔ `"defeated"`, `"released"` ↔ `"launched"`; **chosen:** grounded answer, **rejected:** false refusal) so refusal doesn't trigger on minor string mismatches.
- [ ] **Multi-passage distractor RAG SFT** — Pair 1 relevant passage + 1 closely related distractor passage so the model answers from the matching doc rather than refusing or grabbing a span from the distractor.
- [ ] **Dial down SQuAD-v2 unanswerable ORPO ratio/weight** — Reduce unanswerable refusal pressure so abstention only fires on genuinely absent facts rather than minor wording differences.
- [ ] **Multi-turn conversation-recall & follow-up SFT** — Add examples for `"What have we talked about so far?"`, `"Tell me more"`, and `"Summarize our chat"`.
- [ ] **Clean Shale identity SFT (50–100 pairs)** — Eliminate web-writer persona leakage on `"Who are you?"`.
- [ ] **Scope `Confidence: XX%` calibration formatting** — Restrict confidence suffixes strictly to uncertainty/QA prompts so they do not bleed into general chat.
- [ ] **Preserve `<think>...</think>` through ORPO & broaden `<think>` domains** — Include `<think>` preference pairs in ORPO (or run a post-ORPO think refresh) and add general / short-reasoning `<think>` examples beyond math/logic so Think mode stays intact and doesn't derail creative/chat prompts.

## Runtime / Monitor Follow-Ups

- [ ] **Rebuild `build\win\shale.exe` after Wave 15 training finishes** — Fold the RAG/n-gram/multi-turn fixes (and BM25 rare-entity title boost) into the main binary and drop temporary `build\win\shale_chat.exe`.
- [ ] **Optional: Proxy Desktop Monitor `/api/chat` to resident `shale --serve`** — Reuse KV prefix cache across multi-turn chats instead of re-prefilling via `shale.exe --generate`.
- [ ] **Optional: Conversational / meta-query RAG gating** — Avoid firing RAG on pure meta-chat like `"can you not fetch the content from somewhere"`.

## RAG Pack Hygiene (Next `.silrag` Rebuild)

- [ ] **Add shorthand aliases & core terms to `rag_retro_sdks.txt` cards** — Include standard abbreviations (`PlayStation 2 (PS2)`, `PlayStation 1 (PS1)`, `GameCube (GCN)`, `PS3`, `N64`) and core terms (`hardware`, `libraries`, `SDK`) so abbreviation queries hit the dedicated console card instead of off-topic docs.
- [ ] **Split multi-console umbrella cards (`Open Console SDKs I/II`)** — Break them into per-console cards (or concise entries) so no console sits past the per-doc retrieval cutoff.

## Held-Out QA / RAG Eval Suite (Strictly Eval-Only — NEVER Train On)

- [x] **Stage 500-item held-out QA/RAG eval pack** in `F:\shale-data\evals\qa\` via `scripts/eval/prepare_qa_evals.py` (`strictly_eval_only: true` in `manifest_qa.json`):
  - `nq_open_val_200.jsonl` (`200` items, `google-research-datasets/nq_open` validation)
  - `hotpot_distractor_val_150.jsonl` (`150` items, `hotpotqa/hotpot_qa` distractor validation)
  - `coqa_multiturn_val_150.jsonl` (`30` conversations × `5` turns = `150` turns, `stanfordnlp/coqa` validation)
- [ ] **Track `EM / F1 / Contains` + `False-Refusal %` on Wave 15 checkpoints** via `scripts/eval/run_qa_eval.py` (with and without `--rag`).
