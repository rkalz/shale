# Shale TODO

> Detailed Wave 15 engineering tracker, before/after RAG metrics, dataset SHA-256s, and eval gate table: [docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md](docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md).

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
- [ ] **Strip MC / exam option leakage (`"Option A."`) & orphaned URL fragments** — Scrub bare exam labels and stray URLs from open-ended SFT (staged & linted `mc_leak=0`, `trunc_opener=0`, `stray_url_stripped=172 SFT / 219 ORPO` in SFT v8 / ORPO v6 / Hybrid v3; ready for Wave 15 GPU run).
- [ ] **Scope `Confidence: XX%` calibration formatting** — Restrict confidence suffixes strictly to uncertainty/QA prompts so they do not bleed into creative/general chat (stripped 1,214 ORPO / 20 SFT bleeds, added 60 scoped calibration rows, linted `conf_bleed=0`).
- [ ] **Stage-by-stage eval gate** — Run `scripts/eval/run_qa_eval.py`, `scripts/eval/audit_chat_behavior.py`, and `scripts/eval/fuzz_conversations.py` after every post-training stage (wired into `run_posttrain_pipeline.py`). Wave 14 baselines: `nq_open` `rag_recall=15%`, `hallucination_given_miss=94.1%`; `hotpot` `bare_span_rate=75%`, `false_refusal=15%`; `coqa` `repeat_prev_reply=18.8%`; 100-conv fuzz (`325` turns, `0` HTTP errors) `repeat_prev_turn=7.38%`, `false_refusal=4.62%`, `short_span_on_open=3.08%`, `stress_unanswerable=90.0%` hallucination.

## Runtime / Monitor Follow-Ups

- [x] **Adaptive-RAG intent gate** — Added `rag_should_skip_query()` in `src/cli/cli_generate.c` to skip BM25 injection on pure creative requests, pleasantries, and meta-chat turns.
- [x] **Rebuild `build\win\shale.exe` after Wave 15 training finishes** — Folded the RAG/n-gram/multi-turn fixes, BM25 rare-entity title boost, Adaptive-RAG gate, and `--ties-merge` into the main binary (`0` warnings, `--self-test` PASS) and dropped temporary `build\win\shale_chat.exe`.
- [x] **Optional: Proxy Desktop Monitor `/api/chat` to resident `shale --serve`** — Added `src/ui/desktop/monitor_serve_proxy.cpp` (reuses KV prefix cache across multi-turn chats with automatic fallback to `--generate`; compiled 0 warnings under `-Werror` in `%TEMP%`, picked up on post-Wave-15 `shale_monitor.exe` rebuild).
- [x] **Fresh Wave 15 cooldown shard (`pretrain_v7_wave15_anneal_32k.siltok`)** — `1,105,727,978` tokens (`2.06 GB`), 20 consolidated domains + `7%` `sft_v7_balanced_v8.jsonl` + forum-meta scrubbing, **`val_overlap=0/500`** (OSI license headers excluded), wired into `run_posttrain_pipeline.py`.
- [x] **Clean-RAG Wave 14 CPU re-measurement** — Verified on untouched Wave 14 weights via `build/wsl/shale`: `nq_open` `rag_recall` `15% → 20%`, `em/contains` `5% → 10%`, `f1` `7.5% → 13.7%`, `coqa` `repeat_prev_reply` `18.8% → 12.5%` / buggy turns `26.0% → 23.3%`, `mojibake` `4 → 1`, `forum_boilerplate` `2 → 1`.

## RAG Pack Hygiene (Next `.silrag` Rebuild)

- [x] **Index-time alias expansion (*Doc2Query* lite) in `rag_retro_sdks.txt`** — Expanded 16 console/handheld cards via `scripts/desktop/refine_retro_sdks_rag.py` and rebuilt `rag_open_v7.silrag` / `rag_all_v7.silrag` in place.
- [x] **Split multi-console umbrella cards (`Open Console SDKs I/II`)** — Split 2 umbrella cards into 14 per-platform SDK cards (`298 -> 310` passages, cleaned to `368` `<=768`-char chunks); verified 5/5 `@1/@2` hits across shorthand console/SDK queries on CPU.
- [x] **Fix oversized passages & mixed delimiters (`clean_rag_packs.py`, `353,468` passages / `28` packs)** — Normalized `1,855` `<|endoftext|>` delimiters, added `2,330` `[Source | Title]` headers, chunked `138,480` oversized docs, grouped `7,478` dictionary entries, and dropped `1,367` junk stubs (`>768%`: `64.83% → 0.00%`, `NoHdr%`: `0.00%`, `Stub%`: `0.00%`, `Forum%`: `0.00%`).
- [x] **Strip raw MediaWiki templates & HTML/table markup** — Cleaned across all prose packs via `clean_rag_packs.py` (`Tpl%`: `0.01%`, `Media%`: `0.07%`, `HTML%`: `0.00%` total; residual `Tpl`/`Media` is literal code/Markdown syntax in `rag_cli_dev`/`rag_code_se`/`rag_shale_docs`).
- [x] **Optional: Stop `shale --serve` on `\nQuestion:`** — Added `srv_add_stop(req, "\nQuestion:", 10u);` in `src/runtime/server_kv_cache.c` (WSL `build/shale` verified; Windows binary picks it up on post-Wave-15 rebuild).
- [ ] **Optional future IR upgrade: Learned Sparse Retrieval (DeepCT / SPLADE-lite)** — Offline neural term weighting & synonym expansion compiled straight into `.silrag`'s inverted index (preserves zero-GPU, spinning-metal-friendly runtime while fixing BM25 term-importance blind spots).

## Held-Out QA / RAG Eval Suite (Strictly Eval-Only — NEVER Train On)

- [x] **Stage 500-item held-out QA/RAG eval pack** in `F:\shale-data\evals\qa\` via `scripts/eval/prepare_qa_evals.py` (`strictly_eval_only: true` in `manifest_qa.json`):
  - `nq_open_val_200.jsonl` (`200` items, `google-research-datasets/nq_open` validation)
  - `hotpot_distractor_val_150.jsonl` (`150` items, `hotpotqa/hotpot_qa` distractor validation)
  - `coqa_multiturn_val_150.jsonl` (`30` conversations × `5` turns = `150` turns, `stanfordnlp/coqa` validation)
- [ ] **Track `EM / F1 / Contains` + `False-Refusal %` on Wave 15 checkpoints** via `scripts/eval/run_qa_eval.py` (with and without `--rag`).

## Wave 16+ Research Backlog (arXiv Scout — Dec 27–28, 2026)

- [ ] **Angle-Scheduled Muon (ASM)** (`arXiv:2612.34357`, ICLR 2027, `AMAP-ML/ASM`) — Explicit Frobenius-norm angular scaling (`--muon-asm` / `--muon-asm-scale <F>`) to eliminate implicit step decay in Muon/NorMuon; prototype + CPU ablation wired, queued for a 1–2K-step Wave 16 GPU A/B check vs. baseline NorMuon + T158 QAT.
- [ ] **KVBits — The 2KB Token** (`arXiv:2612.40502`, `hashgrid-labs/kvbits`) — 64–72× cross-layer `int4` KV compression via offline self-distilled KL healing (zero external teacher) + fused code-space attention kernel; target for 8K–32K coding-harness KV prefix caching and RAM-constrained retro/handheld ports.
- [ ] **SIEVE** (`arXiv:2612.40324`, ICLR 2027, `nguyenngocbaocmt02/SIEVE`) — Training-free query-induced-space KV-cluster sparse attention with zero decode overhead; target once context scales past 8K–16K+.
- [ ] **Skydive Duo** (`arXiv:2612.27098`, `Skywalker-yqz/SkydiveDuo`) — *CrossLink* layer-wise low-rank additive bridging onto a 100% frozen T158 MoE backbone (`<1%` trainable params, zero text-path drift) for future offline ASR / full-duplex voice.

## Wave 16 Post-Training & Eval Learnings (Observed from Wave 15)

- [ ] **No-context abstention & false-premise correction SFT/ORPO** — Add 500–800 context-free abstention pairs (fictional entities, post-cutoff/future events, unknowable specifics — balanced with answerable parametric trivia) so calibration holds when the BM25 cutoff drops all `Context:` passages, plus explicit refusal-as-rejected vs. correction-as-chosen ORPO pairs for false premises.
- [ ] **Scale multi-turn SFT ~10× & curb SFT `val_ppl` drift** — Grow clean multi-turn SFT from `402` rows (`0.6%`) to `4,000–6,000` rows (`6–8%`) using strictly val-disjoint open sources (*CoQA train*, *QuAC*, clean *OASST2*, programmatic RAG follow-ups/pivots), and mix 5–10% clean pretraining replay into SFT (or lower peak LR `5e-5 → 3e-5`) to shrink the `11.54 → 12.80` `val_ppl` jump.
- [ ] **Mitigate MoE router load drift during post-training** — Post-training with `--moe-bias-lr 0` widened expert load from `4.1..9.4%` (pretrain) to `0.2..15.4%` (SFT) / `0.2..22.9%` (ORPO); add a `--freeze-router` flag or test tiny `--moe-bias-lr 1e-4` during SFT/ORPO/RLVR.
- [ ] **Raise open-domain RAG recall** — With `false_refusal_given_hit` at `0.0%` on SFT, `nq_open` Top-2 recall (`16.5–20%`) is the main ceiling: expand `rag_wiki_2026` leads (`184K → 350K–500K`), bump default `rag_k` `2 → 3` (with 4K–8K context), and pair with offline SPLADE-lite / DeepCT term weighting in `.silrag`.
- [ ] **Longer pretraining, cooldown & `--muon-asm` A/B** — Resume Wave 16 Leg 2 off `w15_p1.silckpt` (`35K → 50K+` steps), run a 1–2K-step GPU A/B test of `--muon-asm` vs. baseline NorMuon + T158 QAT, and extend cooldown from `1,500 → 2,000–2,500` steps before WSM averaging (since `val_ppl` was still falling at step `1,500`: `13.87 → 11.54`).
- [ ] **Accelerate stage-gate evals ~15× via resident `shale --serve`** — Route `scripts/eval/run_qa_eval.py` and `scripts/eval/audit_chat_behavior.py` through `--spawn-server` instead of ~350 cold `--generate` spawns (cuts stage gates from ~10 min to ~30s and tests the exact KV-prefix-cached serving path).

## Wave 16+ Post-Training & SFT Follow-Ups

- [ ] **Scrub generic `"I'm an AI language model..."` boilerplate from base SFT** — Remove or replace canned filler attractors in `sft_general.txt` / base SFT so out-of-distribution prompts fall back to concise Shale identity / honest boundaries instead of generic boilerplate.
- [ ] **Add explicit brevity / format-constraint SFT examples** — Include `"Answer with only yes or no"` / `"in one word"` / strict format-compliance pairs so the model obeys explicit brevity constraints (helping `IFEval`) without regressing into accidental bare-span stubs on open-ended QA.
