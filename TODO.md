# Shale TODO

> Detailed Wave 15 engineering tracker, completed items, before/after RAG metrics, dataset SHA-256s, and eval gate table: [docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md](docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md).
> Policy: Keep only open (`- [ ]`) items here — remove items as they are implemented/finished and log them in the active wave summary markdown.

## Wave 16+ Research Backlog (arXiv Scout — Dec 27–28, 2026)

- [ ] **Angle-Scheduled Muon (ASM)** (`arXiv:2612.34357`, ICLR 2027, `AMAP-ML/ASM`) — Explicit Frobenius-norm angular scaling (`--muon-asm` / `--muon-asm-scale <F>`) to eliminate implicit step decay in Muon/NorMuon; prototype + CPU ablation wired, queued for a 1–2K-step Wave 16 GPU A/B check vs. baseline NorMuon + T158 QAT.
- [ ] **KVBits — The 2KB Token** (`arXiv:2612.40502`, `hashgrid-labs/kvbits`) — 64–72× cross-layer `int4` KV compression via offline self-distilled KL healing (zero external teacher) + fused code-space attention kernel; target for 8K–32K coding-harness KV prefix caching and RAM-constrained retro/handheld ports.
- [ ] **SIEVE** (`arXiv:2612.40324`, ICLR 2027, `nguyenngocbaocmt02/SIEVE`) — Training-free query-induced-space KV-cluster sparse attention with zero decode overhead; CPU reference prototype + `--self-test-sieve` ablation verified (`src/runtime/sieve_attn.h`), queued for 8K–16K+ runtime integration.
- [ ] **Skydive Duo** (`arXiv:2612.27098`, `Skywalker-yqz/SkydiveDuo`) — *CrossLink* layer-wise low-rank additive bridging onto a 100% frozen T158 MoE backbone (`<1%` trainable params, zero text-path drift) for future offline ASR / full-duplex voice.
- [ ] **Optional future IR upgrade: Learned Sparse Retrieval (DeepCT / SPLADE-lite)** — Offline neural term weighting & synonym expansion compiled straight into `.silrag`'s inverted index (preserves zero-GPU, spinning-metal-friendly runtime while fixing BM25 term-importance blind spots).

## Wave 16 Post-Training & Eval Learnings (Observed from Wave 15)

- [ ] **Longer pretraining, cooldown & `--muon-asm` A/B** — 1K-step GPU A/B (`35K → 36K`) running now in `task-13047`; Leg 2 (`35K → 55K` on `pretrain_v7_wave16_p2_32k.siltok`) + decoupled `2,000–2,500`-step `S=4096` cooldown (clean `pretrain_v7_wave16_anneal_32k.siltok` staged: `851.9M` tok, `0/500` val overlap, `7.0%` SFT v9 replay) + WSM follow.
- [ ] **Run Wave 16 post-training (`--stages posttrain`)** — All CPU scripts/datasets are ready (`v9`/`v7`/`think_v3`/`hybrid_v4`/`rlvr_v2`/`val_v7_ood.txt` all lint-clean, plus `niah4096` opt-in eval ready for `S=4096`, `--freeze-router`, CREMA `5×15` `beta=0.14`, TIES 3-point sweep, softened `hybrid_tune` `50` steps `lr=5e-6`, winner auto-promotion, resident `--spawn-server` gates across QA/Generalist/Tier-2 + `--score-mc --kv fp16`); execute once Wave 16 Leg 2 + cooldown complete.
- [ ] **Open-domain RAG recall follow-up (`rag_k=3` default)** — `rag_open_v7.silrag` upgraded to **`770,203` docs (`556.36 MB`)** with structured Wiki facts, multi-chunk leads, key sections, inflectional stemming, primary-vs-section title boost, case-preserving `X vs Y`, and `CAND_K=128` 2-pass diversity (`nq_open_val_200` `22.0% @ k=2`, `25.5% @ k=3`, **`2.47×` faster**); bump default `rag_k` `2 → 3` once 4K–8K context ships (and pair with optional SPLADE-lite / DeepCT above).
