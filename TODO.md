# Shale TODO

> Detailed engineering trackers, completed items, before/after metrics, dataset SHA-256s, and eval gate tables: [Wave 15](docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md) · [Wave 16](docs/ports/desktop-rdna3/19-wave16-scaling-and-rag-v2.md).
> Policy: Keep only open (`- [ ]`) items here — remove items as they are implemented/finished and log them in the active wave summary markdown.

## Wave 16+ Research Backlog (arXiv Scout — Dec 27–28, 2026)

- [ ] **Angle-Scheduled Muon (ASM)** (`arXiv:2612.34357`, ICLR 2027, `AMAP-ML/ASM`) — Mid-run 1K-step A/B at `35K` regressed (`2.6994/14.87` vs. NorMuon `2.5748/13.13`, archived in doc 19); only revisit from step 0 or with calibrated scale on a future fresh run.
- [ ] **KVBits — The 2KB Token** (`arXiv:2612.40502`, `hashgrid-labs/kvbits`) — 64–72× cross-layer `int4` KV compression via offline self-distilled KL healing (zero external teacher) + fused code-space attention kernel; CPU reference prototype + `--self-test-kvbits` verified (`src/runtime/kvbits_cache.h`), queued for offline KL-healing & 8K–32K runtime / retro-port integration.
- [ ] **SIEVE** (`arXiv:2612.40324`, ICLR 2027, `nguyenngocbaocmt02/SIEVE`) — Training-free query-induced-space KV-cluster sparse attention with zero decode overhead; CPU prototype (`src/runtime/sieve_attn.h`) + real Wave 15 1.5B `--bench-sieve` verified (`+5.64 pp` mean / **`+10.06 pp` on `L23`** peak recall at `T=512, B=64`, keep `L0` dense/whitening-only), queued for 8K–16K+ GPU runtime integration.
- [ ] **Skydive Duo** (`arXiv:2612.27098`, `Skywalker-yqz/SkydiveDuo`) — *CrossLink* layer-wise low-rank additive bridging onto a 100% frozen T158 MoE backbone (`<1%` trainable params, zero text-path drift) for future offline ASR / full-duplex voice.
- [ ] **Optional future IR upgrade: Learned Sparse Retrieval (DeepCT / SPLADE-lite)** — Offline neural term weighting & synonym expansion compiled straight into `.silrag`'s inverted index (preserves zero-GPU, spinning-metal-friendly runtime while fixing BM25 term-importance blind spots).

## Wave 16 Post-Training & Eval Learnings (Observed from Wave 15)

- [ ] **Wave 16 Leg 2 Pretraining (RUNNING — `35K → 55K` Baseline NorMuon)** — Resumed `w15_p1.silckpt` on `pretrain_v7_wave16_p2_32k.siltok` (`task-13639`, `11.2K tok/s`, monitor on `:8138`); decoupled `2,250`-step `S=4096` cooldown (`pretrain_v7_wave16_anneal_32k.siltok` staged: `851.9M` tok, `0/500` val overlap, `7.0%` SFT v9 replay) + WSM follow.
- [ ] **Run Wave 16 post-training (`--stages posttrain`)** — All CPU scripts/datasets are ready (`v9`/`v7`/`think_v3`/`hybrid_v4`/`rlvr_v2`/`val_v7_ood.txt` all lint-clean, plus `niah4096` opt-in eval ready for `S=4096`, `--freeze-router`, CREMA `5×15` `beta=0.14`, TIES 3-point sweep, softened `hybrid_tune` `50` steps `lr=5e-6`, winner auto-promotion, resident `--spawn-server` gates across QA/Generalist/Tier-2 + `--score-mc --kv fp16`); execute once Wave 16 Leg 2 + cooldown complete.
- [ ] **Open-domain RAG recall follow-up (`rag_k=3` default)** — `rag_open_v7.silrag` upgraded to **`770,203` docs (`556.36 MB`)** with structured Wiki facts, multi-chunk leads, key sections, inflectional stemming, primary-vs-section title boost, case-preserving `X vs Y`, and `CAND_K=128` 2-pass diversity (`nq_open_val_200` `22.0% @ k=2`, `25.5% @ k=3`, **`2.47×` faster**); bump default `rag_k` `2 → 3` once 4K–8K context ships (and pair with optional SPLADE-lite / DeepCT above).
