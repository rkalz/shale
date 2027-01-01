# Shale TODO

> Detailed engineering trackers, completed items, before/after metrics, dataset SHA-256s, and eval gate tables: [Wave 15](docs/ports/desktop-rdna3/18-wave15-rag-hygiene-and-posttraining.md) · [Wave 16](docs/ports/desktop-rdna3/19-wave16-scaling-and-rag-v2.md) · [Wave 17](docs/ports/desktop-rdna3/20-wave17-embedder-v2-and-posttraining.md).
> Policy: Keep only open (`- [ ]`) items here — remove items as they are implemented/finished and log them in the active wave summary markdown.

## Wave 16+ Research Backlog (arXiv Scout — Dec 27–28, 2026)

- [ ] **Angle-Scheduled Muon (ASM)** (`arXiv:2612.34357`, ICLR 2027, `AMAP-ML/ASM`) — Mid-run 1K-step A/B at `35K` regressed (`2.6994/14.87` vs. NorMuon `2.5748/13.13`, archived in doc 19); only revisit from step 0 or with calibrated scale on a future fresh run.
- [ ] **KVBits — The 2KB Token** (`arXiv:2612.40502`, `hashgrid-labs/kvbits`) — 64–72× cross-layer `int4` KV compression via offline self-distilled KL healing + fused code-space attention kernel; `--bench-kvbits --pre-rope` verified (`span=1`, `388 B/tok` = `63.3×`, `19.7×` BW: `k_cos_i4` `0.470 → 0.842`, peak `7.3% → 25.9%`, `3.55×`, `parity=0.0`), queued for GPU pre-RoPE KL-healing & 8K–32K runtime.
- [ ] **SIEVE** (`arXiv:2612.40324`, ICLR 2027, `nguyenngocbaocmt02/SIEVE`) — Training-free query-induced-space KV-cluster sparse attention with zero decode overhead; CPU prototype, 4-window `--eval-sieve-ppl` (`-50.8%` PPL gap at 25% budget), GPU `active_pos` planner (`src/runtime/sieve_gpu_plan.h`), and RDNA 3 `gqa_attn_sieve_rdna3` DXIL wired into `d3d12_pc`; run live 4K–16K benchmark after Wave 18 pretraining finishes.
- [ ] **Think-Say Gap** (`arXiv:2612.42162`, Tsinghua CoAI / WeChat AI) — Improved from W15 (`cue_ack 0% / undisclosed 38.1%`) → W16 (`96% / 5.1% / disagree 72%/64%`) → W17 (`94% / 2.6% / disagree 38%/40%`); continue tracking in Wave 18 post-training.
- [ ] **Skydive Duo** (`arXiv:2612.27098`, `Skywalker-yqz/SkydiveDuo`) — *CrossLink* layer-wise low-rank additive bridging onto a 100% frozen T158 MoE backbone; CPU prototype + `--self-test-crosslink` verified (`src/runtime/crosslink.h`) for future offline ASR / full-duplex voice.
- [ ] **RL Can Be Unscrambled** (`arXiv:2612.45376`, `ely2ba/rl-can-be-unscrambled`) — Auto-wired into `run_posttrain_pipeline.py`; monitor Wave 18 RLVR `rel_drift` & `top1_sv` (`branch_think` W17: `0.003944 / 34.80%`).
- [ ] **LossSlice** (`arXiv:2612.46746`, Soochow Univ., `ACEEE-1222/LossSlice`) — Exact-gradient upper-layer token skipping in Shared-KV Transformers; pair with future KVBits / cross-layer KV sharing if adopted.

## Wave 18 Active Pretraining & Post-Training Roadmap

- [ ] **Run Wave 18 `S=8192` pretraining (LAUNCHING)** — `15,000` steps on `pretrain_v7_wave18_8k_32k.siltok` (`1.97B` unseen human-only tokens, `0/500` overlap) off `w16_wsm_fp32.sil` with `--sac-full 0`, `--rope-theta 300000`, AutoP `lr=1.37e-4, wd=0.0913`, `--ckpt-every 1000 --ckpt-keep 2`, `--eval-every 250`. Target: push `niah4096` well past W16 (`25%`) / W17 (`20%`).
- [ ] **Wave 18 post-training abstention calibration** — Restore `honesty_acc` from W17's `0/18` (`stress_unanswerable 9/10`) without sacrificing `control_acc=83.3%` / `NQ contains 2.5×` by adding balanced genuinely-unanswerable abstain-chosen ORPO pairs and tuning `rag_abstain` RLVR reward weight.
- [ ] **Wave 18 `--think-mode` math/code lift** — Raise `--think-mode` eval `--tokens` from `384` to `512–768` (23/100 `MATH-500` thoughts truncated at `384`) and allocate higher math/code prompt share in GRPO so `<think>` beats non-think on GSM8K and MATH-500.
- [ ] **Default Wave 18 post-training evals to Hybrid v2** — Point `run_posttrain_pipeline.py` at `rag_open_v7_hybrid_v2.silrag` + `shale_emb_v2_6l384.silemb` (`R@2=34.5% / R@3=37.5% / R@8=39.5%`, built in `16m 17s` on GPU at `2,564 docs/s`).
