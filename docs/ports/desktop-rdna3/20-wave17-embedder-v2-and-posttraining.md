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

### `nq_open_val_200.jsonl` Recall — v1 vs. v2

| Index | Docs | Embedder | `R@2` | `R@3` | `R@8` | Gated | Warm `k=3` |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `tiny_v2` (`d128+bin+ivf`) | `100.8K` | `v2_6l384` FP32 | `15.5%` | **`16.5%`** *(v1 `16.0%`)* | `24.0%` | 15 | `2.12s` |
| `compact_v2` (`d128+bin+ivf`) | `280.9K` | `v2_6l384` FP32 | **`21.5%`** *(v1 `19.0%`)* | **`24.5%`** *(v1 `21.0%`)* | `28.5%` | 6 | `2.82s` |
| `cd_v2` (`d128+bin+ivf`) | `842.9K` | `v2_6l384` FP32 | `27.5%` | **`32.5%`** *(v1 `29.5%`)* | `34.5%` | 3 | `4.10s` |
| `cd_v2` (`d128+bin+ivf`, Q8) | `842.9K` | `v2_6l384_q8` | **`27.5%`** | **`32.5%`** | **`34.5%`** | 3 | **`3.72s`** |
| `rag_open_v7_hybrid.silrag` (v1) | `2.51M` | `shale_emb_v1` FP32 | `33.5%` | `37.0%` | `39.0%` | 0 | `8.18s` |
| **`rag_open_v7_hybrid_v2.silrag` (v2)** | **`2.51M`** | **`v2_6l384` FP32** | **`34.5%`** | **`37.5%`** | **`39.5%`** | 2 | **`8.08s`** |

- **`cd_v2` Q8 parity:** exact **`0.0 pp`** delta vs. FP32 across `R@2`, `R@3`, `R@8`, and `gated_empty` (`22.4 MB` embedder file).
- **`cd_v2` vs. pure BM25F (`28.0% R@3`):** **`+4.5 pp` `R@3`**.
- **Desktop `rag_open_v7_hybrid_v2.silrag` (`--dim 256`):** **`+1.0 pp` `R@2`, `+0.5 pp` `R@3`, `+0.5 pp` `R@8`** over v1 (`rag_open_v7_hybrid.silrag` kept untouched).

---

## 4. Wave 18 `S=8192` Pretraining Setup & Verification

- **CLI updates (`src/cli/cli_train.c`):** Raised `--seq-len` / `--max-seq` upper clamps `4096 → 16384` and added `--wd <float>` override.
- **Shard:** `F:\shale-data\v7\pretrain_v7_wave18_8k_32k.siltok` (`1,967,623,101` unseen human-only tokens, `107,913` docs `>= 16K` chars, `val_overlap=0/500`).
- **3-step `S=8192` GPU smoke test (`--init-from w16_wsm_fp32.sil`, `--rope-theta 300000`, AutoP `lr=1.37e-4, wd=0.0913`):**
  - `--sac-full 2` ran all 3 steps at `9,880.7–10,331.8 tok/s` (`loss 2.0618 → 2.0810`), then hit a `128 MB` OOM during post-step-3 export staging allocation (`22,995.7 MB` allocated).
  - **`--sac-full 0` PASSED (`exit 0`):** `step 1/3` **`10,517.7 tok/s`** (`loss=2.0618, moe_load=1.0..14.9%`), `val_loss=2.5060 / val_ppl=12.26` (`8` batches), async `.silckpt` saves at steps 2 & 3 + final `{fp32,q4,t158}` export all succeeded cleanly.
- **Launch command:**
  `shale.exe --train F:\shale-data\v7\pretrain_v7_wave18_8k_32k.siltok F:\shale-data\v7\shale_32k_v7.silbpe F:\shale-data\models\shale_moe15b_v7_w18_8k --tok-cache F:\shale-data\v7\pretrain_v7_wave18_8k_32k.siltok --init-from F:\shale-data\models\shale_moe15b_v7_w16_wsm_fp32.sil --size moe1.5b --batch 1 --seq-len 8192 --max-seq 8192 --grad-accum 8 --rope-theta 300000 --steps 15000 --eval-every 250 --ckpt-every 1000 --ckpt-keep 2 --eval-corpus F:\shale-data\v7\val_v7_balanced.txt --grad-ckpt --sac-full 0 --opt normuon --moe-pe-steps 3 --moe-bias-lr 0.001 --qknorm --vres --softcap --attnres --qat --rho-keep 0.85 --rho-drop-top 0.05 --mtp --mtp-weight 0.30 --lr 1.37e-4 --wd 0.0913 --lr-sched constant`
