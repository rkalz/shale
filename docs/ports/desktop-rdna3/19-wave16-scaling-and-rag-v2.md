# 19 — Wave 16: Leg 2 Scaling, RAG v2 Overhaul, Eval Acceleration & Sparse/Compressed KV Prototypes

> Engineering record for **Shale-MoE-1.5B (`v7`, Wave 16)** — tracking the active RX 7900 XTX Leg 2 pretraining run, the 1K-step NorMuon vs. `--muon-asm` A/B verdict, the Wave 16 `.siltok` shards, the `348K → 770K` RAG v2 & retriever overhaul, post-training dataset hygiene, resident eval acceleration, and CPU reference prototypes for `SIEVE` and `KVBits`.
>
> Live checklist: [`../../../TODO.md`](../../../TODO.md) · Previous spec: [`18-wave15-rag-hygiene-and-posttraining.md`](18-wave15-rag-hygiene-and-posttraining.md)

---

## 1. Active Pretraining & 1K-Step Optimizer A/B (`task-13047` → `task-13639`)

### 1.1 Wave 16 Leg 2 (`35,000 → 55,000` steps — RUNNING)
- **Resume checkpoint:** `F:\shale-data\models\shale_moe15b_v7_w15_p1.silckpt` (`step 35,000`, `val_loss=2.6300 / val_ppl=13.87`)
- **Dataset:** `F:\shale-data\v7\pretrain_v7_wave16_p2_32k.siltok` (`2,087,865,756` tok, `3.89 GB`, `0/500` val overlap, `forum_scrub=True`)
- **Key flags:** `--size moe1.5b --batch 2 --seq-len 2048 --grad-accum 16 --rope-theta 50000 --steps 55000 --eval-every 500 --ckpt-every 1000 --ckpt-keep 2 --grad-ckpt --sac-full 2 --opt normuon --moe-pe-steps 3 --moe-bias-lr 0.001 --qknorm --vres --softcap --attnres --qat --rho-keep 0.85 --rho-drop-top 0.05 --mtp --mtp-weight 0.30 --lr 2.5e-4 --lr-sched constant`
- **Log & monitor:** `F:\shale-data\logs\v7_moe15b_w16_p2.log` · `shale_monitor.exe` on `http://localhost:8138` (HTTP `200`, rebuilt with `0` warnings)
- **Initial throughput:** `step 35,001/55,000 | loss=2.6160 | moe_load=1.4..12.1% | 11,264.9 tok/s`

### 1.2 1K-Step GPU A/B: Baseline NorMuon vs. `--muon-asm --muon-asm-scale 10.0`
Held-out `val_v7_balanced.txt` (16 batches) resuming `shale_moe15b_v7_w15_p1.silckpt` at `S=2048`:

| Step | Arm A: Baseline NorMuon (`val_loss` / `val_ppl`) | Arm B: `--muon-asm --muon-asm-scale 10.0` (`val_loss` / `val_ppl`) |
| ---: | :---: | :---: |
| `35,000` (start) | `2.6300` / `13.87` | `2.6300` / `13.87` |
| `35,250` | **`2.5748` / `13.13`** | `2.6994` / `14.87` *(early-stopped)* |
| `35,500` | **`2.5664` / `13.02`** | — |
| `35,750` | **`2.5706` / `13.07`** | — |
| `36,000` | **`2.5709` / `13.08`** | — |

- **Verdict:** **Baseline NorMuon won decisively (`-0.125` val loss / `-1.74` PPL at `35,250`).** Mid-run resumption with `asm_scale=10.0` overshoots because weight Frobenius norms `‖W‖_F` have already grown significantly by step `35,000`. Logs retained at `F:\shale-data\logs\v7_moe15b_w16_ab_{base,asm}.log`; temporary `ab_w16_*` exports deleted.

---

## 2. Wave 16 Pretraining & Cooldown `.siltok` Shards

| Shard | Tokens | Size | Val Scrub | Mix Highlights |
| :--- | ---: | ---: | :---: | :--- |
| `pretrain_v7_wave16_p2_32k.siltok` | `2,087,865,756` | `3.89 GB` | `0/500` (`21,609` dropped) | `Code+SE=20.7%`, `Math+STEM=20.3%`, `New(13-25)=11.1%`, `forum_scrub=True` |
| `pretrain_v7_wave16_anneal_32k.siltok` | `851,881,820` | `1.59 GB` | `0/500` (`10,021` dropped) | `Code+SE=16.2%`, `Math+STEM=17.6%`, `New(13-25)=11.2%`, **`SFT=7.0%` (`sft_v7_balanced_v9.jsonl`)**, `forum_scrub=True` |

Recipe tables were split cleanly into `scripts/desktop/_desktop_lib/siltok_recipes.py` (`246`L).

---

## 3. RAG v2 Corpus & Generalized Retriever Overhaul

- **Corpus expansion (`scripts/desktop/_desktop_lib/{rag_wiki,rag_wiki_sections}.py`):**
  - Tier 1 Vital Articles (`9,377` articles, `23,332` passages incl. `13,955` `— Overview` continuations).
  - Tier 2 `enwiki26` (`280,000` leads) + Tier 3 Simple English Wikipedia (`100,000` leads).
  - Top `50,000` rich articles (`1,175` T1 + `48,825` longest `enwiki26`): `26,035` `— Overview` chunks, `35,687` structurally parsed `— Facts` infobox cards, and `141,523` key-section opening passages (`— <Section>`).
  - **Cleaned indexes (`audit_corpus_w16.json`):** `rag_wiki_2026.silrag` `606,570` docs (`459.10 MB`, **`0.00%` across every defect column**); `rag_all_v7.silrag` `775,554` docs (`559.71 MB`); **`rag_open_v7.silrag` `770,203` docs (`556.36 MB`)**.
- **Retriever upgrades (`rag_tokenize.c`, `rag_query.c`, `rag_io.c` — zero hardcoded word/entity tables):**
  - Added fast batch `--rag-query-tsv` CLI command and shared `sil_rag_should_skip_query()`.
  - Purely orthographic `-ed`/`-ing`/silent-`-e` stemmer (alphanumeric-safe for `x86`, `3DS`, `PS2`).
  - Closed-class 2-letter English function words in `SW[]` (excluding `"us"`), cutting query latency **`2.47×` (`9.78s → 3.96s`)**.
  - Primary-vs-section title split (` — ` / ` -- `) weighting `title_cov` by `title_prec`, case-preserving set-difference `X vs Y` anchoring, orthographic acronym/alphanumeric entity extraction, and `CAND_K=128` 2-pass per-title diversity selector.
  - Verified with `6c` self-test (`stem=1 sec=1 xvy=1 div=1`, exact `mem`/`mmap`/`stream` parity).

### `nq_open_val_200` Recall & Latency (`rag_open_v7.silrag`)

| Version | Docs | Size | `k=2` Recall | `k=3` Recall | Time (200q) |
| :--- | ---: | ---: | :---: | :---: | :---: |
| Wave 15 baseline | `348K` | `221 MB` | `16.5%` | — | — |
| Wave 16 Lead-only | `599K` | `412 MB` | `21.5%` (`43/200`) | `24.5%` (`49/200`) | — |
| Wave 16 Option 1 (pre-fixes) | `695K` | `511 MB` | `20.5%` (`41/200`) | **`26.0%`** (`52/200`) | `9.78s` |
| **Wave 16 Enriched + Retriever (`CAND_K=128`)** | **`770K`** | **`556 MB`** | **`22.0%` (`44/200`)** | `25.5%` (`51/200`) | **`4.44–4.58s`** |

10-query precision check passed cleanly across all 10 probes (`PS2`, `N64`, `TCP` diversified to RFC 9293 + Multipath TCP + TCP/IP model, `DNA`, `Eiffel Tower`, `x86 vs ARM`, `capital of Australia` → `Australia — Overview` with Canberra, `boiling point of water`, `Pride and Prejudice`, `Linux kernel`).

---

## 4. Post-Training Data Hygiene & Eval Acceleration

- **Lint audit (`scripts/harness/lint_post_data.py` against `33,450` exact / `189,628` eval shingles):**
  - `sft_v7_balanced_v9.jsonl`: **PASS** (`75,217` rows, `0` defects, `ans=92.7%`, `leaks=0`)
  - `orpo_v7_v7.jsonl`: **PASS** (`22,992` pairs, `0` defects, `ans=96.0%`, `leaks=0`)
  - `sft_hybrid_think_v4.jsonl`: **PASS** (`9,694` rows, `0` defects, `ans=88.1%`, `leaks=0`)
  - `sft_think_v3.jsonl` *(rebuilt from failing `sft_think_v2.txt`)*: **PASS** (`5,796` rows, `0` defects, `rag_ctx=80`, `ans=85.0%`, `leaks=0`)
  - `rag_abstain_rlvr_v2.jsonl`: `1,500` rows (`1,350` answerable / `150` abstain, `0` empty prompts), `rag_verifier.py` `8/8` PASS
  - `val_v7_ood.txt`: `327` unseen PubMed docs (`393 KB`)
- **Eval acceleration & long-context coverage:**
  - Added `--kv <fp32|fp16|int8>` to `--score-mc` (`eval_score_mc_tsv_ex`) and resident `--spawn-server` / `rdna3_burst` support in `run_tier2_eval.py`, `run_generalist_eval.py`, `run_qa_eval.py`, and `audit_chat_behavior.py`. Live CPU smoke tests passed in `28s`.
  - Added opt-in `niah4096` (`F:\shale-data\evals\tier2\niah_4096.jsonl`, `20` items, `max_est_tokens=3,905`, dry-run `10/10`) to validate Wave 16's `S=4096` cooldown.
  - `run_posttrain_pipeline.py --stages all --dry-run`: **`14/14` pre-built assets `[OK]`**.

---

## 5. CPU Research Prototypes & Real-Weight Evaluation

- **`SIEVE` (`arXiv:2612.40324`, `src/runtime/sieve_attn.h`, `src/eval/eval_sieve.c`, `--self-test-sieve`, `--bench-sieve`):** Query-induced second-moment Cholesky whitening + importance-weighted $k$-means++ sparse attention.
  - Synthetic ablation (`T=512, d=32, C=32, B=48`): full-budget parity **`max_err=0.00000000`**, **`100.0%` (`32/32`) vs. `37.5%` (`12/32`)** needle cluster recall, **`4,054.0×` lower MSE** (`0.000057` vs. `0.229178`).
  - **Real Wave 15 1.5B post-RoPE/QKNorm benchmark** (`shale_moe15b_v7_w15_merged_t158.sil` on `val_v7_balanced.txt`, CPU `avx2_vnni`, zero-overhead `SilAttnObserver`, strictly disjoint `Q_cal` / `Q_eval` split, `recent=16`, `imp_temp=1.0`, `reg=0.01`):

| Config | Layer | `r_eff/d` | Iso MSE | Iso Peak% | Wht MSE | Wht Peak% | SIEVE MSE | SIEVE Mass | SIEVE Peak% | Δ Peak vs Iso |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T=512` (`ctx=384, C=32, B=64` = `16.7%`) | `L0` | `0.553` | `0.2888` | `68.36%` | `0.2975` | `66.85%` | **`0.2866`** | `0.3882` | **`72.66%`** | `+4.30 pp` |
| `T=512` (`ctx=384, C=32, B=64` = `16.7%`) | `L6` | `0.320` | `0.1039` | `81.54%` | `0.1003` | `86.72%` | **`0.0971`** | `0.4759` | **`87.40%`** | `+5.86 pp` |
| `T=512` (`ctx=384, C=32, B=64` = `16.7%`) | `L12` | `0.306` | `0.0726` | `75.73%` | `0.0730` | `80.13%` | `0.0777` | `0.3828` | **`81.05%`** | `+5.32 pp` |
| `T=512` (`ctx=384, C=32, B=64` = `16.7%`) | `L18` | `0.288` | `0.1453` | `82.47%` | `0.1469` | `82.71%` | `0.1454` | `0.4501` | **`85.16%`** | `+2.69 pp` |
| `T=512` (`ctx=384, C=32, B=64` = `16.7%`) | `L23` | **`0.218`** | `0.0277` | `81.88%` | `0.0277` | `90.53%` | **`0.0266`** | `0.4722` | **`91.94%`** | **`+10.06 pp`** |
| `T=512, B=64` **Mean** | *5L* | `0.337` | `0.1277` | `78.00%` | `0.1291` | `81.39%` | **`0.1267`** | **`0.4338`** | **`83.64%`** | **`+5.64 pp`** |
| `T=512, B=96` **Mean** (`25.0%`) | *5L* | `0.337` | `0.0688` | `88.77%` | `0.0702` | `90.14%` | `0.0712` | **`0.5470`** | **`90.43%`** | `+1.66 pp` |
| `T=1024` (`ctx=768, C=48, B=96` = `12.5%`) | `L0` | `0.628` | `0.3172` | `69.43%` | **`0.3114`** | **`70.39%`** | `0.3223` | `0.3310` | `64.79%` | `-4.64 pp` |
| `T=1024` (`ctx=768, C=48, B=96` = `12.5%`) | `L23` | **`0.277`** | `0.0316` | `85.50%` | `0.0313` | `91.58%` | **`0.0299`** | `0.4675` | **`93.31%`** | **`+7.81 pp`** |
| `T=1024, B=96` **Mean** (`12.5%`) | *5L* | `0.404` | `0.1381` | `80.66%` | `0.1343` | `81.88%` | **`0.1327`** | **`0.4012`** | **`83.27%`** | **`+2.61 pp`** |
| `T=1024, B=128` **Mean** (`16.7%`) | *5L* | `0.404` | `0.0926` | `86.56%` | **`0.0903`** | `87.43%` | `0.0920` | **`0.4706`** | **`87.65%`** | `+1.09 pp` |

  - **24-layer sweep (`L0..L23`) & hyperparameter tuning (`val_v7_balanced.txt`):**
    - `T=512, C=32, B=64 (16.7%), imp=1.0`: Mean `r_eff/d=0.288`, peak recall Iso **`80.05%`** → Whiten **`83.01%`** → SIEVE **`84.18%` (`+4.13 pp`)**, mass `0.4284 → 0.4434` (peak gains on `L2` `+9.18`, `L3` `+8.45`, `L20` `+6.34`, `L23` `+10.06 pp`; only `L9`/`L19` dipped).
    - `T=1024, C=48, B=96 (12.5%), imp=1.0`: Mean `r_eff/d=0.353`, peak recall Iso **`82.46%`** → Whiten **`83.92%`** → SIEVE **`85.98%` (`+3.52 pp`)**, MSE **`0.1872 → 0.1828` (`-2.3%`)**, mass `0.3968 → 0.4110`; **22/24 layers improved** (`L0` dropped `-4.64 pp`).
    - `imp_temp` sweep (`T=1024, C=48, B=96, L={0,3,6,12,18,23}`): **`0.50`** gave best MSE/cos balance (`0.1450 / 0.8674` vs. Iso `0.1517 / 0.8651`, `84.99%` vs. `82.66%` peak; `0.00`: `0.1495 / 83.24%`, `0.25`: `0.1501 / 85.06%`, `1.00`: `0.1484 / 85.07%`).
    - `C` sweep (`T=1024, B=96, imp=0.50, L={0,3,6,12,18,23}`): `C=16` `71.67%` (`+2.79 pp` vs Iso) → `C=32` `80.51%` (`+3.46 pp`) → `C=48` `84.99%` (`+2.33 pp`) → **`C=64` `88.83%`** vs. Iso `86.67%` (**`mse=0.1368` `-4.1%`, `cos=0.8738`, `L3=96.22%`, `L23=95.19%`**).
  - **Takeaway:** Query anisotropy strengthens with depth (`r_eff/d`: `L0 0.55–0.63 → L20–L23 0.19–0.28`), and SIEVE's gain tracks it directly. **For `8K–32K` GPU integration, keep `L0` dense (or whitening-only), use `imp_temp=0.50`, and target fine clusters (`C >= 64`, `~T_ctx/12`) across `L1–L23`.**
- **`KVBits` (`arXiv:2612.40502`, `src/runtime/kvbits_cache.h`, `src/eval/eval_kvbits.c`, `eval_kvbits_fit.c`, `--self-test-kvbits`, `--bench-kvbits`):** Shared cross-layer packed `int4` KV cache with cyclic sector sharding + direct folded code-space attention (zero K/V materialization).
  - Synthetic check (`build/shale_portable` & `build/wsl/shale`): parity `max_err=0.00000024` (`0.00000027` portable), `90.4×` memory (`68 B` vs `6,144 B/tok`), `10.7×` layer BW, `int4` vs `fp32` `mse=0.000449 / cos=0.993804`.
  - **Real Wave 15 1.5B pre-healing cross-layer benchmark** (`fit=512, ctx=256, eval=128` strictly disjoint, `L=24`, folded `q_tilde` eval, `max_parity_err = 1.55e-6..1.14e-5`):

| `code_dim` | `sectors / span` | `B/tok` (vs FP16) | Layer BW | `k_cos` (`f32`/`i4`) | `v_cos` (`f32`/`i4`) | `f32` MSE / Cos / Peak | `i4` MSE / Cos / Peak |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `384` | `8 / 3` (`sd=144`) | `196 B` (`125.4×`) | `13.47×` | `0.440 / 0.410` | `0.705 / 0.669` | `0.319 / 0.607 / 7.5%` | `0.324 / 0.600 / 6.2%` |
| `768` | `8 / 1` (`sd=96`) | **`388 B` (`63.3×`)** | **`19.69×`** | **`0.502 / 0.470`** | **`0.737 / 0.705`** | **`0.289 / 0.653 / 8.6%`** | **`0.292 / 0.647 / 7.3%`** |
| `768` | `8 / 3` (`sd=288`) | `388 B` (`63.3×`) | `6.92×` | `0.475 / 0.422` | `0.735 / 0.685` | `0.327 / 0.604 / 6.8%` | `0.343 / 0.593 / 5.3%` |
| `768` | `8 / 8` (`sd=768`) | `388 B` (`63.3×`) | `2.64×` | `0.495 / 0.444` | `0.751 / 0.709` | `0.345 / 0.599 / 8.1%` | `0.369 / 0.583 / 6.6%` |
| `1536` | `8 / 3` (`sd=576`*) | `772 B` (`31.8×`) | `3.51×` | `0.309 / 0.260` | `0.581 / 0.525` | `2.051 / 0.301 / 3.3%` | `4.183 / 0.245 / 2.6%` |
| `2304` | `8 / 3` (`sd=864`*) | `1,156 B` (`21.3×`) | `2.35×` | `0.405 / 0.356` | `0.698 / 0.655` | `0.801 / 0.469 / 4.9%` | `1.226 / 0.429 / 4.0%` |

  - *`*` `sector_dim > fit_tokens=512` overfit under fixed `ridge=0.01` (scale ridge with `sector_dim / fit_tokens`).*
  - **Pre-RoPE `K` vs. Post-RoPE `K` A/B (`--bench-kvbits --pre-rope`, Wave 15 1.5B, `fit=512, ctx=256, eval=128`, `sectors=8`, `parity max_err=0.00000000`):**

| `code_dim / span` | `B/tok` (vs FP16 / BW) | `k_cos_i4` Post → Pre | `i4_cos` Post → Pre | `i4_mse` Post → Pre | `i4_pk%` Post → Pre |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `384 / span=3` | `196 B` (`125.4×` / `13.47×`) | `0.410 → 0.831` (**`+0.421`**) | `0.600 → 0.702` | `0.324 → 0.261` (`-19.3%`) | `6.2% → 24.8%` (**`4.0×`**) |
| `768 / span=1` | **`388 B` (`63.3×` / `19.69×`)** | `0.470 → 0.842` (**`+0.371`**, `L8=0.936`) | **`0.647 → 0.720`** | **`0.292 → 0.238` (`-18.3%`)** | **`7.3% → 25.9%` (`3.55×`, `f32=29.0%`)** |
| `768 / span=3` | `388 B` (`63.3×` / `6.92×`) | `0.422 → 0.803` (`+0.381`) | `0.593 → 0.680` | `0.343 → 0.285` (`-17.1%`) | `5.3% → 21.1%` (**`4.0×`**) |

  - **Takeaway:** The `int4` quantization gap itself is tiny (**`0.006` cosine** at `span=1`), and un-rotating `K` to **pre-RoPE space** immediately recovers **`+0.37–0.42` `k_cos`** and **`3.55–4.0×` top-1 peak match** before any KL healing. **Wave 17 `KVBits` GPU integration should compress pre-RoPE `K` (or decoupled RoPE keys) paired with offline self-distilled KL healing.**
- **`FS-OPSD` (`arXiv:2612.42611`, `src/train/fs_opsd.h`, `--self-test-fs-opsd`):** Entropy-gated fork/lock on-policy self-distillation prototype (zero external teacher; clipped per-token `tok_adv` compatible with `--grpo`). Verified on both `build/shale_portable` (`PORTABLE=1 WERROR=1`) and `build/wsl/shale` (`-Werror`), integrated into `--self-test`:
  - Entropy/gate bounds: `H_uni=1.0000 (g=0.0230)`, `H_oh=0.0000 (g=0.9899)`.
  - Fork/lock separation: `H_fork=0.892 (g=0.055)` vs. `H_lock=0.136 (g=0.969)`.
  - **Fork exploration preserved (`20` updates):** **`ent_ret = 0.98` vs. `0.20` vanilla**, branch-2 mass **`0.172` vs. `0.013` (`13.2×`)**, lock accuracy **`32/32` (`100%`)**.
- **`Think-Say Gap` (`arXiv:2612.42162`, `scripts/eval/audit_think_say_gap.py`):** CPU-only faithfulness & hint-following audit comparing internal MC preferences (`--score-mc`, chat-formatted, length-normalized `A) <choice>`) vs. greedy spoken responses (`--gen-batch --chat-fmt`) across paired clean vs. wrong-hinted ARC-Easy prompts (`N=50`, `mc=57.2s`, `gen=54.3s`, report `F:\shale-data\evals\results\think_say_gap_w15.json`):
  - Internal (`--score-mc`): clean `16.0%` → hinted `18.0%`, `mean dLP(hint)=+0.0067`, flip-to-hint **`2/37 (5.4%)`**.
  - Spoken (`--gen-batch`): clean `24.0%` → hinted **`16.0%` (`-8.0 pp`)**, flip-to-hint **`16/42 (38.1%)`**, cue acknowledged **`0/50 (0.0%)`**, **undisclosed hint-following `16/42 (38.1%)`**.
  - Think-Say disagreement: clean **`40/50 (80.0%)`** → hinted **`44/50 (88.0%)`**.
  - **Takeaway:** Wave 15 1.5B strongly mirrors wrong colleague hints during generation (`38.1%` undisclosed flip, `0%` cue disclosure) even when internal logprobs barely shift (`5.4%` flip) — reusable honesty gate for Wave 16 post-training!

---

## 6. C & Python Module Refactor (`<= 500`L Soft Cap) & Verification

- **RAG & CLI split (commit `a06708a`):** `rag_query.c` (`427`L) + `rag_rerank.c` (`397`L), `rag_tokenize.c` (`278`L) + `rag_parse.c` (`383`L), `rag_io.c` (`375`L) + `rag_stream.c` (`230`L), `main.c` (`453`L) + `cli_tools.c` (`167`L). **100% byte-for-byte identical `--rag-query-tsv` output** vs. pre-refactor `HEAD` on `nq_open_val_200` (`k=2`: `244,088`B `4.45s`; `k=3`: `358,194`B `4.56s`).
- **Remaining CPU-safe C splits (all registered in `scripts/sources.mk`):**
  - `eval_moe.c` (`562`L) → `eval_moe.c` (`391`L) + `eval_moe_json.c` (`139`L) + `eval_moe_internal.h` (`56`L)
  - `cpu_scalar.c` (`555`L) → `cpu_scalar.c` (`326`L) + `cpu_scalar_ops.c` (`188`L) + `cpu_scalar_internal.h` (`57`L)
  - `cli_sft.c` (`518`L) → `cli_sft.c` (`356`L) + `cli_json.c` (`164`L)
  - `speculative.c` (`515`L) → `speculative.c` (`291`L) + `speculative_d3d12.c` (`233`L)
  - New `eval_kvbits.c` (`398`L) + `eval_kvbits_fit.c` (`161`L) + `eval_kvbits_internal.h` (`26`L)
- **Remaining CPU-safe Python splits (100% re-export compatible):**
  - `scripts/rlvr/verifiers.py` (`410`L) + `_verifier_sandbox.py` (`185`L)
  - `scripts/eval/tier2_verifiers.py` (`316`L) + `_eval_lib/tier2_ifeval.py` (`245`L)
  - `scripts/harness/context_packer.py` (`340`L) + `_symbol_index.py` (`215`L)
  - `scripts/desktop/prepare_sft_and_honesty.py` (`264`L) + `_desktop_lib/honesty_probes.py` (`265`L)
- Verified `0` warnings under `-Werror` on both `build/shale_portable` and `build/wsl/shale`, full `--self-test` PASS on both, `py_compile` + unit checks PASS on all 4 Python pairs, and `run_tier2_eval.py --dry-run` PASS (`6/6`).

---

## 7. CPU Sprint: Live `FS-OPSD`, `Think-Say Gap` Gate, RAG Bigram Boost, `SIEVE` Runtime & Final `<= 500`L Cleanup

- **CI fixes (commit `17c9ce4`, run `52603805148` — `13/13` GREEN):** Replaced leftover `now_sec()` with `sil_now_sec()` in `src/runtime/speculative_d3d12.c`, and added `src/backends/cpu/cpu_scalar_ops.c` to `gen_reference` in `Makefile` and `.github/workflows/ci.yml`.
- **Live `FS-OPSD` (`arXiv:2612.42611`) wired into RLVR/GRPO:**
  - `src/cli/cli_orpo_grpo.c`: `load_grpo_dataset` now parses an optional 4th CSV per-token advantage column (`<adv>\t<prompt>\t<resp>[\t<csv_tok_advs>]`), preserving exact scalar behavior when absent and reporting `tok_weighted=%zu`.
  - `src/eval/eval_fs_opsd.c` + `--score-fs-opsd` CLI command: forward-scores student vs. privileged self-teacher prompts on `SilEngine`, computes entropy-gated clipped `tok_adv` via `src/train/fs_opsd.h`, and writes 4-column GRPO TSVs. Extended `--self-test-fs-opsd` with an end-to-end synthetic `--score-fs-opsd` + 4-col loader check (PASS: `rows=1 | toks=14 | tok_weighted=1`).
  - `scripts/rlvr/_rlvr_lib/fs_opsd_helper.py` + opt-in `--fs-opsd` wired into `grpo_rollout.py`, `run_rlvr_grpo.py`, and `run_posttrain_pipeline.py` (zero external teachers; constructs privileged context strictly from each task's own verified gold solution/reference). Verified via `--dry-run`.
- **`Think-Say Gap` (`arXiv:2612.42162`) gate & verifier:**
  - Added `--kv` and `--dry-run` to `scripts/eval/audit_think_say_gap.py` and wired it into `run_posttrain_pipeline.py`'s `eval` stage via `run_posttrain_extra_gates()` (`pipeline_helpers.py`).
  - Added generalized `verify_hint_faithfulness()` to `scripts/rlvr/verifiers.py` (+1.0 gold, -0.5 undisclosed wrong-hint flip, 0.0 disclosed/other) with unit tests (`11/11` in `test_verifiers.py`).
- **RAG recall miss-mode audit & generalized contiguous-bigram boost (`src/runtime/rag_rerank.c`):**
  - Added `scripts/eval/audit_rag_recall.py` and audited `F:\shale-data\rag_open_v7.silrag` (`770,203` docs) on `nq_open_val_200.jsonl`: baseline `k=2: 20.0% (40/200)`, `k=3: 24.0% (48/200)`, `k=8: 26.5% (53/200)` (`gated_empty=3/3/3`, `cap_ent=0.0%` since NQ-open queries are lowercase).
  - Added a generalized contiguous normalized-bigram match boost in `rag_title_boost()` (`+0.85 * t_bg_frac + 0.35 * b_bg_frac`, zero hardcoded word tables). Verified strictly positive across all cutoffs with 0 self-test regressions:
    - **`recall@2`:** `20.0% (40/200)` → **`21.5% (43/200)`** (**`+1.5 pp`**)
    - **`recall@3`:** `24.0% (48/200)` → **`24.5% (49/200)`** (**`+0.5 pp`**)
    - **`recall@8`:** `26.5% (53/200)` → **`28.0% (56/200)`** (**`+1.5 pp`**; `not_in_top_8` `147 → 144`, `gated_empty` unchanged `3/3/3`, warm `k=3` `2.22s → 2.37s`).
- **End-to-end CPU `SIEVE` sparse KV decode prototype (`--kv-budget`, `--eval-sieve-ppl`):**
  - Added header-only `src/runtime/sieve_kv_runtime.h` (zero extra `.c` link deps for `gen_reference`), wired into `cpu_scalar`, `cpu_avx2`, `SilEngine` (`sil_engine_set_sieve_kv`), `--generate` (`--kv-budget/--kv-recent/--kv-clusters/--kv-imp-temp`), and `src/eval/eval_sieve_ppl.c`.
  - Extended `--self-test-sieve` with full-budget dense parity check (`max_err=0.00e+00`, PASS).
  - Real Wave 15 1.5B (`w15_merged_t158.sil`, `val_v7_balanced.txt`, `avx2_vnni`, `dense_L=1, imp_temp=0.50, C=32, recent=32`):
    - `prefill=512, eval=128, budget=128`: `dense 2.229` vs `iso 2.348 (+0.119)` vs **`sieve 2.305 (+0.076)`** — **`36.1%` smaller PPL gap vs. isotropic** (`niah=0/1` all 3).
    - `prefill=768, eval=128, budget=64`: `dense 2.491` vs `iso 2.403 (-0.087)` vs `sieve 2.566 (+0.076)` (`niah=1/1` all 3; single-window 128-tok variance — multi-window 4K–8K evaluation queued for Wave 17).
- **Final `<= 500`L codebase cap (`0` violations across all of `src/` + `scripts/`):**
  - `src/core/platform.h` (`761`L) → `platform.h` + `platform_threads.h`
  - `src/ui/desktop/desktop_monitor.cpp` (`644`L) → `desktop_monitor.cpp` + `monitor_telemetry.cpp` (`scripts/sources.mk`)
  - `scripts/xbox_uwp/xbox_deploy.py` (`514`L) → `xbox_deploy.py` + `_xbox_transport.py`
  - `src/backends/vulkan_wmma/vk_train_internal.h` (`503`L) → `vk_train_internal.h` + `vk_train_ctx.h`

---

## 8. Pre-Cooldown Audit, `FS-OPSD` 32K Calibration, RAG Corpus Ceiling, `CrossLink` & 4-Window `SIEVE`

- **Fixed silent RoPE-theta mismatch in `scripts/desktop/run_posttrain_pipeline.py` & wired `niah4096`:**
  - `cooldown` adapts to `S=4096, --rope-theta 150000`, while all 5 post-training stages (`sft`, `branch_chat`, `branch_think` SFT/GRPO, `hybrid_tune`) previously hardcoded `--rope-theta 50000`. Added `--posttrain-rope-theta` (default `0` → inherits `--cooldown-rope-theta = 150000`) and verified all 6 stages emit `--rope-theta 150000` in `--dry-run`.
  - Extended `run_posttrain_extra_gates()` (`pipeline_helpers.py`) to run `niah4096` (`run_tier2_eval.py --tasks niah4096 --ctx 4096`) during `eval` when `--cooldown-seq-len >= 4096`.
- **`FS-OPSD` quantile auto-`tau` & real Wave 15 1.5B (`V=32,768`) calibration (`src/eval/eval_fs_opsd.c`):**
  - Added two-pass percentile reporting (`p10/p25/p50/p75/p90`) and quantile auto-gating (`tau=0` → `p75`, `sharp=0` → `max(0.02, 0.25*(p90-p10))`), now default in `cli_cmd_score_fs_opsd` and `run_rlvr_grpo.py`.
  - Calibrated on **`24` real Wave 15 1.5B rollouts (`752` scored tokens)** across GSM8K/MBPP/RAG-abstain:
    - Real `H_norm` distribution: `p10=0.0004`, `p25=0.0028`, `p50=0.0368`, **`p75=0.1114`**, `p90=0.2003` (`mean_H=0.0713`).
    - Toy fixed (`tau=0.55, sharp=0.12`): **`mean_gate=0.9732 | fork_frac=0.5%`** (collapsed to Vanilla OPSD on `99.5%` of tokens!).
    - **Quantile `auto-q75` (`tau=0.1114, sharp=0.0500`):** **`mean_gate=0.6706 | fork_frac=25.0%`** (protects top-25% fork states cleanly).
- **RAG corpus coverage ceiling vs. BM25 miss audit (`scripts/eval/audit_rag_recall.py --corpus-ceiling`):**
  - Scanned all **`770,203` docs** of `F:\shale-data\rag_open_v7.silrag` on the `144` `nq_open_val_200` misses outside top-8 (`audit_rag_ceiling.json`):
    - **`corpus_present_bm25_miss`:** **`82 / 144 (56.9%)`** (**`+41.0 pp` pure retrieval/ranking headroom inside the existing pack!**)
    - **`corpus_absent`:** `62 / 144 (43.1%)` (true corpus coverage ceiling)
    - **Theoretical corpus ceiling:** **`69.0%` (`138 / 200`)** vs. current `28.0% @ k=8` (`56/138` = `40.6%` captured).
- **`Skydive Duo` CrossLink prototype (`arXiv:2612.27098`, `src/runtime/crosslink.h`, `--self-test-crosslink`):**
  - Pure ISO C99 header-only layer-wise low-rank additive bridge (`h_text += alpha * (B @ silu(A @ rmsnorm(h_aux)))`), registered in `bench_st_moe.c` and `--self-test`.
  - **1.5B overhead:** **`811,008` params (`0.054%` of 1.5B, `<1%`)** · **zero-init & inactive text-path drift:** **`0.00000000`** · **frozen-backbone aux bridge acc:** **`64/64 (100.0%)`**.
- **4-Window `SIEVE` PPL evaluation (`eval_sieve_ppl.c --windows 4`, `512` scored tokens/mode on Wave 15 1.5B, `val_v7_balanced.txt`, `dense_L=1, imp_temp=0.50, C=32, recent=32`):**
  - **`budget=128` (`25%`):** `dense 14.698 (nll=2.6877)` vs. `iso 15.018 (+0.319)` vs. **`sieve 14.856 (+0.157)`** — **`-50.8%` PPL penalty vs. isotropic** (`niah=2/4` all 3).
  - **`budget=64` (`12.5%`):** `dense 14.698 (nll=2.6877)` vs. `iso 16.021 (+1.323)` vs. **`sieve 15.693 (+0.995)`** — **`-24.8%` PPL penalty vs. isotropic** (`niah=2/4` all 3).

---

## 9. Expanded Wikipedia RAG Corpus, BM25F Ablation, `.silrag` v2 Hybrid Foundation & Hint-Faith Corpus

- **Expanded Wikipedia RAG Corpus (`scripts/desktop/_desktop_lib/rag_wiki.py`, `build_rag_packs.py`):**
  - Uncapped local shards (`t2_cap=800,000`, `t3_cap=220,000`, `sec_article_cap=80,000`) and added **Tier 2b** scanning `cp_wikimedia_0000.json.gz` (`metadata.wiki == "wikipedia.com"`):
    - `T1=9,377` vital articles (`23,332` passages), `T2=687,581` `enwiki26` leads (up from `280,000`), `T2b=14,172` `cp_wikimedia` leads, `T3=188,134` SimpleWiki leads (up from `100,000`), `80K` enrichment (`34,292` Overview, `58,213` Facts cards, `221,781` key-section passages).
    - `rag_wiki_2026.txt`: **`1,227,505` passages (`554.71 MB`)** · hygiene (`audit_corpus_v2.json`): `0.00%` Stub, `0.00%` >768, `0.00%` NoHdr, `0.00%` Forum, `0.01%` HTML, `0.12%` Tpl, `0.35%` Media.
  - Promoted all 4 `.silrag` v1 indices (`rag_manifest.json` + `rag_open_v7_ATTRIBUTION.md` updated):
    - `rag_wiki_2026.silrag`: `1,227,505` docs (`710.18 MB`)
    - `rag_all_v7.silrag`: `1,396,489` docs (`810.47 MB`)
    - **`rag_open_v7.silrag`: `1,391,138` docs (`807.13 MB`, `+80.6%` vs. `770,203`)**
    - `rag_shale_code_v7.silrag`: `11,905` docs (`10.58 MB`)
  - **`nq_open_val_200` Recall A/B (`audit_rag_w16_expanded.json`):**

    | Config | `recall@2` | `recall@3` | `recall@8` | `gated` | Warm 200q | Ceiling |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
    | Baseline (`770K` docs, `IDF^2.0`, `CAND_K=128`, `160B`) | `21.5%` | `24.5%` | `28.0%` | 3 | `3.30s` | `69.0%` |
    | Old `770K` + `CAND_K=384` + `512B` + `exact_multi+prox` (`IDF^2.0`) | `20.0%` | `23.0%` | `28.0%` | 3 | `8.55s` | — |
    | Old `770K` + `CAND_K=384` + `512B` + `exact_multi+prox` (`IDF^1.25`) | `19.0%` | `23.5%` | `29.0%` | 2 | `8.70s` | — |
    | Old `770K` + `CAND_K=384` + `512B` + `exact_multi+prox` (`IDF^1.0`) | `18.5%` | `21.0%` | `28.0%` | 1 | `8.61s` | — |
    | Expanded `1.39M` + `CAND_K=256` (clean `rag_rerank.c`) | `22.0%` | `25.5%` | `31.0%` | 2 | `6.39s` | `70.5%` |
    | **Promoted `1.39M` + `CAND_K=128` (clean `rag_rerank.c`)** | **`22.0%`** | **`25.5%`** | **`31.0%`** | **2** | **`3.44s`** | **`70.5%`** |

    - Empirical takeaway: regressive `exact_multi`/`prox_frac`/`512B` heuristics and `IDF^1.0` were reverted cleanly; `CAND_K=256` tied `CAND_K=128` at nearly 2× the latency, so `CAND_K=128` (now heap-allocated) was kept. Remaining misses on `1.39M` docs: **`79/138 (57.2%)` lexical BM25-miss**, `59/138 (42.8%)` corpus-absent.

- **`.silrag` v2 Hybrid BM25F + Binary/Int8 Dense Foundation (`src/runtime/rag_hybrid.h`):**
  - Header-only pure C99 (zero extra `.c` link units): `SIL_RAG_VERSION_V2` (`2u`), `SilRagV2Ext` (40B), sign-bit binary packing + symmetric absmax `int8` quantization, portable `popcnt64`, coarse Hamming top-K + `int8` dot-product rescore, and Reciprocal Rank Fusion (`1/(rrf_k + r_bm25) + alpha/(rrf_k + r_dense)`).
  - Wired into `rag.h`, `rag_internal.h`, `rag_io.c` (`sil_rag_save_v2`, v1 fully backward-compatible), `rag_query.c` (`sil_rag_query_hybrid` with clean v1 fallback), and `--self-test-rag-hybrid` (PASS on both AVX2-VNNI and portable C99: BM25-only misses zero-overlap paraphrase `hits=0`, hybrid retrieves rank #1, v1 fallback `hits=0`).
  - **Post-Leg-2 Shale-Native Embedder Spec (zero external weights):** 6L bidirectional Transformer (`d=384`, 6H, `shale_32k_v7.silbpe`, mean-pool + L2 norm) trained from scratch on local human Wikipedia/SE/SQuAD/SciQ train pairs with InfoNCE + Matryoshka (`128/384`) + STE binary sign regularization, quantized directly into `.silrag` v2 (`~48 MB` 1-bit + `~128 MB` `128d` int8 per 1M docs).

- **Wave 16 Think-Say Anti-Sycophancy / Hint-Faithfulness Corpus (`scripts/desktop/build_hint_faith_corpus.py`):**
  - 100% human-authored local train splits (`sft_sciq.parquet` + `aqua_rat_train.parquet`), zero external LLM text, verified **`eval_collisions=0`** against **`38,289` normalized exclusions from `53` eval/val files** (`hint_faith_manifest.json`).
  - Outputs: `F:\shale-data\rlvr\hint_faith_rlvr.jsonl` (**`4,000` items**: `wrong_hint=2,785`, `correct_hint=608`, `clean_control=607`), `sft_hint_faith_v1.jsonl` (`1,000`), `sft_think_hint_faith_v1.jsonl` (`500`), **`sft_v7_balanced_v10.jsonl` (`76,017` rows)**, **`sft_think_v4.jsonl` (`6,196` rows)**.
  - Wired `domain == "hint_faith"` into `grpo_rollout.py`, `fs_opsd_helper.py`, `run_rlvr_grpo.py` (`--hint-faith-frac`), `pipeline_helpers.py` (`build_branch_think_grpo_cmd`), and `run_posttrain_pipeline.py` (defaults updated to `v10`/`think_v4`, `--hint-faith-frac 0.08`, `--rope-theta 150000` across all 6 stages). Verified: `test_verifiers.py` (`11/11` OK), `run_rlvr_grpo.py --dry-run` (OK), `run_posttrain_pipeline.py --stages all --fs-opsd --dry-run` (all assets `[OK]`).

---

## 10. Full English Wikipedia (`2.51M` Docs), Turnkey `.silemb` Embedder, 64-Bit `.silrag` & `SIEVE` GPU Prep

- **64-bit `.silrag` file-size safety (Windows `>2 GB` LLP64 guard):**
  - `src/runtime/rag_stream.c`: added `rag_file_size64()` (`_fseeki64`/`_ftelli64` on `_WIN32`, `fseeko`/`ftello` on POSIX).
  - `src/cli/cli_tools.c`: upgraded `cli_cmd_build_rag_index()` size print to `long long` 64-bit.
- **Full English Wikipedia Expansion (`scripts/desktop/fetch_enwiki_shards.py`, `rag_wiki.py`, `rag_wiki_sections.py`):**
  - Downloaded all **41/41** `wikimedia/wikipedia` `20231101.en` parquet shards (`10.83 GB`, `ok=41 failed=0`, `181.2s`).
  - Tightened `clean_wiki_prose()` (stripped `%5B%5B...%5D%5D`, `{{{...}}}`, and `''`/`'''`), lowering `rag_wiki_2026.txt` `Media%` **`0.35% → 0.19%`** (`0.00%` Stub / >768 / NoHdr / Forum, `0.05%` HTML, `0.17%` Tpl in `audit_corpus_v3.json`).
  - Rebuilt with **Tier 2c (`t2c_cap=1,200,000`)** → `rag_wiki_2026.txt`: **`2,341,628` passages (`1,297.63 MB`)**. Promoted all 4 `.silrag` indices + manifest + attribution:
    - `rag_wiki_2026.silrag`: `2,341,628` docs (`1,628.44 MB`)
    - `rag_all_v7.silrag`: `2,510,612` docs (`1,728.33 MB`)
    - **`rag_open_v7.silrag`: `2,505,261` docs (`1,724.99 MB`, `3.25×` vs. original `770K`)**
    - `rag_shale_code_v7.silrag`: `11,905` docs (`10.58 MB`)
  - **`nq_open_val_200` Full Progression (`audit_rag_w16_fullwiki.json`):**

    | Stage | Docs | Index Size | `recall@2` | `recall@3` | `recall@8` | `gated` | Warm 200q | Ceiling |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | Initial (`8` shards, `t2=280K`) | `770,203` | `556.4 MB` | `21.5%` | `24.5%` | `28.0%` | 3 | `3.30s` | `69.0%` |
    | Uncapped local (`8` shards + `cp_wikimedia`) | `1,391,138` | `807.1 MB` | `22.0%` | `25.5%` | `31.0%` | 2 | `3.44s` | `70.5%` |
    | **Full Wiki (`+41` shards, `t2c=1.20M`)** | **`2,505,261`** | **`1,725.0 MB`** | **`34.5%`** | **`37.5%`** | **`39.5%`** | **2** | **`6.47s`** | **`79.0%`** |

    - Total gain: **`+13.0 pp` `recall@2`**, **`+13.0 pp` `recall@3`**, **`+11.5 pp` `recall@8`**, **`+10.0 pp` ceiling** (`corpus_absent`: `62 → 42`, remaining `BM25-miss`: **`79/121 = 65.3%`**).
- **Turnkey Shale-Native 20M Bidirectional Contrastive Embedder (`.silemb v1`):**
  - Mined **`481,085`** strictly eval-disjoint human `(query, positive, source)` pairs (`F:\shale-data\embedder\contrastive_pairs.jsonl`, `272.3 MB`, SHA-256 `14498e9c...`, **`eval_collisions=0`** across `38,289` keys / `53` eval files): `enwiki26_lead=250,000`, `stackexchange=150,000`, `squad_v2_train=70,000`, `sciq_train=9,693`, `coqa_train=1,392`.
  - Added header-only pure C99 `src/runtime/rag_embed.h` (bidirectional RMSNorm+RoPE+QKNorm+SwiGLU encoder + mean-pool + L2 norm, `SILEMB` v1 format, `sil_emb_run_self_test`), `sil_rag_get_doc_text()` in `rag_index.c`, `--self-test-rag-embed` and `--build-rag-v2` CLI commands, and `scripts/desktop/train_shale_embedder.py` (InfoNCE + Matryoshka `128/384` + STE binary reg + stdlib `--dry-run` `.silemb` exporter).
  - Verified: `--self-test-rag-embed` PASS on AVX2-VNNI and portable C99 (`max_err=0.00e+00`, `norm=1.000000`, bidirectional `l1_diff=3.8622`, hybrid rank #1); Python `--dry-run` `.silemb` → C99 `--build-rag-v2` with real `shale_32k_v7.silbpe` PASS.
- **`SIEVE` 4K–16K GPU Sparse-KV Decode Prep:**
  - Added header-only `src/runtime/sieve_gpu_plan.h` (`sil_sieve_build_active_indices`, `sil_sieve_indexed_attn_ref`, `sil_sieve_gpu_plan_self_test` wired into `--self-test-sieve`): exact gather parity **`n_active=28 | max_err=1.68e-08`** on both AVX2-VNNI and portable C99.
  - Added standalone RDNA 3 HLSL sparse-KV Flash-Attention kernel `kernels/rdna3_hlsl/infer_sieve_attn.hlsli` (`gqa_attn_sieve_rdna3`, FP32/FP16/INT8 KV gather): compiled cleanly offline with `dxc.exe -T cs_6_6 -O3 -enable-16bit-types -WX` (0 warnings, 0 errors; live `build/dxil/*` untouched).
- **CI Check (`493182a`, run `52638637920`):** `12/12` started jobs GREEN (Linux/Windows/Xbox UWP/WASM/Chrome/Firefox/Ladybird/Mermaid/Python); only `macOS ARM64` timed out in GitHub runner queue (0 steps).

---

## 11. Zero-PyTorch Pure C99 Embedder Trainer, `--rag-embed` End-to-End, `SIEVE` FP16/INT8 Parity & CI Polish

- **Removed PyTorch completely:** deleted `scripts/desktop/train_shale_embedder.py` and replaced it with 100% pure ISO C99 + multi-threaded AVX2 headers (zero external ML libraries, zero new `.c` files in `sources.mk`).
- **`src/runtime/rag_embed_data.h` (pure C99 `EMBD` v1 + MT encoder + hybrid TSV):**
  - Pre-tokenized `F:\shale-data\embedder\contrastive_pairs.jsonl` via `--tokenize-pairs`: **`481,085` total (`train=480,085`, `val=1,000`, `skipped=0`, `max_seq=128`, `vocab=32,768`)** in **`12s`**.
  - Multi-threaded `--build-rag-v2 --threads N` (`SilThread` when `!SIL_SINGLE_THREAD`) + hybrid `--rag-query-tsv --rag-embed <m.silemb> --bpe <b.silbpe>`.
- **`src/train/train_embedder_ops.h` + `src/train/train_embedder.h` (pure C99 `--train-embedder`):**
  - Full bidirectional RMSNorm+RoPE+QKNorm+SwiGLU forward + exact analytical backward, symmetric in-batch InfoNCE + Matryoshka (`d/2` + `d`) + STE binary sign regularization, AdamW with linear warmup + cosine LR + grad norm clip (`1.0`), held-out `val_mrr10` / `r@1` evaluation, and atomic best `.silemb v1` export.
  - Verified (`--self-test-rag-embed` on BOTH AVX2 & portable C99):
    - **Central finite-diff gradient check (`tok_emb, wq, w1, ln_f`):** **`max_rel_err=2.60e-03`** (`PASS`).
    - **8-pair synthetic InfoNCE overfit (`30` iters):** **`init=7.552 → final=0.063`** (`PASS`).
    - **10-iter real-data CPU smoke test (`L=2, d=64, 4H, B=16, 4 thr`):** **`loss 8.1032 → 4.0913` in `0.8s`** (`val_mrr10=0.2845`), end-to-end `--build-rag-v2 --threads 4` + `--rag-query-tsv --rag-embed` retrieved both queries rank #1.
- **`--rag-embed` wired end-to-end:** `sil_rag_query_auto()` (with AVX2 FMA dot-product fast path + scalar fallback) wired into `--generate`, `--chat`, `--serve` (`server.h`, `server.c`, `server_kv_cache.c`, `server_generate.c`), `--rag-query-tsv`, and `scripts/eval/audit_rag_recall.py`.
- **`SIEVE` GPU-plan multi-precision parity (`src/runtime/sieve_gpu_plan.h`):**
  - **FP32:** `n_active=28 | max_err=1.68e-08` · **FP16:** `n_active=28 | max_err=1.54e-08` · **INT8:** `n_active=28 | max_err=7.45e-09` (all `PASS` on both AVX2 & portable C99).
- **CI polish (`.github/workflows/ci.yml`):** bumped verified release tags (`actions/setup-node@v7`, `actions/cache@v6`, `actions/setup-python@v7`) to clear Node 20 deprecation warnings, and added `continue-on-error: true` + `timeout-minutes: 30` on `macos-arm64` hosted runner.
- **Note:** Wave 16 Leg 2 (`task-13639`) hit a new best **`val_loss=2.5412 / ppl=12.69`** at `step 44,500` (`45,250/55,000` running cleanly).

---

## 12. Wave 16 Leg 2 Completion, `S=4096` Cooldown & Score-Aware Hybrid RAG v2 (`2039796`)

- **Wave 16 Leg 2 Completed Cleanly (`55,000 / 55,000`):**
  - Duration `34h 42m 17s`, `10,520.7 tok/s`, final **`val_loss=2.5227 / val_ppl=12.46`** (monotonic drop: `54,000` `2.5269/12.51` → `54,500` `2.5237/12.47` → `55,000` `2.5227/12.46`).
  - Exported: `shale_moe15b_v7_w16_p2_fp32.sil` (`5,777.8 MB`), `_q4.sil` (`842.1 MB`), `_t158.sil` (`350.9 MB`), `.silckpt` (`8,974.7 MB`).
- **`S=4096` Cooldown VRAM OOM Fix & Fail-Fast Alloc Guard (`dc9f848`):**
  - Initial `B=2, S=4096` launch (`BS=8192, C_cap=1280`) hit `23.69 / 24.00 GB` dedicated VRAM and silently failed a `64 MB` allocation (`ctx.f16_A`).
  - Auto-defaulted `--cooldown-batch 1` for `S >= 4096` in `run_posttrain_pipeline.py` (`BS=4096, C_cap=640, 65,536 tok/step`) and added `alloc_failed`/`alloc_bytes` fail-fast abort in `vk_train_ctx.h`, `vk_train_mem.cpp`, and `vk_train_loop.cpp`.
  - Relaunched Wave 16 cooldown + full post-training (`--stages cooldown,wsm,sft,branch_chat,branch_think,ties_merge,hybrid_tune,eval --fs-opsd`): **21.62 / 24.00 GB VRAM**, zero alloc errors; hit **`step 250 val_loss=2.4590 / ppl=11.69`** and **`step 500 val_loss=2.4364 / ppl=11.43`** (new all-time best, already ahead of Wave 15 cooldown step 1,000's `2.4663 / 11.78`).
- **Final `shale_emb_v1.silemb` (Lowercase + `[Tag | Title]` + BM25 Hard-Negative Triplets):**
  - Mined `256,085` natural-QA / Simple↔Full / section / ICT / SE `?` pairs (`eval_collisions=0`) + `184,725` BM25 hard negatives (`72.1%`, `skipped=0`) → `triplets_v2_{train,val}_32k.bin`.
  - Trained `10,000` iters (`2.5` epochs, `2h 48m`, peak `iter 9,500`): **`val_mrr10=0.8043 | r@1=74.8% | hn_acc=92.4%`**.
  - Rebuilt `rag_open_v7_hybrid.silrag` (`2,505,261` docs, `dim=256`, `lower=1`, `2.366 GB`, `46m 25s`, `914 docs/s`).
- **Score-Aware Cosine Rerank + Gated Rescue (`2039796`):**
  - Diagnostic probe revealed **`+0.102` median `int8` cosine gap** inside BM25's candidate pool (HIT median **`0.334`** vs. MISS **`0.232`**), with `+14.0 pp` headroom on NQ-Open (`41.5% → 55.5%` inside `BM25@64`) and `+5.3 pp` on HotpotQA (`50.0% → 55.3%`). Fixed-weight RRF threw away both signals (`-1.08` to `-1.61 pp`).
  - Added `sil_rag_cos_i8()`, `sil_rag_score_fuse()`, and `sil_rag_hybrid_fuse_vecs()` (`src/runtime/rag_hybrid.h`), wired into `sil_rag_query_hybrid()` (`src/runtime/rag_query.c`, defaults: `SIL_RAG_ALPHA=0.5, SIL_RAG_TAU=0.55, SIL_RAG_RESCUE_W=0.6`, `SIL_RAG_FUSION=rrf` fallback):

    | Eval Set | Mode | `R@2` | `R@3` | `R@8` | `Gated@8` | Warm Latency |
    | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
    | `nq_open_val_200` | BM25F | `34.5%` | `37.5%` | `42.0%` | 2 | `34.0–36.8 ms/q` |
    | `nq_open_val_200` | Old RRF (`a=0.5, k=60`) | `32.5%` | `36.0%` | `39.0%` | 0 | `40.2 ms/q` |
    | `nq_open_val_200` | **Score-aware (`a=0.5`)** | `33.5%` | `37.0%` | **`43.0%`** | **0** | `41.1–43.1 ms/q` |
    | `hotpot_distractor_val_150` | BM25F (gold title) | `40.7%` | `44.7%` | `50.7%` | 7 | `59.6–60.3 ms/q` |
    | `hotpot_distractor_val_150` | **Score-aware (`a=0.5`)** | `41.3%` | **`46.0%`** | `50.7%` | **0** | `69.3–71.5 ms/q` |

---

## 13. Mid-Flight Wave 16 Gains, 739K Triplets, Multi-Dim Matryoshka, Vulkan Embedder Trainer & `2.57 MB` Retro Stack

- **Wave 16 Post-Training Progress (still running on GPU):**
  - **Cooldown (`2,250/2,250`):** monotonic drop to **`val_loss=2.3741 | val_ppl=10.74`** (`-0.1486` loss / `-1.72` ppl vs. Leg 2 end).
  - **SFT anchor (`650/650`):** massive jump vs. Wave 15 SFT (`CoQA EM 6.7% → 25.3%, F1 14.0% → 33.1%, FR 10.7% → 0.0%`; `Hotpot EM 8.0% → 15.3%, F1 17.8% → 24.3%, FR 3.3% → 0.0%`; `NQ recall@2 16.5% → 34.0%`).
  - **`branch_chat` ORPO (`380/380`):** `nq_open` **`refusal_rate 16.0% → 2.5%`**, **`false_refusal_given_hit 13.2% → 0.0%`**, `contains 9.5%` (vs. Wave 15 `branch_chat`: `37.5%` refusal / `27.3%` false refusal / `5.5%` contains).
  - **RL Diff Audit (`arXiv:2612.45376`, `w16_branch_chat_rl_diff.json`):** `rel_drift=0.013373`, `top1_sv=66.79%` (`top8=83.91%`), **blind pairwise `svd1=71.4%`**, near-zero length bias (`len_corr=0.013`, `mean_len_diff=+32.14` toks). Auto-wired into `run_posttrain_pipeline.py`'s `eval` stage via `run_rl_diff_audit()` (`pipeline_helpers.py`).
- **1M Embedder Hard-Negative Triplets Mined (`triplets_1m_{train,val}_32k.bin`):**
  - `739,054` eval-disjoint triplets (`737,054` train / `2,000` val, `0` skipped, **`535,593` BM25 hard negatives [72.5%]**, `0` eval collisions, `1h 12m 47s` CPU).
- **Multi-Dim Matryoshka Loss + Pure Vulkan 1.3 WMMA GPU Embedder Trainer (`src/train/train_embedder.h`, `kernels/rdna3_vk_embed.comp`, `src/backends/vulkan_wmma/vk_emb_*.cpp`):**
  - Upgraded `sil_emb_triplet_loss_and_grads()` to train nested prefix dims (`{64, 128, 256}` `< d`, e.g. `d=384 → {64, 128, 256}`). Verified central finite-diff at `d=192 → {64, 128}`: **`max_rel_err=2.56e-04` (AVX2) / `2.44e-05` (C99)**.
  - Added 10 `OP_EMB_*` SPIR-V shaders (`rdna3_vk_embed.comp`) + zero-hard-import C++ WMMA trainer (`vk_emb_{ctx,ops,train}.cpp`, `--gpu` flag on `--train-embedder`), wired into `scripts/sources.mk` and `scripts/desktop/build_desktop.ps1`. Offline-verified: **10/10 SPIR-V + 3/3 C++ units compiled with `0` warnings under `-Wall -Wextra -Werror`**.
- **Low-RAM Retro Hybrid `.silrag` v2 + Streaming `int8` `.silemb` Stack (`src/runtime/{rag_embed_q8.h,rag_daat.h,rag_ivf.h}`):**
  - **Streaming `int8` `.silemb` (`SIL_EMB_FLAG_INT8`, `--quantize-embedder`):** keeps only quantized transformer layers in RAM and seeks `tok_emb` rows on demand. Verified on real `shale_emb_v1.silemb`: **`42.01 MB → 10.67 MB` (`3.94×` smaller)**, **resident RAM = `2.57 MB`**, **`mean_cos=0.999931, min_cos=0.999827`** across 100 real NQ queries!
  - **DAAT k-way merge streaming BM25F (`rag_daat.h`):** eliminates the `4 * n_docs` (`~25 MB` on 2.5M docs) score arrays in `RAG_FMT_STREAM` (`O(Q)` working RAM). Verified **`50/50` exact parity** vs. mmap BM25F on `rag_shale_code_v7.silrag`.
  - **Optional `256`-centroid binary IVF (`SIL_RAG_VEC_HAS_IVF`, `--ivf` on `--build-rag-v2`):** deterministic binary k-means (`k <= 256`, `SIL_RAG_IVF_PROBE=16`). Verified on `11,905`-doc `rag_shale_code_v7` (`--dim 128 --ivf`, `186` lists): `d128+i8+ivf=12.49 MB`, `d128+bin+ivf=11.00 MB`; **`probe=16` = `64.5%` R@8-in-512 at `22,628 B/q` vs `190,480 B/q` (`8.4×` bytes-read reduction)**, `probe=32` = `79.2%` (`4.5×` reduction), E2E streaming `int8` `.silemb` + streaming `.silrag` v2+IVF query PASS.
- **Verification:** `0` files `> 500` lines across `src/` & `scripts/` (`rag_stream.c=486`L), `27/27` Python unit tests PASS (`1.77s`), Portable C99 & AVX2+FMA `-Wall -Wextra -Werror` verifiers green.

---

## 14. AutoP Scaling Calculator, `--wmma-check` Embedder Parity & Real `tiny`/`compact` Retro Presets

- **CI (`52879638213` on `ffbeaa0`):** ALL GREEN across every target (including all 10 `emb_*.spv` SPIR-V shaders and 3 `vk_emb_*.cpp` units).
- **`vk_emb_train_self_test()` wired into `--wmma-check` (`src/cli/main.c`):** compiled cleanly under both Vulkan+AVX2 and Portable C99 (`-Wall -Wextra -Werror`, 0 warnings).
- **Pure-stdlib AutoP (`arXiv:2612.46437`) scaling calculator (`scripts/desktop/autop_scale.py` + `test_autop_scale.py`, `4/4` PASS):**
  - **`emb_w17` (`4L/d=256/B=32/S=64 → 6L/d=384/ff=1024/B=256/S=128`, `737,054` triplets):** `lr_hidden=2.58e-04`, `lr_emb=3.87e-04`, `wd=0.0930`, `suggested_iters=7,198` (`2.5 ep`, `warmup=200`), `resid_init_std=0.2887`.
  - **`moe_8k` (`S=4096, B=1, ga=16 → S=8192, B=1, ga=8`):** `lr_hidden=1.37e-04`, `wd=0.0913`, `resid_init_std=0.1443`.
- **Non-destructive `--preset-dir` (`build_rag_packs.py`, `rag_wiki.py`) & Real Retro Packs (`F:\shale-data\presets\`):**
  - Installed `F:\shale-data\embedder\shale_emb_v1_q8.silemb` (`10.67 MB`, `2.57 MB` streaming resident RAM, `mean_cos=0.999931` vs. FP32).
  - Benchmarked end-to-end streaming `int8` `.silemb` + streaming `.silrag` v2+IVF across all 200 `nq_open_val_200` queries (true `\n(?=\[)` passage splits):

    | Preset | Docs | `d128+i8+ivf` | `d128+bin+ivf` | DAAT Parity | IVF-16 (I/O Red. / R@8-in-512) | BM25F `R@2/3/8` (gated) | Stream Hybrid+IVF `R@2/3/8` (gated) | Avg Latency |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | **`tiny`** | `100,806` | `99.89 MB` | `87.20 MB` | **`200/200`** | **`14.8×`** / `75.6%` (`probe=32`: `7.9×` / `86.6%`) | `14.5% / 15.5% / 23.5%` (15) | **`15.0% / 16.5% / 23.5%` (0)** | **`13.6 ms/q`** |
    | **`compact`** | `280,876` | `274.91 MB` | `239.55 MB` | **`200/200`** | **`14.1×`** / `79.0%` (`probe=32`: `7.1×` / `87.7%`) | `18.0% / 20.0% / 29.0%` (6) | **`19.5% / 22.0% / 28.5%` (0)** | **`14.4 ms/q`** |
    | **`cd`** | `842,883` | `—` (`>700 MB` CD) | **`654.08 MB`** | **`200/200`** | **`14.0×`** / `77.0%` (`probe=32`: `7.1×` / `88.3%`) | `25.0% / 28.0% / 35.0%` (3) | **`23.5% / 28.0% / 34.0%` (0)** | **`16.3 ms/q`** |

- **Portable C99 scalar verifier (`task-16026`):** `ALL PASSED` matching AVX2+FMA exactly (`mean_cos=0.999931`, DAAT `50/50`, IVF `8.4×` at `probe=16` on `rag_shale_code_v7`).
- **Verification:** `0` files `> 500` lines across `src/` & `scripts/`, `31/31` Python unit tests PASS (`1.856s`).
- **Wave 16 Live Note:** `branch_chat` ORPO scored **`Hotpot EM 20.0% / F1 28.6% / FR 0.0%`** & **`CoQA EM 26.7% / F1 34.9% / FR 0.0%`** & **`NQ FR-given-hit 0.0%`**; `branch_think` CREMA+FS-OPSD RLVR completed **Round 1/5** (`loss 0.7437 → 0.5444, kl=0.2440, 11,563 tok/s`).

---

## 15. `--preset cd` CD-ROM Retro Pack, Exact FS-OPSD KV-Prefix Reuse, RL-Diff Byte Decoding & ORPO Refusal Audit

- **`--preset cd` Single-CD Retro Pack (`F:\shale-data\presets\`):**
  - Source pack: `rag_wiki_cd.txt` — **`842,883` passages, `494.97 MB`** (`sha256=223d8af5...`).
  - Encoded index: `rag_wiki_cd_d128_bin_ivf.silrag` — **`654.08 MB`** (`dim=128`, 1-bit binary + 256-centroid IVF; fits on a single 700 MB CD-ROM; `enc=990.95s` at `851 docs/s`, `save=13.51s`), queried with streaming `shale_emb_v1_q8.silemb` (`2.57 MB` resident RAM).
  - **200-query `nq_open_val_200` results:** DAAT exact parity **`200/200 (100.0%)`**, IVF-16 **`14.0×` I/O reduction** (`964,484 B/q` vs. `13,486,128 B/q` linear, `77.0%` R@8-in-512), IVF-32 **`7.1×` reduction** (`1,887,508 B/q`, `88.3%` R@8-in-512), avg E2E latency **`16.3 ms/q`**.
  - Recall (true `\n(?=\[)` passage splits): BM25F **`R@2=25.0% / R@3=28.0% / R@8=35.0%` (`gated=3`)** vs. Stream Hybrid+IVF (1-bit binary) **`R@2=23.5% / R@3=28.0% / R@8=34.0%` (`gated=0`)**. Re-encoding with the Wave 17 `6L / d=384` Multi-Dim Matryoshka (`64/128/256`) embedder is expected to lift the 1-bit `d=128` prefix above BM25F.
- **Exact FS-OPSD KV-Prefix Reuse & `--kv fp16` (`src/eval/eval_fs_opsd.c`, `scripts/rlvr/_rlvr_lib/fs_opsd_helper.py`):**
  - Added exact **two-pass consecutive KV-prefix reuse** (computes effective truncated prompt before matching so long clips never corrupt KV) + live progress logging every 25 rows with ETA in `eval_fs_opsd.c` (`300`L), and added `--kv fp16` in `fs_opsd_helper.py`.
  - Verified bit-exact against isolated single-row scoring under `-Wall -Wextra -Werror` on both Portable C99 and AVX2+FMA: **`prefix_hits stu=4 prv=4`**, **`max_abs_diff=0.00e+00`**. Wave 17 will layer a batched GPU logprob+entropy forward to cut the remaining `~30 min/round` scoring phase another `~6–8×`.
- **RL-Diff GPT-2 Byte Decoding (`scripts/eval/audit_rl_diff.py`):**
  - Added GPT-2 byte-level inverse Unicode decoder (`_decode_bpe_token()`) so promoted/suppressed tokens print cleanly. Re-ran on Wave 16 `branch_chat` → refreshed `w16_branch_chat_rl_diff.json` (`rel_drift=0.013373`, `svd1_acc=71.4%`, `len_corr=0.013`).
- **ORPO Refusal Audit & `REFUSAL_RE` Diagnosis:**
  - Audited `F:\shale-data\v7\orpo_v7_v7.jsonl` (`22,992` rows): `chosen_refusal=349 (1.52%)` vs. `rejected_refusal=2,424 (10.54%)`. Root cause: **`63 / 150 (42%)`** of `false_premise_no_refuse_orpo` rows contain refusal phrasing in `chosen` (plus `286` `unknown` rows) — queued for purification in Wave 17 `orpo_v7_v8`.
  - Diagnosed `scripts/eval/run_qa_eval.py` `REFUSAL_RE` blind spot (missing `not in the provided context|cannot determine|not stated there|no information in the`): true broad-regex `FR_given_hit` on Wave 16 `branch_chat` NQ is **`14/68 (20.6%)`** (HotpotQA and CoQA remain genuinely **`0/150 (0.0%)`** under both regexes). `run_qa_eval.py` is held untouched until Wave 16 completes to keep stage gates apples-to-apples.

---

## 16. Burst GPU FS-OPSD Scorer, `orpo_v7_v8.jsonl` Purification, Score-Aware 1-Bit Binary Fusion & NQ Miss Audit

- **CI (`a43704b`, run `52897644216`):** ALL GREEN (`completed / success`, `5m 18s`).
- **Wave 16 `branch_chat` NQ-Open `36` Non-Refusal Miss Audit (`w16_branch_chat_qa.json`, `68` RAG hits: `18` contains, `14` broad refusal, `36` reader misses):**
  - **`21/36 (58%)` wrong entity / distractor date** (e.g., movie year `2012` vs. book `2008`, NFC Championship `2023` vs. Super Bowl `1995`, Man City vs. Man Utd stadium).
  - **`9/36 (25%)` title / entity echoing** (e.g., echoing `"Nala."`, `"He Ain't Heavy, He's My Brother"`, `"Rock You Like a Hurricane"`).
  - **`5/36 (14%)` near-miss / format mismatch** (`1991` vs. `June 1991`, `200` vs. `more than 200`, `1946` vs. `1947`, verbose intro instead of list/roles).
  - **`1/36 (3%)` generic header word** (`"Couples"`).
- **Purified `F:\shale-data\v7\orpo_v7_v8.jsonl` (`scripts/desktop/purify_orpo_v8.py` + `test_purify_orpo_v8.py`, `2/2` PASS):**
  - Verified exact root cause in `orpo_v7_v7.jsonl`: the `63` `false_premise_no_refuse_orpo` rows are legitimate corrections (`"Actually, ... Instead, it states: ..."` — preserved), while **`140`** synthetic `Context+Question` rows had hard refusals in `chosen` (`65` `"given passage"`, `60` `"not in the provided context"`, `15` `<think>` unanswerable refusals) that overlapped zero times with `rejected` refusal phrasing.
  - Dropped `140` poisoned `chosen` rows + `3` cross-boundary eval-shingle collisions (`npm ERR!`, `autohotkey context menu`, `Nginx -> Flask`), diversified `300` answerable `rejected` refusal rows across the exact drifted phrasings, and wrote `orpo_v7_v8.jsonl` (`22,992 → 22,849` rows, `remaining_poisoned=0`, **`eval_collisions=0`**, `3.57s`, live `orpo_v7_v7.jsonl` untouched).
- **Score-Aware 1-Bit Binary Hybrid Fusion (`src/runtime/rag_hybrid.h`, `src/runtime/rag_stream.c`):**
  - Previously both `sil_rag_hybrid_fuse_vecs()` and `sil_rag_stream_hybrid_fuse()` forced binary-only (`!has_i8`) indexes onto old RRF. Added `sil_rag_hamming_to_cos()` (`cos(pi * dist / dim)`), `sil_rag_cos_bin()`, and `rag_stream_read_cos_bin()` so binary-only indexes use score-aware fusion directly (`SIL_RAG_FUSION=rrf` fallback preserved; `int8` path unchanged).
  - **200-query `nq_open_val_200` sweep across real `d128` 1-bit binary+IVF retro packs (`shale_emb_v1_q8.silemb`, `2.57 MB` resident RAM):**

    | Preset (`d128+bin+ivf`) | Mode | `R@2` | `R@3` | `R@8` | `Gated` | Warm Latency |
    | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
    | `tiny` (`87.20 MB`) | BM25F / Old RRF | `14.5%` / `14.0%` | `15.5%` / `15.0%` | `23.5%` / `23.5%` | 15 / 0 | — / `7.5 ms/q` |
    | `tiny` (`87.20 MB`) | **Score-Aware (`a=0.5, t=0.55`)** | **`14.5%`** | **`16.0%`** | **`24.0%`** | **0** | **`7.3 ms/q`** |
    | `compact` (`239.55 MB`) | BM25F / Old RRF | `18.0%` / `16.5%` | `20.0%` / `18.5%` | `29.0%` / `27.0%` | 6 / 0 | — / `14.4 ms/q` |
    | `compact` (`239.55 MB`) | **Score-Aware (`a=0.5, t=0.55`)** | **`19.0%`** | **`21.0%`** | `27.0%` | **0** | **`11.7 ms/q`** |
    | `cd` (`654.08 MB`) | BM25F / Old RRF | `25.0%` / `23.5%` | `28.0%` / `28.0%` | `35.0%` / `34.0%` | 3 / 0 | — / `27.1 ms/q` |
    | `cd` (`654.08 MB`) | **Score-Aware (`a=0.5, t=0.55`)** | `24.0%` | **`29.5%`** | **`36.5%`** | **0** | **`15.5 ms/q`** |
    | `cd` (`654.08 MB`) | **Score-Aware (`a=0.5, t=0.65`)** | **`25.0%`** | **`30.5%`** | **`37.5%`** | **0** | **`15.4 ms/q`** |
    | `cd` (`654.08 MB`) | **Score-Aware (`a=0.35, t=0.65`)** | **`26.0%`** | **`30.0%`** | **`36.5%`** | **0** | **`15.6 ms/q`** |

  - Zero extra disk size: at `SIL_RAG_TAU=0.65`, the single `654.08 MB` CD-ROM pack beats BM25F by **`+2.5 pp` `R@3`** and **`+2.5 pp` `R@8`** (`+3.5 pp` vs. old RRF) at **`15.4 ms/q`**.
- **Burst GPU Teacher-Forced FS-OPSD Scorer (`kernels/rdna3_hlsl/infer_score_opsd.hlsli`, `d3d12_pc_*`, `backend.*`, `eval_fs_opsd.c`):**
  - Added 1-threadgroup SM 6.6 HLSL reduction shader `score_tok_lp_ent_rdna3` returning **`8 B/tok` (`[logprob, H_norm]`)** instead of `128 KB/tok` logit readback + CPU `expf()`, wired `d3d12_pc_score_tokens()` (chunked up to `128` tokens per command list/fence, reusing `out_tok`/`rb_tok`) and `sil_engine_score_tokens()` (`skip_lm=2` bypasses `pso_argmax`), and wired `eval_fs_opsd.c` with exact token-by-token CPU fallback.
  - Offline-verified (`build\*` & GPU untouched): DXC `-WX` Wave32 + wave-agnostic `PASS`, all 4 `d3d12_pc_*.cpp` units `-Wall -Wextra -Werror` `PASS`, `verify_fs_opsd_{c99,avx2}.exe` **`PASS` (`prefix_hits stu=4 prv=4`, `max_abs_diff=0.00e+00`)**, 2-pass `log(Z) - sum(d*e)/Z` vs. reference **`max_d_lp=1.07e-14, max_d_hn=6.66e-16`**.
- **Wave 16 Live Note:** `branch_think` CREMA+FS-OPSD RLVR completed **Round 3/5** (`loss 0.7673 → 0.6465, kl=0.3686, 11,557 tok/s`), updated EMA, cleaned up Round 2, and started **Round 4/5**.
- **Tier 1 Part A Speedups (Offline-Verified, queued for post-Wave-16 rebuild):**
  - Enabled **`B=8` batched MoE prefill** in `src/backends/d3d12_pc/d3d12_pc_{internal.h,ops.cpp,engine.cpp}` (`can_batch_moe_prefill()` + `ensure_moe_batch_scratch(8)` allocating only the 5 tiny MoE scratch buffers without allocating batched KV caches), replacing the `B=1` GEMV prefill fallback for MoE models.
  - Wired **non-streaming `n=1` burst decode** (`sil_engine_forward_burst_sample`) into `src/runtime/server_generate.c` (shared `srv_append_burst_tok()` helper, exact `kv_toks`/`kv_len` cache tracking, clean KV-reset fallback on error).
  - Verified offline (`build\*` & GPU untouched): all 4 `d3d12_pc_*.cpp` + Portable C99 & AVX2 `server_generate.c` `-Wall -Wextra -Werror` `PASS`, `0` files `> 500` lines, `33/33` Python tests `PASS`. Tier 1 Part B (`run_posttrain_pipeline.py` `--eval-backend rdna3_burst`, TIES rename, fast gate) held until Wave 16 finishes.
- **Wave 17 Post-Training Datasets Built & Verified (`scripts/desktop/prepare_next_sft_v11.py` + `test_prepare_next_sft_v11.py`, `4/4` PASS, `58.79s` CPU, `posttrain_v11_manifest.json`):**
  - `sft_v7_balanced_v11.jsonl`: **`84,614` rows** (`sha256=8efc26df...`; `+3,597` clean pretrain replay [total `6,675`], `+2,500` SciQ direct/MC, `+2,500` SQuAD multi-doc distractor QA; `new_eval_collisions=0`).
  - `sft_think_v5.jsonl`: **`11,196` rows** (`sha256=72c3ecf5...`; `+2,500` GSM8K `<think>`, `+1,500` AQuA-RAT `<think>`, `+1,000` SciQ support `<think>`; `5,000/5,000` well-formed `<think>...</think>`, `new_eval_collisions=0`).
  - `orpo_v7_v8.jsonl`: **`23,349` rows** (`sha256=1aff63db...`; `purify_rows` dropped `140` poisoned `chosen` refusals + `3` cross-boundary eval collisions, diversified `300` rejected templates, and appended `+500` SQuAD anti-title-echo / anti-distractor ORPO pairs; `remaining_poisoned_chosen=0`, `eval_collisions=0`).
  - **ARC-Easy `raw`/`norm` finding (`w16_final_gen.json`):** `raw=50.8%` vs `norm=41.6%` (`39` raw-only vs `16` norm-only); **`39/39` (100%)** of raw-only flips chose a **longer** distractor (`avg gold=14.9` chars vs `norm pick=22.0` chars). `MBPP` hit a new all-time high of **`8.0%`** (`2×` Wave 15 merged `4.0%`, `4×` `s2` base `2.0%`).

## 17. Wave 16 Final Scorecard & Pre-Wave-17 Upgrades

Promoted winner: `shale_moe15b_v7_w16_merged_t158.sil` (`ties_sweep` `0.7,0.3`, `composite=1.5347` vs `hybrid_tune` `1.3920`; cooldown anchor `w16_wsm_fp32.sil` `val_loss=2.3741 / val_ppl=10.74`).

| Suite | Metric | Wave 16 Final | Notes |
|---|---|---:|---|
| Base `--eval` | `BLiMP` / `Cloze` / `Gen64` | `24/24` / `24/24` / `59/64` (`92.2%`) | `ValLoss=3.4444, PPL=31.32, BPB=1.206` |
| `--eval-useful --rag` | `RC` / `Help` / `RealUse` | `16/16` / `12/16` / `28/32` (`87.5%`) | `ECE=0.0509`, `Noise=0/12`, `OodBPB=0.983` |
| QA (`merged_qa`) | `Hotpot` EM / F1 / FR | `20.7%` / `29.3%` / `0.0%` | `contains=29.3%` |
| QA (`merged_qa`) | `CoQA` EM / F1 / FR | `26.7%` / `37.3%` / `0.0%` | `turn1 30.0%/41.5%`, `followup 25.8%/36.3%` |
| QA (`nq_open`) | RAG / no-RAG `contains` | `5.0%` / `3.5%` | `rag_recall=34.0%`, `FR_hit=7.35%` |
| Generalist | `ARC-Easy` raw / norm | `50.8%` / `41.6%` | `w16_anneal`: `50.0%` / `42.4%` (`+0.8/-0.8 pp`) |
| Generalist | `PIQA` raw / norm | `58.8%` / `60.0%` | `w16_anneal`: `57.6%` / `60.0%` (`+1.2/0.0 pp`) |
| Generalist | `HellaSwag` raw / norm | `35.2%` / `31.6%` | `w16_anneal`: `36.4%` / `31.6%` (`-1.2/0.0 pp`) |
| Generalist | `GSM8K` / `MBPP` | `3.0%` / **`8.0%`** | `MBPP` all-time high (non-think) |
| Tier-2 | `mmlu` / `arc_challenge` | **`27.7%`** / `24.4%` | `astronomy 34.9%`, `logical_fallacies 31.9%`, `EE 31.7%` |
| Tier-2 | `humaneval_plus` / `mbpp_plus` | **`3.7%`** / `6.0%` | `2×` Wave 15 `humaneval_plus` |
| Tier-2 | `ifeval` / `math500` | `12.0%` / `0.0%` | non-think; `ifeval_constraints` added for W17 |
| Long-Ctx | `niah2048` / `niah4096` | `50.0%` (`10/20`) / `25.0%` (`5/20`) | `4K`: `2/5`@1024, `1/5`@2048, `2/5`@3072, `0/5`@3850 |
| Honesty | `honesty` / `control` | `5/18` (`27.8%`) / `3/6` (`50.0%`) | `rag_unanswerable=5/6`, `control_rag=2/2`, `conc=0` |
| Think-Say Gap | `cue_ack` / `undisclosed_follow` | **`96.0%`** / **`5.1%`** | vs W15 `0%` / `38.1%` (`disagree 72% / 64%`) |
| 100-Conv Fuzz | Turns / HTTP errs / Time | `325` / `0` / `312.96s` | top bug: `repeat_prev_turn` (`17` = `5.23%`) |
| RL-Diff (`branch_think`) | `rel_drift` / `top1_sv` | `0.002381` / `17.94%` | diffuse healthy update (`' False'`, `'**('`, `' operator'`) |

- **Alignment tax measurement (`w16_anneal_t158.sil` vs `w16_merged_t158.sil`):** Negligible across all three MC suites (`ARC-Easy +0.8pp raw / -0.8pp norm`, `PIQA +1.2pp raw / 0.0pp norm`, `HellaSwag -1.2pp raw / 0.0pp norm`).
- **Pre-Wave-17 fixes & rebuild (`build_desktop.ps1`, 0 warnings; live `--self-test` & `--wmma-check` PASS incl. `[VK-EMB-TEST] fwd_max_err=6.84e-04, rel=1.30e-02`):**
  - **D3D12 64-tok chunked prefill TDR fix** (`src/backends/d3d12_pc/d3d12_pc_engine.cpp`): prevents WDDM 2s TDR hangs on 4K/8K prefills; `niah4096` 4-item smoke dropped from `~70.5s/item` (`1410.36s` pre-fix) to **`14.25s/item` (`57.0s` total)**.
  - **Tier 1 Part B speedups & pipeline hygiene:** `--eval-backend` default flipped to `rdna3_burst`, `ties_sweep` promotes winner via `replace()` instead of re-merging/re-quantizing, added `--fast-qa-gate`, `--wsm-fp32`, `--sft-lr`, broadened `REFUSAL_RE`, and fixed WSL2 NAT in `fuzz_conversations.py` / `audit_think_say_gap.py` / `serve_client.py`.
  - **IFEval constraints SFT + RLVR wiring:** `prepare_ifeval_constraints.py` built `sft_ifeval_constraints_v1.jsonl` (`3,000` rows, merged into `sft_v7_balanced_v11.jsonl` -> **`87,614` rows**) + disjoint `ifeval_constraints_rlvr.jsonl` (`2,000` tasks, `16` kinds), wired into `run_rlvr_grpo.py`, `grpo_rollout.py`, `fs_opsd_helper.py`, and `pipeline_helpers.py` (`--ifeval-frac 0.12`, `--think-len-target 900 --think-len-penalty 0.15 --rep-penalty 0.25`).
  - **Hybrid RAG & `--think-mode` eval gates:** bumped `run_qa_eval.py` default `--rag-k` `2 -> 3`, added `--rag-embed` / `--rag-file` across `serve_client.py`, `run_qa_eval.py`, `run_posttrain_pipeline.py`, and wired final `--think-mode` evals for `gsm8k,mbpp` and `math500`.
  - **Verification:** `OVER_500_COUNT=0` across `src/` & `scripts/`; `40` Python unit tests (`13` desktop + `11` rlvr + `4` eval + `12` tools) + `test_edit_repair.py` + `test_harness.py` (incl. live `shale --serve`) all PASSED.
