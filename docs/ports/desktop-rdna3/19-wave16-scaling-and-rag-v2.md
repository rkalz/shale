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

  - **Takeaway:** Query anisotropy strengthens monotonically with depth (`r_eff/d`: `L0 0.55–0.63 → L23 0.22–0.28`), and SIEVE's gain tracks it directly: **`+10.06 pp` (`T=512`) / `+7.81 pp` (`T=1024`) non-recent top-1 peak recall on `L23`** and `-3.9%` to `-6.5%` MSE on deep/mid layers. Conversely, early `L0` is nearly isotropic, where importance weighting hurts peak recall at `T=1024` (`-4.64 pp`) — **if deployed on GPU for `8K–32K`, keep `L0` dense (or whitening-only) and apply full SIEVE selectively to anisotropic mid/deep layers (`L6+`).**
- **`KVBits` (`arXiv:2612.40502`, `src/runtime/kvbits_cache.h`, `340`L, `--self-test-kvbits`):** Shared cross-layer packed `int4` KV cache with cyclic sector sharding (`3/8`th slice per layer) + direct folded code-space attention (`D_k` folded into `Q`, `D_v` applied once to weighted code; zero K/V materialization). Verified on both `build/shale_portable` and `build/wsl/shale`: code-space vs. materialized parity **`max_err=0.00000024`** (`0.00000027` portable), **`90.4×` memory compression** (`68 B` vs. `6,144 B/tok`), **`10.7×` lower per-layer bandwidth**, and **`int4` vs. `fp32` latent attention `mse=0.000449` / `cos=0.993804`**.

---

## 6. C Module Refactor (`<= 500`L Soft Cap) & Verification

- Split the 4 C files that exceeded 500L (all registered in `scripts/sources.mk`):
  - `src/runtime/rag_query.c` (`835`L) → `rag_query.c` (`427`L) + `rag_rerank.c` (`397`L)
  - `src/runtime/rag_tokenize.c` (`658`L) → `rag_tokenize.c` (`278`L) + `rag_parse.c` (`383`L)
  - `src/runtime/rag_io.c` (`603`L) → `rag_io.c` (`375`L) + `rag_stream.c` (`230`L)
  - `src/cli/main.c` (`554`L) → `main.c` (`453`L) + `cli_tools.c` (`167`L)
- Verified `0` warnings under `-Werror` on both `build/shale_portable` (`PORTABLE=1 WERROR=1`) and `build/wsl/shale` (`AVX2-VNNI`, D3D12-PC stubs), full `--self-test` PASS on both, and **100% byte-for-byte identical `--rag-query-tsv` output** vs. pre-refactor `HEAD` on `nq_open_val_200` (`k=2`: `244,088`B `4.45s`; `k=3`: `358,194`B `4.56s`).
