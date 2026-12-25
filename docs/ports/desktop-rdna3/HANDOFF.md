# Desktop PC (`desktop-rdna3`) Port Handoff & Next Steps

## 1. Current State
- **Branch**: `desktop-rdna3` (pushed to `origin/desktop-rdna3` over SSH, **NOT merged to `main`**).
- **Verified Wave 8 Builds**: `build/win/shale.exe` (standalone `-static`, only `KERNEL32.dll` + UCRT; `72 DXIL + 45 SPV`), `build/wsl/shale` (`72 DXIL`), and `build/shale_portable` all compile with `0` warnings (`-Werror`, `dxc -WX`, `glslang`) and pass all checks (`--self-test`, `--wmma-check`, `--verify`) including **Phase-C-ready `OP_CE` (`4K` & `8K`), chunked CSR `OP_EMBED_BWD`, `24`-way fused Polar Express `NorMuon`, persistent descriptor cache, and fused Block `AttnRes`**.
- **Peak Wave 8 Numbers**:
  - `Vulkan 128x128 uvec4-LDS WMMA` (`4096^2`, Win VRAM): **`77.68–78.28 TFLOP/s` (`NT`) / `69.60–70.29 TFLOP/s` (`TN`) / `69.03 TFLOP/s` (`NN`)**
  - `Vulkan 64x64 uvec4-LDS WMMA` (`768x768x4096 TN`, Win VRAM): **`36.07 TFLOP/s`**
  - `D3D12 float4 SGEMM` (`2048^2 TN`): **`22.87 TFLOP/s`** Win / **`19.91–21.62 TFLOP/s`** WSL2
  - `Shale-85M QAT` (`B=16, S=256`, Win): **`77,395.9 tok/s` (`~279M tok/hr`, `7.38x` Wave 2)**
  - `Shale-125M QAT` (`B=16, S=256`, Win): **`61,750.2 tok/s` (`~222M tok/hr`, `65.16 ms` step, `cast_act 0.05 ms`, `misc_ops 3.78 ms`)**
  - `Shale-125M QAT` (`B=32, S=256`, Win): **`65,532.3 tok/s` (`~236M tok/hr`)** AdamW / **`44,824.6 tok/s`** (`ga=1`) & **`52,526.3 tok/s` (`~189M tok/hr`)** (`ga=2`) exact `24`-way batched Polar Express `NorMuon` (`6.25 -> 0.90`!)
  - `Shale-125M QAT` (`B=16, S=512`, Win): **`59,534.9 tok/s` (`~214M tok/hr`)**
  - `Block AttnRes` (`--attnres`, `SIL_FLAG_ATTNRES`, `arXiv:2603.15031`): FD **`0.00000`**, fused `ar_fwd+RMS+FP16` **`y_e=0.00000 / inv_e=0.00000 / f16_e=0.00192`**, `1-batch overfit` **`12,403.6 tok/s`** (`+26.8%` vs W7), exported 18L `T158` `--verify` **`0.000000`** (`AVX2`) / **`0.000001`** (`Scalar`/`RX 7900 XTX`) / **`0.000004`** (`UHD 770`)
  - `Qwen2.5-0.5B Q4_0` RX Burst: **`1,097.57 tok/s` (`305.16 GB/s`)** Win
  - `TinyLlama-1.1B Q4_0` RX Burst: **`696.14 tok/s` (`405.32 GB/s`, `42.2%` BW)** WSL2
- **Workflow Notes**:
  - SSH works passwordlessly (`ssh rofael@localhost` for WSL2, `git@github.com:rkalz/shale.git` for GitHub).
  - Never run Windows and WSL2 GPU benchmarks concurrently.
  - **Storage preference**: `F:\` is a `5 TB` `WD Elements 2621` USB3 HDD (`4,657.2 GB` free). Stage all large corpus downloads at **`F:\shale-data\`** (`/mnt/f/shale-data/`).

## 2. Quick-Start Commands
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --self-test
.\build\win\shale.exe --wmma-check
.\build\win\shale.exe --train <corpus> <bpe> <prefix> --size 125m --batch 32 --grad-accum 2 --seq-len 256 --qat --qat-warmup 200 --opt normuon --qknorm --vres --softcap --ckpt-every 500 --eval-every 250 --train-backend vk_wmma
```
```bash
ssh rofael@localhost "cd /mnt/c/Users/aleez/.gemini/antigravity/scratch/shale && bash scripts/desktop/build_desktop.sh && ./build/wsl/shale --self-test && ./build/wsl/shale --train-check"
```

## 3. Phase C Complete — `Shale-125M` Organic v5 (`F:\shale-data\models\`)
- **AMP Loss-Scaling Fix (`vk_wmma_train.cpp`):** Unscaled `ce_scale = 1.0f` / `fa_grad_scale = 1.0f` + FP32 `1/total_valid_toks` unscale before clip/opt eliminates FP16 cross-entropy non-target underflow on `V=8192`.
- **Desktop Monitor (`src/ui/desktop/`):** Live Task Manager & training dashboard (`build/win/shale_monitor.exe`, `http://localhost:8138`), ADL2 RDNA 3 board power sensor `73`, DXGI/PDH GPU+VRAM+Disk, 24-thread P/E CPU grid, loss curve, models list, and log tail.
- **3-Way Pilot (`150` steps, `B=16, ga=2, S=512`):** `NorMuon (0x7)` `4.8338` (`125.69` PPL, `46.6k tok/s`) vs `NorMuon+AttnRes (0x17)` `4.6821` (`108.00` PPL, `36.5k tok/s`) vs `AdamW (0x7)` `5.6557` (`285.92` PPL, `54.0k tok/s`).
- **`Shale-125M-v5-Base` (`6,000` steps = `196.6M` tok, `1h 03m 56s`, `51.4k tok/s`, `47.97 MB` `T158`):** `organic_valid` **`1.376` BPB (`57.10` PPL)**, `WT-103 Test` **`31.52` PPL (`1.480` BPB)**, `BLiMP 22/24`, `Cloze 23/24`, `Gen64 53/64`.
- **`Shale-125M-v5-SFT` (`400` steps, `17,558` pairs, `2m 2s`, `58.6k tok/s`, `47.97 MB` `T158`):** `organic_valid` **`1.408` BPB (`62.64` PPL)**, **`BLiMP 23/24 (95.8%)`**, **`Cloze 23/24 (95.8%)`**, **`Gen64 55/64 (85.9%)`**, **`RealUse 24/32 (75.0%)`**, **`Rep4 8.9%`**, `Noise 0/12`, `100% EXACT` `--verify`, **`1,157.81 tok/s`** `RX Burst` / **`1,155.15 tok/s`** `AVX-VNNI INT8`.
## 4. Wave 9 & Overnight `Shale-125M` v6 Complete (`F:\shale-data\models\`)
- **Wave 9 Optimizations:** 64-bit streaming `bpe.c`, `64x64 Split-K=4` TN WMMA (`31.26 TF/s` `768x768x8192`), zero-spill `OP_ATTNRES_BWD_DX` (`+10.5%`), 2-slot ping-pong submission, async bit-exact `.silckpt` resume (`VKCK`), and RX 7900 XTX Infinity Cache `B=8 ga=12` sweet spot (`41,649.1` `8K` / `39,434.1 tok/s` `16K`).
- **Overnight Pretrain & SFT:** `16K` BPE, `1.51B`-tok corpus (`6.373 GB`), `24,000` steps (`1.18B` unique tok, `8h 34m 39s` @ `38.2k tok/s`, best `val_loss=2.8864 / 17.93 PPL`, final `2.9272 / 18.67 PPL`); SFT `800` steps (`48,400` pairs, `5m 34s` @ `40.7k tok/s`).
- **`SIL_FLAG_FP32_HEAD` Export Fix:** Keeps tied `lm_head` in FP32 (omitted on disk when `tied_embeddings != 0`, shrinking `v6` `t158` `73.34 -> 70.81 MB` and `v5` `t158` `47.97 -> 46.71 MB`).
  - **`Shale-125M-v6-Base` (`70.81 MB`):** `Organic` **`29.29 PPL / 1.056 BPB`** (was `102.77 / 1.449`), `WT-103 Test` **`21.83 PPL / 1.156 BPB`**, **`24/24` BLiMP**, **`24/24` Cloze**, **`59/64` Gen64**, `ECE=0.0317`.
  - **`Shale-125M-v6-SFT` (`70.81 MB`):** `Organic` **`35.87 PPL / 1.119 BPB`**, **`24/24` BLiMP**, **`24/24` Cloze**, **`60/64 (93.8%)` Gen64**, **`28/32 (87.5%)` RealUse**, `Rep4=23.2%` (`13.3%` `--rag`), `Noise=0/12`, **`858.62 tok/s`** `RX Burst` (`63.76 GB/s`), **`100% EXACT`** `--verify` (`Q4_0` `KV-INT8` also fixed to `12/12`!).
  - See [10 — Wave 9 & Overnight v6 Report](10-wave9-and-shale-125m-v6-overnight.md).
## 5. Wave 10 Complete — `FP16` Head, Batched `AttnRes` Prefill, Vulkan `ORPO`, `S=1024` & Web Chat UI
- **`SIL_QUANT_FP16` + `SIL_FLAG_FP16_HEAD`:** Tied FP16 `lm_head` shrinks `v6` `t158` **`70.81 -> 46.81 MB` (`-33.9%`)** with zero quality loss (`v6_base` `29.29 PPL / 1.056 BPB`), boosting `AVX-VNNI INT8` **`+33.0%`** (`529.51 tok/s`), `SSSE3 INT8` **`+32.7%`** (`494.35 tok/s`), `AVX2` **`+23.2%`**, and `RX 7900 XTX Burst` **`892.95` (`906.65` on `v6_orpo`) tok/s**.
- **Batched `B=16` `AttnRes`/`VRes` Prefill:** Enabled on both `d3d12_pc_engine.cpp` and `cpu_avx2.c` (`160`-tok RAG prefill `615.30 -> 792.63 tok/s`, **`+28.8%`**).
- **Vulkan WMMA `--orpo` + `S=1024` Post-Training (`F:\shale-data\models\`):**
  - `shale_125m_v6_sft2` (`S=1024`, `1,000` steps, `29,079` pairs from `sft_v6_rich.txt`, `16m 03s` @ `34.4k tok/s`).
  - `shale_125m_v6_orpo` (`S=1024`, `400` steps, `20,000` UltraFeedback pairs, `lambda=0.15`, `7m 12s` @ `32.7k tok/s`): **`29/32 (90.6%)` RealUse (`16/16` RC, ties `SmolLM2-135M`!)**, **`24/24` BLiMP**, **`24/24` Cloze**, `D3=78.7%`, `Rep4=17.0%`, `Noise=0/12`, `100% EXACT` `--verify`.
- **Interactive Web Chat & RAG UI (`http://localhost:8138`):** `POST /api/chat` via direct `CreateProcessA` pipe (zero shell, zero forbidden PE imports; `469–922 ms` end-to-end).
- See [11 — Wave 10 Report](11-wave10-fp16-head-batched-attnres-orpo-and-web-chat.md).
## 6. Phase D Complete — `Shale-300M` v1 & Staged `v7` `7.00B`-Tok Human Corpus
- **`--size 300m` Preset (`306.2M` params, `88.89 MB` `T158 + FP16 head`):** `d=1024, L=24, nh=16, n_kv=4, hd=64, d_ff=3072`.
- **`vk_wmma_train.cpp` ORPO Leak Fix:** Removed 2 stray `d_seq_scales` allocations inside the 24-layer loops -> `1-batch ORPO overfit` jumped **`15.1k -> 50.9k tok/s` (`3.38x`)**.
- **`Shale-300M-v1-Base` (`14,000` steps, `688.1M` tok, `10h12m32s` @ `18.74k tok/s`):** In-train `val_ppl=17.96` (`qat_a=1.00`), `Organic` **`28.12 / 1.043 BPB`**, `WT-103 Valid` **`18.61 / 1.289`**, `WT-103 Test` **`20.65 / 1.135`**, **`24/24` BLiMP / Cloze**, **`60/64 (93.8%)` Gen64**, `RealUse 26/32`.
- **`Shale-300M-v1-SFT` (`S=1024`, `1,000` steps, `31m10s` @ `17.74k tok/s`):** `Organic` `33.03 / 1.094`, **`RealUse 28/32 (87.5%)`** (`15/16` RC, `13/16` Help), `24/24` BLiMP / Cloze, `59/64` Gen64.
- **`Shale-300M-v1-ORPO` (`S=1024`, `400` steps, `12m56s` @ `17.42k tok/s`):** `Organic` `33.71 / 1.100`, `WT-103 Test` `25.40 / 1.212`, `59/64` Gen64, **`D3=87.9%`**, **`Rep4=7.4%`**, **`Noise=0/12`**, **`576.42 tok/s`** `RX Burst` / **`235.70 tok/s`** `AVX-VNNI INT8`.
- **Staged `v7` Human-Curated Corpus (`F:\shale-data\v7\`):** **`25.102 GB`** / **`6,998,753,444` unique tokens** across **9 modular domains** (`44.63%` prose/everyday/wiki/books vs `55.37%` code/SE/math/OER/papers, Dec-2026 Wikipedia, zero unaudited bulk AI dumps) + **`shale_32k_v7.silbpe`** (`+71.3%` C++, `+51.9%` Rust, `+48.0%` Python).
- **Published:** GitHub Pre-release `v1.1.0-300m-v1` on `rkalz/shale`. See [12 — Phase D Report](12-phase-d-shale-300m.md).
## 7. Wave 11 Complete — Tier-1 Trainer Upgrades (`mmap`, `--grad-ckpt`, Rho-1, `t+2` MTP)
- **Zero-copy `>2B` `.siltok` / `.silloss` `mmap` + Stage Controls:** `SilMmapFile` (`0.0001–0.0002s` warm / `0.0793s` cold on `6,998,753,444` tokens), `--data-offset`/`--data-len`, `--lr-sched constant|decay`, final-step `.silckpt` save, `VK_CKPT_VERSION=2` (explicit `pad_reserved`), and `--seq-len`/`--max-seq` raised to `4096`.
- **`--grad-ckpt` Activation Checkpointing:** Single shared `scratch_act` + `f16_B/C/D` body-only sizing (`~1.2 GB` saved at `V=32K`); **bit-exact parity `max_diff=0.0000000`**; `Shale-300M` (`V=32K`) fits comfortably at `S=1024` (`12.6k tok/s`) and `S=2048` (`9.7k tok/s`).
- **Rho-1 (`OP_RHO_MASK`) + Curriculum `t+2` MTP:** Single-WG zero-sync histogram mask (`kept=54/90`, `bad=0`, `ref=0/1`) + auxiliary `t+2` head reusing `logits`/`f16_A/B` (`loss 10.4022 -> 9.3075 -> 8.6934`, `mtp 10.4538 -> 9.0104 -> 8.4250` across Stage 1 + Stage 2 `--resume` with `decay`). See [13 — Wave 11 Report](13-wave11-tier1-mmap-gradckpt-rho1-mtp.md).
- **Wave 12 Complete — Fine-Grained Sparse MoE (`SIL_FLAG_MOE`, `76 DXIL + 55 SPIR-V`, `VK_CKPT_VERSION=3`):**
  - Presets `--size moe1.3b` (`d_ff_e=1024, d_ff_s=1024`) and `--size moe1.5b` (`d_ff_e=1152, d_ff_s=1024`): Layer 0 dense + 23/24 routed layers (`E=16, top_k=2, C_cap=768`), sigmoid + bias routing with L1-normalized weights, aux-loss-free bias balancing (frozen on `--lr-sched decay`).
  - Verified across Scalar, AVX1, AVX2, AVX2 VNNI, D3D12 SM 6.6 (Win + WSL2, zero-CPU-sync `moe_route_rdna3` Burst), Portable ISO C99, and Vulkan WMMA (`--grad-ckpt` **bit-exact `max_diff=0.0000000`** via deterministic `OP_MOE_ASSIGN_SLOTS`).
  - Real `v7` `6.998B`-token smoke tests: `moe1.5b` **`7,805.3 -> 7,568.1 tok/s`** Stage 1 (`loss 10.4263 -> 9.5640`, `val_loss=9.3533`, `moe15b_t158.sil` **`350.9 MB`**, `.silckpt` `11,458.7 MB`) and **`7,852.3 -> 7,688.3 tok/s`** Stage 2 `--resume` (`9.4375 -> 9.2499`), `100% EXACT` `--verify` on all backends, **`320.22 tok/s`** RX 7900 XTX Burst / **`190.04 tok/s`** AVX-VNNI (`8P`). `moe1.3b` `--profile`: `442.52 ms` GPU step (`opt` `118.09 ms`, `misc_ops` `60.38 ms`). See [14 — Wave 12 Report](14-wave12-fine-grained-sparse-moe.md).
- **Wave 12b Complete — 3D Batched Expert WMMA, Persistent `exp_w16` & BF16 Momentum (`76 DXIL + 55 SPIR-V`):**
  - 3D `gl_WorkGroupID.z` batched WMMA (`64x64` & `128x128`), stacked `ew{1,3,2}_all`, batched `OP_GNORM`/`OP_MUON_SCALE`/`OP_NORMUON_APPLY`, register-cached `OP_MOE_GATE_FWD`, `E`-WG deterministic `OP_MOE_ASSIGN_SLOTS`, tile-compacted `OP_MOE_GATE_BWD_DW`, `C_cap=640` (`--moe-cap-factor 1.25`), `persist_w16+m_bf16`, `g==0` zero-skip, `--moe-pe-steps 3..5`, and `cast_act` profiler billing fix.
  - Real `v7` `6.998B`-tok `moe1.5b`: **`8,438.1 tok/s`** (`ga=8, pe=5`, `8,639.7` resume), **`9,745.4 tok/s`** (`ga=16, pe=5`), **`10,494.9 tok/s`** (`ga=16, pe=3`, **`+38.7%` vs W12** — **`96.1%` of dense `300m` `10,918.8 tok/s`**!). `moe15b.silckpt` shrunk **`11,458.7 -> 8,974.7 MB` (`-21.7%`)**; `moe1.3b` `ga=8, pe=5` hit **`8,721.1 tok/s`** (`9,033.9` step 1). All parity checks PASS (`max_diff=0.0000000`, `3D WMMA max_err=0.000396`, `100% EXACT` `--verify`). See [15 — Wave 12b Report](15-wave12b-batched-3d-moe-speedup.md).
- **Generalist Eval Suite & RLVR/GRPO Pipeline Complete (CPU-Only While `v7` Stage 1 Runs):**
  - Live `Shale-MoE-1.5B` `v7` Stage 1 (`task-3099`): `step 450/12000 | loss=3.9191 | mtp=4.8127 | moe_load=4.1..10.4% | 10,080.9 tok/s | qat_a=0.90` (`val_loss=5.3929 / val_ppl=219.84` at step 250).
  - Model-load-once `--score-mc` / `--gen-batch` + native `--grpo` (`d_seq_scales_ring[2]`, race-free via `stage_up_ring[slot]`) + `scripts/rlvr/{verifiers,test_verifiers,run_rlvr_grpo}.py` + `scripts/eval/run_generalist_eval.py` + 7 staged datasets on `F:\shale-data\{evals,rlvr}\`.
  - CPU-only `Shale-300M` v1 `--suite fast` (`avx2_vnni`, 8T): **Base** `ARC-Easy 43.60%` (`51.60%` raw), `PIQA 57.60%` (`58.40%` raw), `HellaSwag 31.20%` (`37.20%` raw), `GSM8K 0/100`, `MBPP 0/100` vs **ORPO** **`45.60%`** (`+2.00%`), **`58.00%`** (`+0.40%`), **`33.60%`** (`+2.40%`), `GSM8K 0/100`, `MBPP 0/100`.
  - See [16 — Generalist Evals & RLVR/GRPO Report](16-generalist-evals-and-rlvr-grpo.md).
- **Wave 13 CPU-Only Pre-Work COMPLETED While Stage 1 Runs (`task-3099` live @ step `8,800/12,000`, `10,040.0 tok/s`, best `val_loss=3.5829`):**
  - **Multi-Source BM25 RAG (`src/runtime/rag.{h,c}`, `src/cli/main.c`):** Legacy single-`\n` fallback (`rag_wiki.txt` `1 -> 7,310` docs), `<|endoftext|>` delimiter, comma-separated multi-file loading, `top_k <= 8`, dynamic `rdoc`, and **`5` modular `v7` packs (`27,000` passages, `10.59 MB`)** on `F:\shale-data\rag_*.txt` (`rag_wiki_2026`, `rag_code_se`, `rag_stem_oer`, `rag_howto`, `rag_shale_docs`).
  - **`--inspect-moe` & `--clone-split-moe` (`src/layers/moe.h`, `cpu_{scalar,avx2}.{h,c}`, `src/eval/eval.{h,c}`, `src/cli/main.c`):** `RAMP`, `HOPE`, `PEEP`, `MAESTRO`, `ReLU²` active density, top-6 tokens, optional `--knockout` `ΔLoss`, and safe FP32 clone-and-split. `-Werror` clean & `--self-test` PASS on Portable C99, Web `gen_reference.c`, and CPU-only AVX2/VNNI. Staged **`moe_probes_v7.tsv` (`22` sub-domains, `327` passages)**.
  - **Desktop Monitor (`build\win\shale_monitor.exe`, `0` forbidden PE imports, live on `http://localhost:8138`):** Added **RAG Pack selector** + `k` input and interactive **`MoE Map`** tab (`/api/moe`).
  - **Post-Training & Eval Packs (`F:\shale-data\v7\wave13_data_manifest.json`):** `val_v7_balanced.txt` (`194` docs, `505.6 KB`), `sft_code_v7_exec.txt` (`16,056` pairs, `1` `mbpp_test` overlap skipped!), `sft_math_v7_clean.txt` (`19,473` pairs, `0` `<<...>>` tags, `8,000` `AQuA-RAT`), `sft_v7_balanced_v2.txt` (`43,987` pairs, `21.04 MB`), `orpo_v7.txt` (`19,969` pairs), and **`DAPO` dynamic prompt top-up** in `scripts/rlvr/run_rlvr_grpo.py` (`test_verifiers.py` **`5/5` PASS**).
- **Stage 1 (`Shale-MoE-1.5B` `v7`, `step 11,000`, `720.9M` tok, flat `lr=2.5e-4`) COMPLETE & MERGED INTO `main` (`v1.2.0-moe1.5b-v7-s1`):**
  - `shale_moe15b_v7_s1_step11k_t158.sil` (**`350.89 MB`**, `T158 + FP16 head`), **`--verify 100% EXACT` all 8 backends** (`RX 7900 XTX` `0.000006`, `UHD 770` `0.000010`), **`--wmma-check` PASS (incl. GPU `--grpo` check @ `54.8k tok/s`)**.
  - Generalist (`--suite fast`, RX 7900 XTX): `ARC-Easy` `41.2%` norm (**`54.4%` raw**), `PIQA` **`59.6%` norm** (`58.4%` raw), `HellaSwag` `29.2%` (`33.6%` raw), `GSM8K`/`MBPP` `0/100` *(pre-SFT raw base)*.
  - Balanced Prose (`val_v7_balanced.txt`): **`30.61 PPL / 1.198 BPB`**, **`BLiMP 24/24`**, **`Cloze 24/24`**, **`Gen64 58/64 (90.6%)`**; `USEFUL+RAG`: `InBPB=1.141`, **`OodBPB=1.084` (`Gap=-0.058`)**, `RealUse=27/32 (84.4%)`, `Noise=0/12`.
  - `--inspect-moe --knockout` (`21` cats, `368` experts, live on `http://localhost:8138` **MoE Map**): Code PPL **`3.33–7.11`** (`SQL 3.33`, `C/C++ 3.91`, `Zig/Go 5.16`, `Rust 5.17`, `Python 7.11`), STEM/Math **`12.30–18.34`**, `everyday_diy_cooking 56.17`; **`0` redundant pairs (`>=0.60`)**, `38` specialists, `170` weak (`L1 E10` `ramp=0.00`). Stage 2 decision: `--moe-bias-lr 0.005 -> 0.001`, skip `--clone-split-moe`.
  - Monitor UI (`src/ui/desktop/index.html`): added **`Chat Fmt` toggle** (auto-OFF for `_base`/`_s1`/`_s2`/`_s3`, auto-ON for `_sft`/`_orpo`/`_grpo`).
- **Next Up — Remaining Wave 13 Pre-Stage-2 Work (full spec + human data addendum in [`17-wave13-between-runs-plan.md`](17-wave13-between-runs-plan.md)):**
  1. **Training Speed & VRAM (Target `+25–35%` `tok/s`):** `SonicMoE` `128`-tile rounding, Chunked CE (`1024`-tok), Selective Activation Checkpointing + BF16/FP16 `AttnRes`/MoE scatter, and `Turbo-Muon` pre-conditioning.
  2. **Pretraining/Cooldown Quality:** `doc_id` FlashAttn masking, Layer-1 router centering (`arXiv:2610.37914`), `OP_RHO_MASK` band-pass (`--rho-keep 0.85 --rho-drop-top 0.05`), **`--avg-sil` WSM/WSD-SWA** (`arXiv:2507.17634`, `arXiv:2410.05192`) + `--ckpt-keep 5`, `sqrt_decay`, `rope_theta=50000`, and Stage 3 **data-mix annealing** (`arXiv:2501.00656`).
  3. **Human Data Expansion, Evals & Post-Training:** Expand Python RLVR (`169 -> 5,000+` via `APPS`/`TACO`/`CodeContests`), add `hendrycks_math` / `finemath-4plus` / `MegaMath` (non-synth) / untapped Common Pile (`wikibooks`, `wikiversity`, `pubmed`, `peps`, `ubuntu_irc`) / `Essential-Web`, few-shot base evals + `~3×` faster evals (KV prefix rewind + `rdna3_burst`), Verifier-Filtered RFT/STaR before ORPO/GRPO, and `Dr. GRPO` constant length denominator.
  4. **Execute Stage 2:** Resume `shale_moe15b_v7_s1.silckpt` (`--data-offset 1000000000 --eval-corpus F:\shale-data\v7\val_v7_balanced.txt --moe-bias-lr 0.001 --ckpt-every 500 --ckpt-keep 5`).
- **Note:** Windows AC standby sleep is disabled (`powercfg /change standby-timeout-ac 0`). Desktop monitor daemon runs at `http://localhost:8138`.
