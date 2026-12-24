# 16 — Generalist Evaluation Suite (`ARC-Easy`, `PIQA`, `HellaSwag`, `GSM8K`, `MBPP`) & RLVR / GRPO Post-Training Pipeline

> **Built strictly CPU-only while `Shale-MoE-1.5B` `v7` Stage 1 trains live on the RX 7900 XTX (`~10,080 tok/s`, zero GPU contention, `0.13%` tok/s delta).**  
> **Branch**: `desktop-rdna3` (isolated from `main`)

---

## 1. Summary

To fairly measure **`Shale-MoE-1.5B` (`v7`)**'s generalist gains over **`Shale-300M` v1** — and to unlock verifiable post-training on Python code and grade-school math — this wave adds:

1. **Model-load-once portable ISO C99 CLI scorers** (`--score-mc`, `--gen-batch`) in `src/eval/eval.{h,c}` and `src/cli/main.c`.
2. **Native advantage-weighted `--grpo` RLVR trainer mode** in `src/train/train.h`, `src/cli/main.c` (`load_grpo_dataset`), and `src/backends/vulkan_wmma/vk_wmma_train.cpp` (reusing `OP_SCALE_ROWS_F16` with double-buffered `d_seq_scales_ring[2]` staged race-free inside `stage_up_ring[slot]`).
3. **Human-authored, anti-collapse eval & RLVR datasets** staged on `F:\shale-data\{evals,rlvr}\` with SHA-256 manifests.
4. **Deterministic Python verifiers, AST safety checks, generalist eval runner, and online GRPO orchestrator** under `scripts/eval/` and `scripts/rlvr/`.
5. **CPU-only `Shale-300M` v1 generalist baselines** (`Base` vs `ORPO`, `--threads 8`, zero GPU touch).

---

## 2. Architecture & CLI Reference

### 2.1 `--score-mc` (Multiple-Choice Conditional Log-Likelihood)
```text
shale --score-mc <model.sil> <bpe.silbpe> <in.tsv> <out.tsv> [--backend avx2_vnni] [--threads 8] [--max-items N] [--ctx 512]
```
- Loads `SilModel`, `SilBpe`, and `SilEngine` **once**.
- Input TSV: `<id>\t<gold_idx>\t<prompt_esc>\t<choice0_esc>\t<choice1_esc>...` (up to 8 choices).
- Concatenates `prompt + choice` before BPE encoding for exact boundary merges, finds the longest common token prefix `lcp`, prefills `ftoks[0..lcp-2]`, and accumulates exact conditional log-likelihood `sum log P(choice_t | prompt, choice_<t>)`.
- Reports both raw sum (`acc_raw`) and byte-length-normalized (`acc_norm`) accuracy.

### 2.2 `--gen-batch` (Batch Evaluation & GRPO Rollout Generator)
```text
shale --gen-batch <model.sil> <bpe.silbpe> <in.tsv> <out.tsv> [--backend avx2_vnni|rdna3_burst] [--threads 8] [--tokens 192] [--n-samples G] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--seed U] [--chat-fmt] [--ctx 512]
```
- Loads the model **once** and emits `G` completions per prompt with deterministic per-`(item, sample)` PRNG seeding.
- Supports greedy eval (`--temp 0.0 --n-samples 1`) and stochastic GRPO rollouts (`--temp 0.8 --n-samples 8`).
- Stops cleanly on `bpe_is_stop(bpe, tok)` and chat turn markers (`\nUser:`, `<|endoftext|>`, `<|im_end|>`, `<|im_start|>`) when `--chat-fmt` is set.

### 2.3 Native `--grpo` RLVR Policy Optimization
```text
shale --train <round_grpo.tsv> <bpe.silbpe> <out_prefix> --grpo [--grpo-clip 2.0] --init-from <cur_fp32.sil> ...
```
- TSV record format (newline/tab/CR/backslash escaped, immune to multi-line Python blocks):
  `<advantage_float>\t<prompt_esc>\t<response_esc>`
- Reuses `pack_masked_pair` (`tgt = -1` on prompt & padding) and `OP_SCALE_ROWS_F16` (`mode=0` per-sequence gradient scaling):
  `scale[b] = clamp(adv[b], -grpo_clip, grpo_clip) * (128.0 / max(valid_toks[b], 1))`
- Positive advantage reinforces the completion via standard NLL descent; negative advantage repels it via negated gradient; `inv_tok = 1 / (128.0 * B * ga)` keeps gradient norm scaling identical to `--orpo`.
- `d_seq_scales_ring[2]` is copied from `stage_up_ring[slot]` inside each microbatch command buffer (zero extra sync, race-free under 2-slot ping-pong submission).
- **Note:** A 10-step 1-batch GRPO unit check (`+1.0` vs `-1.0` advantage) was added inside `vk_wmma_train_sanity_check` but **not yet executed on GPU** while Stage 1 trains. Run `build_desktop.ps1` and `build\win\shale.exe --wmma-check` once Stage 1 completes.

---

## 3. Staged Human-Authored Datasets (`F:\shale-data\`)

Downloaded via `scripts/desktop/prepare_eval_and_rlvr_data.py` (parquet fallback with zero `datasets` dependency; zero unaudited AI dumps).

| Split / File | Source | Full Count | Fast Subset | Bytes (Full) |
| :--- | :--- | ---: | ---: | ---: |
| `evals/arc_easy_test.jsonl` | `allenai/ai2_arc` (`ARC-Easy`, `test`) | 2,376 | 250 | 740,721 |
| `evals/piqa_valid.jsonl` | `baber/piqa` (`validation`) | 1,838 | 250 | 589,860 |
| `evals/hellaswag_valid.jsonl` | `Rowan/hellaswag` (`validation`) | 10,042 | 250 | 8,311,501 |
| `evals/gsm8k_test.jsonl` | `openai/gsm8k` (`main`, `test`) | 1,319 | 100 | 815,466 |
| `evals/mbpp_test.jsonl` | `google-research-datasets/mbpp` (`sanitized`, `test`) | 257 | 100 | 143,147 |
| `rlvr/gsm8k_train.jsonl` | `openai/gsm8k` (`main`, `train`) | 7,473 | — | 4,551,721 |
| `rlvr/mbpp_train.jsonl` | `google-research-datasets/mbpp` (`sanitized`, `train+prompt+validation`, disjoint) | 170 | — | 95,077 |

SHA-256 digests are recorded in `F:\shale-data\evals\manifest.json` and `F:\shale-data\rlvr\manifest.json`.

---

## 4. `Shale-300M` v1 CPU-Only Generalist Baseline (`--suite fast`)

Run in WSL2 via `./build/wsl/shale --backend avx2_vnni --threads 8` (16 threads and 100% of RX 7900 XTX reserved for Stage 1). Tokenizer: `F:\shale-data\shale_16k.silbpe`.

| Task | N | Random | `Shale-300M-v1-Base` (`acc_norm` / `acc_raw`) | `Shale-300M-v1-ORPO` (`acc_norm` / `acc_raw`) | Delta (`acc_norm`) |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **`ARC-Easy`** | 250 | 25% | `43.60%` (109) / `51.60%` (129) | **`45.60%`** (114) / `50.80%` (127) | **`+2.00%`** |
| **`PIQA`** | 250 | 50% | `57.60%` (144) / `58.40%` (146) | **`58.00%`** (145) / `58.40%` (146) | **`+0.40%`** |
| **`HellaSwag`** | 250 | 25% | `31.20%` (78) / `37.20%` (93) | **`33.60%`** (84) / `38.00%` (95) | **`+2.40%`** |
| **`GSM8K`** | 100 | — | `0.00%` (0/100, `124.68 tok/s`) | `0.00%` (0/100, `86.24 tok/s`, `--chat-fmt`) | `0.00%` |
| **`MBPP`** | 100 | — | `0.00%` (0/100, `136.93 tok/s`) | `0.00%` (0/100, `118.91 tok/s`, `--chat-fmt`) | `0.00%` |
| **Elapsed** | — | — | `17m32s` | `16m51s` | — |

**Key Observations:**
- Post-training (`SFT + ORPO`) improved **`acc_norm` on all three MC benchmarks** (`+2.00%` `ARC-Easy`, `+0.40%` `PIQA`, `+2.40%` `HellaSwag`).
- On `GSM8K` and `MBPP`, `Shale-300M` v1 (pre-`v7` corpus with zero Python code and minimal grade-school math) scored `0/100`: `Base` echoed the literal `'#### <number>'` placeholder and ` ```python` fence; `ORPO` followed the chat format (`def remove_Occ(...):`) but put literal test arguments in the signature and repeated `#` on `GSM8K`. This gives a clean zero-floor baseline for **`v7` `Shale-MoE-1.5B`**.

---

## 5. Verifier Safety & Build Verification

- **`scripts/rlvr/verifiers.py`:**
  - `verify_gsm8k`: handles `####`, `\boxed{}`, `"answer is"`, currency `$`, commas, and fractions (`3/4`).
  - `verify_python_mbpp`: AST syntax + forbidden import/call filter (`os`, `sys`, `subprocess`, `socket`, `ctypes`, `open`, `exec`, `eval`, etc.), executed in isolated `python -I` subprocess with `stdin=DEVNULL` and strict `3.0s` timeout.
  - `compute_group_advantages`: group-relative z-score `A_i = (r_i - mean) / (std + eps)`; drops zero-variance groups.
- **CPU-Only Verification Results:**
  - `build\win\shale_eval.exe` (isolated build in `build\win\obj_eval\`, live `build\win\shale.exe` untouched): `0` warnings, clean PE imports (only `KERNEL32.dll` + UCRT).
  - `build\win\shale_eval.exe` 2-item smoke test (`avx2_vnni`, 4T): `SCORE-MC 2/2`, `GEN-BATCH 55.42 tok/s`.
  - WSL2 `build/wsl/shale` (`SKIP_DXIL=1 bash scripts/desktop/build_desktop.sh`): `0` warnings.
  - Portable ISO C99 (`make PORTABLE=1 WERROR=1`): `0` warnings, `--self-test` **ALL CHECKS PASSED** (incl. MoE round-trip).
  - `scripts/rlvr/test_verifiers.py`: **4/4 OK** (`0.517s`).
  - `scripts/rlvr/run_rlvr_grpo.py --dry-run`: `pass=14/32 (43.8%)`, `kept_groups=7/8`, `rows=28`, exact `±0.999998` normalized advantages written to `round_1_grpo.tsv`.

---

## 6. Live `Shale-MoE-1.5B` `v7` Stage 1 Status During This Work

| Step | Train Loss | `t+2` MTP Loss | MoE Load Min..Max | `val_loss` / `val_ppl` | Throughput | `qat_a` |
| ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `1` | `10.4457` | `10.4737` | `0.5..20.8%` | — | `10,556.5 tok/s` | `0.00` |
| `50` | `8.3149` | `8.4281` | `0.1..39.9%` | — | `10,116.5 tok/s` | `0.10` |
| `100` | `6.6573` | `7.0450` | `1.8..14.5%` | — | `10,089.9 tok/s` | `0.20` |
| `150` | `6.0210` | `6.4529` | `2.7..10.7%` | — | `10,081.5 tok/s` | `0.30` |
| `200` | `5.4444` | `5.9051` | `2.5..11.2%` | — | `10,076.7 tok/s` | `0.40` |
| `250` | `5.2525` | `5.6355` | `3.6..11.9%` | **`5.3929` / `219.84`** | `10,074.6 tok/s` | `0.50` |
| `300` | `4.8092` | `5.3338` | `2.6..10.1%` | — | `10,067.8 tok/s` | `0.60` |
| `350` | `4.5552` | `5.1974` | `3.6..10.4%` | — | `10,069.6 tok/s` | `0.70` |
| `400` | `4.2140` | `5.0414` | `4.5..8.7%` | — | `10,076.6 tok/s` | `0.80` |
| `450` | `3.9191` | `4.8127` | `4.1..10.4%` | — | `10,080.9 tok/s` | `0.90` |

---

## 7. Post-Stage-1 Commands (Run Only After `v7` Stage 1 Finishes!)

```powershell
# 1. Rebuild production shale.exe and run the new GRPO GPU sanity check
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --wmma-check

# 2. Evaluate Shale-MoE-1.5B v7 checkpoint (fast GPU/CPU comparison)
python3 scripts/eval/run_generalist_eval.py --shale ./build/win/shale.exe `
  --model F:\shale-data\models\shale_moe15b_v7_s1_t158.sil `
  --bpe F:\shale-data\v7\shale_32k_v7.silbpe --suite fast --backend avx2_vnni --threads 8

# 3. Launch online RLVR/GRPO on top of SFT + ORPO checkpoint
python3 scripts/rlvr/run_rlvr_grpo.py --shale ./build/win/shale.exe `
  --model-init-fp32 F:\shale-data\models\shale_moe15b_v7_orpo_fp32.sil `
  --model-rollout F:\shale-data\models\shale_moe15b_v7_orpo_t158.sil `
  --bpe F:\shale-data\v7\shale_32k_v7.silbpe --size moe1.5b `
  --rounds 4 --prompts-per-round 64 --group-size 8 --steps-per-round 40 `
  --sft-anchor-file F:\shale-data\v7\sft\sft_v7_balanced.txt --sft-anchor-count 64
```
