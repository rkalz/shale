# Shale Main-Line Handoff (Wave 24, i5-3337U + GT 740M + HD 4000)

Separate from the Xbox One S handoff (`docs/ports/xbox-one-s/HANDOFF.md`). Written when AI compute ran out and the 2013 laptop was about to be shut down (`2026-12-11 ~08:00` local).

## 1. State

- **Shipped (Wave 23, CI green `a974957`)**: `Shale-25M-Organic-v3` (`1.820` Organic BPB / `64.35` PPL / `58.16` WT-103 Valid), `Shale-13M-Organic-v3-8K` (`24/24` BLiMP, `48/64` GenBench), SFT variants, `Shale-50M` decode numbers.
- **Wave 24 (this session, committed locally as `bb1210b`, merged with `origin/main` Xbox port)**:
  - `src/runtime/rag.{c,h}`: zero-dependency BM25 retriever (`--rag`, `--rag-k`, `--eval-useful --rag`), stopword list expanded and `IDF^2` weighting.
  - `--orpo` / `--orpo-lambda` zero-reference trainer (single + dual GPU), `S>256` dual-GPU fallback, `--no-repeat-ngram`, `--size 85m`.
  - Docs: `docs/29-wave24-shale-50m-organic-v4-rag-orpo.md`, `docs/TOC.md`, `README.md`, `HARDWARE-BENCHMARKS.md`, `docs/DEAD-ENDS.md`.
- `rag.c` was added to `Makefile`, `scripts/build.ps1`, `.github/workflows/ci.yml`, `scripts/github-actions-ci.yml`, `scripts/xbox_uwp/build_xbox.{ps1,sh}`.
- **Not verified**: the stopword/`IDF^2` fix was never confirmed against the photosynthesis query (the eval/generate run was cancelled). ORPO was only smoke-tested (`13M`, 5 steps, loss `4.4448 -> 4.1724`); no ORPO model was trained or evaluated.

## 2. Abandoned / incomplete

- **`Shale-50M-Organic-v4-8K` Phase A** was killed at step `~600/2400` (`loss 4.7282`, `~290 tok/s`, split `5+3`). Only the step-400 best checkpoint survives: `models/shale_50m_v4_8k_phaseA_best_{fp32,t158}.sil` (`ValLoss 5.3469`, `BPB 2.148`). The `.silckpt` was deleted, so it cannot be resumed. It is **not** a usable model, only a partial checkpoint.
- Phase B (factual cooldown + QAT), 50M SFT, and ORPO were never run. Organic v4 data (`data/organic_*_v4.txt`, `models/organic_train_v4_8k.siltok`) is built and ready.
- `85M` cannot train on the GT 740M (`err=-4`, `CL_MEM_OBJECT_ALLOCATION_FAILURE` at `B=1, S=256, --grad-ckpt`); `50M` is the 2 GB ceiling. `85M` inference works (`262.87` CPU INT8 / `249.93` 740M burst / `85.14` HD4K tok/s).

## 3. Release

- Assets staged in `brain/f380ed2b-fb5f-4e2e-8956-bb50e34e0910/scratch/release_v1/` (`12` files incl. `SHA256SUMS.txt`) with notes in `scratch/release_notes_v1.md`. Publish with `gh release create v1.0.0 <files> --notes-file ...` (needs unsandboxed network).
- The release notes label the `50M` file as an early Phase A checkpoint. Re-check that wording before publishing.
- CI on the merged commit has not been run. Push first, then confirm all jobs (incl. `xbox-uwp`, `macos-arm64-xbox-cross`) are green.

## 4. How to work on this

```powershell
Set-Location C:\Users\aleez\.gemini\antigravity\scratch\silicon-lm
powershell -ExecutionPolicy Bypass -File scripts\build.ps1      # native OpenCL build
.\build\shale.exe --self-test
# -Werror matrix: see .github/workflows/ci.yml (Portable C99, AVX1 -DSIL_NO_OPENCL)
```

Rules (also in `AGENTS.md`): organic data only (no synthetic/distilled), never touch frozen held-out splits (`data/organic_valid.txt`, `data/wikitext103_{valid,test}.txt`), keep `models/ + data/ < 10 GB`, never commit `models/`, `data/`, `build/`, don't rebuild `build/shale.exe` while a training run holds it, and CPU+GPU training is out of scope (separate effort).

## 5. Next steps (ranked)

1. Rebuild and verify `--rag` on `Explain how photosynthesis works in simple terms.` and `--eval-useful --rag data/organic_rag_v4.txt` for `25M`/`13M` SFT; record numbers in `MODEL-QUALITY.md`.
2. Restart `50M` Phase A from scratch (`~16 h` for 2400 steps at `~280 tok/s`) or reduce to a shorter schedule, then Phase B (`--qat`, fall back to `--batch 2 --grad-accum 16` on `err=-4`), SFT, ORPO.
3. Train and evaluate a real ORPO model on `data/organic_orpo_v4.txt` (start from `13M-8K-SFT`).
4. Add `19/19 --verify` for any new `50M` model and update `MODEL-QUALITY.md` / `HARDWARE-BENCHMARKS.md` with measured values only.
