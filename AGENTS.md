# AGENTS.md — Repository Structure, Documentation & Contribution Guide

> Practical guide for **human readers** and **AI / human contributors** navigating, reading, extending, and documenting **Shale**.

---

## 1. How to Read This Repository

Start with the living overview files first, then dive into the chronological wave docs (`docs/NN-*.md`) only when you want historical context or ablation trajectories:

| File | Audience | Purpose & What Belongs Here |
| :--- | :--- | :--- |
| [`README.md`](README.md) | Everyone | High-level snapshot of latest peak numbers, highlights, build/CLI quick start, and full Table of Contents. |
| [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) | Model / ML readers | **Living specification of the latest model architecture** (forward graph, `2M` / `13M` / `110M` presets, layer math, quantization formats, per-layer citations, and Section 5 historical index). |
| [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) | Systems / perf readers | **Latest active-wave (`Waves 17–19`)** inference speeds, `--verify` parity, and `--bench-shapes` / external GGUF results. |
| [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) | External LLM users | Fetch, `--import-gguf`, `--verify`, `--generate`, & `--chat` workflow for pretrained GGUF models (`SmolLM2-135M`, `TinyLlama-1.1B`), observed speed/quality comparison, code/kernel split, and secondary optimization notes. |
| [`MODEL-QUALITY.md`](MODEL-QUALITY.md) | ML / eval readers | **Latest active (`Waves 14–16`) + Wave 1 baselines** (`ValLoss`, `PPL`, `BPB`, `BLiMP`, `StoryCloze`), `--fast-int8` fidelity, & Shale-vs-GGUF quality comparison. |
| [`docs/TOC.md`](docs/TOC.md) | Full index | Master Table of Contents (standalone guides, archives, and all chronological `docs/01..NN` wave docs), kept out of `README.md`. |
| [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) | Systems / perf historians | Archived historical training throughput, `--profile`, speculative decoding, `--bench-power`, and Waves 1–16 benchmarks moved out of `HARDWARE-BENCHMARKS.md`. |
| [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md) | ML historians | Archived superseded checkpoints (`Waves 1–13`) and controlled `2M` ablations moved out of `MODEL-QUALITY.md`. |
| [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) | Contributors / researchers | **Negative results log**: rejected, reverted, or opt-in experiments with exact measured regressions/trade-offs and hardware root causes. |
| [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md) | Format / systems readers | Exact byte layout of `.sil` (`SIL1` Split-SoA weights), `.silckpt` training checkpoints, and `.silbpe` tokenizers. |
| [`docs/PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md) | Hardware porters | Six hardware-first design rules and porting matrix (`AVX2/VNNI`, `ARM64 NEON`, Apple `Metal`, AMD `GCN/RDNA`, `Intel Xe`, `RVV 1.0`). |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Everyone | Plain-English glossary of LLM research, MoE, quantization, eval, multimodal, and hardware abbreviations used across Shale (synced into RAG). |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | Researchers / readers | **Model & engine design citations** only: arXiv papers, blogs, vendor tuning docs, and open-source kernels mapped to Shale source files. |
| [`docs/DATA-SOURCES.md`](docs/DATA-SOURCES.md) | Data / eval readers | **Corpus, open-source code, `.silrag` RAG pack & benchmark sources** with licenses, leakage audits, and builder scripts (kept separate from `REFERENCES.md`). |
| `docs/01` .. `docs/NN-wave*.md` | Deep dives & history | Chronological per-wave engineering write-ups documenting why each optimization or architectural change happened over time. |

---

## 2. Codebase Layout & Local Artifacts

- **`src/`** — Modular pure-C runtime & trainer:
  - [`src/core/`](src/core/): [`platform.h`](src/core/platform.h) (OS/ISA/endianness/threading portability), [`silicon_format.h`](src/core/silicon_format.h) / [`silicon_format.c`](src/core/silicon_format.c) (`SilConfig`, `SilLayer`, `SilModel`, `T158` & `Q4_0` Split-SoA packing, `.sil` / `.silckpt` I/O), and [`bpe.h`](src/core/bpe.h) / [`bpe.c`](src/core/bpe.c) (`BPE1` `4096`-vocab & `BPE2` external `GPT-2`/`SentencePiece` tokenizer + `ChatML`/`Zephyr` templates).
  - [`src/layers/`](src/layers/): Header-only portable ISO C99 shared layers ([`norm.h`](src/layers/norm.h), [`rope.h`](src/layers/rope.h), [`kv_cache.h`](src/layers/kv_cache.h), [`attention.h`](src/layers/attention.h), [`activation.h`](src/layers/activation.h)). **Rule**: backends with superior native intrinsics (`AVX1`/`F16C`/`SSSE3`, Kepler PTX, HD 4000 SLM) always defer to their hardware-native path.
  - [`src/compat/`](src/compat/): [`gguf.h`](src/compat/gguf.h) / [`gguf.c`](src/compat/gguf.c) (zero-dependency GGUF v2/v3 importer supporting `F32, F16, BF16, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K`, `llama` RoPE unpermutation, and `SIL_FLAG_SILU` external SwiGLU compatibility, isolated from Shale-bespoke `T158` + `ReLU^2` kernels).
  - [`src/backends/`](src/backends/): [`backend.h`](src/backends/backend.h) / [`backend.c`](src/backends/backend.c) (`SilBackendOps` engine registry & `--backends`, auto megakernel fallback), [`cpu/cpu_scalar.c`](src/backends/cpu/cpu_scalar.c) (zero-intrinsic ISO C99 reference engine with `KV-FP16`/`KV-INT8`), [`cpu/cpu_avx1.c`](src/backends/cpu/cpu_avx1.c) (`AVX1`, `F16C` `KV-FP16`, `SSE4.1` `KV-INT8`, `16 KB` L1d blocked T-MAC, sparse `ReLU^2`, `SSSE3 pshufb` `--fast-int8` LUT & `K=4` batched prefill), and [`opencl/gpu_engine.c`](src/backends/opencl/gpu_engine.c) / [`opencl/ocl_dyn.h`](src/backends/opencl/ocl_dyn.h) (dynamic OpenCL host engine for GT 740M `sm_35` & Intel HD 4000 `1-WG` megakernel / native `KV-INT8` / `4 KB` zero-copy).
  - [`src/bench/`](src/bench/): [`bench.h`](src/bench/bench.h) / [`bench.c`](src/bench/bench.c) (`--self-test`, `--verify`, `--bench`, `--bench-power`, `--bench-shapes` harness extracted cleanly out of CLI).
  - [`src/runtime/`](src/runtime/): [`speculative.h`](src/runtime/speculative.h) / [`speculative.c`](src/runtime/speculative.c) (2-way & 3-way heterogeneous speculative decoding + async `SSD` overlap).
  - [`src/eval/`](src/eval/): [`eval.h`](src/eval/eval.h) / [`eval.c`](src/eval/eval.c) (`--eval`: held-out `PPL`, `BPB`, `Top-1`/`Top-5`, `BLiMP (24)`, `StoryCloze (24)`, `GenBench (64)`).
  - [`src/train/`](src/train/): [`train.h`](src/train/train.h) / [`train.c`](src/train/train.c) (GT 740M trainer: `BitNet` STE QAT, prompt-masked `--sft`, `WSD` LR schedule, `AdamW` / hybrid `Muon NS5`, `.silckpt` checkpointing, `--eval-corpus`).
  - [`src/cli/`](src/cli/): [`main.c`](src/cli/main.c) (CLI driver for `--backends`, `--import-gguf`, `--generate`, persistent multi-turn `--chat`, `--train`, `--eval`; presets `--size 2m|13m|25m`, `--kv`, `--ctx`, `--chat-fmt`).
- **`kernels/`** — OpenCL kernels + inline Kepler PTX:
  - [`kernels/gk208_infer.cl`](kernels/gk208_infer.cl): GT 740M specialized persistent megakernels (`t158`, `q4`, `fp32`, Dual-SMX Split-K FlashDecoding, `-DSIL_GPU_KV_FP16`, negative-`n_steps` prefill), `T2+T3` LUT, `Vec-LUT`, `argmax_batch_sm35`.
  - [`kernels/gk208_train.cl`](kernels/gk208_train.cl): Double-buffered `SGEMM128`, tiled SLM `16`-query `attn_fwd` / `attn_bwd_dq` & coalesced `attn_bwd_dkv`, masked `cross_entropy_fwd_bwd` (`--sft`), `float4` `AdamW` / `Muon`, `QAT` STE.
  - [`kernels/hd4000_infer.cl`](kernels/hd4000_infer.cl): Intel HD 4000 `1-WG` persistent SLM megakernels (`t158`, `q4`, `fp32`, Tiled SLM FlashAttention, `vload_half` `KV-FP16`, native `KV-INT8`, negative-`n_steps` prefill) + `9.22 KB` `T2+T3` SLM zero-copy kernels.
- **`scripts/` & CI** — [`scripts/sources.mk`](scripts/sources.mk) (single shared source list consumed by `Makefile`, desktop/portable/Xbox build scripts, and CI), [`scripts/build.ps1`](scripts/build.ps1) (native `w64devkit` zero-warning build), [`scripts/fetch_organic_corpus.ps1`](scripts/fetch_organic_corpus.ps1) (100% organic corpus + human SFT downloader/splitter), [`scripts/serve_files.ps1`](scripts/serve_files.ps1) (read-only LAN HTTP artifact server for `models/` and `data/` with `Range` resume & `/manifest.txt`), [`scripts/prune_models.ps1`](scripts/prune_models.ps1) (enforce `10 GB` combined `models/` + `data/` cap, archive `T158` snapshots to `models/archive/`, and remove unused intermediates), [`scripts/prune_data.ps1`](scripts/prune_data.ps1) (clean `data\raw/` after build and compress retired/finished training sets into `data/archive/` once hitting the `10 GB` cap or with `-Force`/`-CompressTrain`), [`scripts/build_sft_dataset.ps1`](scripts/build_sft_dataset.ps1) (legacy synthetic SFT builder), and [`scripts/github-actions-ci.yml`](scripts/github-actions-ci.yml) synced with live **green** [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Local-only directories (NEVER commit)**: `build/`, `models/*.sil*`, `models/*.gguf`, `models/*.csv`, `models/archive/`, `data/archive/`, and `data/` stay untracked locally to keep the Git history clean and lightweight.

---

## 3. Documentation Rules for Contributors

1. **Keep Latest Architecture Separate from History & Maintain `docs/TOC.md`**:
   - Edit [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) so it always reflects **only the latest model architecture**, tensor shapes, quantization packing, and math.
   - Do **not** clutter [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) with old before/after comparisons; document chronological wave milestones in a new `docs/NN-waveX-<slug>.md` file and add entries to [Section 5 of `MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md#5-architecture-evolution-historical-docs) and [`docs/TOC.md`](docs/TOC.md) (keep [`README.md`](README.md) concise with compressed highlights and a link to `docs/TOC.md`).
2. **Keep Hardware Speed Separate from Model Quality, Archive Non-Latest Suites, & Retain Wave 1 Baselines**:
   - Put raw **latest active-wave** `tok/s`, `% HW BW`, `--verify` parity, and `--bench-shapes` numbers into [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md), and put **latest active** `ValLoss`, `PPL`, `BPB`, `BLiMP`, `StoryCloze`, `--fast-int8` fidelity, and cross-model quality comparisons into [`MODEL-QUALITY.md`](MODEL-QUALITY.md).
   - **Archive Non-Latest-Wave Suites While Preserving Wave 1 Progress**: Move superseded or retired benchmark suites that are not re-run on the latest waves verbatim into [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) (speed/profiling) and [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md) (quality/ablations), **AND always retain the Wave 1 / initial baseline alongside the latest peak (+ total gain)** in `HARDWARE-BENCHMARKS.md` and `MODEL-QUALITY.md` for every ongoing benchmark tracked from the beginning so progress stays immediately visible.
3. **Shale-First Priority, Organic Data Preference, Architectural Separation & Backend-Intrinsic Dominance**:
   - **Shale Is Always Priority #1**: External GGUF model optimizations may be noted as secondary/optional opportunities, but native **Shale** models (`T158`, `ReLU^2` zero-skipping, `SubLN`, on-silicon Kepler training, `25M`/custom scaling) always take top optimization and quality priority. When comparing quality across Shale (`V=4096`) and external tokenizers (`V=32000`/`49152`), use tokenizer-invariant **`BPB`** alongside **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`**.
   - **Organic, Human-Authored Corpora & SFT Preferred Over Synthetic/Distilled Data**: Prefer 100% human-written text (`Simple English Wikipedia`, `Project Gutenberg`, `BabyLM`, `WikiText-103`) and human-written SFT (`Databricks Dolly 15k`, `OpenAssistant OASST2`) over LLM-synthesized/distilled corpora (`TinyStories` kept only for historical continuity evaluation).
   - **`10 GB` Combined `models/` + `data/` Cap & Unused Cleanup Hygiene**: Automatically run [`scripts/prune_models.ps1`](scripts/prune_models.ps1) and [`scripts/prune_data.ps1`](scripts/prune_data.ps1) whenever combined `models/` + `data/` usage hits **`10 GB`** (or pass `-Force` / `-CompressTrain` after multi-model sweeps) to remove redundant `.silckpt`/`_fp32`/`_q4` intermediates, archive superseded `T158` weights, remove `data/raw/` once splits are built, and compress inactive training sets into `data/archive/`, leaving held-out validation splits uncompressed.
   - **Shale-Bespoke vs. External Compatibility & Benchmarking**: Keep native Shale paths in [`src/core/`](src/core/) cleanly separated from external GGUF/tokenizer compatibility ([`src/compat/`](src/compat/), `SIL_FLAG_SILU`, `*_ffn_compat_silu`) and verify/benchmark harnesses ([`src/bench/`](src/bench/)). Document reproducible external GGUF fetch/import/benchmark instructions in [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md).
   - **Shared `src/layers/` with Intrinsic Deferral**: Put portable shared layer math in [`src/layers/`](src/layers/*.h) and model-specific compositions in model/backend definitions, **always deferring to superior backend-native intrinsics** (`AVX1`/`F16C`/`SSE4.1`/`SSSE3` in `cpu_avx1.c`, inline Kepler PTX in `gk208_infer.cl`, Intel HD 4000 SLM/Gen7 paths in `hd4000_infer.cl`) rather than replacing fast SIMD/GPU code with generic scalar helpers. Keep `~80%` silicon-bespoke OpenCL kernels separate per target architecture; only factor genuinely identical stateless OpenCL C helpers (`~15–20%`, e.g., LUT setup, `embed_lookup`, `swiglu_*`, `softcap_logits_*`) when clean.
4. **Always Cite Sources (arXiv + Public Non-arXiv Docs)**:
   - Every architectural component or math formula in [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) should carry a `**Sources**:` line mapped back to [`docs/REFERENCES.md`](docs/REFERENCES.md).
   - Alongside formal arXiv papers, actively document publicly readable engineering blog posts, vendor tuning manuals (`NVIDIA Kepler`, `PTX ISA`, `Agner Fog`, `0x80.pl`), and open-source implementations (`ggml-org/llama.cpp`, `modded-nanogpt`, `CLBlast`, etc.).
5. **Log Negative Results & Dead Ends in [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md)**:
   - If an experiment regresses speed, fails verification, proves worse on a trade-off, or stays opt-in (`--subln`, `--opt muon`), record its exact command, numbers, and root cause in [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) — **even if it is never shipped in an official Wave**.
6. **Universal Mermaid `xychart-beta` Syntax**:
   - Use bare `bar [...]` and `line [...]` series arrays **without** quoted series labels inside the block (GitHub's Mermaid renderer rejects `bar "Label" [...]`), and place an italicized legend caption line (`*Bars (left to right): ...*`) immediately below the chart.
   - Before committing any chart edits, verify zero violations:
     ```powershell
     Select-String -Path *.md,docs\*.md -Pattern '    (bar|line) ["]'
     ```
7. **Report Only Observed Outputs**:
   - Never estimate, extrapolate, or rewrite benchmark or loss metrics from memory; record exact numbers emitted by `--eval`, `--verify`, `--bench`, `--profile`, `--train`, and `--generate`.
8. **Keep Research Citations, Data Sources, Glossary & Offline RAG in Sync**:
   - **Model/algorithm/kernel design citations** → [`docs/REFERENCES.md`](docs/REFERENCES.md) (and pull relevant ML/LLM research abstracts into `rag_llm_research.txt` via [`scripts/desktop/build_llm_research_data.py`](scripts/desktop/build_llm_research_data.py)).
   - **Training corpora, open-source code repos, `.silrag` RAG packs & benchmark datasets** → [`docs/DATA-SOURCES.md`](docs/DATA-SOURCES.md) (keep strictly separate from `docs/REFERENCES.md`).
   - **New niche abbreviations, metrics, or architectural terms** → plain-English entries in [`docs/GLOSSARY.md`](docs/GLOSSARY.md).
   - After adding/updating docs, glossary, or references, make sure new files are tracked in Git (`git add`, since `build_rag_shale_repo` reads `git ls-files`) and rebuild `rag_shale_docs.txt` + `rag_all_v7.silrag` (CPU-only, zero GPU usage):
     ```bash
     python3 scripts/desktop/build_rag_packs.py --shale-repo-only --build-silrag --shale-bin build/wsl/shale
     ```
9. **Pair Every New Knowledge Base or Capability with a Disjoint Reference Benchmark**:
   - Whenever adding a new domain corpus, RAG pack, or model capability, stage a strictly disjoint held-out human-authored reference benchmark in `F:\shale-data\evals\tier2\` and wire it into [`scripts/eval/run_tier2_eval.py`](scripts/eval/run_tier2_eval.py) (e.g., Astrophysics → `MMLU-Astronomy`, Multilingual → `FLORES-200`, Speech → `LibriSpeech`/`FLEURS`, Vision/Video → `TextVQA`/`DocVQA`/`POPE`/`MMMU`/`Video-MME`).
10. **File Size & Modularity Policy (`250–500` Line Target)**:
    - Target **`250–500` lines** (`<= 500` soft cap) across all active source languages (C/C++, Python, HTML/CSS/JS/TS, and GPU shaders).
    - Avoid artificial `< 200`-line micro-splits that only add header or import boilerplate.
    - Keep subsystem-private headers (`*_internal.h` / `*_internal.hpp`) scoped inside their module directory, and keep the shared C/C++ source list in [`scripts/sources.mk`](scripts/sources.mk) synced with `Makefile`, platform build scripts, and CI.

---

## 4. Build, Hardware Verification & Commit Checklist

1. **Build cleanly (0 warnings)** & run self-contained checks (`make PORTABLE=1 WERROR=1` / `make test`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
   .\build\shale.exe --self-test
   ```
2. **Never run GPU commands concurrently**: On Windows WDDM with a single `Compute 0` GK208 queue, run `--train`, `--train-check`, `--verify`, `--bench`, `--bench-power`, and GPU `--eval` sequentially in a single shell call.
3. **Required verification gates before pushing code changes**:
   - **Trainer changes**: Run `.\build\shale.exe --train-check` and confirm `max_err = 0.000000` across `SGEMM`, `Attention`, and optimizer checks.
   - **Inference / kernel changes**: Run `.\build\shale.exe --verify <model_13m.sil> <model_2m.sil>` and confirm **`100% EXACT`** greedy token parity (`max_logit_err <= 0.000004` for FP32/Q4/T158 kernels, or `<= 0.05` & `< 0.1` PPL delta for INT8 approximate paths).
   - **Quality / data changes**: Run `.\build\shale.exe --eval <model.sil> models\tokenizer.silbpe data\corpus.txt` (held-out validation slice) and record `ValLoss`, `PPL`, `BLiMP`, and `StoryCloze`.
   - **Performance changes**: Run `.\build\shale.exe --bench <model_13m.sil> <model_2m.sil>` to capture `tok/s`, `% HW BW`, and live FFN sparsity.
4. **Clean Git commits & attribution**:
   - Run `git status -s` before staging and commit only source (`src/`, `kernels/`), `scripts/`, `LICENSE`, and Markdown documentation (`*.md`, `docs/*.md`).
   - Author commits under `Rofael Aleezada <me@rofael.com>` (`git config user.name` / `user.email`) and co-sign agent/model contributions with `Co-authored-by: Google Antigravity <antigravity@google.com>`.
