# AGENTS.md — Repository Structure, Engineering Policies & Contribution Guide

> Practical guide for **human readers** and **AI / human contributors** navigating, extending, verifying, and documenting **Shale**.

---

## 1. How to Read This Repository

Start with the living overview files first, then dive into port docs (`docs/ports/<target>/`) or chronological wave logs (`docs/01..29-*.md`) when you want historical context or ablation trajectories:

| File | Audience | Purpose & What Belongs Here |
| :--- | :--- | :--- |
| [`README.md`](README.md) | Everyone | High-level snapshot of latest numbers, highlights, build/CLI quick start, and link to `docs/TOC.md`. |
| [`TODO.md`](TODO.md) | Contributors | **Open (`- [ ]`) items only** — remove items once finished and log completed metrics in the active wave summary doc. |
| [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) | Model / ML readers | **Living specification of the latest model architecture** (forward graph, presets, MoE/attention/quantization math, per-layer citations, and historical index). |
| [`docs/POST-TRAINING.md`](docs/POST-TRAINING.md) | Post-training / RLVR | SFT, ORPO, CREMA/GRPO, FS-OPSD, Think-Say faithfulness, merge sweeps, and post-training pipeline design. |
| [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) | Systems / perf readers | **Latest active-wave** inference/training speeds, `--verify` parity, and `--bench-shapes` / external GGUF results. |
| [`MODEL-QUALITY.md`](MODEL-QUALITY.md) | ML / eval readers | **Latest active + Wave 1 baseline** quality metrics (`ValLoss`, `PPL`, `BPB`, `BLiMP`, `StoryCloze`, QA/Generalist/Tier-2), and cross-model comparisons. |
| [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) | External LLM users | Fetch, `--import-gguf`, `--verify`, `--generate`, and `--chat` workflow for pretrained GGUF models. |
| [`docs/TOC.md`](docs/TOC.md) | Full index | Master Table of Contents (guides, archives, port docs, and all chronological wave write-ups). |
| [`docs/BENCHMARKS-ARCHIVE.md`](docs/BENCHMARKS-ARCHIVE.md) | Systems historians | Archived historical speed, profiling, speculative decoding, power, and superseded-wave benchmarks. |
| [`docs/QUALITY-ARCHIVE.md`](docs/QUALITY-ARCHIVE.md) | ML historians | Archived superseded checkpoints and controlled ablations moved out of `MODEL-QUALITY.md`. |
| [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) | Contributors / researchers | **Negative results log**: rejected, reverted, or opt-in experiments with exact measured regressions and root causes. |
| [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md) | Format / systems readers | Exact byte layout of `.sil` (`SIL1`), `.silckpt`, `.silbpe`, `.silrag`, and `.silemb` formats. |
| [`docs/PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md) | Hardware porters | Hardware-first design rules and porting matrix (`AVX2/VNNI`, `RDNA 3`, `GCN 1`, `Kepler`, `Gen7`, `ARM64`, `Web/WASM`, `RVV 1.0`). |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Everyone | Plain-English glossary of LLM, MoE, quantization, RAG, eval, and hardware terms (synced into RAG). |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | Researchers / readers | **Model & engine design citations** only (arXiv papers, vendor tuning manuals, blogs, open-source kernels). |
| [`docs/DATA-SOURCES.md`](docs/DATA-SOURCES.md) | Data / eval readers | **Corpus, code, `.silrag` RAG pack & benchmark sources** with licenses, leakage audits, and builder scripts. |
| [`docs/ports/desktop-rdna3/`](docs/ports/desktop-rdna3/) | Desktop RDNA 3 / Vulkan | Desktop RX 7900 XTX bring-up, WMMA trainer, sparse MoE, active wave trackers (e.g., `18-wave15-*`, `19-wave16-*`), and `HANDOFF.md`. |
| [`docs/ports/web/`](docs/ports/web/) | Web / WASM / WebGPU | Browser build, WASM/WebGPU/WebNN backends, and headless browser CI docs. |
| [`docs/ports/xbox-one-s/`](docs/ports/xbox-one-s/) | Xbox One S UWP | D3D12/HLSL GCN 1/Jaguar AVX1 UWP port and MSIX packaging docs. |
| `docs/01` .. `docs/29-*.md` | Historians | Chronological laptop (`Ivy Bridge` + `Kepler GK208` + `HD 4000`) wave write-ups. |

---

## 2. Codebase Layout & Local Artifacts

- **`src/`** — Modular pure ISO C99 runtime, trainer, server, evals & UI (zero external ML frameworks):
  - [`src/core/`](src/core/): `platform.h` (OS/ISA/endianness/threading/mmap portability), `silicon_format.{h,c}` (`SilConfig`, `SilLayer`, `SilModel`, `T158`/`Q4_0`/MoE packing, `.sil`/`.silckpt` I/O), and `bpe.{h,c}` (`BPE1`/`BPE2` tokenizers + chat templates).
  - [`src/layers/`](src/layers/): Header-only portable ISO C99 shared layers (`norm.h`, `rope.h`, `kv_cache.h`, `attention.h`, `activation.h`). Backend-native intrinsics always take precedence.
  - [`src/compat/`](src/compat/): Zero-dependency GGUF v2/v3 importer isolated from Shale-native kernels.
  - [`src/backends/`](src/backends/): Registry + hardware backends: `cpu/` (scalar C99, AVX1, AVX2/VNNI), `vulkan_wmma/` (RDNA 3 Vulkan WMMA trainer/infer), `d3d12_pc/` (Desktop D3D12/HLSL), `d3d12/` (Xbox One S UWP), `opencl/` (Kepler GK208 & Intel HD 4000), `wasm/`, `webgpu/`, `webnn/`, and `web_hybrid/`.
  - [`src/runtime/`](src/runtime/): `.silrag` v1/v2 BM25F + Binary/Int8 Hybrid RRF RAG (`rag*.c`, `rag_hybrid.h`), bidirectional `.silemb` encoder (`rag_embed.h`, `rag_embed_data.h`, `rag_embed_mine.h`), HTTP `--serve` server, speculative decoding, `SIEVE` sparse-KV (`sieve_attn.h`, `sieve_gpu_plan.h`), `KVBits` cache (`kvbits_cache.h`), and `CrossLink` (`crosslink.h`).
  - [`src/train/`](src/train/): Trainer (`train.{h,c}`, MoE, NorMuon, QAT, Rho-1, MTP), `CREMA` (`crema.h`), `FS-OPSD` (`fs_opsd.h`), `ASM` (`muon_asm.h`), and pure-C99 multi-threaded AVX2 contrastive embedder trainer (`train_embedder.h`, `train_embedder_ops.h`, `train_embedder_opt.h`).
  - [`src/eval/`](src/eval/), [`src/bench/`](src/bench/), [`src/cli/`](src/cli/): Eval harness, `--self-test*`/`--verify`/`--bench*` harnesses, and CLI driver (`main.c`, `cli_tools.c`, `cli_generate.c`, `cli_train.c`, `cli_sft.c`, `cli_orpo_grpo.c`, `cli_sampling.c`).
  - [`src/ui/`](src/ui/): Platform UIs — `desktop/` (monitor & chat server on `:8138`), `web/` (WASM/WebGPU web app), and `xbox_uwp/`.
- **`kernels/`** — Hardware-native shaders & compute kernels:
  - `rdna3_hlsl/` & `rdna3_infer.hlsl` / `rdna3_train.hlsl` (Desktop D3D12/HLSL, incl. `infer_sieve_attn.hlsli`),
  - `rdna3_vk/` & `rdna3_vk_*.comp` / `rdna3_wmma.comp` (RDNA 3 Vulkan cooperative-matrix trainer/infer),
  - `gcn1_infer.hlsl` / `gcn1_train.hlsl` (Xbox One S),
  - `gk208_infer.cl` / `gk208_train.cl` (NVIDIA Kepler),
  - `hd4000_infer.cl` (Intel Gen7), and `webgpu_infer.wgsl`.
- **`scripts/` & CI** — [`scripts/sources.mk`](scripts/sources.mk) (single shared source list consumed by `Makefile`, platform builds, and CI), `desktop/` (data/corpus/RAG/post-training pipelines), `eval/`, `rlvr/`, `harness/`, `tools/`, `web/`, `xbox_uwp/`, `build.ps1`, `fetch_models.sh`, and live [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Local-only directories (NEVER commit)**: `build/`, `models/`, `data/`, and external desktop data root `F:\shale-data`.

---

## 3. Core Engineering, Data & Documentation Rules

1. **Zero External ML Frameworks, Zero External Pretrained Weights, Zero LLM Distillation**:
   - All Shale runtime, inference, and training code (including the `.silemb` embedder and `.silrag` v2 hybrid engine) runs in **100% pure ISO C99 + hardware-native kernels** — no PyTorch, no external ML libraries, and no external pretrained weights.
   - Use **100% human-authored corpora, SFT, RLVR, and RAG data** (never LLM-synthesized or distilled text). Verify strictly **`0` eval collisions** against held-out eval/val files whenever building or modifying datasets.
2. **Avoid Hardcoded Word Lookup Tables**:
   - Do not add brittle hardcoded word/keyword lookup tables in runtime code or data/eval scripts. Use structural rules, corpus statistics, normalization, or learned Shale-native models.
3. **Clean Code Identifiers (No `step` / `phase` / `wave`)**:
   - Never use `step`, `phase`, or `wave` in **new** code file names, headers, structs, fields, or function names. Keep chronological wave labels strictly inside `docs/`.
4. **Avoid Versioning Until Released**:
   - Do **not** create `_v2` / `v2` copies of scripts, artifacts, models, or binary formats while iterating on an unreleased feature. Iterate in-place on the canonical unversioned (or `v1`) name until a version has actually been published/released; only bump versions once backward compatibility with a released artifact is required.
5. **`TODO.md` Open-Items-Only Hygiene**:
   - Keep only open (`- [ ]`) items in [`TODO.md`](TODO.md). Remove completed items and archive them (with exact before/after metrics, SHA-256s, and commands) in the active wave summary markdown (e.g., `docs/ports/desktop-rdna3/19-wave16-scaling-and-rag-v2.md`).
6. **Keep Living Docs Separate from History & Maintain `docs/TOC.md`**:
   - Keep [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) focused on **only the latest architecture**; put chronological milestones in `docs/ports/<target>/NN-*.md` and link them from [`docs/TOC.md`](docs/TOC.md).
   - Keep raw speed (`HARDWARE-BENCHMARKS.md`) separate from quality (`MODEL-QUALITY.md`). Archive superseded suites to `docs/BENCHMARKS-ARCHIVE.md` and `docs/QUALITY-ARCHIVE.md` while retaining Wave 1 baselines alongside the latest peak.
   - Keep **all 6 top-level docs** (`README.md`, `AGENTS.md`, `TODO.md`, `MODEL-QUALITY.md`, `HARDWARE-BENCHMARKS.md`, `EXTERNAL-MODELS.md`) updated at every completed wave or major capability milestone.
7. **Shale-First Priority & Backend-Intrinsic Dominance**:
   - Native Shale models (`T158`, MoE, NorMuon, `.silemb`, `.silrag`) are always priority #1; keep external GGUF compatibility isolated in `src/compat/`. Use tokenizer-invariant **`BPB`** alongside `BLiMP`, `StoryCloze`, QA, Generalist, and Tier-2 suites for cross-tokenizer comparisons.
   - Always defer to superior backend-native intrinsics (`AVX1`/`AVX2`/`VNNI`, `RDNA 3` WMMA/HLSL, `Kepler` PTX, `HD 4000` SLM) rather than replacing fast SIMD/GPU paths with generic scalar helpers.
8. **Citations, Data Sources, Glossary, Negative Results & Disjoint Benchmarks**:
   - Model/algorithm/kernel citations → [`docs/REFERENCES.md`](docs/REFERENCES.md) (arXiv + vendor manuals + engineering blogs + OSS kernels).
   - Corpora, RAG packs, code repos & benchmark datasets → [`docs/DATA-SOURCES.md`](docs/DATA-SOURCES.md) (keep separate from `REFERENCES.md`).
   - Niche terms/abbreviations → [`docs/GLOSSARY.md`](docs/GLOSSARY.md).
   - Rejected, reverted, or opt-in dead ends → [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) with exact commands, numbers, and root cause.
   - Pair every new knowledge domain or capability with a strictly disjoint held-out human-authored benchmark.
9. **Universal Mermaid `xychart-beta` Syntax & Observed Numbers Only**:
   - Use bare `bar [...]` / `line [...]` arrays with **no** quoted series labels inside Mermaid `xychart-beta` blocks, placing an italicized caption line immediately below. Lint with:
     ```powershell
     Select-String -Path *.md,docs\*.md -Pattern '    (bar|line) ["]'
     ```
   - Record **only exact observed outputs** — never estimate or extrapolate metrics from memory.
10. **File Size & Modularity Policy (`250–500` Line Target)**:
    - Keep active source files **`<= 500` lines** across all languages (`src/` and `scripts/` — C/C++, Python, HTML/CSS/JS/TS, and shaders).
    - Avoid artificial micro-splits; keep subsystem-private headers (`*_internal.h`) inside their module and keep [`scripts/sources.mk`](scripts/sources.mk) synced with `Makefile`, platform builds, and CI.

---

## 4. Build, Hardware Verification & Commit Checklist

1. **Protect Active GPU Training Runs**:
   - Never run concurrent GPU jobs on the same device queue, and **never overwrite live `build/win/*`, `build/dxil/*`, or `build/spv/*`** while a training run is active. Build concurrent CPU verification/embedder binaries into a separate scratch directory.
2. **Required Build & Self-Test Gates (0 warnings, `-Wall -Wextra -Werror`)**:
   - Portable C99: `-O2 -std=c99 -Wall -Wextra -Werror -Isrc -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD`
   - Desktop CPU AVX1 & AVX2+FMA builds (using the shared list from [`scripts/sources.mk`](scripts/sources.mk)), plus CI targets in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
   - Run the matching self-tests for what you changed: `--self-test`, `--self-test-kv`, `--self-test-crema`, `--self-test-asm`, `--self-test-sieve`, `--self-test-kvbits`, `--self-test-fs-opsd`, `--self-test-crosslink`, `--self-test-rag-hybrid`, `--self-test-rag-embed`.
   - **Trainer changes**: confirm `--train-check` parity (`max_err = 0.000000`).
   - **Inference / kernel changes**: confirm `--verify` exact greedy token parity.
   - **RAG / quality changes**: run `--eval` / `scripts/eval/audit_rag_recall.py` and record exact measured numbers.
3. **Clean Git Commits & Attribution**:
   - Check `git status -s` before staging; commit only source (`src/`, `kernels/`), `scripts/`, `LICENSE`, and Markdown docs.
   - Author commits under `Rofael Aleezada <me@rofael.com>` and co-sign agent contributions with `Co-authored-by: Google Antigravity <antigravity@google.com>`.
   - Keep `gh` and `git` commands separate (never chain them in one command line).
