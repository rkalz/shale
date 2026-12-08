# AGENTS.md — Repository Structure, Documentation & Contribution Guide

> Practical guide for **human readers** and **AI / human contributors** navigating, reading, extending, and documenting **Shale**.

---

## 1. How to Read This Repository

Start with the living overview files first, then dive into the chronological wave docs (`docs/NN-*.md`) only when you want historical context or ablation trajectories:

| File | Audience | Purpose & What Belongs Here |
| :--- | :--- | :--- |
| [`README.md`](README.md) | Everyone | High-level snapshot of latest peak numbers, highlights, build/CLI quick start, and full Table of Contents. |
| [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) | Model / ML readers | **Living specification of the latest model architecture** (forward graph, `2M` / `13M` / `110M` presets, layer math, quantization formats, per-layer citations, and Section 5 historical index). |
| [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) | Systems / perf readers | Training throughput, GPU `--profile` kernel breakdowns, inference `--bench` speeds across all waves, FFN sparsity, and speculative decoding speedups. |
| [`MODEL-QUALITY.md`](MODEL-QUALITY.md) | ML / eval readers | Strictly disjoint held-out validation `ValLoss` / `PPL`, `Top-1` / `Top-5`, `BLiMP (24)`, `StoryCloze (24)`, `--fast-int8` fidelity, and optimizer A/B comparisons. |
| [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) | Contributors / researchers | **Negative results log**: rejected, reverted, or opt-in experiments with exact measured regressions/trade-offs and hardware root causes. |
| [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md) | Format / systems readers | Exact byte layout of `.sil` (`SIL1` Split-SoA weights), `.silckpt` training checkpoints, and `.silbpe` tokenizers. |
| [`docs/PORTING-PLAYBOOK.md`](docs/PORTING-PLAYBOOK.md) | Hardware porters | Six hardware-first design rules and porting matrix (`AVX2/VNNI`, `ARM64 NEON`, Apple `Metal`, AMD `GCN/RDNA`, `Intel Xe`, `RVV 1.0`). |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | Researchers / readers | Formal citations mapping arXiv papers **and** public engineering blogs, vendor docs, and open-source repos to exact source files in Shale. |
| `docs/01` .. `docs/NN-wave*.md` | Deep dives & history | Chronological per-wave engineering write-ups documenting why each optimization or architectural change happened over time. |

---

## 2. Codebase Layout & Local Artifacts

- **`src/`** — Modular pure-C runtime & trainer:
  - [`src/core/`](src/core/): [`platform.h`](src/core/platform.h) (OS/ISA/endianness/threading portability), [`silicon_format.h`](src/core/silicon_format.h) / [`silicon_format.c`](src/core/silicon_format.c) (`SilConfig`, `SilLayer`, `SilModel`, `T158` & `Q4_0` Split-SoA packing, `.sil` / `.silckpt` I/O), and [`bpe.c`](src/core/bpe.c) (`4096`-vocab byte-level BPE).
  - [`src/backends/`](src/backends/): [`backend.h`](src/backends/backend.h) / [`backend.c`](src/backends/backend.c) (`SilBackendOps` engine registry & `--backends`), [`cpu/cpu_scalar.c`](src/backends/cpu/cpu_scalar.c) (zero-intrinsic ISO C99 reference engine with `KV-FP16`/`KV-INT8`), [`cpu/cpu_avx1.c`](src/backends/cpu/cpu_avx1.c) (`AVX1`, `F16C` `KV-FP16`, `SSE4.1` `KV-INT8`, `16 KB` L1d blocked T-MAC, sparse `ReLU^2`, `SSSE3 pshufb` `--fast-int8` LUT & `K=4` batched prefill), and [`opencl/gpu_engine.c`](src/backends/opencl/gpu_engine.c) / [`opencl/ocl_dyn.h`](src/backends/opencl/ocl_dyn.h) (dynamic OpenCL host engine for GT 740M `sm_35` & Intel HD 4000 `1-WG` megakernel / native `KV-INT8` / `4 KB` zero-copy).
  - [`src/runtime/`](src/runtime/): [`speculative.h`](src/runtime/speculative.h) / [`speculative.c`](src/runtime/speculative.c) (2-way & 3-way heterogeneous speculative decoding + async `SSD` overlap).
  - [`src/eval/`](src/eval/): [`eval.h`](src/eval/eval.h) / [`eval.c`](src/eval/eval.c) (`--eval`: held-out `PPL`, `Top-1`/`Top-5`, `BLiMP`, `StoryCloze`).
  - [`src/train/`](src/train/): [`train.h`](src/train/train.h) / [`train.c`](src/train/train.c) (GT 740M trainer: `BitNet` STE QAT, prompt-masked `--sft`, `WSD` LR schedule, `AdamW` / hybrid `Muon NS5`, `.silckpt` checkpointing, `--eval-corpus`).
  - [`src/cli/`](src/cli/): [`main.c`](src/cli/main.c) (CLI driver for `--backends`, `--self-test`, `--verify`, `--bench`, `--bench-power`, `--bench-shapes`, `--generate`, persistent multi-turn `--chat`, `--train`, `--eval`; presets `--size 2m|13m|25m`, `--kv`, `--ctx`, `--chat-fmt`).
- **`kernels/`** — OpenCL kernels + inline Kepler PTX:
  - [`kernels/gk208_infer.cl`](kernels/gk208_infer.cl): GT 740M specialized persistent megakernels (`t158`, `q4`, `fp32`, Dual-SMX Split-K FlashDecoding, `-DSIL_GPU_KV_FP16`, negative-`n_steps` prefill), `T2+T3` LUT, `Vec-LUT`, `argmax_batch_sm35`.
  - [`kernels/gk208_train.cl`](kernels/gk208_train.cl): Double-buffered `SGEMM128`, tiled SLM `16`-query `attn_fwd` / `attn_bwd_dq` & coalesced `attn_bwd_dkv`, masked `cross_entropy_fwd_bwd` (`--sft`), `float4` `AdamW` / `Muon`, `QAT` STE.
  - [`kernels/hd4000_infer.cl`](kernels/hd4000_infer.cl): Intel HD 4000 `1-WG` persistent SLM megakernels (`t158`, `q4`, `fp32`, Tiled SLM FlashAttention, `vload_half` `KV-FP16`, native `KV-INT8`, negative-`n_steps` prefill) + `9.22 KB` `T2+T3` SLM zero-copy kernels.
- **`scripts/` & CI** — [`scripts/build.ps1`](scripts/build.ps1) (native `w64devkit` zero-warning build), [`scripts/prune_models.ps1`](scripts/prune_models.ps1) (archive `T158` snapshots to `models/archive/` and clean superseded `.silckpt`/FP32/Q4 artifacts), [`scripts/build_sft_dataset.ps1`](scripts/build_sft_dataset.ps1) (`5,072`-pair single+multi-turn SFT builder), and [`scripts/github-actions-ci.yml`](scripts/github-actions-ci.yml) synced with live **green** [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Local-only directories (NEVER commit)**: `build/`, `models/*.sil*`, `models/*.csv`, `models/archive/`, and `data/` stay untracked locally to keep the Git history clean and lightweight.

---

## 3. Documentation Rules for Contributors

1. **Keep Latest Architecture Separate from History**:
   - Edit [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) so it always reflects **only the latest model architecture**, tensor shapes, quantization packing, and math.
   - Do **not** clutter [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) with old before/after comparisons; document chronological wave milestones in a new `docs/NN-waveX-<slug>.md` file and add one row to [Section 5 of `MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md#5-architecture-evolution-historical-docs) and [`README.md`](README.md).
2. **Keep Hardware Speed Separate from Model Quality**:
   - Put raw `tok/s`, `% HW BW`, `--profile` millisecond buckets, and speculative throughput into [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md).
   - Put held-out `ValLoss`, `PPL`, `Top-1` / `Top-5`, `BLiMP`, `StoryCloze`, `--fast-int8` fidelity, and training quality curves into [`MODEL-QUALITY.md`](MODEL-QUALITY.md).
3. **Always Cite Sources (arXiv + Public Non-arXiv Docs)**:
   - Every architectural component or math formula in [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) should carry a `**Sources**:` line mapped back to [`docs/REFERENCES.md`](docs/REFERENCES.md).
   - Alongside formal arXiv papers, actively document publicly readable engineering blog posts, vendor tuning manuals (`NVIDIA Kepler`, `PTX ISA`, `Agner Fog`, `0x80.pl`), and open-source implementations (`ggml-org/llama.cpp`, `modded-nanogpt`, `CLBlast`, etc.).
4. **Log Negative Results & Dead Ends in [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md)**:
   - If an experiment regresses speed, fails verification, proves worse on a trade-off, or stays opt-in (`--subln`, `--opt muon`), record its exact command, numbers, and root cause in [`docs/DEAD-ENDS.md`](docs/DEAD-ENDS.md) — **even if it is never shipped in an official Wave**.
5. **Universal Mermaid `xychart-beta` Syntax**:
   - Use bare `bar [...]` and `line [...]` series arrays **without** quoted series labels inside the block (GitHub's Mermaid renderer rejects `bar "Label" [...]`), and place an italicized legend caption line (`*Bars (left to right): ...*`) immediately below the chart.
   - Before committing any chart edits, verify zero violations:
     ```powershell
     Select-String -Path *.md,docs\*.md -Pattern '    (bar|line) ["]'
     ```
6. **Report Only Observed Outputs**:
   - Never estimate, extrapolate, or rewrite benchmark or loss metrics from memory; record exact numbers emitted by `--eval`, `--verify`, `--bench`, `--profile`, `--train`, and `--generate`.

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
