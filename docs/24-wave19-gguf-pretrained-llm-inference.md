# Wave 19: Real Pretrained GGUF LLM Inference, Modular Separation & Hardware-Intrinsic Layers

> **Wave 19** enables zero-dependency import and `100% EXACT` cross-backend inference on real pretrained open-weight GGUF language models (**`SmolLM2-135M-Instruct` @ `60.38 tok/s` GT 740M**, **`157.79 tok/s` prefill**; **`TinyLlama-1.1B-Chat-v1.0` @ `15.79 tok/s` GT 740M**, **`4.07x` CPU AVX1**), while cleanly refactoring the codebase around **Shale-bespoke** ([`src/core/`](core/silicon_format.h)), **external compatibility** ([`src/compat/`](../src/compat/)), **benchmarking** ([`src/bench/`](../src/bench/)), **shared portable layers with hardware-intrinsic deferral** ([`src/layers/`](../src/layers/)), and **archived historical benchmark ledgers** ([`BENCHMARKS-ARCHIVE.md`](BENCHMARKS-ARCHIVE.md), [`QUALITY-ARCHIVE.md`](QUALITY-ARCHIVE.md)).

---

## 1. GGUF Importer, `SIL_FLAG_SILU` & `BPE2`

- **Pure-C99 GGUF v2/v3 Reader (`--import-gguf`)** ([`src/compat/gguf.c`](../src/compat/gguf.c)): Zero external dependencies (`llama.cpp` not required at runtime). Decodes `F32`, `F16`, `BF16`, `Q4_0` *(lossless direct nibble+scale repack into Split-SoA)*, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`, unpermuting `llama`-style interleaved RoPE rows (`wq`, `wk`) into split-half order during conversion.
- **External Dense SwiGLU Flag (`SIL_FLAG_SILU = 0x08`)**: Native Shale architectures run sparse **`ReLU^2`** (`*_ffn_shale_sparse_relu2`) with gate-driven `W3` zero-skipping and dual-side `W2^T`. External GGUF models carry `SIL_FLAG_SILU`, gating `*_ffn_compat_silu()` across CPU Scalar, CPU AVX1, OpenCL GT 740M (`Fused` + `2-SMX Megakernel`), and Intel HD 4000 (`SLM` + `1-WG Megakernel`), plus clean automatic `gt740m_mega` -> `gt740m` shape fallback in [`src/backends/backend.c`](../src/backends/backend.c) when `d_ff > 2560` (`TinyLlama-1.1B`).
- **Dual-Mode `BPE2` Tokenizer** ([`src/core/bpe.c`](../src/core/bpe.c)): Retains backwards-compatible `BPE1` for Shale-native `4096`-vocab models and adds `BPE2` supporting **GPT-2 byte-level BPE** (byte-to-Unicode table, merge rank lookup, ChatML formatting) and **SentencePiece BPE** (`U+2581` space escaping, `<0xXX>` byte fallbacks, max-score merges, Zephyr formatting) with `bpe_is_stop()` turn termination.

---

## 2. Clean Codebase Split & Hardware-Intrinsic Rule

| Module | Purpose | Rule & Ownership |
| :--- | :--- | :--- |
| [`src/core/`](../src/core/) | **Shale-bespoke engine** | `T158` ternary packing, `ReLU^2` zero-skipping, `SubLN`, `QKNorm`/`VRes`, `BPE1`/`BPE2`. |
| [`src/compat/`](../src/compat/) | **External LLM compatibility** | `--import-gguf` reader & dequant/repack logic isolated from native Shale formats. |
| [`src/bench/`](../src/bench/) | **Verify & benchmark harness** | `--self-test`, `--verify`, `--bench`, `--bench-power`, `--bench-shapes` extracted from `src/cli/main.c`. |
| [`src/layers/`](../src/layers/) | **Shared portable C99 layers** | `norm.h`, `rope.h`, `kv_cache.h`, `attention.h`, `activation.h` for scalar/shared paths — **backends with superior native intrinsics (`AVX1`/`F16C`/`SSSE3` `residual_add_avx1`, `rope_apply_avx1`, `rmsnorm_avx1`, Kepler PTX, HD 4000 SLM) always defer to their hardware-native implementation**. |

### OpenCL Kernel Overlap Assessment (`kernels/gk208_infer.cl` vs `kernels/hd4000_infer.cl`)

Only **`~15–20%`** of OpenCL device code (`build_t23_lut`, `T23_ACCUM_BYTE`, `embed_lookup`, `swiglu_*`, `softcap_logits_*`) is identical portable OpenCL C that could live in shared headers (`-I kernels`); **`~80%`** is genuinely silicon-specific (`sm_35` inline PTX `shfl.down.b32`, `ld.global.nc.v4`, `cvt.rn.f16.f32`, 2-SMX grid atomics vs Intel Gen7 unconditional SLM barriers, tree reductions, `vload_half`, `1-WG` resident `64 KB` SLM loops) and remains intentionally specialized per chip.

---

## 3. Verified Pretrained Model Results & Wave 20+ Roadmap

- **Post-Refactor `--self-test` & `--verify`**: Clean `-Werror` builds on both `shale_portable.exe` (`-std=c99`) and native `shale.exe`; **`17/17` `100% EXACT` parity** on `models\smollm2_135m_q4.sil` (`0.000021` GT 740M Fused, `0.000048` 2-SMX Mega, `0.000050` HD 4000 SLM, `0.000059` HD 4000 1-WG Mega, `12/12 EXACT` `KV-FP16` / `KV-INT8`).
- **Observed Inference Speeds (`--ctx 512`, `temp=0.0`)**:
  - **`SmolLM2-135M-Instruct` (`Q4_0`, `72.28 MB` active)**: **`60.38 tok/s`** (`GT 740M Mega`), `59.64 tok/s` (`GT 740M Fused`, **`157.79 tok/s`** prefill), `27.43 tok/s` (`CPU AVX1`), `17.50 tok/s` (`HD 4000 SLM`).
  - **`TinyLlama-1.1B-Chat-v1.0` (`Q4_0`, `555.27 MB` active)**: **`15.79 tok/s`** (`GT 740M Fused`, **`20.97 tok/s`** prefill) vs `3.88 tok/s` (`CPU AVX1`) — **`4.07x` GPU speedup** (vs `T158` where `SSSE3 INT8` CPU leads), with clean greedy English generation & `</s>` EOS stop (`14.82 tok/s` on laptop haiku).
- **Cross-Model Quality Benchmark (`--eval` on GT 740M: `BPB`, `BLiMP`, `StoryCloze`)**:
  - **`Shale-2M-8K-Muon` (`T158`)**: `ValLoss=2.7156 | PPL=15.11 | BPB=1.033 | Top1=43.3% | BLiMP=21/24 (87.5%) | Cloze=23/24 (95.8%)`
  - **`Shale-13M-15K` (`T158`)**: **`ValLoss=2.2347 | PPL=9.34 | BPB=0.850 | Top1=49.6% | BLiMP=19/24 (79.2%) | Cloze=23/24 (95.8%)`**
  - **`Shale-13M-SFT5K` (`T158`)**: `ValLoss=2.5103 | PPL=12.31 | BPB=0.954 | Top1=47.2% | BLiMP=21/24 (87.5%) | Cloze=23/24 (95.8%)`
  - **`SmolLM2-135M-Instruct` (`Q4_0`)**: `ValLoss=2.9653 | PPL=19.40 | BPB=1.054 | Top1=39.2% | BLiMP=20/24 (83.3%) | Cloze=24/24 (100.0%)`
  - **`TinyLlama-1.1B-Chat-v1.0` (`Q4_0`)**: `ValLoss=2.6303 | PPL=13.88 | BPB=1.057 | Top1=49.3% | BLiMP=22/24 (91.7%) | Cloze=22/24 (91.7%)`
- **Historical Benchmark Archival & Wave 1 Retention**: Retired/intermediate Waves 1–16 hardware speeds & `--profile` tables moved to [`BENCHMARKS-ARCHIVE.md`](BENCHMARKS-ARCHIVE.md) and Waves 1–13 quality/ablation tables moved to [`QUALITY-ARCHIVE.md`](QUALITY-ARCHIVE.md), while retaining **Wave 1 initial baselines alongside latest peaks** in top-level `HARDWARE-BENCHMARKS.md` and `MODEL-QUALITY.md`. Full index moved from `README.md` into [`TOC.md`](TOC.md).
- **Secondary / Optional External-Model Notes** *(native **Shale** models remain Priority #1; see [`../EXTERNAL-MODELS.md`](../EXTERNAL-MODELS.md))*:
  1. CPU `Q4_0` `SSSE3`/`AVX1` `pmaddubsw` INT8 activation dot kernel (`~2–3x` CPU `Q4_0` speedup).
  2. Fused `W1 + W3 + SiLU` GPU kernel (`ffn_gate_up_silu`) cutting 2 launches + DRAM round-trip per layer.
  3. Tiled `sx[]` `2-SMX` Kepler megakernel unlocking `d_ff > 2560` (`TinyLlama-1.1B`).
  4. `K=8` batched prefill for `mega` (`~2x` prefill win observed in `gt740m`) + fused `QKV` launch.
  5. `FP16`/quantized `token_emb` row lookup + tied `lm_head` sharing (`2x–4x` RAM savings, unblocking `Qwen2.5-0.5B` on HD 4000).
