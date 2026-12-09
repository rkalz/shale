# Shale Documentation Index & Table of Contents

> Full repository navigation index moved out of [`../README.md`](../README.md) to keep the landing page concise.

---

## 1. Standalone Guides, Specifications & Archives

- [`../AGENTS.md`](../AGENTS.md) — Guide for humans and coding agents on repo structure, reading order, intrinsic deferral, Shale-first priority, benchmark archival rules, and contribution workflow
- [`../EXTERNAL-MODELS.md`](../EXTERNAL-MODELS.md) — Copy-pasteable fetch, `--import-gguf`, `--verify`, `--generate`, & `--chat` workflow for pretrained Hugging Face GGUF models, observed speed/quality comparison, code/kernel split, and secondary external optimization notes
- [`../HARDWARE-BENCHMARKS.md`](../HARDWARE-BENCHMARKS.md) — **Latest active-wave (`Waves 17–19`)** speed, Wave 1 -> latest peak progressions, `--verify` parity, and `--bench-shapes` / external GGUF results
- [`../MODEL-QUALITY.md`](../MODEL-QUALITY.md) — **Latest active (`Waves 14–22`)** multi-domain `ValLoss` / `PPL` / `BPB` (`Organic`, `WikiText-103`, `TinyStories`), INT8 fidelity, `--eval-useful` anti-overfitting suite, `BLiMP`, `StoryCloze`, `GenBench (64)`, & 14-model comparison
- [`BENCHMARKS-ARCHIVE.md`](BENCHMARKS-ARCHIVE.md) — Historical training throughput, `--profile`, speculative decoding, `--bench-power`, & Waves 1–16 benchmark archive
- [`QUALITY-ARCHIVE.md`](QUALITY-ARCHIVE.md) — Superseded quality checkpoints (`Waves 1–13`) & controlled `2M` ablations archive
- [`MODEL-ARCHITECTURE.md`](MODEL-ARCHITECTURE.md) — Human-readable layer definitions, presets (`2M`, `13M`, `25M`, `110M`), math, and code map
- [`SIL-FORMAT.md`](SIL-FORMAT.md) — Binary `.sil`, `.silckpt`, and `.silbpe` (`BPE1`/`BPE2`) file format specification
- [`PORTING-PLAYBOOK.md`](PORTING-PLAYBOOK.md) — Hardware-first lessons from implemented backends + future target porting matrix (`AVX2/VNNI`, `ARM64 NEON`, Apple `Metal`, `GCN/RDNA`, `Intel Xe`, `RVV 1.0`)
- [`DEAD-ENDS.md`](DEAD-ENDS.md) — Rejected, reverted, and non-default experiments with measured root causes
- [`REFERENCES.md`](REFERENCES.md) — Formal papers and technical documentation mapped to Shale implementations

---

## 2. Chronological Design & Optimization Waves (`docs/01` .. `docs/27`)

- [01 — Hardware Profile](01-hardware-profile.md) — Platform characterization & OpenCL + inline PTX rationale
- [02 — Format & Tokenizer](02-format-and-tokenizer.md) — Split-SoA `.sil` overview (`Q4_0`, `T158`) & 4096-vocab byte-level BPE
- [03 — Wave-1 Inference](03-wave1-inference.md) — CPU AVX1 T-MAC, GT 740M PTX & Megakernel, HD 4000, & Speculative Decoding
- [04 — Wave-1 Bugfixes & Baselines](04-wave1-bugfixes-and-baselines.md) — Non-volatile `shfl`, non-coherent `ld.global.nc`, WDDM queues, & baselines
- [05 — Eval Suite & Wave-1 Results](05-eval-suite-and-wave1-results.md) — Held-out PPL / BLiMP / StoryCloze & scaling math
- [06 — Wave-2 Optimizations](06-wave2-optimizations.md) — Zero-barrier `T158_TRITS`, parallel CPU LUT, `128x64` SGEMM, & zero-sync clipping
- [07 — Wave-3 Sparsity, Checkpoints & Profiler](07-wave3-sparsity-checkpoints-and-profile.md) — Exact `ReLU^2` zero-skipping, 4-warp SLM attention, `.silckpt`/WSD, & GPU profiling
- [08 — Wave-4 SGEMM128 & Fused Sparsity](08-wave4-sgemm128-and-fused-sparsity.md) — Double-buffered `128x128` SGEMM (`211.8 GFLOP/s`), `float4` AdamW, & fused sparse FFN
- [09 — Wave-5 Tiled Attention & SubLN](09-wave5-tiled-attention-and-subln.md) — Zero-shuffle 16-query & coalesced `dK/dV` Attention (**3.82x** Attention speedup) & BitNet `SubLN`
- [10 — 13M 1-Epoch Training & Sampling](10-13m-3k-epoch-training.md) — `Shale-13M-3K` 3,000-step QAT (`PPL = 15.27`), `--top-p`, & `--rep-pen`
- [11 — Wave-6 `T2+T3` GPU T-MAC & L1d Blocking](11-wave6-t23-gpu-tmac-and-l1-blocking.md) — `T2+T3` Split-Byte SLM LUT (`707.39 tok/s` `13M` / `278.19 tok/s` `110M`) & `16 KB` CPU L1d blocking
- [12 — Wave-7 Specialized Megakernels, `Vec-LUT`, & `SSD`](12-wave7-2026-research.md) — Specialized megakernels (`754.44 tok/s` `13M`, `453.94 tok/s` `Q4_0`, `220.58 tok/s` `SSD` Speculative, & `BITCOS`)
- [13 — Wave-8 Adaptive Sparse `W2^T` & `Mega Burst`](13-wave8-sparse-w2-and-burst-megakernel.md) — **`1,056.94 tok/s`** multi-step persistent megakernel burst (`509.20` `Q4_0`, `340.22` `110M`) & sparsity-gated CPU `W2^T` (`605.25` `2T` / `458.25` `1T`)
- [14 — Wave-9 `SSSE3` `pshufb` 16-Way INT8 LUT](14-wave9-ssse3-pshufb-int8-lut.md) — **`1,160.60 tok/s`** `13M` / **`409.85 tok/s`** `110M` (`2.68x–3.28x` CPU speedup, lossless `PPL = 15.26`) via `--fast-int8`
- [15 — Wave-10 Hybrid GPU `Muon` (`NS5`) & Porting Playbook](15-wave10-muon-and-porting-playbook.md) — `--opt muon` (`max_err=0.000000`, `PPL 80.57` vs `81.26` A/B) & [`PORTING-PLAYBOOK.md`](PORTING-PLAYBOOK.md)
- [16 — Wave-11 Aligned Speculative Decoding](16-wave11-aligned-speculative-decoding.md) — **`322.63 tok/s`** `CPU+GT740M` / **`146.39 tok/s`** `HD4000+GT740M` (`63.3%` accept, `argmax_batch_sm35`, & `Shale-2M-3K` `PPL=18.79`)
- [17 — Wave-12 `Shale-13M-6K` Scaling (`PPL = 12.22`)](17-wave12-shale-13m-6k-scaling.md) — `60 MB` TinyStoriesV2 scaling (`ValLoss=2.5032`, `PPL=12.22`, `BLiMP 21/24`, `Cloze 23/24`), `--eval-corpus`, `--lr`/`--min-lr`
- [18 — Wave-13 `INT8` Microkernels, `arch_flags`, `Muon` Crossover & `13M-12K` (`PPL = 9.71`)](18-wave13-ablations-cpu-int8-and-13m-12k.md) — Hybrid `bias = 63` `SSSE3 INT8`, opt-in `--qknorm`/`--vres`/`--softcap`, `2,000`-step `Muon` crossover (`PPL = 21.03`), `Shale-2M-6K` (`PPL = 15.29`), and single-digit perplexity `Shale-13M-12K` (`PPL = 9.71`)
- [19 — Wave-14 Platform Modularity, `src/` Refactor, `3-Way` Speculative & `Muon NS5` Polish](19-wave14-platform-modularity-3way-and-muon-polish.md) — Cross-platform C99 scalar engine (`PORTABLE=1`, `0%` native slowdown), modular `src/` subdirectories, `CPU+HD4000+740M` 3-way decode (`175.39 tok/s`), `Shale-2M-8K-Muon` (`PPL = 15.11`), and `13M-14K-Muon` (`BLiMP = 22/24`)
- [20 — Wave-15 `HD 4000` `1-WG` Megakernel (`380 tok/s`), `KV-FP16/INT8`, `--bench-power`, `13M-15K` (`PPL = 9.34`), `--sft`, & CI](20-wave15-hd4000-mega-kv-power-sft-and-ci.md) — **3.68x** `HD 4000` unlock (**`380–384 tok/s`** `13M` / **`109.77`** `110M` at **`2.2%` CPU**, `dGPU=NO`), `F16C`/`SSE4.1` KV quant, `Shale-13M-15K` (**`PPL = 9.34`**), prompt-masked `--sft` + `--chat-fmt`, and self-contained `--self-test` CI
- [21 — Wave-16 GPU `KV-FP16`, `128`-Tok Prefill (`934 tok/s`), Multi-Turn `--chat`, `13M-SFT5K`, & `Shale-25M`](21-wave16-gpu-kv-fp16-prefill-chat-and-25m.md) — Live green CI, GPU `KV-FP16` (`316.65` GT 740M vs `26.33` HD 4000 Gen7 scalar lowering), `934 tok/s` prefill, persistent `--chat` + `Shale-13M-SFT5K` (`PPL=12.31, BLiMP=21/24`), **`Shale-25M`** (`609.62` GT 740M / `602.98` CPU INT8 / `209.24` HD 4000), & `scripts/prune_models.ps1` (`2.14 GB` freed)
- [22 — Wave-17 Dual-SMX FlashDecoding (`1,226.83 tok/s`), HD 4000 Tiled FlashAttn & `KV-INT8`, & CPU `K=4` Prefill](22-wave17-flashdecoding-hd4k-kv-int8-and-cpu-batch-prefill.md) — **All-time `13M T158` record (`1,226.83 tok/s` GT 740M)**, **`2.17x`** `ctx=512` (`687.06 tok/s`, `381.84` @ `ctx=1024`), **`5.08x`** HD 4000 `KV-FP16` recovery (`133.72 tok/s`) + native `KV-INT8` (`109.60`, `0.70 MB`), **`400.52 tok/s`** HD 4000 prefill, **`+40.3%`** CPU `SSSE3 INT8 K=4` prefill (`1,141.07 tok/s`), and **`+30.6%`** HD 4000 `Shale-25M` (`187.81` Mega / `234.16` Burst)
- [23 — Wave-18 Industry Small-LLM Shape Benchmarks (`SmolLM2-135M` to `TinyLlama-1.1B`)](23-wave18-industry-llm-shape-benchmarks.md) — Live `--bench-shapes` (`T158` & `Q4_0`) across `SmolLM2-135M` (`212.09 tok/s`), `SmolLM2-360M` (`109.60 tok/s`), `Qwen2.5-0.5B` (`83.18 tok/s`), & **`TinyLlama-1.1B`** (**`47.88 tok/s` CPU INT8 `T158`**, `28.93` 740M `T158`, `21.96` 740M `Q4_0` @ **`99.6%` HW BW**)
- [24 — Wave-19 Real Pretrained GGUF Inference, Code Split & Intrinsic Layers](24-wave19-gguf-pretrained-llm-inference.md) — Zero-dependency `--import-gguf` (`F32..Q6_K`), `BPE2` (`GPT-2`/`SPM`), `SIL_FLAG_SILU` SwiGLU (**`SmolLM2-135M` @ `60.38 tok/s`**, **`TinyLlama-1.1B` @ `15.79 tok/s`**), `src/{compat,bench,layers}/` split with hardware-intrinsic deferral, benchmark archival, & cross-model quality evaluation
- [25 — Wave-20 100% Organic Pretraining & SFT, `GenBench (64)`, `MiniCPM5-1B`, & `10 GB` Hygiene](25-wave20-organic-pretraining-sft-and-eval.md) — `SimpleWiki+Gutenberg+BabyLM` (`3M` tok `Shale-13M-Organic-3K` -> **`8.86x` WikiText-103 PPL cut**, `2.025 BPB` vs `1.901` May 2026 `MiniCPM5-1B`), `Dolly+OASST2` human SFT, `O(N log N)` SPM / dynamic `bpe.c`, `Q4_1`/`Q5_1` & `head_dim=128` GK208 fix, `10 GB` cleanup scripts, & 11-model `GenBench (64)` sweep
- [26 — Wave-21 Fast Kepler (`GK208`) On-Silicon Trainer, Document-Masked Attention & `.siltok` Cache](26-wave21-fast-kepler-trainer.md) — `LDS.128`/`STS.128`/`STG.128` `sgemm128` (**`257.2 GFLOP/s`** `0 B` spill), zero-copy `D` residual fusion, `dw_beta=0` on `ga=0`, split `S<=128` (`15 KB` SLM) / `S<=256` `<|endoftext|>` doc-masked attention (`66.24 ms`), `--grad-accum K` (**`954 tok/s`** `13M Muon`, **`1,276 tok/s`** `13M AdamW`, **`531 tok/s`** `25M S=256`), `--qat-after N`, `.siltok` cache (**`0.006s`**, `45x–80x`), & honest `--profile` timer fix
- [27 — Wave-22 Dual-GPU Thermal Auto-Rebalancing, `Organic v2` Scaling, Replay SFT, & `--eval-useful`](27-wave22-dual-gpu-and-organic-v2.md) — Bit-exact **`GT 740M + HD 4000`** dual-GPU training (`--train-check-dual` **`71.0 GFLOP/s`** `0 B` spill, `WaitForSingleObject(INFINITE)` fix, EMA thermal PWM rebalancing: **`1,721 tok/s`** QAT / **`1,218–1,351 tok/s`** sustained `13M`, **`709 tok/s`** **`+40.1%`** / **`645–698 tok/s`** `25M`), **`Shale-13M-Organic-v2`** (**`71.18` Org PPL, `1.865` BPB** beats `MiniCPM5-1B`, **`72.06` WT-103**, `22/24` BLiMP), **`13M-SFT-v2`** (`23/24` BLiMP), **`25M-Organic-v2`** (**`78.01` PPL**, `-35.9%`), & `--eval-useful` (`Noise 0/12`, `ECE 0.0199`)

---

## 3. Target Porting Logs (`docs/ports/`)

- [Xbox One S (`UWP` — AMD Jaguar `6C` + GCN 1.1 `D3D12`)](ports/xbox-one-s.md) — Zero-Windows macOS cross-compile & `makemsix` pipeline, UWP Game Mode (`5120 MB`), `cpu_jaguar` + `gcn1_{infer,train}.hlsl`, and verified hardware peaks (**`807.22 tok/s`** `13M` Jaguar INT8, **`727.65 tok/s`** `13M` `d3d12_burst`, **`115.28 tok/s`** `SmolLM2-135M`, **`352.40–372.90 GFLOP/s`** `SGEMM`, **`2,281.0 tok/s`** on-console `QAT`)
  - [01 — Wave 0: UWP Bring-Up, macOS Cross-Compile Pipeline & Baselines](ports/xbox-one-s/01-uwp-bringup-and-baselines.md) — Hardware profile, `clang-cl -march=btver2` + `makemsix`, `9` UWP/AppContainer/`Q4_0`/Async Compute fixes, & baselines
  - [02 — Wave 1: GCN 1.1 `T2+T3` GEMV, `O(S^2)` `attn_bwd_dkv`, Zero-Reupload Workflow & Zero-Warning CI](ports/xbox-one-s/02-wave1-gcn1-gemv-and-attn-bwd.md) — `3.07x`–`21.13x` GPU inference (`493.60` `13M`, `66.98` `1.1B`), `14.57x` `2M QAT` (`2,281.0 tok/s`), & `fxc /WX` CI
  - [03 — Wave 2: Fused GLU Kernels, `16-Tok` GPU Decode Burst, Multi-Core Setup & `--view` Launch Parameter](ports/xbox-one-s/03-wave2-fused-glu-and-decode-burst.md) — Fused `W1+W3+Act` GLU, `16-tok` `d3d12_decode_burst` (`597.13` `13M` `bench`, `727.65` `generate`, `157.89` `135M`), `Load4`/`Store4` SGEMM, parallel CPU init, & `--view` / `shale://` UI routing
  - [04 — Wave 3: Hybrid GCN 1.1 + Jaguar 6C Training, UMA `L0` Shared Buffers, Parallel DXBC Cache & Instant Chat](ports/xbox-one-s/04-wave3-hybrid-cpu-gpu-training.md) — Merged `origin/main`, simultaneous `5G+1C` training (`2,433.9 tok/s` peak, exact parity), `UMA=1:CC` zero-copy buffers, parallel DXBC cache, `0.52s` warm Chat, `.silbpe` guard, & `19/19` `--self-test`
  - [05 — Wave 4: GCN 1.1 Register-Resident Attention (`7.15x` Training), Batched Prefill, `1.5B–7B` Models, Live Log Streaming & Parallel File I/O](ports/xbox-one-s/05-wave4-gcn1-attention-prefill-and-large-models.md) — Register-resident attention (**`16,653.4`** / **`17,577.2 tok/s`** `2M QAT`, **`3,378.8 tok/s`** `13M QAT`), `8`-tok batched prefill + `hd<=256` (`Mistral-7B T158` `14.17 tok/s`), live log streaming, `Tab 6 File I/O` + parallel uploads, toasts, & training tokenizer guard
  - [06 — Wave 5: DDR3 Bandwidth (`44.7%`), Hybrid Benchmarks, Live OOM Guard & Perf Telemetry](ports/xbox-one-s/06-wave5-ddr3-bandwidth-hybrid-bench-and-perf-telemetry.md) — Zero-barrier `Q4_0` (`+33%`–`+71%`, **`30.55 GB/s`** / **`44.7%` DDR3 BW**), dual `64`/`128`-row `T158` (`14.98` `Mistral-7B`), `2-Stream Aggr` (`311.53 tok/s` `135M`), `Mem BW` + `Network` 6-card Perf UI, & runtime UWP OOM Guard/Watchdog
