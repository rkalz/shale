# Shale

> *Squeezing liquid fuel out of bespoke silicon — zero frameworks, bare-metal kernels.*

**Shale** is a zero-dependency C/C++ language model training and inference engine built from scratch with hardware-bespoke SIMD and GPU kernels across **desktop PC (Windows & WSL2)**, **web browsers**, **game consoles**, and **legacy mobile silicon**. Priority #1 is native **BitNet `1.58-bit` (`T158`) + sparse `ReLU^2`** models—spanning compact dense transformers (`2M`–`300M`) through **Fine-Grained Sparse MoE (`1.3B`–`1.5B`)**—with full end-to-end pretraining, post-training (`SFT`, zero-reference `ORPO`, verifiable `RLVR/GRPO`), and zero-dependency **`--import-gguf`** compatibility for pretrained Hugging Face models.

> New to the repo? Start with [`AGENTS.md`](AGENTS.md) for layout and rules, [`TODO.md`](TODO.md) for open work, [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) & [`docs/ports/`](docs/TOC.md#3-target-porting-logs-docsports) for observed speeds, [`MODEL-QUALITY.md`](MODEL-QUALITY.md) for eval results, and [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) for GGUF usage. **Full documentation index: [`docs/TOC.md`](docs/TOC.md).**

---

## Hardware Targets & Verified Peaks

| Platform / Target | Bespoke Silicon & Backends | Verified Highlights |
| :--- | :--- | :--- |
| **[Desktop PC (Win + WSL2)](docs/ports/desktop-rdna3.md)** | Intel **i7-13700K** (`8P+8E`, `AVX2/FMA3/F16C/AVX-VNNI`), AMD **RX 7900 XTX** (`RDNA 3` SM 6.6 `D3D12` + Vulkan `128x128` WMMA, `78.28 TFLOP/s`), Intel **UHD 770** (`Xe-LP`) | **`77.4k tok/s`** `85M` QAT · **`65.5k tok/s`** `125M` QAT (`52.5k` `NorMuon`) · **`10.5k–11.2k tok/s`** `Shale-MoE-1.5B` (`S=2048, V=32K, SAC-full`) · **`1,097.6 tok/s`** `Qwen2.5-0.5B Q4_0` Burst · **`696.1 tok/s`** (`405.3 GB/s`) `TinyLlama-1.1B Q4_0` |
| **[Web Browser](docs/ports/web.md)** | Zero-Emscripten `wasm32` (`SIMD128` + `SharedArrayBuffer` worker pool), `WebGPU` WGSL compute, phase-aware hybrid & W3C `WebNN` (`CPU`/`GPU`/`NPU`), `>2 GiB` streaming (`1.7B–3.2B+`) | **`13,593.9 tok/s`** `2M` · **`3,521.7 tok/s`** `13M` · **`563.9 tok/s`** `SmolLM2-135M` · **`120.2 tok/s`** (`70.0 GB/s`) `TinyLlama-1.1B` · `100%` greedy & tokenizer parity |
| **[Xbox One S (UWP)](docs/ports/xbox-one-s.md)** | AMD **Jaguar `6C`** (`SSSE3 INT8`) + **GCN 1.1 `D3D12`** (`5120 MB` Game Mode, cross-compiled & signed MSIX on macOS) | **`807.2 tok/s`** `13M` CPU / **`727.7 tok/s`** `D3D12 Burst` · **`341.4 tok/s`** `135M T158` · **`29.1 tok/s`** `Llama-3.2-3B T158` · **`15.0 tok/s`** `Mistral-7B T158` · **`2,562.2 tok/s`** on-console `25M` QAT |
| **[2013 Laptop & Portable C99](HARDWARE-BENCHMARKS.md)** | Intel **i5-3337U** (`AVX1/SSSE3`), NVIDIA **GT 740M** (`sm_35` inline PTX megakernels), Intel **HD 4000** (`1-WG` SLM FlashAttention) + `PORTABLE=1` ISO C99 | **`1,226.8 tok/s`** `13M` `740M` · **`1,224.9 tok/s`** `SSSE3 INT8` · **`389.6 tok/s`** `HD 4000` (`2.2%` CPU) · **`1,721 tok/s`** Dual-GPU QAT |

---

## Architecture Overview

```mermaid
flowchart TD
    IN["Byte-Level BPE Token ID (BPE1 V=4K/8K/16K | BPE2 32K/GGUF) -> token_emb"] --> BLK["L x Transformer Block (2M..300M Dense | moe1.3b/moe1.5b Sparse MoE | External GGUF)"]
    BLK --> ATTN["RMSNorm -> GQA Q/K/V -> RoPE -> FlashAttn / Causal Attn (+ QKNorm, VRes, Block AttnRes) -> Wo"]
    ATTN --> FFN["RMSNorm -> Dense ReLU^2/SwiGLU FFN or Shared + 16-Expert Top-2 Sparse MoE (Aux-Loss-Free Bias)"]
    FFN --> OUT["Final RMSNorm -> Tied FP16/FP32 lm_head (+ Softcap, t+2 MTP) -> Platform Backends"]
```

---

## Highlights

- **Native `T158` (`1.60 bpw`), Split-SoA `Q4_0`, & Fine-Grained Sparse MoE**: Eliminates weight-activation multiplies with `T-MAC` / `SSSE3 pshufb` / `AVX-VNNI vpdpbusd` LUTs on CPU and Split-Byte `T2+T3` LDS LUTs on GPU, paired with exact `ReLU^2` `W3` zero-skipping (`50%–79.6%` sparsity) and `SIL_FLAG_MOE` (`E=16, top_k=2` + always-on shared expert, aux-loss-free bias balancing, `350.9 MB` `moe1.5b` `T158`).
- **Bare-Metal Training Across Vulkan WMMA, D3D12, & OpenCL PTX**: Software-pipelined `128x128` / `64x64` FP16->FP32 WMMA + 3D batched expert GEMMs (`gl_WorkGroupID.z`), Wave32 FlashAttention-2, Polar Express **`NorMuon`** (with BF16 expert momentum), **`RelaxQAT`**, Block **`AttnRes`**, **`--grad-ckpt`** + **`--sac-full`** (`S=2048`), zero-copy `>2B`-token `u16` `.siltok` `mmap`, **`Rho-1`** selective excess-loss masking, and curriculum **`t+2` MTP** (`10.5k–11.2k tok/s` `moe1.5b` on RX 7900 XTX).
- **Post-Training, Verifiable RLVR & Hybrid `.silrag` v2 RAG**: Prompt-masked **`--sft`**, reference-free **`--orpo`**, **`CREMA`** / **`FS-OPSD`** / native **`--grpo`** with AST-sandboxed Python/`GSM8K`/Abstain-R1 verifiers, **`--ties-merge`** branch merging, model-load-once **`--score-mc`** (`--kv fp16/int8`) / **`--gen-batch`** / persistent **`--serve`** HTTP server, full-English-Wikipedia **`.silrag` v2** (`2.51M` docs, `34.5%@2 / 37.5%@3 / 39.5%@8` BM25F, `8 ms/q` 256-bit Hamming + AVX2 `int8` dense scan), pure-C99 **`.silemb`** bidirectional contrastive embedder (zero PyTorch), verified CPU prototypes for **`SIEVE`**, **`KVBits`**, and **`CrossLink`**, plus a live Win32 monitor + Chat/RAG web UI.
- **Zero-Dependency Portability & GGUF Interop**: Clean modular [`src/`](src/) layout with strict `-Wall -Wextra -Werror` across Windows (`-static`, zero hard DLL imports on `d3d12.dll`/`vulkan-1.dll`), WSL2 Linux, freestanding WebAssembly, Xbox UWP, and `PORTABLE=1` ISO C99—plus built-in **`--import-gguf`** (`F32`..`Q6_K`, `BPE2` GPT-2/SPM).

---

## Build & Quick Start

```powershell
# Desktop PC — Native Windows (standalone zero-admin toolchain)
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --backends
.\build\win\shale.exe --self-test
.\build\win\shale.exe --wmma-check
```

```bash
# Desktop PC — WSL2 / Linux
bash scripts/desktop/build_desktop.sh
./build/wsl/shale --self-test && ./build/wsl/shale --train-check

# Portable ISO C99 (zero SIMD / zero GPU)
make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test

# Web (WASM + TypeScript + Node parity tests)
make web-test
```

```powershell
# Legacy 2013 Laptop (OpenCL + Kepler PTX + AVX1/SSSE3)
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

### Common Commands

```powershell
# Pretrain a Fine-Grained Sparse MoE (Shale-MoE-1.5B, T158 QAT, NorMuon, AttnRes, MTP, Rho-1, S=2048)
.\build\win\shale.exe --train corpus.txt bpe32k.silbpe out_prefix --tok-cache corpus.siltok `
  --size moe1.5b --batch 2 --seq-len 2048 --grad-accum 16 --rope-theta 50000 --grad-ckpt --sac-full 2 `
  --rho-keep 0.85 --rho-drop-top 0.05 --mtp --mtp-weight 0.30 --opt normuon --qknorm --vres --softcap --attnres --qat --lr-sched constant --steps 55000

# Verify parity, benchmark throughput & serve interactive chat (with optional hybrid .silrag v2 + .silemb)
.\build\win\shale.exe --verify model_t158.sil
.\build\win\shale.exe --bench model_t158.sil
.\build\win\shale.exe --bench-shapes
.\build\win\shale.exe --serve model_t158.sil bpe32k.silbpe --backend rdna3 --kv fp16 --ctx 2048 --rag rag_open_v7_hybrid.silrag --rag-embed shale_emb_v1.silemb --rag-k 3

# Train pure-C99 contrastive embedder (.silemb) & upgrade a .silrag index to hybrid v2 (zero PyTorch)
.\build\win\shale.exe --train-embedder pairs_train.bin pairs_val.bin shale_emb_v1.silemb --layers 4 --d-model 256 --heads 4 --d-ff 512 --max-seq 96 --batch 64 --iters 10000 --lowercase --threads 10
.\build\win\shale.exe --build-rag-v2 rag_open_v7.silrag shale_emb_v1.silemb bpe32k.silbpe rag_open_v7_hybrid.silrag --threads 10

# Interactive chat (with optional BM25 RAG) & generalist MC/gen evaluation
.\build\win\shale.exe --chat model_t158.sil bpe.silbpe --backend rdna3 --kv fp16 --ctx 1024
.\build\win\shale.exe --score-mc model_t158.sil bpe.silbpe mc_in.tsv mc_out.tsv --backend avx2_vnni --threads 8
.\build\win\shale.exe --gen-batch model_t158.sil bpe.silbpe gen_in.tsv gen_out.tsv --backend avx2_vnni --threads 8 --tokens 192

# Import & run pretrained Hugging Face GGUF models (see EXTERNAL-MODELS.md)
.\build\win\shale.exe --import-gguf tinyllama-1.1b-chat-v1.0.Q4_0.gguf tinyllama_1b_q4.sil tinyllama_1b.silbpe --quant q4 --max-seq 512
```

---

## Documentation

- **Full Index & All Wave Logs**: [`docs/TOC.md`](docs/TOC.md)
- **Platform Ports**: [Desktop PC (Win + WSL2)](docs/ports/desktop-rdna3.md) | [Web (WASM + WebGPU + WebNN)](docs/ports/web.md) | [Xbox One S (UWP)](docs/ports/xbox-one-s.md)
- **Benchmarks & Quality**: [`HARDWARE-BENCHMARKS.md`](HARDWARE-BENCHMARKS.md) | [`MODEL-QUALITY.md`](MODEL-QUALITY.md) | [`EXTERNAL-MODELS.md`](EXTERNAL-MODELS.md) | [`TODO.md`](TODO.md)
- **Specs, Citations & Rules**: [`docs/MODEL-ARCHITECTURE.md`](docs/MODEL-ARCHITECTURE.md) | [`docs/SIL-FORMAT.md`](docs/SIL-FORMAT.md) | [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | [`docs/REFERENCES.md`](docs/REFERENCES.md) | [`docs/DATA-SOURCES.md`](docs/DATA-SOURCES.md) | [`AGENTS.md`](AGENTS.md)

---

## License

Released under the [MIT License](LICENSE).
