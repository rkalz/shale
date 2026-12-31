# External Pretrained GGUF Models on Shale (`--import-gguf`)

> **Shale can directly import and execute real open-weight GGUF language models** (`F32`, `F16`, `BF16`, `Q4_0` lossless repack, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) across **Desktop PC (`AVX2/VNNI`, `RX 7900 XTX RDNA 3`, `Intel UHD 770`)**, **Web (`WASM SIMD128`, `WebGPU`, `WebNN`)**, **Xbox One S (`UWP GCN 1.1` + `Jaguar`)**, and **2013 Laptop (`AVX1`, `GT 740M`, `HD 4000`)**, with **zero external runtime dependencies** and **`100% EXACT` cross-backend parity**.
> Binary weights (`.gguf`, `.sil`, `.silbpe`) stay local and untracked (`models/` is in `.gitignore`). Follow the copy-pasteable commands below to fetch, convert, verify, benchmark, and chat with any supported GGUF model.

---

## 1. Supported Models & Copy-Pasteable Fetch Commands

### Tested & Verified Pretrained Models

| Model | Source Repository | Quant In -> `.sil` Out | Dimensions (`d / L / H / ff / V`) | Tokenizer & Chat Template | Active / File Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`SmolLM2-135M-Instruct`** | `bartowski/SmolLM2-135M-Instruct-GGUF` | `Q8_0` -> `Q4_0` | `d=576, L=30, H=9/3, hd=64, ff=1536, V=49152` | `BPE2` (`GPT-2`) / **`ChatML`** | `72.28 MB` active (`~186 MB` file) |
| **`Baguettotron-321M`** *(Nov 2025)* | `PleIAs/Baguettotron` *(GGUF)* | `Q4_0` *(lossless)* | `d=576, L=80, H=9/3, hd=64, ff=1536, V=65536` | `BPE2` (`GPT-2`) / **`ChatML`** | `172.48 MB` active (`316.5 MB` file) |
| **`SmolLM2-360M-Instruct`** | `bartowski/SmolLM2-360M-Instruct-GGUF` | `Q4_0` *(+ `Q4_1`)* | `d=960, L=32, H=15/5, hd=64, ff=2560, V=49152` | `BPE2` (`GPT-2`) / **`ChatML`** | `194.30 MB` active (`374.3 MB` file) |
| **`MiniCPM5-1B`** *(**May 2026**)* | `openbmb/MiniCPM5-1B-GGUF` | `Q4_K_M` -> `Q4_0` | `d=1536, L=24, H=16/2, hd=128, q_dim=2048, ff=4608, V=130560` | `BPE2` (`GPT-2`) / **`ChatML`** | `472.37 MB` active (`802 MB` emb) |
| **`TinyLlama-1.1B-Chat-v1.0`** | `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` | `Q4_0` -> `Q4_0` *(lossless!)* | `d=2048, L=22, H=32/4, hd=64, ff=5632, V=32000` | `BPE2` (`SPM`) / **`Zephyr`** | `555.27 MB` active (`~811 MB` file) |

### Download GGUF Weights

**Windows (PowerShell):**

```powershell
New-Item -ItemType Directory -Force models | Out-Null

# SmolLM2-135M-Instruct (~138 MB Q8_0 GGUF -> converts to Q4_0 .sil)
curl.exe -L -o models\SmolLM2-135M-Instruct-Q8_0.gguf "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf?download=true"

# TinyLlama-1.1B-Chat-v1.0 (~608 MB Q4_0 GGUF -> lossless Q4_0 repack!)
curl.exe -L -o models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf?download=true"
```

**Linux / macOS (Bash):**

```bash
mkdir -p models
curl -L -o models/SmolLM2-135M-Instruct-Q8_0.gguf "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf?download=true"
curl -L -o models/tinyllama-1.1b-chat-v1.0.Q4_0.gguf "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf?download=true"
```

---

## 2. Import, Verify, Benchmark & Chat Commands

```powershell
# 1. Build Shale (Desktop Win: scripts\desktop\build_desktop.ps1 | WSL2: build_desktop.sh | Legacy laptop: build.ps1 | Portable: make PORTABLE=1)
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1

# 2. Import GGUF -> Split-SoA .sil + BPE2 .silbpe (safe to delete the .gguf afterward)
.\build\shale.exe --import-gguf models\SmolLM2-135M-Instruct-Q8_0.gguf models\smollm2_135m_q4.sil models\smollm2_135m.silbpe --quant q4_0 --ctx 512
.\build\shale.exe --import-gguf models\tinyllama-1.1b-chat-v1.0.Q4_0.gguf models\tinyllama_1b_q4.sil models\tinyllama_1b.silbpe --quant q4_0 --ctx 512

# 3. Verify bit/greedy parity across CPU Scalar, CPU AVX1, GT 740M, and HD 4000
.\build\shale.exe --verify models\smollm2_135m_q4.sil

# 4. Run greedy inference on CPU AVX1, GT 740M, 2-SMX Megakernel, or Intel HD 4000
.\build\shale.exe --generate models\smollm2_135m_q4.sil models\smollm2_135m.silbpe --backend gt740m --chat-fmt --prompt "Explain in two sentences why GPUs are good at matrix multiplication." --tokens 80 --temp 0.0
.\build\shale.exe --generate models\tinyllama_1b_q4.sil models\tinyllama_1b.silbpe --backend gt740m --chat-fmt --prompt "Explain in two sentences why GPUs are good at matrix multiplication." --tokens 80 --temp 0.0

# 5. Interactive multi-turn KV-cached chat REPL (/reset, /stats, /quit)
.\build\shale.exe --chat models\tinyllama_1b_q4.sil models\tinyllama_1b.silbpe --backend gt740m --kv fp16 --ctx 512 --tokens 120 --temp 0.0

# 6. Synthetic shape sweep (tests SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B, TinyLlama-1.1B without downloads)
.\build\shale.exe --bench-shapes
```

### How `--import-gguf` Maps GGUF onto Shale's Native Engine

1. **GGUF v2/v3 Parser (`src/compat/gguf.c`)**: Parses metadata KV tables (`llama.embedding_length`, `block_count`, `attention.head_count`, `head_count_kv`, `feed_forward_length`, `rope.freq_base`, `rms_epsilon`, `tokenizer.ggml.model`, `tokens`, `merges`, `scores`, `chat_template`) and tensor headers cleanly in C99.
2. **Dequant / Lossless `Q4_0` Repack**: Decodes `F32`, `F16`, `BF16`, `Q4_0` *(exact lossless nibble+scale repack into Split-SoA!)*, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`, applying GGUF `llama` **interleaved -> split-half RoPE permutation** on `wq` and `wk` (`even` / `odd` -> `[0..hd/2 - 1] | [hd/2..hd - 1]`), and supporting `head_dim` up to `128` (`MiniCPM5-1B`) in GK208 attention kernels.
3. **`SIL_FLAG_SILU` SwiGLU Compatibility Flag (`0x08`)**: Native Shale models use **ReLU²** with gate-driven `W3` zero-skipping (`50%–79.6%` sparsity) and dual-side `W2^T`; imported external models set `SIL_FLAG_SILU`, routing FFN through clean `*_ffn_compat_silu()` helpers without polluting Shale's sparse `ReLU^2` path.
4. **`BPE2` Dual-Mode Tokenizer (`src/core/bpe.c`)**: Preserves original `BPE1` for Shale checkpoints and adds `BPE2` supporting both **Hugging Face GPT-2 byte-level BPE** (byte-to-Unicode table + merge ranks, `SmolLM2`) and **SentencePiece Unigram/BPE max-score** (`U+2581` `▁` space marker + `<0xXX>` byte fallbacks, `TinyLlama`), plus **ChatML** (`<|im_start|>`) and **Zephyr** (`<|user|>`/`</s>`) templates + `bpe_is_stop()`.

---

## 3. Cross-Platform Speed Summary & 2013 Laptop Parity Details

### Cross-Platform External GGUF Peaks (See Port Docs for Full Sweeps)

| Model | [Desktop RDNA 3](docs/ports/desktop-rdna3.md) | [Web (WASM / WebGPU / WebNN)](docs/ports/web.md) | [Xbox One S (UWP)](docs/ports/xbox-one-s.md) | 2013 Laptop (`GT 740M`) |
| :--- | :---: | :---: | :---: | :---: |
| **`SmolLM2-135M-Instruct`** (`Q4_0`) | **`747.2 tok/s`** (`56.6 GB/s`) | **`563.9 tok/s`** (`10T SAB`) / `244.0` WebGPU | **`341.4 tok/s`** (`T158`) / `237.3` (`Q4_0`) | **`60.4 tok/s`** (`Mega`) |
| **`SmolLM2-360M-Instruct`** (`Q4_0`) | **`795.5 tok/s`** (`162.1 GB/s`) | **`269.4 tok/s`** (`10T SAB`) / `171.2` WebGPU | **`189.7 tok/s`** (`T158`) / `116.8` (`Q4_0`) | **`24.2 tok/s`** (`Mega`) |
| **`Qwen2.5-0.5B`** (`Q4_0`) | **`1,097.6 tok/s`** (`305.2 GB/s`) | — | **`152.8 tok/s`** (`T158`) / `97.5` (`Q4_0`) | **`37.2 tok/s`** (`Fused`, shape) |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`) | **`696.1 tok/s`** (`405.3 GB/s`) | **`120.2 tok/s`** (`70.0 GB/s`) | **`86.1 tok/s`** (`T158`) / `49.7` (`Q4_0`) | **`15.8 tok/s`** (`Fused`) |
| **`Llama-3.2-3B` / `Mistral-7B`** (`T158` / stream) | — | **`>2 GiB` streaming** (`1.7B` & `3.2B`) | **`29.1 tok/s`** (`3B`) / **`15.0 tok/s`** (`7B`) | — |

### 2013 Laptop Observed Parity & Speed Results

Tested sequentially on **Intel Core i5-3337U** (2C/4T Ivy Bridge `AVX1`+`F16C`), **NVIDIA GeForce GT 740M** (GK208 `sm_35`, `12.83 GB/s`), and **Intel HD Graphics 4000** (16 EUs `12.59 GB/s` 4 KB zero-copy):

### A. Cross-Backend Parity (`.\build\shale.exe --verify models\smollm2_135m_q4.sil`)

| Backend | Max Logit Error vs CPU AVX1 | Greedy Match |
| :--- | :---: | :--- |
| **Portable C99 Scalar** (`cpu_scalar`) | `0.000023` | **`100% EXACT`** |
| **CPU AVX1 KV-FP16 (`F16C`)** / **KV-INT8 (`SSE4.1`)** | `0.013829` / `0.518979` | **`12/12 (100% EXACT)`** |
| **GT 740M `Fused`** / **`2-SMX Megakernel`** / **`Mega Burst`** | `0.000021` / `0.000048` / exact | **`100% EXACT`** (`steps=9`) |
| **Intel HD 4000 `SLM`** / **`1-WG Mega`** / **`Mega Burst`** | `0.000050` / `0.000059` / exact | **`100% EXACT`** (`steps=9`) |
| **GT 740M `2-SMX KV-FP16`** / **HD 4000 `KV-FP16`** / **HD 4000 `KV-INT8`** | `0.015232` / `0.017779` / `0.405709` | **`12/12 (100% EXACT)`** |
| **Prefill** (`CPU AVX1` / `GT 740M Vec-LUT` / `GT 740M Mega` / `HD 4000 1-WG`) | `0.000000`–`0.000059` | **`100% EXACT`** (`11+1` tokens) |

### B. Measured Throughput (`--generate`, `ctx = 512`, `--temp 0.0`)

| Model | Prompt | `CPU AVX1` (`tok/s`) | `HD 4000` (`tok/s`) | `GT 740M Fused` (`tok/s`) | `GT 740M 2-SMX Mega` (`tok/s`) | Prefill Peak |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M-Instruct` `Q4_0`** | Matrix mult (`80` tok) | `27.43` *(prefill `36.91`)* | `17.50` *(prefill `25.36`)* | `59.64` *(**`157.79` prefill**)* | **`60.38`** (`83.08` prefill) | **`157.79 tok/s`** (`gt740m`) |
| **`Baguettotron-321M` `Q4_0`** | Capital of France (`64` tok) | — | — | — | **`23.79`** (`32.18` prefill) | `32.18 tok/s` (`mega`) |
| **`SmolLM2-360M-Instruct` `Q4_0`** | Gravity 1-sent. (`21` tok, `<|im_end|>`) | — | — | — | **`24.22`** (`32.19` prefill) | `32.19 tok/s` (`mega`) |
| **`MiniCPM5-1B` `Q4_0`** *(May 2026)* | Capital of France (`64` tok, `--chat-fmt`) | `4.34` *(prefill `6.30`)* | *(SKIP: `802 MB` emb > 512 MB)* | **`16.12`** | *(shape guard -> `gt740m`)* | **`30.88 tok/s`** (`gt740m`) |
| **`TinyLlama-1.1B-Chat-v1.0` `Q4_0`** | Matrix mult (`80` tok) | `3.88` *(prefill `4.35`)* | — | **`15.79`** (`19.26` prefill on fallback) | *(shape guard -> `gt740m`)* | **`20.97 tok/s`** (`gt740m`) |
| **`TinyLlama-1.1B-Chat-v1.0` `Q4_0`** | 2013 laptop haiku (`33` tok, clean `</s>`) | — | — | **`14.82`** | — | `19.97 tok/s` (`48` tok) |

```mermaid
xychart-beta
    title "Real Pretrained Q4_0 Inference Speed Across 2013 Hardware (tok/s)"
    x-axis ["SmolLM2-135M CPU", "SmolLM2-135M HD4K", "SmolLM2-135M 740M", "SmolLM2-135M Mega", "TinyLlama-1.1B CPU", "TinyLlama-1.1B 740M"]
    y-axis "Tokens / Sec" 0 --> 65
    bar [27.43, 17.50, 59.64, 60.38, 3.88, 15.79]
```
*Bars (left to right): Observed decode throughput (`tok/s`, `--ctx 512`, `KV-FP32`, `--temp 0.0`) on i5-3337U (`AVX1`), Intel HD 4000 (`SLM`), NVIDIA GT 740M (`Fused`), and GT 740M (`2-SMX Megakernel`).*

### C. Multi-Domain Quality Comparison (`--eval`: `Organic`, `WikiText-103`, `TinyStories`, `GenBench 64`) vs. Native Shale

Compare native **Shale** (`T158` `1.60 bpw`, trained on-silicon) directly against imported pretrained **GGUF (`Q4_0`)** weights (`2024–2026`) using tokenizer-invariant **`BPB` (bits/byte)** plus zero-shot **`BLiMP (24)`**, **`StoryCloze (24)`**, and **`GenBench (64)`** (full ledger including **`Shale-125M`**, **`Shale-300M`**, and **`Shale-MoE-1.5B`** in [`MODEL-QUALITY.md`](MODEL-QUALITY.md)):

| Model & Quantization | Size (`Active`) | **Organic `BPB`** *(lower=better)* | **WikiText-103 `BPB`** | **TinyStories `BPB`** | **`BLiMP (24)`** | **`StoryCloze (24)`** | **`GenBench (64)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Shale-13M-Organic-3K`** (`T158`, `3M` tok) | `~13M` (`7.57 MB`) | `2.025` | `2.561` | `1.752` | `19/24 (79.2%)` | `19/24 (79.2%)` | `43/64 (67.2%)` |
| **`Shale-25M-Organic-2K`** (`T158`, `2M` tok) | `~25M` (`12.77 MB`) | `2.099` | `2.641` | `1.806` | `18/24 (75.0%)` | `15/24 (62.5%)` | `42/64 (65.6%)` |
| **`Baguettotron-321M`** (`Q4_0`, Nov 2025) | `321M` (`172.48 MB`) | `1.831` | `1.641` | `1.295` | `22/24 (91.7%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`MiniCPM5-1B`** (`Q4_0`, May 2026) | `1B` (`472.37 MB`) | `1.901` | `1.453` | `1.157` | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |
| **`SmolLM2-135M-Instruct`** (`Q4_0`, 2024) | `135M` (`72.28 MB`) | `1.646` | `1.477` | `1.054` | `20/24 (83.3%)` | **`24/24 (100.0%)`** | `59/64 (92.2%)` |
| **`TinyLlama-1.1B-Chat-v1.0`** (`Q4_0`, 2024) | `1.1B` (`555.27 MB`) | `1.735` | `1.576` | `1.057` | `22/24 (91.7%)` | `23/24 (95.8%)` | `57/64 (89.1%)` |
| **`SmolLM2-360M-Instruct`** (`Q4_0`, 2024) | `360M` (`194.30 MB`) | **`1.531`** | **`1.329`** | **`0.905`** | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** |

### D. Verbatim Observed Outputs (`--temp 0.0`, Identical Across CPU & GPU)

- **`SmolLM2-135M-Instruct`** (`80 tokens in 1.325s`, **`60.38 tok/s`** GT 740M Mega):
  > The key to a good performance in matrix multiplication is to ensure that the input data is well-defined and has a clear meaning. In a multi-stage process, the input data should be well-defined, as the input data may be a single value, a list of values, a set of values, a set of groups, a set of groups, a set of groups, a set of
- **`TinyLlama-1.1B-Chat-v1.0`** (`80 tokens in 5.067s`, **`15.79 tok/s`** GT 740M):
  > GPUs (Graphics Processing Units) are good at matrix multiplication because they are designed to perform complex calculations quickly and efficiently. GPUs have specialized hardware designed to perform matrix multiplication, which is a computationally intensive operation that involves multiplying two matrices together. This type of computation is often used in applications such as image processing, computer graphics, and scientific computing. GPUs are designed to
- **`TinyLlama-1.1B-Chat-v1.0` Haiku** (`33 tokens in 2.227s`, **`14.82 tok/s`** GT 740M, clean `</s>` stop):
  > Runnin' neural nets on old laptop,
  > Battery life's a concern,
  > But I'm a helpin' hand.

---

## 4. Why CPU Beat GPU on `T158`, While GT 740M Dominates External `Q4_0`

The apparent "CPU vs GPU inversion" comes directly from **weight quantization density + activation sparsity**:

1. **On Native `T158` (`1.60 bpw`)**:
   - The i5-3337U uses **`SSSE3 pshufb` 16-way INT8 LUT-GEMM** plus **ReLU² `W3` zero-skipping** (`50%–79.6%` rows skipped) across **dual-channel DDR3 (`~17 GB/s` theoretical)**, reading **`3.47x` fewer bytes** per weight than `Q4_0`. That lets CPU INT8 reach **`47.88 tok/s`** at `1.1B T158` (and **`1,224.86 tok/s`** at `13M`), beating GT 740M's `64`-bit DDR3 bus (`12.83 GB/s`, `28.93 tok/s` at `1.1B T158`).
2. **On Real Pretrained `Q4_0` (`4.50 bpw`) Models**:
   - Real Hugging Face models use dense **SiLU** (`0%` gate-skipping) and **`Q4_0` weights (`~2.8x` more bits per weight than `T158`)**.
   - On `Q4_0`, `cpu_avx1.c` does not yet have an integer `SSSE3`/`AVX1` `maddubs` dot kernel — it unpacks every 4-bit nibble to **FP32 (`~3–4 GB/s` effective CPU throughput)**. Meanwhile, GT 740M (`gk208_infer.cl`) streams packed `uint` nibbles across `192` threads/SMX (`up to 12.78 GB/s = 99.6%` of DDR3 hardware ceiling in Wave 18!), making GT 740M **`2.20x` faster on `SmolLM2-135M`** (`60.38` vs `27.43 tok/s`) and **`4.07x` faster on `TinyLlama-1.1B`** (`15.79` vs `3.88 tok/s`, **`4.82x` faster on prefill**).

---

## 5. Architecture Split & OpenCL Kernel Shareability

To keep Shale's native advantages cleanly readable alongside standard-LLM support:

| Directory | Responsibility | What Lives Here |
| :--- | :--- | :--- |
| [`src/core/`](src/core/) | **Shale-bespoke engine** | `SIL1` Split-SoA format, `T158` `1.60 bpw` LUT-GEMM, exact `ReLU^2` zero-skipping (`*_ffn_shale_sparse_relu2`), `SubLN`, `QKNorm`/`VRes`, `BPE1`/`BPE2`. |
| [`src/layers/`](src/layers/) | **Portable shared layer headers** | [`norm.h`](src/layers/norm.h), [`rope.h`](src/layers/rope.h), [`kv_cache.h`](src/layers/kv_cache.h), [`attention.h`](src/layers/attention.h), [`activation.h`](src/layers/activation.h). **Deferral Rule**: backends with superior native intrinsics (`AVX1`/`F16C`/`SSE4.1`/`SSSE3` in `cpu_avx1.c`, inline Kepler PTX, HD 4000 SLM) always override generic shared C99 helpers. |
| [`src/compat/`](src/compat/) | **External model compatibility** | [`gguf.h`](src/compat/gguf.h) / [`gguf.c`](src/compat/gguf.c) (`--import-gguf` v2/v3 parser, `F32/F16/BF16/Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K` decode, `llama` RoPE unpermutation) + `SIL_FLAG_SILU` SwiGLU FFN helpers (`*_ffn_compat_silu`). |
| [`src/bench/`](src/bench/) | **Verify & benchmark harness** | `bench.h` / `bench.c` (`--self-test`, `--verify`, `--bench`, `--bench-power`, `--bench-shapes`), cleanly extracted from `src/cli/`. |

### Can OpenCL Kernels Share `layers/` Too? (~15–20% Yes, ~80% Silicon-Bespoke)

Inspecting [`kernels/gk208_infer.cl`](kernels/gk208_infer.cl) alongside [`kernels/hd4000_infer.cl`](kernels/hd4000_infer.cl) shows why GPU kernels are **not** mostly generic:
- **~15–20% Shareable Helpers** (candidate for `kernels/common/*.cl` via `-I kernels`): `build_t23_lut`, `T23_ACCUM_BYTE`, `embed_lookup`, `swiglu_*`, and `softcap_logits_*` are identical portable OpenCL C.
- **~80% Genuinely Silicon-Bespoke**: GK208 uses inline Kepler PTX (`shfl.down.b32`, `ld.global.nc.v4`, `cvt.rn.f16.f32`, `#pragma OPENCL`, 2-SMX atomic grid sync, `48`-register scheduling), whereas Intel HD 4000 uses Gen7 unconditional workgroup SLM barriers, tree SLM reductions without warp shuffle, `vload_half`/`vstore_half`, `4 KB` zero-copy pointers, and a single-WG `64 KB` SLM resident loop (`hd4000_megakernel_*`). Unifying those core compute loops would hurt occupancy and throughput on both chips.

---

## 6. Secondary / Optional Optimization Notes for External Models

> **Shale-First Priority**: Native **Shale** models (`T158` `1.60 bpw`, `ReLU^2` zero-skipping, `SubLN`, on-silicon Kepler training, and custom scaling) always remain **Priority #1**. The observations below are recorded as **secondary / optional** opportunities discovered while running external dense `Q4_0` + `SiLU` models:

1. **CPU `Q4_0` `SSSE3` / `AVX1` Integer `pmaddubsw` Kernel**: Currently `Q4_0` unpacks every 4-bit nibble into 32-bit `float` (`3.88 tok/s` on `TinyLlama`). Dynamically quantizing the activation vector per 32-weight block into signed `INT8` (matching `--fast-int8`'s `T158` path) unlocks `~2–3x` faster CPU `Q4_0` inference.
2. **Fused `W1 + W3 + SiLU` GPU Kernel (`ffn_gate_up_silu`)**: Dense `SiLU` models currently dispatch **3** GPU operations per layer (`gemv(W1)`, `gemv(W3)` re-reading normalized `xb` from DRAM, plus `swiglu` global R/W). Fusing `W1 || W3` + `SiLU` eliminates `2` kernel launches per layer (`60` launches on `SmolLM2-135M`, `44` on `TinyLlama`) plus the redundant `d_xb` and `d_hb` DRAM round-trips.
3. **Tiled `sx[]` + Shape-Adaptive `2-SMX` Kepler Megakernel for `d_ff > 2560`**: `TinyLlama-1.1B` (`d_ff = 5632`) hits the `d_ff <= 2560` SLM buffer cap on `gk208_megakernel_q4` and falls back cleanly to `gt740m` Fused (`15.79 tok/s`). Streaming/tiling `W2`'s SLM input vector removes the cap and lifts `1.1B` toward `~20+ tok/s`.
4. **Batched `K=8` Prefill for Megakernel + Fused `QKV` Launch**: Notice on `SmolLM2-135M` (`42`-tok prompt), `gt740m`'s `K=8` batched `gemm_batch_q4_0` hit **`157.79 tok/s`**, nearly **`2x` faster** than `mega`'s token-by-token prefill (`83.08 tok/s`). Routing prompt prefill through `K=8` batched GEMM (and fusing `Wq/Wk/Wv` into a single `d_xb` read) cuts prefill latency in half on long prompts.
5. **FP16/Quantized `token_emb` Lookup + Tied `lm_head` Sharing**: Keeping `token_emb` in `FP32` inflates `Qwen2.5-0.5B` embeddings to **`544.5 MB`** (exceeding Intel HD 4000's `512 MB` max single-buffer allocation) and duplicates storage on `tied_embeddings=1` models. On-demand row dequantization from `Q8_0`/`FP16` shrinks host/VRAM RAM by **`2x–4x`** and unblocks `0.5B` models on iGPU.
