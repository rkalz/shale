# Shale Model Architecture & Layer Definitions

> **Living specification of the latest Shale model architecture**, layer math, tensor dimensions, quantization formats, and academic/engineering citations.
> For the binary `.sil` / `.silckpt` / `.silbpe` wire layout, see [`SIL-FORMAT.md`](SIL-FORMAT.md). For full paper & write-up citations, see [`REFERENCES.md`](REFERENCES.md). For how these design choices evolved wave by wave over time, see [Section 5 (`Architecture Evolution`)](#5-architecture-evolution-historical-docs).

---

## 1. End-to-End Forward Graph

```mermaid
flowchart TD
    IN["Input Token ID t in [0, V)"] --> EMB["Token Embedding Lookup: x = token_emb[t] in R^d (FP32)"]
    EMB --> LOOP["L x Transformer Block (l = 0 .. L-1)"]
    LOOP --> N1["Pre-Attn RMSNorm: xb = rms_att * x / sqrt(mean(x^2) + eps)"]
    N1 --> QKV["QKV Linear Projections: q = Wq xb [H*hd], k = Wk xb [H_kv*hd], v = Wv xb [H_kv*hd]"]
    QKV --> ROPE["Split-Half RoPE on Q & K (theta = 10000) -> Append (K, V) to KV Cache"]
    ROPE --> ATTN["5:1 Grouped-Query Causal Attention: xb2 = softmax(Q K^T / sqrt(hd) + M) V"]
    ATTN --> SN1{"Optional SubLN (--subln)?"}
    SN1 -- Yes --> SN1Y["xb2 = RMSNorm(xb2, rms_sub_att)"] --> WO["Wo Projection + Residual: x += Wo xb2"]
    SN1 -- No --> WO
    WO --> N2["Pre-FFN RMSNorm: xb = rms_ffn * x / sqrt(mean(x^2) + eps)"]
    N2 --> GLU["Sparse-Gated ReLU^2-GLU: hb = ReLU(W1 xb)^2 * (W3 xb) in R^d_ff"]
    GLU --> SN2{"Optional SubLN (--subln)?"}
    SN2 -- Yes --> SN2Y["hb = RMSNorm(hb, rms_sub_ffn)"] --> W2["Down W2 Projection + Residual: x += W2 hb"]
    SN2 -- No --> W2
    W2 --> FIN["Final RMSNorm: xb = rms_final * x / sqrt(mean(x^2) + eps)"]
    FIN --> LM["Tied LM Head: logits = lm_head * xb in R^V -> Argmax / Top-p Sampling"]
```

---

## 2. Built-In Model Presets

All Shale presets use a **`4096`-vocab byte-level BPE** tokenizer (except the synthetic `--train-check` toy net), tied input embeddings / output `lm_head`, bias-free linear layers, and `rms_eps = 1e-5`, `rope_theta = 10000.0`:

| Preset | CLI / Location | `vocab_size` (`V`) | `d_model` (`d`) | `n_layers` (`L`) | `n_heads / n_kv` (`H / H_kv`) | `head_dim` (`hd`) | `d_ff` | `max_seq_len` | Total Params | `T158` Active Bytes / Tok |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Train-Check Toy`** | [`src/train/train.c`](../src/train/train.c) | `64` | `80` | `2` | `5 / 1` | `16` | `160` | `32` | `~0.14M` | `—` *(FP32 sanity)* |
| **`Shale-2M`** | `--size 2m` | `4096` | `160` | `4` | `5 / 1` | `32` | `480` | `256` | `~2.0M` | `~0.5 MB/tok` (`T158`) |
| **`Shale-13M`** | `--size 13m` | `4096` | `320` | `10` | `10 / 2` | `32` | `960` | `256` *(to `4096` `--ctx`)* | `~13.0M` | `2.57 MB/tok` (`T158`) |
| **`Shale-25M`** | `--size 25m` | `4096` | `448` | `12` | `14 / 2` | `32` | `1280` | `256` *(to `4096` `--ctx`)* | `~25M` | `5.77 MB/tok` (`13.39 MB` `T158` / `119.32 MB` `FP32`) |
| **`Stress-110M`** | `--bench` ([`src/cli/main.c`](../src/cli/main.c)) | `4096` | `720` | `12` | `15 / 3` | `48` | `2000` | `128` | `109.9M` | `13.53 MB/tok` (`T158`) |

*(Note: `Shale-13M` `q_bytes` in `T158` fits easily inside 8 MB on disk and leaves ample room for KV cache and batched training buffers inside the GT 740M's 2 GB VRAM.)*

---

## 3. Layer-by-Layer Specification, Math & Citations

### A. Token Embedding & Tied Output Head (`token_emb`, `lm_head`)
- **Embedding (`token_emb [vocab_size, d_model]`)**: Always kept in `FP32` for exact row indexing without per-token dequantization overhead.
- **Weight Tying (`tied_embeddings = 1`)**: During GPU training, `p_emb` is shared as both the input lookup table and the output `lm_head` weight (accumulating gradients from both `embed_bwd` and `SGEMM_TN` of logit gradients). On export to `.sil`, `lm_head` is quantized to the target format (`FP32`, `Q4_0`, or `T158`).
- **Sources**: Press & Wolf (2017), *"Using the Output Embedding to Improve Language Models"* ([`arXiv:1608.05859`](https://arxiv.org/abs/1608.05859)); Andrej Karpathy [`llama2.c`](https://github.com/karpathy/llama2.c) ([`REFERENCES.md §3 & §6`](REFERENCES.md#3-transformer-architecture--io-aware-tiled-attention)).

### B. Root Mean Square Normalization (`RMSNorm`)
- Parameter-free mean subtraction with a learnable per-channel gain vector $w \in \mathbb{R}^n$:
  $$y_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_{j=0}^{n-1} x_j^2 + \epsilon}} \cdot w_i, \qquad \epsilon = 10^{-5}$$
- Every block runs two standard `RMSNorm` layers (`rms_att` `[d_model]`, `rms_ffn` `[d_model]`), followed by a final `rms_final [d_model]` before `lm_head`.
- **Sources**: Zhang & Sennrich (2019), *"Root Mean Square Layer Normalization"* ([`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467); [`REFERENCES.md §3`](REFERENCES.md#3-transformer-architecture--io-aware-tiled-attention)).

### C. `5:1` Grouped-Query Attention (`GQA`), Split-Half `RoPE` & Tiled Causal Attention
- Let $q_{\text{dim}} = H \cdot \text{hd}$ and $kv_{\text{dim}} = H_{\text{kv}} \cdot \text{hd}$ (`5` query heads sharing each KV head across all presets):
  - `Wq`: `[q_dim, d_model]`
  - `Wk`, `Wv`: `[kv_dim, d_model]`
  - `Wo`: `[d_model, q_dim]`
- **Rotate-Half `RoPE`**: Pairs channels `(i, i + hd/2)` for `i ∈ [0, hd/2)` with inverse frequency $\theta_i = 10000^{-2i/\text{hd}}$:
  $$q'_i = q_i \cos(p \theta_i) - q_{i+\text{hd}/2} \sin(p \theta_i), \qquad q'_{i+\text{hd}/2} = q_i \sin(p \theta_i) + q_{i+\text{hd}/2} \cos(p \theta_i)$$
- **Tiled Causal Attention, Runtime KV Compression (`--kv`), & Unified Prompt Prefill (`sil_engine_prefill`)**: Scores $\frac{1}{\sqrt{\text{hd}}} q_h \cdot k_{h/\text{mul}}^T$ over cached positions $t \in [0, \text{pos}]$, softmax-normalized and weighted against $v_{h/\text{mul}}$ (IO-aware `16`-query/`16`-key SLM tiles during GPU training; **Dual-SMX Split-K FlashDecoding** `mega_rope_attn_flash` on GT 740M; and GQA-shared coalesced **SLM Tiled FlashAttention** `hd4k_rope_attn_tiled` inside Intel HD 4000's `1-WG` megakernel for `--ctx` up to `4096`). Prompt tokens are ingested via `sil_engine_prefill()` (CPU `AVX1`/`Scalar`/`SSSE3 INT8 K=4`, GT 740M `Vec-LUT K=8`, or negative-`n_steps` GPU megakernel skipping intermediate `lm_head` passes) and kept live across `--chat` turns. Inference supports `SilKvType`: `FP32` (`1.0x`), `FP16` (`F16C` on CPU, inline PTX `cvt.rn.f16.f32`/`cvt.f32.f16` on GT 740M, OpenCL `vload_half`/`vstore_half` on HD 4000 — `2.0x` KV RAM cut), and per-head/pos symmetric `INT8` (`SSE4.1` dequant on CPU & native `char` + `128`-byte scale tail on HD 4000 `1-WG` — `3.6x` savings; maps to `KV-FP16` on GT 740M).
- **Sources**: Ainslie et al. (2023), *GQA* ([`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245)); Su et al. (2021), *RoFormer* ([`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864)) & EleutherAI Blog ([*"Rotary Embeddings: A Relative Revolution"*](https://blog.eleuther.ai/rotary-embeddings/)); Dao et al. (2022), *FlashAttention* ([`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135)) ([`REFERENCES.md §3`](REFERENCES.md#3-transformer-architecture--io-aware-tiled-attention)).

### D. Optional BitNet `SubLN` (`--subln`) & Wave 13 Opt-In Architecture Flags (`arch_flags`)
- **BitNet `SubLN` (`--subln`, `cfg.use_subln = 1`)**: Inserts an extra `RMSNorm` right before the down/output linear projections (`rms_sub_att [q_dim]` before `Wo`, `rms_sub_ffn [d_ff]` before `W2`) to stabilize activation variance ahead of ternary matrix multiplies.
- **Wave 13 `arch_flags` Bitmask (`0x3C` in `SilConfig`, backwards-compatible)**:
  - `--qknorm` (`SIL_FLAG_QKNORM = 1<<0`): Parameter-free per-head RMSNorm applied to rotated `Q` (`[n_heads, head_dim]`) and `K` (`[n_kv_heads, head_dim]`) immediately before scaled dot-product attention scores.
  - `--vres` (`SIL_FLAG_VRES = 1<<1`): Value Residual mixing layer `l > 0` values half-and-half with layer `0` values (`v_cache[l] = 0.5 * (v[l] + v_cache[0])`).
  - `--softcap` (`SIL_FLAG_SOFTCAP = 1<<2`): Logit soft-capping at `30.0 * tanh(logits / 30.0)` inside both GPU cross-entropy (`cross_entropy_fwd_bwd`) and all inference backends.
  - `--seed <U>`: Reproducible PRNG seed override for `--train` runs.
- **Controlled Bake-Off Outcome**: In Wave 13's `1,000`-step `Shale-2M` QAT bake-off (`seed=1337`), all three flags preserved `100%` cross-backend GPU parity (`max_logit_err <= 0.000003`) and `--vres`/`--softcap` improved step-500 warmup (`3.7788`/`3.7965` vs `3.8005`), **but** baseline Pre-Norm (`3.3892`) outperformed every individual flag at step 1000 (`--softcap 3.3929`, `--vres 3.3956`, `--qknorm 3.4078`), so all three remain opt-in CLI flags rather than defaults.
- **Sources**: Ma et al. (2024), *"The Era of 1-bit LLMs"* ([`arXiv:2402.17764`](https://arxiv.org/abs/2402.17764)); Dehghani et al. (2023), *ViT-22B QKNorm* ([`arXiv:2302.05442`](https://arxiv.org/abs/2302.05442)); Zhou et al. (2024), *Value Residual Learning* ([`arXiv:2410.17897`](https://arxiv.org/abs/2410.17897)); Gemma Team (2024), *Gemma 2 Softcap* ([`arXiv:2408.00118`](https://arxiv.org/abs/2408.00118)) ([`REFERENCES.md §1 & §3`](REFERENCES.md#1-low-bit-quantization--zero-multiply-table-lookup)).

### E. Sparse-Gated `ReLU^2`-GLU Feed-Forward Network (`W1`, `W3`, `W2`)
- Gated linear unit with **squared-ReLU gating**:
  $$h_1 = W_1 x_b \in \mathbb{R}^{d_{\text{ff}}}, \qquad h_3 = W_3 x_b \in \mathbb{R}^{d_{\text{ff}}}, \qquad h_b = \max(h_1, 0)^2 \odot h_3, \qquad x \mathrel{+}= W_2 h_b$$
- Weight shapes: `W1 [d_ff, d_model]`, `W3 [d_ff, d_model]`, `W2 [d_model, d_ff]`.
- **Zero-Skipping (`100%` Bit-Exact)**:
  - Whenever $h_1[r] \le 0$, $h_b[r] = 0$, so **the entire $r$-th row computation of `W3` is skipped** during inference.
  - On CPU (`AVX1` / `SSSE3`), when FFN sparsity is at least `60%` (`na * 5 <= d_ff * 2`), `W2` dynamically switches to column-major `int8_t` `W2^T` accumulation over only active non-zero indices `hb[c] != 0`.
- **Sources**: Shazeer (2020), *"GLU Variants Improve Transformer"* ([`arXiv:2002.05202`](https://arxiv.org/abs/2002.05202)); Song et al. (2024), *Turbo Sparse* ([`arXiv:2406.05955`](https://arxiv.org/abs/2406.05955)); Song et al. (2023/2024), *PowerInfer* ([`arXiv:2312.12456`](https://arxiv.org/abs/2312.12456)) & *PowerInfer-2* ([`arXiv:2406.06282`](https://arxiv.org/abs/2406.06282)) ([`REFERENCES.md §2 & §3`](REFERENCES.md#2-activation-sparsity--heterogeneous-execution)).

### F. Weight Quantization & Runtime Packing (`SilQuantType`)
1. **`SIL_QUANT_FP32` (`32.0 bpw`)**: Standard row-major IEEE-754 floats.
2. **`SIL_QUANT_Q4_0` (`4.5 bpw`)**: `32`-weight symmetric blocks (`[-8..+7]`), Split-SoA packed nibbles (`qs[]`) separated from FP16 block scales (`scales[]`) for contiguous GPU `uint4` loads.
3. **`SIL_QUANT_T158` (`1.60 bpw`)**: Ternary weights `{-1, 0, +1}` with per-row FP16 scale (`1 / alpha`), packed `5` trits per byte (`3^5 = 243 <= 255`) padded to `80` columns (`16` bytes = `uint4`). During BitNet QAT training, `quantize_ste_t158` quantizes weights to `{-alpha, 0, +alpha}` on every forward pass while accumulating gradients in FP32 master weights via straight-through estimation (STE).
   - Under `--fast-int8` on CPU, `T158` matrices are repacked in RAM at load time into `4`-bit pair indices `[n_rb][n_quads][16]` for 16-row `SSSE3` `pshufb` in-register table lookups (`-0.01` delta in ValLoss, bit-exact greedy parity).
- **Sources**: Ma et al. (2024), [`arXiv:2402.17764`](https://arxiv.org/abs/2402.17764) & Hugging Face Blog ([*"Fine-tuning LLMs to 1.58bit: extreme quantization made easy"*](https://huggingface.co/blog/1_58_llm_extreme_quantization)); Wei et al. (2024), *T-MAC* ([`arXiv:2407.00088`](https://arxiv.org/abs/2407.00088)) & Microsoft [`BitNet.cpp`](https://github.com/microsoft/BitNet); Georgi Gerganov / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`Q4_0`); Agner Fog ([*Software Optimization Resources*](https://www.agner.org/optimize/)) & NVIDIA ([*Parallel Thread Execution ISA*](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)) ([`REFERENCES.md §1 & §6`](REFERENCES.md#1-low-bit-quantization--zero-multiply-table-lookup)).

---

## 4. Source Code Map

| Component | Where It Lives |
| :--- | :--- |
| **Platform Abstraction (`OS`, Endianness, Threads, Dynamic Libs)** | [`src/core/platform.h`](../src/core/platform.h) |
| **Core Structs (`SilConfig`, `SilLayer`, `SilModel`)** | [`src/core/silicon_format.h`](../src/core/silicon_format.h) |
| **Quantization, Model Alloc, Endian-Aware `.sil` Save/Load** | [`src/core/silicon_format.c`](../src/core/silicon_format.c) |
| **Unified Execution Backend Registry (`SilBackendOps`, `--backends`)** | [`src/backends/backend.h`](../src/backends/backend.h), [`src/backends/backend.c`](../src/backends/backend.c) |
| **Portable Zero-Intrinsic ISO C99 Scalar Engine** | [`src/backends/cpu/cpu_scalar.c`](../src/backends/cpu/cpu_scalar.c) |
| **CPU Forward Pass (`AVX1` + `SSSE3 INT8` LUT + `W2^T`)** | [`src/backends/cpu/cpu_avx1.c`](../src/backends/cpu/cpu_avx1.c) (`cpu_forward_token`) |
| **GT 740M & HD 4000 OpenCL Inference Host** | [`src/backends/opencl/gpu_engine.c`](../src/backends/opencl/gpu_engine.c) |
| **GT 740M Specialized Megakernels, `T2+T3` LUT, `Vec-LUT`, `argmax_batch`** | [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl) |
| **Intel HD 4000 SLM Zero-Copy Kernels** | [`kernels/hd4000_infer.cl`](../kernels/hd4000_infer.cl) |
| **Heterogeneous Speculative Decoding (`SSD` + 2-Way / 3-Way Draft)** | [`src/runtime/speculative.c`](../src/runtime/speculative.c) |
| **GT 740M Training Loop (`SGEMM128`, QAT STE, WSD, `AdamW` / `Muon`)** | [`src/train/train.c`](../src/train/train.c) & [`kernels/gk208_train.cl`](../kernels/gk208_train.cl) |
| **Tokenizer (`4096` Byte-Level BPE)** & **Eval (`PPL`, `BLiMP`, `StoryCloze`)** | [`src/core/bpe.c`](../src/core/bpe.c), [`src/eval/eval.c`](../src/eval/eval.c) |
| **CLI Entry & Presets (`--verify`, `--bench`, `--generate`, `--chat`)** | [`src/cli/main.c`](../src/cli/main.c) (`bench_one_model` & `cmd_train`) |

---

## 5. Architecture Evolution (Historical Docs)

For chronological design decisions, ablation numbers, and how each layer or runtime optimization was introduced over time, consult the numbered wave documents:

| Doc | Historical Architecture Milestone |
| :--- | :--- |
| [`02-format-and-tokenizer.md`](02-format-and-tokenizer.md) | `.sil` Split-SoA binary layout, `5`-trits/byte `T158` packing, `4096`-vocab byte-level BPE tokenizer, and initial CPU baseline. |
| [`03-wave1-inference.md`](03-wave1-inference.md) | First persistent Kepler megakernels (`2-SMX` L2 barrier), split-half `RoPE`, and SLM GQA attention. |
| [`07-wave3-sparsity-checkpoints-and-profile.md`](07-wave3-sparsity-checkpoints-and-profile.md) | `ReLU^2` activation-sparsity `W3` row skipping, `.silckpt` training checkpoints, and `WSD` learning-rate schedule. |
| [`09-wave5-tiled-attention-and-subln.md`](09-wave5-tiled-attention-and-subln.md) | `16x16` IO-aware tiled attention forward/backward kernels (`3.82x` attention speedup) and optional BitNet `SubLN` (`--subln`). |
| [`11-wave6-t23-gpu-tmac-and-l1-blocking.md`](11-wave6-t23-gpu-tmac-and-l1-blocking.md) | Split-Byte `T2+T3` SLM LUT (`(b * 228u) >> 11`) on GT 740M & HD 4000 plus `16 KB` L1d blocking on CPU. |
| [`14-wave9-ssse3-pshufb-int8-lut.md`](14-wave9-ssse3-pshufb-int8-lut.md) | Runtime `4`-bit pair LUT repacking and `SSSE3` `pshufb` 16-row `INT8` inference (`--fast-int8`). |
| [`15-wave10-muon-and-porting-playbook.md`](15-wave10-muon-and-porting-playbook.md) | Hybrid GPU `Muon` (`NS5` + `AdamW`) optimizer for hidden 2D weight matrices (`--opt muon`). |
| [`16-wave11-aligned-speculative-decoding.md`](16-wave11-aligned-speculative-decoding.md) | GPU batch `argmax_batch_sm35` (`Vec-LUT` + `SSD`) and QAT-aligned `Shale-2M-3K` draft model. |
| [`17-wave12-shale-13m-6k-scaling.md`](17-wave12-shale-13m-6k-scaling.md) | `--eval-corpus`, `--lr`/`--min-lr` CLI controls, and `60 MB` slice `Shale-13M-6K` QAT scaling (`PPL = 12.22`). |
| [`18-wave13-ablations-cpu-int8-and-13m-12k.md`](18-wave13-ablations-cpu-int8-and-13m-12k.md) | Hybrid `bias = 63` `SSSE3 INT8` microkernel, opt-in `arch_flags` (`--qknorm`/`--vres`/`--softcap`), `2,000`-step `Muon` crossover (`PPL = 21.03`), `Shale-2M-6K` (`PPL = 15.29`), and `Shale-13M-12K` (**`PPL = 9.71`**, `9.70` INT8). |
| [`19-wave14-platform-modularity-3way-and-muon-polish.md`](19-wave14-platform-modularity-3way-and-muon-polish.md) | Platform abstraction (`platform.h`, `cpu_scalar.c`, `backend.c`, `PORTABLE=1`), clean `src/` subdirectories, 3-way whole-silicon speculative decode (`175.39 tok/s`), `Shale-2M-8K-Muon` (**`PPL = 15.11`**), and `13M-14K-Muon` (`BLiMP = 22/24`). |
| [`20-wave15-hd4000-mega-kv-power-sft-and-ci.md`](20-wave15-hd4000-mega-kv-power-sft-and-ci.md) | Intel `HD 4000` `9.22 KB` SLM + `1-WG` persistent megakernels (**`380–384 tok/s`** at **`2.2%` CPU**, **`dGPU=NO`**), `F16C`/`SSE4.1` `KV-FP16`/`KV-INT8` (`--ctx 4096`), `--size 25m`, prompt-masked `--sft` + `--chat-fmt`, `Shale-13M-15K` (**`PPL = 9.34`**), and self-contained `--self-test` CI. |
| [`21-wave16-gpu-kv-fp16-prefill-chat-and-25m.md`](21-wave16-gpu-kv-fp16-prefill-chat-and-25m.md) | Live green 4-job GitHub Actions CI (`14ebc85`), GPU `KV-FP16` (`sm_35` PTX `cvt` & HD 4000 `vload_half`), `934 tok/s` `sil_engine_prefill()`, persistent multi-turn `--chat` + last-`Assistant:` SFT (`Shale-13M-SFT5K` **`PPL = 12.31`**, `BLiMP = 21/24`), **`Shale-25M`** (`13.39 MB` T158, `609.62` GT 740M / `602.98` CPU INT8), and `scripts/prune_models.ps1` (`2.14 GB` reclaimed). |
| [`22-wave17-flashdecoding-hd4k-kv-int8-and-cpu-batch-prefill.md`](22-wave17-flashdecoding-hd4k-kv-int8-and-cpu-batch-prefill.md) | GT 740M Dual-SMX Split-K FlashDecoding (**`1,226.83 tok/s`** `13M` record, `2.17x` `ctx=512`, `381.84` @ `ctx=1024`), HD 4000 Tiled SLM FlashAttention (`172.40` `ctx=512`, **`5.08x`** `KV-FP16` recovery, native `KV-INT8`), and CPU `SSSE3 INT8 K=4` batched prefill (`1,141.07 tok/s`, `+40.3%`). |
