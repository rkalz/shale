# Citations, Papers & Technical Sources

**Shale** is built from scratch in portable C, AVX1/F16C, and OpenCL + inline Kepler `sm_35` PTX, without external ML frameworks or runtime libraries. Many of the core algorithms, quantization schemes, scheduling math, and evaluation harnesses are inspired by or adapted from published research and open systems work listed below.

---

## 1. Low-Bit Quantization & Zero-Multiply Table Lookup

| Technique / Concept | Source / Paper | How Shale Applies It | Where in Shale |
| :--- | :--- | :--- | :--- |
| **Ternary `{-1, 0, +1}` Weights, Absmean STE QAT, `ReLU^2`, `SubLN`** | **Ma et al. (2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, [`arXiv:2402.17764`](https://arxiv.org/abs/2402.17764); **BitNet b1.58 2B4T Technical Report (2025)** | Ternary `T158` weight representation (`5 trits/byte`, `1.60 bpw`), straight-through estimator (STE) absmean quantization during GPU training (`qat_ste_t158`), squared-ReLU (`ReLU^2`) gated FFN, and optional `SubLN` sub-layer RMSNorm (`--subln`). | [`src/silicon_format.c`](../src/silicon_format.c), [`src/train.c`](../src/train.c), [`docs/09-wave5-tiled-attention-and-subln.md`](09-wave5-tiled-attention-and-subln.md) |
| **Table-Lookup Low-Bit GEMM (`T-MAC`)** | **Wei et al. (2024)**, *"T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge"*, [`arXiv:2407.00088`](https://arxiv.org/abs/2407.00088) | Replaces weight-activation floating-point multiplications with precomputed activation partial-sum LUTs in CPU L1d (`256`-stride 5-trit LUT with `16 KB` L1d blocking) and a **Split-Byte `T2+T3` SLM LUT** (`9 + 27` entries per group with `(b * 228u) >> 11` base-9 split) on GT 740M & Intel HD 4000. | [`src/cpu_avx1.c`](../src/cpu_avx1.c), [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl), [`kernels/hd4000_infer.cl`](../kernels/hd4000_infer.cl), [`docs/11-wave6-t23-gpu-tmac-and-l1-blocking.md`](11-wave6-t23-gpu-tmac-and-l1-blocking.md) |
| **`Q4_0` Block-32 4-Bit Linear Quantization** | **Gerganov / `ggml` & `llama.cpp`** block-32 symmetric 4-bit quantization (`Q4_0`) + **SoA Coalescing** | Uses `32`-weight blocks with FP16 scales (`[-8..+7]`, `4.50 bpw`), refactored from Array-of-Structs into 128-byte aligned **Split Structure-of-Arrays (Split-SoA)** (`qs[]` separate from `scales[]`) so GPU warps issue contiguous 128-bit `uint4` loads. | [`src/silicon_format.c`](../src/silicon_format.c), [`docs/SIL-FORMAT.md`](SIL-FORMAT.md), [`docs/02-format-and-tokenizer.md`](02-format-and-tokenizer.md) |
| **LUT-Based Multiply Elimination (Retro Inspiration)** | Classical 8-bit/1990s CPU quarter-square / table-lookup multiply techniques | Inspiration for pushing table-lookup arithmetic across weak/constrained SIMD and non-tensor-core hardware. | [`docs/03-wave1-inference.md`](03-wave1-inference.md) |

---

## 2. Activation Sparsity & Heterogeneous Execution

| Technique / Concept | Source / Paper | How Shale Applies It | Where in Shale |
| :--- | :--- | :--- | :--- |
| **Activation-Sparsity Neuron Skipping on Consumer GPUs & Edge** | **Song et al. (2023)**, *"PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU"*, [`arXiv:2312.12456`](https://arxiv.org/abs/2312.12456); **Song et al. (2024)**, *"PowerInfer-2: Fast Large Language Model Inference on a Smartphone"*, [`arXiv:2406.06282`](https://arxiv.org/abs/2406.06282) | Exact runtime `W3` row skipping driven by `ReLU^2` gate zeros (`g <= 0.0f` skips reading `W3[row]` and executing `W2[:,row]` where sparse), yielding `50%–79.6%` exact FFN skipping with `100%` bit-exact output. | [`src/cpu_avx1.c`](../src/cpu_avx1.c), [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl), [`kernels/hd4000_infer.cl`](../kernels/hd4000_infer.cl), [`docs/07-wave3-sparsity-checkpoints-and-profile.md`](07-wave3-sparsity-checkpoints-and-profile.md) |
| **Sparse-Gated FFN Efficiency (`ReLU^2`)** | **Song et al. (2024)**, *"Turbo Sparse: Achieving LLM SOTA Performance with Minimal Activated Parameters"*, [`arXiv:2406.05955`](https://arxiv.org/abs/2406.05955) | Adopts `ReLU^2` gating instead of dense `SiLU` so a majority of intermediate FFN neurons hit exact zero during inference (measured up to **`79.6%`** on 1-epoch `Shale-13M-3K`). | [`src/cpu_avx1.c`](../src/cpu_avx1.c), [`src/train.c`](../src/train.c), [`docs/08-wave4-sgemm128-and-fused-sparsity.md`](08-wave4-sgemm128-and-fused-sparsity.md) |
| **Heterogeneous Speculative Decoding** | **Leviathan, Kalman & Matias (2022)**, *"Fast Inference from Transformers via Speculative Decoding"*, [`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192) | Generates `K` draft tokens on `2M` (`CPU AVX1` or `Intel HD 4000`), verifies `K+1` tokens in a single batched target GEMM on `GT 740M`, and preserves exact target distribution output. | [`src/speculative.c`](../src/speculative.c), [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl) |

---

## 3. Transformer Architecture & IO-Aware Tiled Attention

| Technique / Concept | Source / Paper | How Shale Applies It | Where in Shale |
| :--- | :--- | :--- | :--- |
| **Rotary Position Embedding (`RoPE`)** | **Su et al. (2021)**, *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*, [`arXiv:2104.09864`](https://arxiv.org/abs/2104.09864) | Precomputed split-half `cos`/`sin` rotary tables (`rope_theta = 10000`) applied in-place to `Q` and `K` across CPU and OpenCL forward/backward kernels. | [`src/cpu_avx1.c`](../src/cpu_avx1.c), [`src/gpu_engine.c`](../src/gpu_engine.c), [`src/train.c`](../src/train.c) |
| **Root Mean Square Layer Normalization (`RMSNorm`)** | **Zhang & Sennrich (2019)**, *"Root Mean Square Layer Normalization"*, [`arXiv:1910.07467`](https://arxiv.org/abs/1910.07467) | Mean-free normalization across pre-attention, pre-FFN, final logit projection, and optional `SubLN` normalization layers with analytical backward `dx`/`dw` kernels. | [`src/cpu_avx1.c`](../src/cpu_avx1.c), [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl), [`src/train.c`](../src/train.c) |
| **Grouped-Query Attention (`GQA`)** | **Ainslie et al. (2023)**, *"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"*, [`arXiv:2305.13245`](https://arxiv.org/abs/2305.13245) | Uses `5:1` GQA (`10` Q heads / `2` KV heads on `13M`, `5/1` on `2M`, `15/3` on `110M`) to cut KV-cache footprint and DDR3 attention traffic by `5x`. | [`src/cpu_avx1.c`](../src/cpu_avx1.c), [`kernels/gk208_infer.cl`](../kernels/gk208_infer.cl), [`src/train.c`](../src/train.c) |
| **IO-Aware Tiled Attention & Online Softmax** | **Dao et al. (2022)**, *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*, [`arXiv:2205.14135`](https://arxiv.org/abs/2205.14135) | Tiles attention forward and backward (`dQ` and coalesced `dK/dV`) in GPU shared memory (`attn_fwd`, `attn_bwd_dq`, `attn_bwd_dkv` with `16`-query / `16`-key SLM tiles) to cut off-chip DDR3 traffic (`3.82x` Wave-5 training attention speedup). | [`src/train.c`](../src/train.c), [`docs/09-wave5-tiled-attention-and-subln.md`](09-wave5-tiled-attention-and-subln.md) |

---

## 4. Training Schedules & Data-Constrained Scaling

| Technique / Concept | Source / Paper | How Shale Applies It | Where in Shale |
| :--- | :--- | :--- | :--- |
| **Warmup–Stable–Decay (`WSD`) LR Schedule** | **Hu et al. (2024)**, *"MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies"*, [`arXiv:2404.06395`](https://arxiv.org/abs/2404.06395); **Wen et al. (2024)**, *"Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective"*, [`arXiv:2410.05192`](https://arxiv.org/abs/2410.05192) | Default `--lr-sched wsd` (`10%` linear warmup, constant high-LR valley, `20%` linear annealing decay), supporting clean multi-run `.silckpt` resume + final cooldown (`2.7256` ValLoss on `Shale-13M-3K`). | [`src/train.c`](../src/train.c), [`docs/07-wave3-sparsity-checkpoints-and-profile.md`](07-wave3-sparsity-checkpoints-and-profile.md), [`docs/10-13m-3k-epoch-training.md`](10-13m-3k-epoch-training.md) |
| **Data-Constrained Multi-Epoch Scaling** | **Muennighoff et al. (NeurIPS 2023)**, *"Scaling Data-Constrained Language Models"*, [`arXiv:2305.16264`](https://arxiv.org/abs/2305.16264) | Guides token-budget and `<= 4` epoch repetition headroom calculations (`13M-3K` trained `0.96` epochs over `3.21M` tokens -> `PPL = 15.27`, leaving headroom before repetition diminishing returns). | [`docs/05-eval-suite-and-wave1-results.md`](05-eval-suite-and-wave1-results.md), [`docs/10-13m-3k-epoch-training.md`](10-13m-3k-epoch-training.md) |

---

## 5. Sampling, Corpus & Evaluation Benchmarks

| Technique / Concept | Source / Paper | How Shale Applies It | Where in Shale |
| :--- | :--- | :--- | :--- |
| **Nucleus (`Top-p`) Sampling** | **Holtzman et al. (2019)**, *"The Curious Case of Neural Text Degeneration"*, [`arXiv:1904.09751`](https://arxiv.org/abs/1904.09751) | `--top-p` (default `0.9`) truncates the temperature-scaled softmax distribution to the smallest token prefix whose cumulative probability exceeds `p`. | [`src/main.c`](../src/main.c), [`docs/10-13m-3k-epoch-training.md`](10-13m-3k-epoch-training.md) |
| **Repetition Penalty** | **Keskar et al. (2019)**, *"CTRL: A Conditional Transformer Language Model for Controllable Generation"*, [`arXiv:1909.05858`](https://arxiv.org/abs/1909.05858) | `--rep-pen` (default `1.15` during sampled `--generate`/`--chat`, `1.0` when `--temp 0` for bit-exact greedy parity) divides positive logits and multiplies negative logits of previously emitted tokens. | [`src/main.c`](../src/main.c), [`docs/10-13m-3k-epoch-training.md`](10-13m-3k-epoch-training.md) |
| **TinyStories Training & Validation Corpus** | **Eldan & Li (2023)**, *"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"*, [`arXiv:2305.07759`](https://arxiv.org/abs/2305.07759) | Uses `TinyStoriesV2-GPT4-valid.txt` with a `4096`-vocab byte-level BPE tokenizer (`12 MB` train slice, disjoint `64 KB` @ `15 MB` held-out validation slice). | [`src/bpe.c`](../src/bpe.c), [`src/eval.c`](../src/eval.c), [`docs/02-format-and-tokenizer.md`](02-format-and-tokenizer.md) |
| **BLiMP Linguistic Minimal Pairs** | **Warstadt et al. (2019)**, *"BLiMP: The Benchmark of Linguistic Minimal Pairs for English"*, [`arXiv:1912.00582`](https://arxiv.org/abs/1912.00582) | Zero-shot 24-pair English grammar sensitivity harness (`good` vs. ungrammatical sequence log-probability comparison) built into `--eval`. | [`src/eval.c`](../src/eval.c), [`docs/05-eval-suite-and-wave1-results.md`](05-eval-suite-and-wave1-results.md) |
| **Story Cloze Test** | **Mostafazadeh et al. (2016)**, *"A Corpus and Evaluation Framework for Descriptive Common Sense Story Generation"*, [`arXiv:1604.01696`](https://arxiv.org/abs/1604.01696) | Zero-shot 24-item narrative ending preference test (`ctx + good` vs. `ctx + bad` log-probability comparison) built into `--eval` (`23/24 = 95.8%` on `Shale-13M-3K`). | [`src/eval.c`](../src/eval.c), [`docs/05-eval-suite-and-wave1-results.md`](05-eval-suite-and-wave1-results.md) |
