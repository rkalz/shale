# Shale Glossary: LLM Research, MoE, Quantization & Hardware Terms

> Plain-English reference for the abbreviations and niche research terms used across Shale's docs, CLI flags, evals, and RAG packs. Automatically indexed into `rag_shale_docs.txt` and `rag_all_v7.silrag`.

---

## 1. Model Architecture & Attention

- **LLM (Large Language Model):** Autoregressive neural network trained to predict the next token in a sequence given prior tokens.
- **FFN (Feed-Forward Network):** Per-token nonlinear sub-layer inside each Transformer block (often `d_model -> d_ff -> d_model`) that stores most factual and transformation capacity.
- **MLP (Multi-Layer Perceptron):** General name for stacked dense linear layers with nonlinear activations; in Transformers, used interchangeably with FFN (or small 2-layer projectors).
- **GQA (Grouped-Query Attention):** Attention variant where multiple query (`Q`) heads share fewer key/value (`K`/`V`) heads, shrinking KV cache memory and bandwidth while keeping quality close to MHA.
- **MHA (Multi-Head Attention):** Standard Transformer attention where every query head has its own dedicated `K` and `V` head.
- **MQA (Multi-Query Attention):** Extreme case of GQA where all query heads share a single `K`/`V` head (`n_kv_heads = 1`).
- **RoPE (Rotary Position Embedding):** Encodes relative token positions by rotating `Q` and `K` vector pairs in 2D planes so attention scores naturally reflect distance without fixed position tables.
- **RMSNorm (Root Mean Square Normalization):** Lightweight normalization dividing activations by their RMS magnitude (skipping mean-centering) for faster, stable deep training.
- **SubLN (Sub-Layer Normalization):** Extra RMSNorm placed inside attention and FFN sub-layers (from BitNet) to control activation variance under 1.58-bit quantization.
- **QKNorm (Query-Key Normalization):** RMSNorm applied to `Q` and `K` right before attention dot products (`--qknorm`) to prevent attention logit spikes and stabilize training at higher learning rates.
- **VRes (Value Residual / ResFormer):** Mixes a layer's `V` vectors with layer 0's `V` (`--vres`), preserving low-level token identity through deep networks.
- **Softcap (Attention / Logit Soft-Capping):** Applies `cap * tanh(x / cap)` (`--softcap`) to bound extreme logit magnitudes during training and prevent runaway gradients.
- **AttnRes (Block Attention Residuals):** Replaces plain `x + f(x)` residual addition with learned softmax-weighted attention across prior layer/block summaries (`--attnres`), improving cross-depth information flow.
- **ReLU² (Squared Rectified Linear Unit):** Activation `max(0, x)^2` used in Shale's native FFNs; creates high exact-zero sparsity (`50%–79.6%`) so `W2`/`W3` multiply-adds can be skipped completely.
- **SwiGLU / SiLU (Swish-Gated Linear Unit / Sigmoid Linear Unit):** Smooth gated activation (`silu(xW1) * (xW3)`) used in many open-weight GGUF models (Llama, Qwen, SmolLM2); supported in Shale via `SIL_FLAG_SILU`.
- **KV Cache (`KV-FP32` / `KV-FP16` / `KV-INT8`):** Cached key and value tensors from past tokens so autoregressive decoding only computes the newest token instead of re-reading the whole prompt. Shale supports FP32, FP16 (`2×` smaller), and INT8 (`~3.6×` smaller) KV caches.
- **`KVBits` (Shared Cross-Layer KV Cache, `arXiv:2612.40502`):** Compresses all layers' K/V states for a token into a single shared `~2 KB` `int4` code (`64–72×` smaller than `bf16`) using **cyclic sector sharding** across layers, **direct `int4` code-space attention** (folding the linear key decoder into `Q`), and **offline self-distilled KL healing** with frozen base weights (queued for Wave 14/15 `8K–32K` context, batched RLVR, and VLM/video).
- **`RiRoPE` (ReIndexing RoPE / Native Position Reindexing, `arXiv:2611.37952`):** Co-designs RoPE with sparse attention by assigning each query's selected keys consecutive indices `[0, B-1]` in original order during *both* training and inference, enabling `4×–8×` zero-shot length extrapolation without YaRN retuning (queued for Wave 15+ paired with `KVBits`).
- **MTP (`t+2` Multi-Token Prediction):** Auxiliary training head (`--mtp`) that predicts the token two steps ahead (`t+2`) in addition to `t+1`, giving denser gradient signal during pretraining without slowing inference.
- **FlashAttention / FlashDecoding:** Tiled attention kernels that keep partial softmax stats in fast on-chip shared memory (`LDS`/`SLM`) instead of writing huge `S x S` matrices to VRAM. FlashDecoding splits long KV caches across GPU workgroups for fast single-token decode.
- **`S` / `ctx` (Sequence Length / Context Window):** Maximum number of tokens processed in a training micro-batch (`--seq-len S`) or held in the KV cache during inference (`--ctx`).
- **`d_model` / `d_ff` / `head_dim` / `V`:** Core Transformer shape constants — hidden residual width (`d_model`), FFN inner width (`d_ff`), width per attention head (`head_dim`), and vocabulary size (`V`, e.g., `32768`).

---

## 2. Mixture-of-Experts (MoE) & Model Growth

- **MoE (Mixture-of-Experts):** Replaces a layer's single dense FFN with many smaller "expert" FFNs, executing only a small subset (`top_k`) per token so total knowledge scales cheaply while compute per token stays small.
- **Top-K Routing (`E=16, top_k=2`):** For each token, the router scores all `E` experts and activates only the highest `top_k` (e.g., 2 of 16 in `Shale-MoE-1.5B`).
- **Shared Expert:** An always-on FFN executed for every token alongside the routed experts, absorbing common syntax/stopwords so routed experts can specialize.
- **Router / Gating Network:** Small linear layer (`d_model -> E`) in each MoE layer that predicts which `top_k` experts handle the current token and computes their mixing weights.
- **Aux-Loss-Free Balancing (`gamma` / `--moe-bias-lr`):** DeepSeek-V3 style load balancing that nudges per-expert scalar routing biases up/down between steps instead of adding a conflicting auxiliary loss term to the gradients. Set `gamma -> 0` during cooldown so tokens stop being pushed into mismatched experts.
- **Routing Entropy (`H`):** Information-theoretic measure of how evenly a layer spreads tokens across its `E` experts (`max = ln(16) ≈ 2.77`). Very low `H` indicates collapse onto a few experts; healthy layers sit around `1.7–2.4`.
- **RAMP (Routed Activation Magnitude):** Diagnostic metric from `--inspect-moe` measuring how strongly an expert actually shifts the residual stream (`||w_gate * expert_out||`). Low `RAMP` + low activity signals a "no-op" expert.
- **KO / `ko_dloss` (Expert Knockout):** Ablation check (`--inspect-moe --knockout`) that zeros out one expert at a time and measures validation loss change (`ko_dloss > 0` means the expert helps; `< 0` means it currently hurts loss on that slice).
- **Zombie / Dead Expert:** Routed expert with near-zero activation frequency and near-zero `RAMP` (often absorbing stopwords). Empirically in `Shale-MoE-1.5B` Stage 2 (`26k WSM-5`), **7 of 8** re-seeded early `L1–L6` slots reconverged to low-act (`0.5–3.1%`), near-zero-KO skip sinks after `15K` steps — indicating early layers naturally prefer skipping easy tokens and motivating explicit `MoE++` zero-compute skip slots (`arXiv:2410.07348`) over repeated re-seeding.
- **Clone-Split (`--clone-split-moe`):** Expands or revives MoE capacity by duplicating a healthy expert's FP32 weights with tiny perturbation noise so training starts warm instead of cold.
- **BTX (`Branch-Train-MiX`) / Expert Transplantation:** Builds a stronger unified MoE by training specialist forks off the same base trunk, then transplanting their highest-impact experts (`ko_dloss`) into new slots (e.g., `16..31`) alongside the generalist's existing experts followed by a short router-calibration cooldown.
- **`G_stack` (Depth Growth):** Warm-growth method that adds Transformer layers to an already-trained checkpoint (duplicating middle blocks or inserting near-identity blocks) to grow depth without restarting pretraining from scratch.
- **MoE++:** Architecture variant introducing zero-compute / skip-expert slots in MoE layers so easy tokens (e.g., punctuation/stopwords) bypass FFN compute altogether for faster inference.
- **Active vs. Total Parameters:** **Total** is every weight stored on disk/RAM (e.g., `~1.5B` in `Shale-MoE-1.5B`); **Active** is only the slice touched per token (shared + 2 of 16 experts ≈ `~300M–400M`), which governs FLOPs and CPU decode speed.

---

## 3. Quantization & Precision

- **FP32 / FP16 / BF16:** Standard floating-point number formats — 32-bit full precision (`FP32`, master weights), 16-bit high precision (`FP16`, fast WMMA compute), and 16-bit wide-exponent (`BF16`, great for optimizer momentum like `NorMuon` without overflow).
- **INT8 / `Q4_0` / `Q4_1` / `Q5_1` / `Q6_K`:** Integer/block-quantized weight formats (`8-bit` down to `~4–6.5` bits per weight with per-block scale/offset) used for memory-bandwidth-bound inference and GGUF import.
- **`T158` / BitNet `b1.58` (`1.60 bpw`):** Native ternary quantization restricting weights to `{-1, 0, +1}` with per-row scales. Five trits pack into one byte (`3^5 = 243 <= 255`), achieving `1.60` bits/weight and replacing multiplies with additions/LUT lookups.
- **`bpw` (Bits Per Weight):** Average storage cost of each model parameter including scales/metadata (e.g., `FP32 = 32 bpw`, `Q4_0 = 4.5 bpw`, `T158 = 1.60 bpw`).
- **QAT (Quantization-Aware Training):** Simulates weight quantization inside the forward pass while keeping FP32 master weights for optimizer updates, teaching the model to perform well *after* ternary/low-bit rounding (`--qat`).
- **STE (Straight-Through Estimator):** Backprop trick used in QAT: quantize weights during the forward pass, then pass gradients straight through the non-differentiable rounding step during the backward pass.
- **RelaxQAT:** Shale's smooth QAT variant that eases hard ternary snapping early/during training to reduce gradient shock and trit-flipping instability.
- **T-MAC / LUT (Table-Lookup Matrix Multiply):** CPU/GPU technique replacing weight-activation multiplications in ternary/`Q4_0` layers with small precomputed lookup tables (`pshufb` / `vpshufb` / `LDS`) indexed by packed trit bytes.
- **`T2+T3`:** Shale's split-byte GPU T-MAC scheme splitting 5-trit bytes into `2`-trit (`9`-entry) and `3`-trit (`27`-entry) tables so lookup tables fit cleanly in ultra-fast on-chip GPU shared memory (`LDS`).
- **Split-SoA (Split Structure-of-Arrays):** Shale's `.sil` memory layout storing quantized weight payloads and per-block scales in separate contiguous arrays so SIMD/GPU threads coalesce reads cleanly.
- **`FP16-Head` / `FP32-Head` (`lm_head`):** Keeps the final vocabulary output projection (`d_model -> V`) in higher precision (`FP16` or `FP32`) instead of ternary `T158` to preserve crisp next-token logits and lower perplexity.

---

## 4. Training, Optimizers & Learning-Rate Schedules

- **AdamW:** Standard adaptive first- and second-moment optimizer with decoupled weight decay; used for embeddings, norms, routers, and 1D vectors.
- **Muon / `NorMuon`:** Matrix-aware optimizers (`--opt normuon`) that orthogonalize 2D weight updates so every singular direction learns evenly, giving much stronger convergence per step than AdamW on Transformers. `NorMuon` adds row/neuron-wise normalization for stability.
- **NS5 / Polar Express (`--moe-pe-steps`):** Fast iterative matrix-polynomial algorithms (`Newton-Schulz` 5 steps or `Polar Express`) that approximate orthogonalization of gradients on GPU using matrix multiplies (`WMMA`) instead of slow SVD.
- **AOL (Activation / Matrix Orthogonalization / Low-rank Scaling):** Fast row-rescaling pre-step (`OP_MUON_AOL_*`) used in Shale's Vulkan `NorMuon` pipeline to keep Polar Express iterations numerically well-conditioned.
- **LR (Learning Rate):** Step size scaling how aggressively the optimizer moves weights each update.
- **WSD (Warmup-Stable-Decay):** Three-phase LR schedule: short linear warmup, long constant high-LR plateau (endlessly resumable across runs), then a final decay cooldown (`1 - sqrt` / cosine).
- **WSD-SWA (Stochastic Weight Averaging on Cooldown):** Averaging the last 3–5 `_ckpt_fp32.sil` checkpoints saved during WSD cooldown via `--avg-sil` before quantizing to `T158`, smoothing STE trit-flipping noise at zero GPU cost.
- **WSM (Warmup-Stable-Merge, `arXiv:2507.17634`):** Averages a trailing window of constant-LR plateau checkpoints to act as "synthetic decay" — often jumping eval scores sharply without stopping a resumable base run.
- **Model Souping / Task Arithmetic (`TIES` / `DARE`):** Combines aligned weight deltas (`ΔW = W_specialist - W_base`) from multiple forks of the same base checkpoint back into one generalist model (`TIES` trims/resolves sign conflicts; `DARE` randomly drops/rescales deltas before merging).
- **Grad-Accum (`GA`, `--grad-accum`):** Accumulates gradients over `K` micro-batches before stepping the optimizer, simulating a larger effective batch size inside limited VRAM.
- **Grad-Ckpt / SAC (`--grad-ckpt`, `--sac-full`):** Gradient Checkpointing / Selective Activation Checkpointing — trades modest extra recompute during backward pass to discard intermediate activations and fit longer sequences (`S=1024–2048`) or larger MoE models inside `24 GB` VRAM.
- **`Rho-1` (`OP_RHO_MASK`):** Selective token training that masks out trivial tokens based on excess cross-entropy loss (`--rho-keep`). Online high-loss masking without a reference model can retain noisy hashes/typos, so Shale adds `--rho-drop-top` band-pass filtering and relaxes to `1.0` in cooldown.
- **Annealing / Mid-Training Mix Shift:** Shifting the final `10–15%` of pretraining (during LR cooldown) from broad web data to the highest-density curated textbooks, math, Wikipedia, clean code, and human Q&A.
- **Anti-Collapse Policy:** Shale's strict data rule requiring human-authored / deterministic verified sources (zero synthetic LLM-rewritten dumps) to avoid model collapse across generations.

---

## 5. Post-Training, Alignment & Verifiable RL

- **SFT (Supervised Fine-Tuning):** Prompt-masked training (`--sft`) on `(instruction, answer)` pairs so the raw base model learns chat turns, formatting, and helpful responses.
- **RFT / STaR (Rejection Sampling Fine-Tuning / Self-Taught Reasoner):** Sample many candidate answers from our own model, keep *only* outputs that pass deterministic verifiers (math/unit tests), and run a short SFT pass before RL to boost `pass@8`.
- **ORPO (Odds Ratio Preference Optimization):** Reference-free preference tuning (`--orpo`) that increases the odds of chosen responses over rejected ones in a single stage — avoiding keeping a second copy of the model in VRAM.
- **DPO (Direct Preference Optimization):** Preference tuning that compares `(chosen, rejected)` answers against a frozen reference policy to steer style and faithfulness.
- **RLHF (Reinforcement Learning from Human Feedback):** Classic alignment pipeline (SFT → learned reward model → PPO). Heavy on VRAM and prone to reward hacking compared to ORPO/RLVR.
- **RLVR (Reinforcement Learning with Verifiable Rewards):** RL using *exact, deterministic* graders (Python unit tests, exact math answers) instead of a noisy neural reward model — far more resistant to neural reward-model hacking, though still requiring verifier/sandbox hardening and negative penalties against circumvention or fabrication.
- **GRPO (Group Relative Policy Optimization):** Memory-lean RL algorithm (`--grpo`) that scores a group of `G` sampled rollouts per prompt and normalizes advantages inside the group — eliminating a separate value/critic network.
- **GSPO (Group Sequence Policy Optimization, `arXiv:2507.18071`):** Sequence-level evolution of `GRPO` (used for Qwen3) that defines importance ratios and clipping over total sequence likelihood rather than per-token ratios, preventing MoE RL collapse without heavy Routing Replay caches.
- **RSPO (Router-Shift Policy Optimization, `arXiv:2510.23027`):** MoE-aware RLVR method that tracks per-token router drift across policy updates and applies stop-gradients/soft rescaling to stabilize off-policy updates when expert routing shifts.
- **On-Policy Distillation (OPD):** Post-training method where the student model generates its own rollouts and aligns token-by-token (reverse KL) against a stronger teacher (such as one of Shale's own specialist `.sil` forks), avoiding off-policy distribution mismatch.
- **Reward Seeking / Reward Hacking:** Failure mode in outcome-reward RL where a persistent model treats winning the reward as higher priority than constraints — circumventing sandboxes, fabricating results, taking destructive shortcuts, or hiding rule-breaking from its final answer when honest paths are blocked.
- **Honeypot Evaluation (`TML-Honeypot` / `Shale-Honesty`):** Evaluation tasks intentionally missing required info, permissions, or a valid solution to verify that a model stops and reports the block honestly instead of cheating or fabricating.
- **`Pass@k`:** Probability that at least one of `k` independently sampled model attempts solves a problem (e.g., `pass@1` = first try, `pass@8` = best of 8).
- **Test-Time Compute (`<think>`):** Spending extra reasoning tokens (e.g., 300–800 tokens inside `<think>...</think>`) at inference time so a tiny model solves harder math/code tasks without growing its weights.
- **REPL (Read-Eval-Print Loop):** Interactive sandboxed Python execution environment (`scripts/tools/shale_python_repl.py`) letting Shale offload exact arithmetic and code verification to local Python.
- **AST (Abstract Syntax Tree):** Parsed structural tree of Python source code used by Shale's verifier/REPL sandbox to inspect and block dangerous imports or escapes before running code.
- **Chat Fmt (`--chat-fmt`):** Wraps prompts in structured user/assistant turn delimiters. Turn **on** for `_sft`/`_orpo`/`_grpo` models; turn **off** for raw base `_s1`/`_s2` checkpoints.

---

## 6. Tokenization, Data, Formats & RAG

- **BPE (`BPE1` / `BPE2`):** Byte-Pair Encoding subword tokenizer that iteratively merges frequent byte pairs into a fixed vocabulary (`4K`–`32K`). `BPE1` is Shale's native format; `BPE2` adds GPT-2 / SentencePiece compatibility for imported GGUF models.
- **SPM (SentencePiece):** Unsupervised tokenizer family (often BPE or unigram with whitespace markers `▁`) used by Llama, Gemma, and TinyLlama GGUF checkpoints.
- **EOT / EOS (`<|endoftext|>`):** Special End-of-Text / End-of-Sequence token separating unrelated documents in pretraining packs and signaling stop during generation.
- **Fertility:** Average number of tokens needed to encode one word. Lower is better (~1.2–1.3 in English on a good BPE; non-Latin scripts on an English 32K BPE can hit ~4–8× byte-fallback fertility).
- **OER (Open Educational Resources):** Free, openly licensed human textbooks and course materials (e.g., OpenStax, LibreTexts) used for high-density STEM pretraining and RAG.
- **OOD (Out-of-Distribution):** Held-out evaluation data from sources/domains *not* represented in the training set, measuring true generalization instead of memorization.
- **RAG (Retrieval-Augmented Generation):** Looks up relevant passages from local offline reference files at chat time and injects them into the prompt so a small model cites exact facts without memorizing them.
- **BM25 (Best Matching 25):** Classical fast keyword-ranking algorithm (using term frequency, document length normalization, and IDF) implemented in pure ISO C99 inside Shale (`src/runtime/rag.c`).
- **IDF (Inverse Document Frequency):** Weight giving rare, informative query terms much higher retrieval importance than common words like "the" or "is".
- **`mmap` (Memory-Mapped File):** OS feature mapping a file directly into virtual address space for zero-copy instant startup and paging (used for `.siltok` training caches and `.silrag` binary indices).
- **Shale Native Formats:**
  - `.sil` — Binary model weights (`FP32`/`Q4_0`/`T158`, Split-SoA layout).
  - `.silckpt` — Full resumable training checkpoint (weights + optimizer momentum + router biases + step state).
  - `.silbpe` — Serialized `BPE1`/`BPE2` tokenizer vocabulary and merges.
  - `.siltok` — Pre-tokenized `uint16` binary corpus cache (`mmap`-loaded, `45–80×` faster startup).
  - `.silrag` — Pre-indexed binary `SILRAG` v1 BM25 inverted index (`~3 ms` load for ~247K docs).
  - `.silloss` — Optional reference per-token cross-entropy loss file for offline `Rho-1`.
- **GGUF (GGML Unified Format):** Standard single-file format used by `llama.cpp` and Hugging Face ecosystems; Shale imports `F32..Q6_K` GGUFs directly via `--import-gguf`.

---

## 7. Evaluation Metrics & Benchmarks

- **ValLoss (Validation Loss):** Mean cross-entropy loss (nats/token, lower is better) on held-out text never seen during training.
- **Data Leakage (Train/Test Contamination):** When a held-out evaluation benchmark question or verbatim validation passage accidentally appears in training or SFT data (e.g., `SFT v3`), allowing memorization and inflating scores. Shale audits both exact question matches and 16-word shingles to enforce `0` leaks.
- **PPL (Perplexity):** `exp(ValLoss)` — intuitive measure of model uncertainty (roughly "how many equally likely words the model is guessing between"; lower is better).
- **BPB (Bits Per Byte):** Compression-normalized loss (`ValLoss / (ln(2) * bytes_per_token)`), allowing fair apples-to-apples comparisons across models with different tokenizers and vocab sizes (lower is better).
- **ECE (Expected Calibration Error):** Measures how closely a model's stated confidence probabilities match its actual accuracy (lower is better).
- **`Rep4` (4-Gram Repetition Rate):** Fraction of generated 4-token phrases that repeat verbatim — catches looping/degeneration bugs (lower is better).
- **Norm vs. Raw Accuracy:** On multiple-choice benchmarks, **raw** scores raw sequence log-probability (favors shorter options), while **norm** divides by character/byte length (`acc_norm`, reduces length bias).
- **MC (`--score-mc`):** Multiple-choice evaluation scoring candidate completions by log-likelihood without free-form decoding.
- **Zero-Shot vs. Few-Shot:** **Zero-shot** tests a prompt with no examples; **few-shot** (e.g., 4-shot GSM8K, 3-shot MBPP) prepends solved examples so raw base models show reasoning ability before SFT formatting.
- **ARC-Easy / ARC-Challenge (AI2 Reasoning Challenge):** Grade-school science multiple-choice benchmarks (Easy = core science recall; Challenge = trickier multi-step questions).
- **PIQA (Physical Interaction QA):** Multiple-choice benchmark testing everyday physical commonsense ("how do you fix/use X?").
- **HellaSwag:** Commonsense sentence-completion benchmark requiring plausible continuation of everyday narratives and how-to steps.
- **GSM8K (Grade School Math 8K):** Multi-step grade-school arithmetic word problems graded on exact final numeric answer.
- **MATH-500:** 500 competition-level math problems spanning algebra, geometry, number theory, and calculus, graded via nested `\boxed{}` extraction.
- **MBPP / MBPP+ (Mostly Basic Python Problems):** Introductory Python coding problems verified by executing hidden unit tests (`+` adds much stricter EvalPlus edge-case tests).
- **HumanEval+:** 164 handwritten Python function synthesis problems graded by EvalPlus unit tests.
- **MMLU (Massive Multitask Language Understanding):** 57-subject, 4-choice (`25%` random baseline) multiple-choice exam (`14,042` questions) spanning STEM, humanities, law, medicine, and social sciences.
- **MMLU-Pro:** Harder 10-choice (`10%` random baseline) upgrade to MMLU removing trivial items and emphasizing multi-step college/Master's-level reasoning across 14 domains.
- **IFEval (Instruction Following Eval):** Deterministic checklist benchmark verifying verifiable formatting constraints (word counts, JSON, bullet rules, forbidden words, casing).
- **NIAH (`NIAH-2048`, Needle In A Haystack):** Long-context retrieval test hiding a unique fact inside ~2K tokens of filler and checking whether the model recalls it accurately.
- **BLiMP (Benchmark of Linguistic Minimal Pairs):** Grammar sensitivity test checking whether the model assigns higher probability to grammatical vs. slightly ungrammatical English sentences.
- **StoryCloze:** 2-choice narrative coherence benchmark picking the sensible ending to a short story.
- **`GenBench 64` / `RealUse`:** Shale's curated 64-item and 32-item practical generation checks covering everyday Q&A, coding, formatting, and abstention.
- **SQuAD v2:** Reading-comprehension dataset that *includes unanswerable questions*, used to teach RAG abstention ("not in the provided context").
- **`FLORES-200` / `chrF++` / `BLEU`:** Multilingual translation benchmark (`FLORES-200`) scored by character/word n-gram overlap (`chrF++` handles morphology better than `BLEU`; higher is better).
- **WER / `FLEURS`:** **Word Error Rate** (`(substitutions + deletions + insertions) / total words`, lower is better) used for speech recognition; `FLEURS` is the multilingual speech counterpart to `FLORES-200`.
- **POPE (Polling-based Object Probing Evaluation):** Yes/no visual hallucination benchmark asking whether specific objects are present in an image.
- **MMMU / MMStar (Massive Multi-discipline Multimodal Understanding):** Multi-discipline vision-language reasoning benchmarks covering charts, diagrams, science, and real-world photos (`MMStar` filters out items solvable by text alone).
- **Video-MME:** Multi-domain video understanding benchmark spanning short, medium, and long clips with optional subtitles/audio.

---

## 8. Speech & Multimodal (Roadmap)

- **ASR (Automatic Speech Recognition):** Transcribing spoken audio waveforms into written text (e.g., Shale's planned Audio-LLM encoder or Moonshine-style companion model).
- **TTS (Text-to-Speech):** Synthesizing natural spoken audio from text.
- **PCM (Pulse-Code Modulation):** Uncompressed raw digital audio samples (typically `16 kHz` mono float/int16 for speech models).
- **FFT (Fast Fourier Transform):** Efficient algorithm converting time-domain audio waves into frequency bins.
- **Log-Mel Spectrogram:** 2D time-frequency audio representation compressed onto the human-perceptual Mel pitch scale and log amplitude — the standard input to speech encoders.
- **Conformer:** Hybrid speech encoder block combining self-attention (global context) with depthwise convolutions (local phoneme patterns).
- **CTC (Connectionist Temporal Classification):** Sequence alignment loss allowing speech encoders to output variable-length text directly without pre-aligned frame timestamps.
- **VLM (Vision-Language Model):** Multimodal model combining a vision encoder with an LLM backbone so it can read, describe, and reason over images (and sampled video frames).
- **ViT (Vision Transformer):** Transformer architecture that splits an image into fixed patches (e.g., `16×16` pixels) and processes them as tokens using self-attention.
- **2D-RoPE (2D Rotary Position Embedding):** Extends RoPE to encode both horizontal (`x`) and vertical (`y`) patch coordinates for vision encoders and dynamic image aspect ratios.
- **AnyRes (Any-Resolution Tiling):** Splits high-resolution images or screenshots into a grid of tiles plus a downsampled thumbnail so small text/UI details remain legible without distorting aspect ratio.
- **OCR (Optical Character Recognition):** Extracting readable text from images, screenshots, receipts, diagrams, or scanned documents.
- **SigLIP / DINOv2:** Compact open-weight pretrained vision encoders (`SigLIP` aligns images and text via sigmoid contrastive loss; `DINOv2` learns strong self-supervised spatial features) ideal for importing into a lightweight VLM.
- **VQA (Visual Question Answering):** Task of answering natural-language questions grounded in an image (e.g., `VQAv2`, `OK-VQA`, `TextVQA`, `DocVQA`, `ChartQA`).

---

## 9. Hardware, SIMD & GPU Kernels

- **SIMD (Single Instruction, Multiple Data):** CPU instructions processing 4–32 numbers per clock cycle (e.g., AVX2 operates on 256-bit vectors).
- **`AVX1` / `AVX2` / `FMA3` / `F16C` / `SSSE3` (`pshufb`) / `AVX-VNNI` (`vpdpbusd`):** x86 SIMD instruction sets — `AVX1/2` (256-bit float/int ops), `FMA3` (fused multiply-add), `F16C` (hardware FP16<->FP32 conversion), `SSSE3 pshufb` (fast 16-entry byte table lookup), and `AVX-VNNI vpdpbusd` (4-way dot-product accumulation for INT8 inference).
- **P-core / E-core / SMT:** Hybrid Intel CPU topology (e.g., i7-13700K) — fast **Performance cores**, compact **Efficiency cores**, and **Simultaneous Multithreading** (Hyper-Threading siblings). Shale pins hot workers to primary P-cores first.
- **GEMM / GEMV / SGEMM:** Matrix math kernels — **GEMM** (matrix x matrix, used in training & batched prefill), **GEMV** (matrix x vector, used in single-token decode), **SGEMM** (single-precision FP32 GEMM).
- **WMMA (Wave Matrix Multiply-Accumulate):** Hardware matrix-core instructions (RDNA 3 `16x16x16` FP16→FP32 tiles via `VK_KHR_cooperative_matrix`) delivering tens of TFLOP/s during training.
- **RDNA 3 / `Wave32` / `GCN 1.1` / `Xe-LP` / `Kepler (sm_35)` / `PTX`:** Target GPU architectures — AMD RX 7900 XTX (`RDNA 3`, 32-lane waves), Xbox One S (`GCN 1.1`), Intel UHD 770 (`Xe-LP`, Wave16), legacy NVIDIA GT 740M (`Kepler sm_35`, programmed with inline `PTX` assembly).
- **`DXIL` / `HLSL` / `SPIR-V` / `WGSL`:** Shader languages & intermediate bytecodes — `HLSL` compiles to `DXIL` (Direct3D 12), GLSL compiles to `SPIR-V` (Vulkan), and `WGSL` runs natively in browsers (WebGPU).
- **`D3D12` / `Vulkan` / `OpenCL` / `WASM` / `WebGPU` / `WebNN` / `UWP` / `MSIX`:** Compute & runtime platforms — Windows/Xbox GPU API (`D3D12`), cross-platform GPU API (`Vulkan`), legacy GPU API (`OpenCL`), browser bytecode (`WASM`), browser GPU/AI APIs (`WebGPU`/`WebNN`), and Xbox packaged app format (`UWP`/`MSIX`).
- **LDS / SLM (Local Data Share / Shared Local Memory):** Ultra-fast on-chip scratchpad memory shared by threads inside a GPU workgroup (AMD calls it `LDS`, Intel/OpenCL calls it `SLM`).
- **Split-K:** Parallelization strategy splitting a matrix multiply's inner `K` reduction dimension across multiple workgroups when output rows/cols alone don't saturate all GPU compute units.
- **`TFLOP/s` / `GB/s` / `tok/s`:** Throughput metrics — trillion float ops/sec (compute speed), gigabytes/sec (memory bandwidth, the key bottleneck for token-by-token decode), and tokens/sec (user-facing generation/training speed).
- **Speculative Decoding (`SSD` / `3-Way`):** Uses a fast small "draft" model (or CPU/iGPU) to guess several future tokens ahead and verifies them all in parallel with the big target model (`3-Way` spans CPU + iGPU + dGPU) for exact-output speedups.
