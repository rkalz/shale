# Wave-3: Exact ReLU^2 Sparsity (Zero-Skipping), 4-Warp SLM Attention, Checkpoints & GPU Profiles

## 1. Constrained-Hardware Research Applied: PowerInfer / TurboSparse Exact Gate-Driven Sparsity

Because BitNet uses **`ReLU^2-GLU`** (`fmax(g, 0)^2 * u`) instead of dense SwiGLU, any FFN channel where the gate `g = W1[r] * x <= 0` contributes **strictly zero** to the output — making the `W3[r]` dot product dead compute and dead DRAM bandwidth!

We implemented **Exact Gate-Driven `W3` Zero-Skipping** (`max_logit_err = 0.000002-0.000004`, **`100% EXACT` greedy token match** across every backend):

```mermaid
flowchart LR
    XB["Normalized xb [d]"] --> W1["Gate Projection W1[r] * xb -> gate[r]"]
    W1 --> CHK{"gate[r] <= 0.0?"}
    CHK -->|"Yes (50%-69% of rows)"| SKIP["Skip W3[r] Read + Compute -> Output 0"]
    CHK -->|"No (Active Row)"| W3["Compute W3[r] * xb -> Out = gate[r]^2 * up"]
    SKIP --> W2["Down-Proj W2"]
    W3 --> W2
```

- **CPU AVX1**: Fused sparse-gated `W3` workers inspect `gate[r] <= 0.0f`, pack only active row indices into `act[256]`, and execute 4-row-blocked `T158-TMAC` or 2-row-blocked `Q4_0` solely on active rows, reusing `W1`'s LUT.
- **GT 740M 2-SMX Megakernel**: Fused `mega_ffn_gate_up_{t158,q4,fp32}` computes `W1[row] * x`, broadcasts `g` across the sub-warp via `asm volatile("shfl.idx.b32 ...")`, and **skips loading `W3[row]` entirely** when `g_b <= 0.0f`, also eliminating 10 `global_sync` barriers and `act_hb2` memory traffic per token.
- **Restored Standalone Fused `Q4_0`**: Reverted `gemv_q4_0_sm35` to zero-barrier branchless `ldg_f4` loads, restoring and beating Wave-1 speed.

### Wave-3 Measured FFN Activation Sparsity & `--bench` Throughput

| Benchmark (`13M-v2` & `Stress-110M`) | FFN Sparsity | Wave-2 | Wave-3 |
| :--- | :---: | :---: | :---: |
| **`13M T158` CPU AVX1 (4T HT)** | `61.9%` | `472.79 tok/s` | **`515.07 tok/s`** (`1.94 ms/tok`) |
| **`13M FP32` CPU AVX1 (4T HT)** | `69.1%` | `341.64 tok/s` | **`388.54 tok/s`** (`20.19 GB/s`) |
| **`13M FP32` GT 740M Megakernel** | `69.1%` | `188.42 tok/s` | **`206.90 tok/s`** (`83.8% HW BW`) |
| **`13M Q4_0` GT 740M Fused** | `68.3%` | `244.41 tok/s` | **`350.53 tok/s`** |
| **`13M Q4_0` GT 740M Megakernel** | `68.3%` | `333.32 tok/s` | **`355.56 tok/s`** (`372.53` on FP32 bench run) |
| **`13M T158` GT 740M Megakernel** | `61.9%` | `239.10 tok/s` | **`252.24 tok/s`** |
| **Speculative `CPU+GT740M` / `HD4000+GT740M`** | — | `150.70 / 72.81` | **`179.99 / 86.34 tok/s`** (`51.9%` accept) |
| **`Stress-110M T158` CPU 4T HT** | `50.2%` | `105.41 tok/s` | **`115.21 tok/s`** |
| **`Stress-110M Q4_0` GT 740M Fused** | `50.5%` | `114.81 tok/s` | **`166.30 tok/s`** (`51.9% HW BW`) |
| **`Stress-110M Q4_0` GT 740M Megakernel** | `50.5%` | `118.78 tok/s` | **`130.80 tok/s`** (`122.03` on standalone Q4 run) |

## 2. Training Upgrades: 4-Warp SLM Attention, Checkpoints, WSD LR & GPU Profiler

- **4-Warp SLM Attention (`lws=128`, 100% SMX occupancy)** + on-chip `s_p[4][256]` softmax + `ldg_f4`/`ldg_f1` read-only cache loads (`gk208_train.cl`).
  - **Toy `--train-check` jumped `8,865 -> 9,379 tok/s`** (`loss=0.0984`, SGEMM `127.9 GFLOP/s`, `max_err=0.000000`).
  - **`13M` QAT Training jumped `599 -> 890 tok/s`** (**+48.6% over Wave-2, +64.2% over Wave-1**!).
- **Atomic `.silckpt` Checkpointing (`MoveFileExA`), WSD LR Schedule, & CPU-AVX1 Intermediate Eval (`2M-v2` `1..200 -> 201..400`)**:
  - Step `100/200`: `ValLoss=5.2292 | PPL=186.65 | Top1=18.8% | Top5=35.9% | BLiMP=11/24 | Cloze=12/24`
  - Step `200/200`: `ValLoss=4.3756 | PPL= 79.48 | Top1=26.6% | Top5=45.6% | BLiMP=15/24 | Cloze=15/24`
  - Resume at Step `201/400`: `loss=3.9092 | gnorm=0.955 | lr=1.50e-03 | 4062 tok/s` (zero spike; full AdamW `m, v` and RNG state preserved).
  - Step `300/400`: `ValLoss=4.0806 | PPL= 59.18 | Top1=27.6% | Top5=48.7% | BLiMP=16/24 | Cloze=15/24`
  - Step `400/400`: **`ValLoss=3.8896 | PPL= 48.89 | Top1=30.6% | Top5=51.8% | BLiMP=16/24 | Cloze=18/24`** (beats Wave-1 450-step `2M` cosine run in 400 steps / `94.9s`).

### `2M-v2` 400-Step Held-Out Validation Curve

```mermaid
xychart-beta
    title "2M-v2 WSD Resume: Held-Out ValLoss (Steps 100-400)"
    x-axis ["Step 100", "Step 200", "Step 300", "Step 400"]
    y-axis "Validation Loss" 3.5 --> 5.5
    line "2M-v2 ValLoss" [5.23, 4.38, 4.08, 3.89]
```

```mermaid
xychart-beta
    title "2M-v2 WSD Resume: Held-Out Perplexity (Steps 100-400)"
    x-axis ["Step 100", "Step 200", "Step 300", "Step 400"]
    y-axis "Perplexity" 40 --> 200
    bar "2M-v2 PPL" [186.65, 79.48, 59.18, 48.89]
```

## 3. Exact OpenCL Event GPU Kernel Profiles (`--profile`)

| Bucket | `2M` (L=4, d=160) Step 2 | `13M` (L=10, d=320) Step 2 | Next Optimization Target |
| :--- | :---: | :---: | :--- |
| **`SGEMM_TN` (bwd weights)** | `46.30 ms (26.4%)` | `367.86 ms (28.4%)` | Largest remaining slice (`lm_head` & `d_ff` accumulation); tune `K` unroll / double buffering |
| **`SGEMM_NN` (bwd dx)** | `34.47 ms (19.6%)` | `299.86 ms (23.2%)` | `V=4096` logit gradient reads; 1-pass softmax-logits fusion or sampled vocab |
| **`SGEMM_NT` (fwd)** | `32.48 ms (18.5%)` | `248.19 ms (19.2%)` | Total SGEMM = **`70.7%`** of `13M` step time (`915.9 / 1294.8 ms`) |
| **Attention (fwd+bwd)** | `37.49 ms (21.3%)` | **`253.71 ms (19.6%)`** | Massive drop via 4-warp SLM; online FlashAttention backward could remove `P_probs`/`dS_buf` |
| **GradNorm + AdamW** | `8.29 ms (4.7%)` | `62.82 ms (4.9%)` | FP16-compressed AdamW `(m, v)` states or fused multi-tensor update to halve DRAM traffic |
| **Norm + RoPE + GLU + Emb** | `12.45 ms (7.1%)` | `51.03 ms (3.9%)` | Fuse `rmsnorm` / `rope` / `relu2_glu` + BitNet `SubLN` before `o_proj` & `w2` for stability |
| **QAT STE + CrossEntropy** | `4.24 ms (2.4%)` | `11.38 ms (0.9%)` | Already negligible (`< 1%` on `13M`) |

### Wave-3 `13M` GPU Step Kernel Profile (`1,294.8 ms` Total)

```mermaid
xychart-beta
    title "Wave-3 13M Step-2 GPU Time Breakdown (ms)"
    x-axis ["SGEMM_TN", "SGEMM_NN", "Attention", "SGEMM_NT", "GradNorm+AdamW", "Norm+RoPE+GLU", "QAT+CE"]
    y-axis "Time (ms)" 0 --> 400
    bar "Wave-3 Time (ms)" [367.9, 299.9, 253.7, 248.2, 62.8, 51.0, 11.4]
```
