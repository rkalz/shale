# Wave-4: 128x128 Double-Buffered Kepler SGEMM, Tiled SLM Attention, Vectorized AdamW & Fused Sparse FFN

Guided directly by the Wave-3 `--profile` showing SGEMM consuming `70.7%` (`915.9 ms`) and Optimizer/RMSNorm taking `11.1%` (`113.8 ms`) of a `13M` training step, Wave 4 targeted both compute utilization and kernel launch/memory traffic across all devices.

## 1. Training Optimizations (`kernels/gk208_train.cl`, `src/train.c`)

1. **`128x128` Double-Buffered `8x8` Kepler SGEMM (`sgemm128_{nn,nt,tn}`, `BK=8`)**:
   - Scaled per-thread register tiling from `8x4` (`32` FMAs/k) to **`8x8` (`64` FMAs/k)**, doubling global-memory reuse per loaded operand.
   - Switched shared-memory layout to bank-conflict-free strided indexing (`As[cur][k][ty + i*16]`, `Bs[cur][k][tx + j*16]`) with prime padding `[2][8][129]`.
   - Software-pipelined double buffering issues the `k0 + 8` `ld.global.nc.v4.f32` global prefetches into registers before computing the `k = 0..7` FMA loop, overlapping DRAM latency with arithmetic using **1 barrier per `K` tile**.

```mermaid
flowchart LR
    PRE["Prefetch K+8 Tile via ldg_f4 into Registers"] --> STORE["Store Reg Tile to As[next] and Bs[next] (Prime Padded 129)"]
    ACT["Compute 8x8 Outer-Product FMAs (64 FMAs/k) on As[cur] and Bs[cur]"] --> BAR["Single Workgroup Barrier & Swap cur <-> next"]
    STORE --> BAR
```
   - Auto-dispatches `sgemm128_*` when `M >= 128 && N >= 128`, falling back to bank-conflict-free `128x64` (`sgemm_*`) for narrow `kv_dim=64` or tiny test tensors.
2. **Vectorized `grad_sq_norm` (Multi-WG `float4`), `adamw_step_f4`, and 2D `rmsnorm_bwd_dw`**:
   - Multi-workgroup `float4` L2 norm reduction saturates GPU memory bandwidth on large parameter tensors (`1,280`-element embeddings, `307K`-element FFN matrices).
   - `adamw_step_f4` updates weights, moments, and zeroes gradients 4 floats per instruction when `(n & 3) == 0`.
   - `rmsnorm_bwd_dw` upgraded from 1D token-serial loops to `(32, 8)` 2D workgroups across `N_tok`.
3. **Cooperative 4-Warp SLM Tiled Attention (`attn_fwd`, `attn_bwd_dq`, `head_dim <= 32 && S <= 256`)**:
   - 4 warps in a workgroup now process 4 adjacent queries of the same `(b, h)` sharing cooperatively cached `sKV[32][33]` tiles in shared memory.

### Wave-3 -> Wave-4 Kepler SGEMM & `13M` Training Profile

| Metric (`--train-check` / `13M` QAT `--profile`) | Wave-3 | Wave-4 | Change |
| :--- | :---: | :---: | :---: |
| **`sgemm128_nn` (`512^3`, `max_err=0.000000`)** | `128.1 GFLOP/s` (`64x128`) | **`211.8 GFLOP/s`** | **+65.3%** |
| **`sgemm128_nt` (`1024x960x320` 13M FFN)** | — | **`210.1 GFLOP/s`** | — |
| **`sgemm128_tn` (`960x320x1024` 13M dW)** | — | **`189.8 GFLOP/s`** | — |
| **Toy `--train-check` Throughput** | `9,437 tok/s` (`0.3s`) | **`10,379 tok/s`** (`0.2s`) | **+10.0%** (3.21x vs Wave-1) |
| **`13M` QAT Training (`step 5/5`)** | `890 tok/s` | **`1,227 tok/s`** | **+37.9%** (2.26x vs Wave-1) |
| **Step 2 Kernel Sum (`13M`, `B=8, S=128`)** | `1,294.84 ms` | **`852.46 ms`** | **-34.2%** |
| — `SGEMM_NT (fwd)` | `248.19 ms (19.2%)` | **`138.53 ms (16.3%)`** | **1.79x faster** |
| — `SGEMM_NN (bwd_dx)` | `299.86 ms (23.2%)` | **`157.02 ms (18.4%)`** | **1.91x faster** |
| — `SGEMM_TN (bwd_dw)` | `367.86 ms (28.4%)` | **`195.53 ms (22.9%)`** | **1.88x faster** |
| — `GradNorm + AdamW` | `62.82 ms (4.9%)` | **`38.45 ms (4.5%)`** | **1.63x faster** |
| — `Attention (fwd+bwd)` | `253.71 ms (19.6%)` | `263.42 ms (30.9%)` | Next top bottleneck |

```mermaid
xychart-beta
    title "13M Training Kernel Time (ms): Wave-3 vs Wave-4"
    x-axis ["SGEMM_TN", "SGEMM_NN", "SGEMM_NT", "Attention", "GradNorm+AdamW"]
    y-axis "Time (ms)" 0 --> 400
    bar [367.9, 299.9, 248.2, 253.7, 62.8]
    bar [195.5, 157.0, 138.5, 263.4, 38.5]
```
*Bars (left to right): **Bar 1** = Wave 3, **Bar 2** = Wave 4.*

## 2. Inference Optimizations (`gk208_infer.cl`, `hd4000_infer.cl`, `gpu_engine.c`, `cpu_avx1.c`)

- **Fused Sparse-Gated `ReLU^2` `ffn_gate_up` on Standalone GT 740M Fused & Intel HD 4000**:
  - Extended gate-driven `W3` row zero-skipping beyond CPU & Megakernel into `ffn_gate_up_{fp32,q4_0,t158}_{sm35,hd4000}` (`Unconditional barriers` on HD 4000, sub-warp `shfl.idx.b32` broadcast on GT 740M).
  - Eliminated 20 kernel launches (`W3` + `swiglu`), `d_hb2` memory writes, and `sx`/`x_sum` duplicate SLM loads per token.
- **AVX1 SIMD GQA Attention (`cpu_avx1.c`)**: Vectorized `dot(q, k)` and `o += a * v` loops using `_mm256_loadu_ps` / `_mm256_mul_ps` / `_mm256_add_ps`.

### Wave-3 -> Wave-4 Inference Benchmark Highlights (`100% EXACT` Parity Preserved)

| Model & Backend | Wave-3 | Wave-4 | Change |
| :--- | :---: | :---: | :---: |
| **`13M Q4_0` GT 740M Fused** | `350.53 tok/s` | **`391.48 tok/s`** (`2.55 ms/tok`) | **+11.7%** (new 13M GPU peak) |
| **`13M Q4_0` GT 740M Megakernel** | `355.56-372.53 tok/s` | **`380.50 tok/s`** | **+2.1% to +7.0%** |
| **`13M T158` GT 740M Fused** | `207.76 tok/s` | **`242.31 tok/s`** | **+16.6%** |
| **`13M T158` CPU AVX1 (1T)** | `316.44 tok/s` | **`381.90 tok/s`** | **+20.7%** |
| **`13M FP32` GT 740M Megakernel** | `206.90 tok/s` | **`211.79 tok/s` (`85.8% HW BW`)** | **+2.4%** |
| **`13M FP32` Intel HD 4000** | `75.10 tok/s` | **`84.61 tok/s`** | **+12.7%** |
| **`Stress-110M Q4_0` GT 740M Fused** | `166.30 tok/s` | **`178.55 tok/s` (`55.7% HW BW`)** | **+7.4%** |
| **`Stress-110M T158` GT 740M Fused** | `69.42 tok/s` | **`73.88 tok/s`** | **+6.4%** |
| **Speculative `HD 4000 + GT 740M`** | `86.34 tok/s` | **`91.50 tok/s`** (`51.9%` accept) | **+6.0%** |

## Next Room to Grow (Wave-5 Candidates)
1. **Attention Backward `attn_bwd_dkv` Tiling (`30.9%` of `13M` step time)**: Currently loops serially over `h` and `q_pos` loading `Q`/`dO` without SLM caching; cooperative `sQ`/`sdO` shared-memory tiling mirrors what we did for `SGEMM`.
2. **BitNet `SubLN` Normalization (`o_proj` & `w2`)**: Adding sub-layer RMSNorm before `wo` and `w2` improves ternary QAT stability when scaling up training steps or corpus size.
3. **Host-GPU Pinned Batch Transfers / Overlapped Sampling**:Overlap batch RNG encoding with the active GPU step.
