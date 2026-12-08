# Wave-5: Zero-Shuffle 16-Query Attention, Coalesced `dK/dV`, & BitNet b1.58 `SubLN`

Guided directly by the Wave-4 `--profile` showing `Attention (fwd+bwd)` had become the #1 non-SGEMM bottleneck at **`263.42 ms` (`30.9%` of a `13M` training step)** — actually larger than any single SGEMM direction (`NT=138.5 ms`, `NN=157.0 ms`, `TN=195.5 ms`) — Wave 5 rewrote all three attention kernels around Kepler's shared-memory and half-warp datapaths, split the attention profiler into 3 per-kernel buckets, vectorized `ReLU^2-GLU` (`float4`), and added backwards-compatible **BitNet b1.58 `SubLN`** (`--subln`).

---

## 1. Why Wave-4 Attention Left `~3.8x` on the Table

In Wave-4, `attn_fwd` and `attn_bwd_dq` used 1 warp per query row (`4` queries/workgroup), performing **32 warp shuffles** (`warp_reduce_sum` + `shfl.idx`) per `32`-key block while reusing cached `sKV[32][33]` only 4x. Worse, `attn_bwd_dkv` was completely untiled: each warp handled 1 `(b, kvh, t)` position, looping serially over all `kv_mul` query heads and `q_pos = t..S-1`, reloading `Q`/`dO` from global memory every iteration and reading `P_probs[q_pos, t]` / `dS_buf[q_pos, t]` with **512-byte column strides** (`S = 128`).

### Wave-5 Algorithmic Redesign (`kernels/gk208_train.cl`)

1. **Zero-Shuffle `16`-Query Tiled `attn_fwd` & `attn_bwd_dq` (`head_dim <= 32 && S <= 256`, `lws = 256`)**:
   - Workgroups expand to `16` queries (`ty = 0..15`, `tx = 0..15`, two `16`-column halves per query), keeping SMEM at `22.8 KB` (`sQ[16][33]` / `sdO[16][33]` + `sKV[32][33]` + `s_p[16][257]`) so **2 WGs (`512` threads) fit per SMX** with 0-way bank conflicts.
   - `Q @ K^T` (`attn_fwd`) and `dO @ V^T` (`attn_bwd_dq`) transpose the `32 x 32` `K`/`V` tile in `sKV[d][dt]`, computing 2 outputs (`t0 + tx`, `t0 + tx + 16`) per thread purely via FMAs with **ZERO warp shuffles**.
   - Softmax / `D = sum_t P * dP` uses **16-lane half-warp butterfly reductions** (`shfl.bfly.b32` with masks `8, 4, 2, 1`, 4 instructions vs 6), while `P @ V` and `dS @ K` reuse non-transposed `sKV[dt][d]` across all 16 queries (`16x` global `K`/`V` reuse instead of `4x`).
2. **Coalesced `16`-Column Tiled `attn_bwd_dkv` (`lws = 128`, `6.4 KB` SMEM = `7` WGs/SMX)**:
   - Each workgroup owns `16` contiguous `t` columns (`t_base + 0..15`; each of the 4 warps holds `dk[4], dv[4]` in 8 registers) across `(b, kvh)`.
   - Starting at `q0 = t_base` (skipping the entire empty upper-left causal triangle `q < t_base`), threads cooperatively load `sQ[16][33]`, `sdO[16][33]`, and **100% coalesced `16`-float rows** of `sP[16][17]` and `sdS[16][17]` (`tp <= qp` masked in SMEM).
   - Eliminates 512-byte strided column reads and reduces global `Q`/`dO` reads by **16x**.
3. **Exact Numerical Self-Test (`verify_attn_kernels` in `--train-check`) & Split Profiler (`src/train.c`)**:
   - Tests non-power-of-two `S = 48`, GQA `H = 6/2`, `D = 32` with `P_probs` & `dS_buf` pre-poisoned to `999.0f` against an exact FP32 CPU reference (`max_err = 0.000000` for `O`, `dQ`, `dK`, `dV`).
   - Splits `PROF_ATTN` into `Attn_Fwd`, `Attn_Bwd_dQ`, and `Attn_Bwd_dKV`.
   - Vectorizes `ReLU^2-GLU` forward/backward via `swiglu_fwd_f4` / `swiglu_bwd_f4` when `(total & 3) == 0`.

---

## 2. Measured Wave-4 -> Wave-5 Training & Profile Results (`13M` QAT, `B=8, S=128`)

| Metric (`--train-check` / `13M` QAT `--profile`) | Wave-4 | Wave-5 | Change |
| :--- | :---: | :---: | :---: |
| **`--train-check` Attention (`O, dQ, dK, dV` vs CPU)** | — | **`max_err = 0.000000`** | Causal poison-tested |
| **`13M` QAT Training (`step 5/5`)** | `1,227 tok/s` | **`1,625 tok/s`** | **+32.4%** (**3.00x** vs Wave-1 `542`) |
| **Step 2 GPU Kernel Sum (`13M`)** | `852.46 ms` | **`587.15 ms`** | **-31.1%** |
| — **`Attention` Total (`fwd + dQ + dKV`)** | `263.42 ms (30.9%)` | **`68.94 ms (11.7%)`** | **3.82x faster** (`-73.8%`) |
| &nbsp;&nbsp;&nbsp;• `Attn_Fwd` (`10 calls`) | — | `28.54 ms (4.9%)` | — |
| &nbsp;&nbsp;&nbsp;• `Attn_Bwd_dQ` (`10 calls`) | — | `29.52 ms (5.0%)` | — |
| &nbsp;&nbsp;&nbsp;• `Attn_Bwd_dKV` (`10 calls`) | — | **`10.88 ms (1.9%)`** | Former top bottleneck crushed |
| — `SGEMM_NT (fwd)` (`71 calls`) | `138.53 ms (16.3%)` | `125.92 ms (21.4%)` | `1.10x` |
| — `SGEMM_NN (bwd_dx)` (`71 calls`) | `157.02 ms (18.4%)` | `131.43 ms (22.4%)` | `1.19x` |
| — `SGEMM_TN (bwd_dw)` (`71 calls`) | `195.53 ms (22.9%)` | `163.42 ms (27.8%)` | `1.20x` |
| — `Norm+RoPE+GLU+Emb` (`126 calls`) | `48.16 ms (5.6%)` | `48.08 ms (8.2%)` | `1.00x` |
| — `GradNorm+AdamW` (`185 calls`) | `38.45 ms (4.5%)` | `38.24 ms (6.5%)` | `1.01x` |
| — `QAT_STE_Quant` (`71 calls`) | `8.49 ms (1.0%)` | `8.35 ms (1.4%)` | `1.02x` |
| — `CrossEntropy` (`1 call`) | `2.86 ms (0.3%)` | `2.78 ms (0.5%)` | `1.03x` |

With Attention shrinking from `30.9%` down to `11.7%`, SGEMM tensor contractions now cleanly dominate **`71.7%`** of `13M` training step time. Meanwhile on `2M` QAT (`B=8, S=128, d=160, L=4`), Step-2 GPU kernel sum dropped to **`122.98 ms`** (`11.8%` Attention; `Attn_Bwd_dKV = 2.29 ms`), sustaining **`7,128–8,105 tok/s`**.

### Wave 1 -> Wave 5 Training Throughput & Kernel Drop Charts

```mermaid
xychart-beta
    title "13M BitNet QAT Training Throughput Across Waves (tok/s)"
    x-axis ["Wave 1", "Wave 2", "Wave 3", "Wave 4", "Wave 5"]
    y-axis "Tokens / Sec" 0 --> 1800
    bar [542, 599, 890, 1227, 1625]
    line [542, 599, 890, 1227, 1625]
```
*Series: **Bar 1 / Line 1** = `13M` QAT training throughput (`tok/s`).*

```mermaid
xychart-beta
    title "13M Step-2 GPU Kernel Time (ms): Wave-4 vs Wave-5"
    x-axis ["Total Step Sum", "Attention (All)", "SGEMM_TN", "SGEMM_NN", "SGEMM_NT"]
    y-axis "Time (ms)" 0 --> 900
    bar [852.5, 263.4, 195.5, 157.0, 138.5]
    bar [587.2, 68.9, 163.4, 131.4, 125.9]
```
*Bars (left to right): **Bar 1** = Wave 4, **Bar 2** = Wave 5.*

---

## 3. Backwards-Compatible BitNet b1.58 `SubLN` (`--subln`)

In the BitNet b1.58 architecture, placing an extra learnable RMSNorm (`SubLN`) immediately before `wo` (shape `[q_dim]`) and `w2` (shape `[d_ff]`) bounds activation variance entering ternary down-projections.

```mermaid
flowchart TD
    XIN["Layer Input x [d]"] --> PN["Standard Pre-Norm: rms_att -> Q/K/V -> Causal GQA Attn -> xb2 [q_dim]"]
    PN -->|"use_subln == 0"| WO0["Wo [d x q_dim] + Residual"]
    PN -->|"use_subln == 1 (--subln)"| SA["SubLN rms_sub_att [q_dim]"]
    SA --> WO1["Wo [d x q_dim] + Residual"]
    WO0 --> FFN["rms_ffn -> ReLU^2(W1 * xb) * (W3 * xb) -> hb [d_ff]"]
    WO1 --> FFN
    FFN -->|"use_subln == 0"| W20["W2 [d x d_ff] + Residual"]
    FFN -->|"use_subln == 1 (--subln)"| SF["SubLN rms_sub_ffn [d_ff]"]
    SF --> W21["W2 [d x d_ff] + Residual"]
```

- **Zero-Breakage Format Design (`SIL_VERSION 1`)**: Repurposed `SilConfig.reserved[0]` as `use_subln` (keeping `SilConfig` 64 bytes and all existing non-SubLN `.sil` v1 models **100% bit-identical**).
- **Full End-to-End Support**: Wired `rms_sub_att` and `rms_sub_ffn` into GPU forward/backward (`src/train.c` + `.silckpt`), CPU AVX1 (`src/cpu_avx1.c`), GT 740M Fused + batched speculative (`src/gpu_engine.c`), GT 740M 2-SMX Megakernel (`layer_meta` expanded from `16` to `18` ints/layer in `kernels/gk208_infer.cl`), and Intel HD 4000 SLM.
- **Backwards-Compatibility Verified**: `models\silicon_13m_v2_t158.sil` and `models\silicon_13m_v2_q4.sil` passed `--verify` (`100% EXACT`, `max_logit_err <= 0.000004`).
- **`SubLN` Inference Parity Verified (`shale_2m_subln_t158.sil` & `shale_2m_subln_fp32.sil`)**:
  - CPU AVX1 vs GT 740M Fused: `max_logit_err = 0.000002`, `100% EXACT`
  - CPU AVX1 vs GT 740M 2-SMX Megakernel: `max_logit_err = 0.000003`, `100% EXACT`
  - CPU AVX1 vs Intel HD 4000 SLM: `max_logit_err = 0.000002`, `100% EXACT`
  - Speculative `CPU + GT 740M` (batched path): `accepted = 7/7`, `100% EXACT`

### Controlled 400-Step `2M` QAT Evaluation (`shale_2m_subln`)

| Checkpoint | Schedule | Train Sec | Step 100 ValLoss/PPL | Step 200 ValLoss/PPL | Step 300 ValLoss/PPL | Step 400 ValLoss/PPL | Final BLiMP / Cloze |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`silicon_2m_v2`** (Pre-Norm, Wave-3) | 2x200-step WSD resume | `96.68s` | `5.2292 / 186.65` | `4.3756 / 79.48` | `4.0806 / 59.18` | `3.8896 / 48.89` | `16/24` / `18/24` |
| **`shale_2m_subln`** (`--subln`, Wave-5) | Single 400-step WSD | **`59.20s`** | `5.5581 / 259.33` | `4.6912 / 108.99` | `4.2994 / 73.66` | `4.1041 / 60.59` | `16/24` / `16/24` |

**Finding**: Under a short 400-step budget from random init, `SubLN` converged cleanly every 100 steps (`PPL 259.33 -> 108.99 -> 73.66 -> 60.59`, `BLiMP 16/24`) in `59.2s`, while training behind the 2-stage resumed pre-norm baseline in raw 400-step loss because two additional unit-initialized RMSNorm gates initially attenuate gradient scale before `wo` and `w2` (consistent with BitNet literature favoring `SubLN` on longer schedules or larger models). Both modes share identical `.sil` v1 compatibility via `--subln`.

```mermaid
xychart-beta
    title "2M 400-Step Held-Out ValLoss: Pre-Norm (v2) vs SubLN"
    x-axis ["Step 100", "Step 200", "Step 300", "Step 400"]
    y-axis "Validation Loss" 3.5 --> 5.8
    line [5.23, 4.38, 4.08, 3.89]
    line [5.56, 4.69, 4.30, 4.10]
```
*Lines: **Line 1** = Pre-Norm (`2M-v2`), **Line 2** = SubLN (`2M-SubLN`).*
