# Wave-7: 2026 Research Applied — Specialized Megakernels, `Vec-LUT`, `SSD`, & `BITCOS`

Wave 7 translates four **2026 systems & LLM papers** directly onto 2013 constrained silicon, with **`100% EXACT` greedy parity** across all 4 verification suites (`13M-3K T158`, `2M SubLN T158`, `13M Q4_0`, `13M-3K FP32`, `max_logit_err <= 0.000004`):

- **`13M-3K T158` GT 740M Megakernel**: `707.39 ->` **`754.44 tok/s`** (`1.33 ms/tok`, **all-time Shale record**)
- **`13M Q4_0` GT 740M Megakernel**: `380.50 ->` **`453.94 tok/s`** (`2.20 ms/tok`, **`+19.3%`** — now beats Fused `391.48`)
- **`Speculative CPU + GT740M` (`SSD + Vec-LUT`)**: `157.86 ->` **`220.58 tok/s`** (`225.66` peak, **`+39.7%`** vs Wave 6)
- **`Speculative HD4000 + GT740M` (`Vec-LUT`)**: `86.69 ->` **`113.13 tok/s`** (`117.71` peak, **`+30.5%`** vs Wave 6)
- **`Stress-110M T158` GT 740M Megakernel**: `278.19 ->` **`287.11 tok/s`** (`296.21` peak, `31.8%–32.8%` HW BW)

---

## 1. Empirical Test of `BITCOS` (`arXiv:2609.16338`, Intel Labs Sep 2026)

[`BITCOS`](REFERENCES.md#1-low-bit-quantization--zero-multiply-table-lookup) shows that trained 2B–7B ternary models often exhibit up to `51.5%` zero weights, enabling bitmap + compacted-sign packing (`2 - z` bits/weight, down to `1.485 bpw` vs. `1.600 bpw` for `T158`).

Before altering `.sil`, we measured the exact weight-zero ratio inside `models/shale_13m_3k_best_t158.sil` across all `11,673,600` layer weights:
- **Zero weights**: `3,674,913 / 11,673,600` = **`31.48%`** -> `BITCOS` size = **`1.685 bpw`** (vs. `1.600 bpw` `T158`).
- **Takeaway**: `2 - z < 1.600` requires `z > 40%`. Dense 13M weights trained for 1 epoch keep higher weight entropy (`~31.5%` zeros vs `~51.5%` on 2B4T), so **keeping 5-trits/byte `T158` saves `5.3%` DRAM traffic** at our current model scale — a clear win from measuring before adopting.

---

## 2. Specialized Zero-Spill Persistent Megakernels (`ForgeMegakernel`, `MPK`)

In Wave 6, a single token inside `gk208_megakernel` executed **`83` global barriers** on `13M` (`8` per layer + embed + final norm + logits) and idled SMX #1 on every `if (wg == 0) mega_rmsnorm` call. Wait — first fusing `T158 + Q4_0 + FP32` inside one monolithic megakernel *regressed* `13M` (`707.39 -> 585.73–697.05 tok/s`) because Kepler's `lws = 1024` caps register allocation at `64` regs/thread, causing silent local register spills!

Splitting into **three specialized kernels** (`gk208_megakernel_t158`, `gk208_megakernel_q4`, `gk208_megakernel_fp32`) eliminates register spilling while cutting barriers **`83 -> 52`** (`-37.3%`):

```mermaid
flowchart TD
    IN["act_x in L2"] --> FN["Dual-SMX Fused RMSNorm -> s_xn[1200] -> T2+T3 LUT (or Q4 sx): 0 global_sync"]
    FN --> WQ["Wq: 50/50 SMX Row Split (reuses LUT)"]
    WQ --> WKV["SMX0 runs Wk || SMX1 runs Wv Concurrently (0 extra barriers)"]
    WKV --> GS1["global_sync #1 (Att Inputs Ready)"]
    GS1 --> ROPE["SMX0: RoPE + KV Cache -> local barrier -> SLM GQA Attn (ah in lut3)"]
    ROPE --> GS2["global_sync #2"]
    GS2 --> WO["Wo: 50/50 Split + Residual -> global_sync #3"]
    WO --> FFN["Dual-SMX RMSNorm -> LUT -> Fused ReLU^2 Sparse W1/W3 (50/50) -> global_sync #4"]
    FFN --> W2["W2: 50/50 Split + Residual -> global_sync #5 (5 barriers/layer vs 8)"]
```

- **Dual-SMX Single-Read RMSNorm (`mega_rmsnorm_to_t23_lut` / `mega_rmsnorm_to_q4_sx`)**: Both SMXs read `x` and `w` once into `s_xn[1200]` (`4.7 KB` SLM) and build `lut2/lut3` or `sx/sx_bias` directly — **eliminating `act_xb` global DRAM traffic and `21` `global_sync` barriers per token**.
- **50/50 Balanced Row Split + Concurrent `Wk || Wv`**: Splitting rows `(rows + 1) >> 1` across SMX #0 and SMX #1 balances work evenly (`320` -> `160 + 160` instead of `256 + 64`), and running `Wk` on SMX #0 in parallel with `Wv` on SMX #1 halves KV projection latency.
- **Zero-Barrier `RoPE -> SLM Attention`**: Runs `RoPE + KV write` and `GQA Attention` inside `wg == 0` using one fast SMX barrier + SLM `ah` (`lut3`/`sx`/`s_att`), removing global `att_scratch` traffic and another `10` global barriers per token.

---

## 3. `Vec-LUT` Multi-Token Verify (`ACM MobiSys 2026`) & `SSD / Saguaro` (`arXiv:2603.03251`)

- **`Vec-LUT` (`gemm_batch_t158_sm35` in `kernels/gk208_infer.cl`)**: Builds a batched `K`-token `T2+T3` SLM LUT (`MAX_BATCH * 16 * 36` floats = `18.4 KB` SMEM, `64` rows/WG at `4` threads/row). Each 4-byte weight word `w` decodes once (`hi = (b * 228u) >> 11`, `lo = b - hi * 9u`) and accumulates across all `K` tokens with **zero multiplies and zero constant-cache stalls**.
- **Async `SSD` Overlap (`gpu_forward_batch_submit` + `src/speculative.c`)**: Submits non-blocking `GT 740M` verification (`CL_FALSE` readback + `clFlush`) and immediately drafts the `K`-token continuation after the predicted bonus token on `CPU AVX1` *while the GPU verifies*. When the target bonus token matches (`ssd = 4/28` on synthetic bench, `1/1` on `2M SubLN`), the next draft step finishes in **`0.00 ms`**, pushing `CPU+GT740M` speculative decode from `157.86 ->` **`220.58 tok/s`** (**`+39.7%`**).

---

## 4. Measured Results: Wave 6 vs. Wave 7 (`--bench`)

| Model & Backend | Wave 6 (`tok/s`) | Wave 7 (`tok/s`) | Change |
| :--- | :---: | :---: | :---: |
| **`13M-3K T158` GT 740M Megakernel** | `707.39` | **`754.44`** (`1.33 ms/tok`, `15.8%` BW) | **+6.7%** (New Peak) |
| **`13M Q4_0` GT 740M Megakernel** | `380.50` | **`453.94`** (`2.20 ms/tok`, `25.9%` BW) | **+19.3%** |
| **Speculative `CPU AVX1 + GT 740M`** | `157.86` | **`220.58`** (`ssd=4/28`, `225.66` peak) | **+39.7%** |
| **Speculative `HD 4000 + GT 740M`** | `86.69` | **`113.13`** (`117.71` peak, `Vec-LUT`) | **+30.5%** |
| **`Stress-110M T158` GT 740M Megakernel** | `278.19` | **`287.11`** (`296.21` peak, `31.8%` BW) | **+3.2%–6.5%** |
| **`Stress-110M Q4_0` GT 740M Fused** | `179.39` | **`185.90`** (`5.38 ms/tok`, `58.0%` BW) | **+3.6%** |
| **`Stress-110M Q4_0` GT 740M Megakernel** | `131.15` | **`136.03`** (`7.35 ms/tok`, `42.4%` BW) | **+3.7%** |

```mermaid
xychart-beta
    title "Wave 6 vs Wave 7 Peak Inference Speedups (tok/s)"
    x-axis ["13M T158 740M-Mega", "13M Q4 740M-Mega", "Spec CPU+740M", "Spec HD4000+740M", "110M T158 740M-Mega", "110M Q4 740M-Fused"]
    y-axis "Tokens / Sec" 0 --> 780
    bar [707.4, 380.5, 157.9, 86.7, 278.2, 179.4]
    bar [754.4, 453.9, 220.6, 113.1, 287.1, 185.9]
```
*Bars (left to right): **Bar 1** = Wave 6, **Bar 2** = Wave 7.*
