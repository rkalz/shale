# Wave-8: Adaptive CPU Sparse `W2^T` & Persistent Multi-Step Megakernel Burst

Wave 8 breaks the **`1,000 tok/s`** barrier on 2013 64-bit DDR3 laptop silicon by eliminating per-token host WDDM launch/sync overhead in the persistent GT 740M megakernel and introducing a sparsity-gated column-major `W2^T` kernel on CPU AVX1 — verified **`100% EXACT` greedy parity** across all 4 suites (`13M-3K T158`, `2M SubLN T158`, `13M Q4_0`, `13M-3K FP32`, `max_logit_err <= 0.000004`):

- **`13M-3K T158` GT 740M (`2-SMX Mega Burst`)**: **`1,056.94 tok/s`** (`0.95 ms/tok`, `2.85 GB/s`, `22.2%` HW BW, vs. `754.44 tok/s` Wave-7 single-step peak — **`+40.1%`**)
- **`13M Q4_0` GT 740M (`2-SMX Mega Burst`)**: **`509.20 tok/s`** (`1.96 ms/tok`, `3.73 GB/s`, `29.1%` HW BW, vs. `453.94 tok/s` Wave-7 — **`+12.2%`**)
- **`Stress-110M T158` GT 740M (`2-SMX Mega Burst`)**: **`333.85–340.22 tok/s`** (`2.94–3.00 ms/tok`, `37.6%` HW BW)
- **`13M-3K T158` CPU AVX1 (`4T` / `2T` / `1T`)**: **`625.86`** / **`605.25`** / **`458.25 tok/s`** (`+17.4%` vs Wave-7 `2T` `515.39`, **`+12.1%` vs Wave-7 `1T` `408.68`**, cold peak `711.71 tok/s` `4T` / `597.67` `2T`)
- **`Speculative CPU + GT 740M` (`SSD`)**: **`226.32 tok/s`** (`accept=44.0%`, `ssd=4/28`)

---

## 1. Multi-Step Persistent Megakernel Burst (`gpu_forward_tokens_mega`)

Even with single-launch megakernels (`52` internal barriers on `13M`), per-token greedy generation still pays ~`202 us` of Windows WDDM host round-trip overhead per token (`clEnqueueNDRangeKernel` -> map `out_tok` -> CPU read -> enqueue next token).

Wrapping an autoregressive `n_steps` decode loop directly inside `gk208_megakernel_t158`, `gk208_megakernel_q4`, and `gk208_megakernel_fp32` (`kernels/gk208_infer.cl` & `src/gpu_engine.c`) lets both GK208 SMXs:

1. **Compute greedy `argmax` on-chip** (`mega_argmax_wg0`) into `__global volatile int* out_tok` (`out_tok[step]`).
2. **Synchronize across both SMXs** (`global_sync`) so SMX #0's argmax token is globally visible before SMX #1 reads `token_emb[cur_tok * d_model]`.
3. **Run up to `n_steps` (`64` in `--bench`, `9` verified `100% EXACT` in `--verify`) inside a single OpenCL kernel launch**, eliminating WDDM submission latency between consecutive tokens.

---

## 2. Empirical Crossover: Column-Major Sparse `W2^T` vs. `1.6-bpw` `T158-TMAC`

Wave 8 also tested dual-side **PowerInfer** column-major `W2^T` accumulation driven by `ReLU^2` zeros (`hb[c] != 0.0f`) on both CPU and GT 740M:

- **CPU AVX1 (`gemv_w2_sparse_col_t158_worker` in `src/cpu_avx1.c`)**: Pre-transposes `W2` into 128-byte aligned column-major `int8_t` slices (`8 bpw` vs. `1.60 bpw` row-major `T158`) and accumulates `64`-row AVX1/SSE4.1 blocks over active channels `na`:
  - At **`79.6%` sparsity** (`13M-3K`, `na ≈ 196 / 960`), `int8_t` reads `5x` larger elements over `5x` fewer columns (`~1.0x` DRAM), **eliminates all LUT lookups**, and boosts CPU `1T`/`2T` significantly (`1T: 408.68 -> 458.25`, `2T: 515.39 -> 605.25`, `4T: 625.86` / `711.71` peak).
  - At **`50.2%` sparsity** (`Stress-110M`), `int8_t` column reads cost `8 * 0.498 = 3.98 bpw` — **2.5x more bandwidth** than `1.60 bpw` `T158-TMAC`, regressing `157.72 -> 149.27 tok/s`.
  - **Fix — Runtime Crossover Gate (`na * 5 <= c->d_ff * 2`, i.e., `>= 60%` FFN sparsity)**: Each layer dynamically chooses `gemv_w2_sparse_col_t158_worker` when sparse and dense `T158-TMAC` otherwise, retaining both peaks cleanly.
- **GT 740M Kepler Result (Reverted on GPU)**: Keeping scattered 2-bit `W2^T` (`mega_gemv_w2_sparse_t158` using `atomic_inc` + `ldg_u32`) regressed GT 740M (`754 -> 621 tok/s` on `13M`, `287 -> 155 tok/s` on `110M`) because coalesced `uint4` sequential `T2+T3` LUT reads across all `1024` threads saturate the 64-bit DDR3 bus far better than scattered scalar `ldg_u32` loads across `160–360` rows. Reverting GPU `W2` back to `mega_gemv_t158` while keeping `Mega Burst` immediately restored single-step speed and delivered **`1,056.94 tok/s`** in burst mode.

```mermaid
xychart-beta
    title "Wave 7 vs Wave 8 Inference Peak Throughput (tok/s)"
    x-axis ["13M T158 Mega/Burst", "13M Q4 Mega/Burst", "110M T158 Mega/Burst", "13M T158 CPU-2T"]
    y-axis "Tokens / Sec" 0 --> 1100
    bar [754.4, 453.9, 287.1, 515.4]
    bar [1056.9, 509.2, 340.2, 605.3]
```
*Bars (left to right): **Bar 1** = Wave 7 Peak, **Bar 2** = Wave 8 (`Mega Burst` / Sparse-Gated CPU `2T`).*
