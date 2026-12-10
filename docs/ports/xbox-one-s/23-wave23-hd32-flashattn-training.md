# Wave 23 — `hd=32` Tiled FlashAttention-2 LDS (`11.11x` Kernel Speedup, `2.37x` `Shale-25M` `S=256` QAT)

> **Target**: Xbox One S (`Durango` / `Edmonton`, Jaguar 6C + GCN 1.1 12 CU, `5120 MB` UWP Game Mode)  
> **Build**: `1.0.0.65` (`40` `.cso` shaders pulled, `37` training shaders compiled)

---

## 1. Wave 22 A/B Finding (`sgemm_nt_128_gcn` `float4` LDS)

Before implementing Wave 23, we A/B tested replacing `s_A8` / `s_B8_nt` in `sgemm_nt_128_gcn` with `float4` LDS tiles (`s_A8_k4[2][2][128]`, `s_B8_k4[2][2][128]`) on build `1.0.0.64`. While `SGEMM NT 1024x1024` improved from `315.85` to `365.36 GFLOP/s` (`+15.7%`), real end-to-end `Shale-25M` QAT training (`M = 512`) regressed from `1413.2` to `1350.3 tok/s` (`-4.5%`) due to scalar epilogue stores and `ly + m0*16` LDS bank conflicts, so that change was reverted.

---

## 2. `hd=32` Tiled FlashAttention-2 LDS (`attn_*_tile32_gcn`)

Built-in Xbox training presets (`Shale-2M`, `Shale-13M`, `Shale-25M`) use `head_dim = 32`, which previously fell back to `O(S^2)` `attn_{fwd,bwd_dq,bwd_dkv}_gcn` even when `FlashAttention-2 LDS` (`tile64`) was active for `hd=64`.

- **[`kernels/gcn1_train.hlsl`](../../../kernels/gcn1_train.hlsl)**:
  - Added `attn_fwd_tile32_gcn`, `attn_bwd_dq_tile32_gcn`, and `attn_bwd_dkv_tile32_gcn` (`[numthreads(8, 8, 1)]`, `Br=8, Bc=8`), reusing `s_fa_{q,k,v,do,p,s}` (`~5.2 KB` LDS) with one `float4` per thread (`8 x float4 = 32` dims).
- **[`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp)**:
  - Wired `pso_attn_fwd_tile32`, `pso_attn_dq_tile32`, and `pso_attn_dkv_tile32` (`37` training shaders total).
  - Enabled `use_fa32 = (cfg->head_dim == 32 && S >= 128 && ...)` and `use_fa_all = use_fa64 || use_fa32`, allocating `la[l].probs` as `O(S)` (`N_tok * n_heads * 4` bytes) for both `S=128` and `S=256`.
  - Added `FlashAttn LDS hd32 S=256` (`B=2, S=256, H=14, KV=2, hd=32`) parity & speedup benchmark to `train-check`.

---

## 3. Measured Hardware Results (`1.0.0.65`, `192.168.4.39`)

| Workload / Benchmark | Before (Wave 21) | **After (Wave 23)** | Gain / Parity |
|---|---:|---:|---|
| **`train-check` `FlashAttn LDS hd32 S=256`** | `32.38 ms` (`7.00 MB` `probs`) | **`2.92 ms`** (**`0.03 MB`** `probs`) | **`11.11x` faster**, **`233x` less `probs`**, `err=(0.000000, 0.000000, 0.000001)` |
| **`Shale-25M` QAT (`B=4, S=128, ga=1`)** | `1,413.2 tok/s` (`val_loss=7.4749`) | **`2,183.4 tok/s`** (`val_loss=7.4747`) | **`1.54x` faster** |
| **`Shale-25M` QAT (`B=2, S=256, ga=1`)** | `865.9 tok/s` (`val_loss=7.4591`) | **`2,053.2 tok/s`** (`val_loss=7.4590`) | **`2.37x` faster** (`val_ppl=1735.40`) |
| **Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`** | — | **`ALL CHECKS PASSED`** | Zero warnings |
