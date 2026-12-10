# Wave 21 — `128x128` SGEMM Micro-Arch Study & `S=256` FlashAttention-2 Training (`3.61x` Speedup, `256x` Less `probs` VRAM)

> **Target**: Xbox One S (`Durango` / `Edmonton`, Jaguar 6C + GCN 1.1 12 CU, `5120 MB` UWP Game Mode)  
> **Build**: `1.0.0.63` (`51` hash-matched `.cso` shaders staged)

---

## 1. `128x128` SGEMM Micro-Arch A/B Study & Diagnostic Benchmarks

To inspect every GEMM transpose orientation used in forward and backward training passes (`NN` = input grad `dX`, `NT` = forward `Y = X * W^T`, `TN` = weight grad `dW = X^T * dY`), we added `1024x1024` `NT` and `TN` benchmarks to `train-check` in [`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp) and A/B tested two micro-architectural variants in [`kernels/gcn1_train.hlsl`](../../../kernels/gcn1_train.hlsl):

| Variant | `512x512` NN | `1024x1024` NN | `1024x1024` NT | `1024x1024` TN | Outcome |
|---|---:|---:|---:|---:|---|
| **Baseline (`k0 += 8u`, `ar = tid >> 1u`)** | `315.29–328.60 GFLOP/s` | **`537.30–554.11 GFLOP/s`** | `315.85 GFLOP/s` | **`547.52 GFLOP/s`** | **Kept** |
| **Unrolled `k0 += 16u` + `ar = tid & 127u`** | `324.90 GFLOP/s` | `547.88 GFLOP/s` | `375.77 GFLOP/s` | `527.91 GFLOP/s` | Reverted (`180s` FXC compile, hurt NN/TN) |
| **`k0 += 8u` + `ar = tid & 127u`** | `322.92 GFLOP/s` | `520.82 GFLOP/s` | `362.40 GFLOP/s` | `543.87 GFLOP/s` | Reverted (4 KB global load stride hurt NN) |

Keeping `k0 += 8u` with `ar = tid >> 1u` preserves 32-byte coalesced DRAM reads and fast `cso/disk` shader loading (`34` shaders in `403.9 ms`).

---

## 2. `S=256` FlashAttention-2 `O(S)` Memory & `seq_len` Plumbing

### Changes
- **`O(S)` `probs` (LSE) Buffer Allocation** ([`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp)):
  - Computed `use_fa_all = (cfg->head_dim == 64 && S > 128 && c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64)` and allocated `la[l].probs` as `N_tok * n_heads * 4` bytes (LSE only) instead of `N_tok * n_heads * S * 4` bytes (**`256x` smaller** at `S=256`).
- **`S=256` FlashAttention-2 Benchmark & Parity** ([`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp)):
  - Added end-to-end `(Fwd + dQ + dK/dV)` comparison at `B=4, S=256, H=8, KV=4, hd=64` between `attn_*_tile64_gcn` (FlashAttention-2 LDS) and `attn_*_64_gcn` (64-lane `O(S^2)`).
- **`seq_len` Plumbing** ([`xbox_runner.h`](../../../src/ui/xbox_uwp/xbox_runner.h), [`xbox_runner.c`](../../../src/ui/xbox_uwp/xbox_runner.c), [`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c)):
  - Added optional `seq_len` (`64..256`, default `128`) to `POST /run` (`cmd="train"`), ensuring `cfg.max_seq_len >= opts.seq_len`.

---

## 3. Final Verification (`1.0.0.63`, `192.168.4.39` & Host)

| Check / Benchmark | Result | Notes |
|---|---|---|
| **Xbox `self-test`** | **`ALL CHECKS PASSED` (19/19)** | Scalar, AVX1, SSSE3 INT8, SubLN/SiLU, BPE/BPE2 |
| **Xbox `train-check` `SGEMM 512x512`** | **`328.60 GFLOP/s` (`0.82 ms`)** | `max_err=0.000000` |
| **Xbox `train-check` `SGEMM 1024x1024`** | **`537.30` (NN) / `315.85` (NT) / `547.52 GFLOP/s` (TN)** | `NT/TN 1024x512` & `TN 4096x160 b1`: `max_err=0.000000` |
| **Xbox `train-check` `FlashAttn LDS S=128`** | **`PASS`** | `fwd=0.000000 dq=0.000000 dkv=0.000000` |
| **Xbox `train-check` `FlashAttn LDS S=256` (`B=4, H=8, KV=4, hd=64`)** | **`5.56 ms` vs `20.05 ms` (`3.61x`)** | `probs`: **`8.00 MB -> 0.03 MB`** (`256x` reduction), `err=(0.000000, 0.000000, 0.000001)` |
| **Xbox `Shale-25M` QAT (`S=256, B=2`, 10 steps)** | **`865.9 tok/s`**, `val_loss=7.4591` | `val_ppl=1735.52` (`S=128, B=4`: `1413.2 tok/s`, `val_loss=7.4749`) |
| **Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`** | **`ALL CHECKS PASSED`** | Zero warnings |
