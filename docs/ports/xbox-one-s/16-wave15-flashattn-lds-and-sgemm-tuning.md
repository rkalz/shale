# Wave 15: `float4` LDS `128x128` SGEMM (`545.99 GFLOP/s`) & 1-Wave Tiled FlashAttention-2 LDS

> **Target**: Retail **Xbox One S** (`192.168.4.39`, GCN 1.1 `12 CUs`, `545.99 GFLOP/s` `1024^2` `SGEMM`)  
> **MSIX**: `1.0.0.52` | **Commit**: Wave 15 (`Track 1`)

---

## 1. Engineering Changes & Hardware A/B Findings

1. **Bank-Conflict-Free `float4` LDS `SGEMM` (`kernels/gcn1_train.hlsl`)**:
   - Upgraded `sgemm_nn_128_gcn` (`s_B8_4[2][8][33]`) and `sgemm_tn_128_gcn` (`s_A8_4[2][8][33]` + `s_B8_4[2][8][33]`) to 16-byte `float4` (`ds_read_b128`) LDS reads, cutting LDS instructions 4x and eliminating 4-way bank conflicts.
   - **A/B vs `64x128` (`4x8`, 32 accumulators/thread)**: Tested `64x128` on live Xbox One S (`1.0.0.51`). Although `64x128` doubles tile count and occupancy, halving arithmetic intensity per LDS byte dropped `1024x1024` from **`545.99 GFLOP/s` (`3.93 ms`)** to `448.56 GFLOP/s` (`4.79 ms`) and slowed `Shale-25M` SGEMM from **`673.8–679.0 ms`** to `849.8 ms` (`1,342.9` vs `1,501.8 tok/s`). Kept **`128x128` `float4` LDS**.
2. **1-Wavefront Tiled FlashAttention-2 in LDS (`attn_fwd_tile64_gcn`, `attn_bwd_dq_tile64_gcn`, `attn_bwd_dkv_tile64_gcn`)**:
   - Implemented `hd == 64` FlashAttention-2 forward (`O`, `lse`), fused `D_i` + `dQ`, and `dK`/`dV` kernels in `kernels/gcn1_train.hlsl`, verified at `S=128, H=8, KV=4, hd=64` with **`fwd=0.000000`, `dq=0.000000`, `dkv=0.000000`** max error.
   - **A/B `16x16` (`256T`, `19.6 KB` LDS) vs `8x8` (`64T`, `9.2 KB` LDS) vs `attn_*_64_gcn` at `S=128`**:
     - `16x16` (`1.0.0.50`): `Attn = 561.9 ms` on `Shale-25M` (high LDS limited CU occupancy).
     - `8x8` 1-wavefront (`1.0.0.51`): `Attn = 546.9 ms` (`-15.0 ms` faster than `16x16`).
     - `attn_*_64_gcn` (`S <= 128` fits in GCN 1.1's `512 KB` L2): `Attn = 537.0–550.5 ms`.
   - Wired `attn_*_tile64_gcn` for **`S > 128`** (where `O(S^2)` `probs` overflows L2) while keeping `attn_*_64_gcn` for `S <= 128`.

---

## 2. Live Xbox One S Verification (`1.0.0.52`)

| Check / Benchmark | Result | Notes |
|---|---|---|
| **`GCN 1.1 SGEMM 1024x1024`** | **`545.99 GFLOP/s` (`3.93 ms`)** | All-time Xbox One S SGEMM record (up from `542.34`) |
| **`GCN 1.1 SGEMM 512x512`** | **`328.76 GFLOP/s` (`0.82 ms`)** | `max_err=0.000000` |
| **`GCN 1.1 FlashAttn LDS S=128`** | **`fwd=0.000000 dq=0.000000 dkv=0.000000`** | Exact FP32 parity across Fwd, dQ, dK/dV |
| **`Shale-25M` QAT (`B=4, S=128, ga=4`)** | **`1,501.8 tok/s`** | `SGEMM=673.8–679.0 ms` (vs `694.6 ms` Wave 12), `ValLoss=6.5005` |
| **`Shale-13M` QAT (`B=4, S=128, ga=4`)** | **`3,091.5 tok/s`** | `SGEMM=296.3 ms | Attn=276.7 ms` |
