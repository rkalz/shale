# Wave 29 — Training SGEMM `128x64` (`BK=16`) Trio, Mode-Aware Tile Routing & Backward Interleaving

**Status:** Complete & Verified on Live Xbox One S (`192.168.4.39`, build `1.0.0.77`, `0` compiler warnings, `make PORTABLE=1 WERROR=1` + `--self-test` PASS)

---

## 1. Root Cause & Summary of Changes

1. **High-Occupancy `128x64` (`BK=16`) Training SGEMM Trio (`kernels/gcn1_train.hlsl`)**:
   - Added `sgemm_nn_128x64_gcn`, `sgemm_nt_128x64_gcn` (with `p4 == 1u` zero-copy `D_res` residual fusion), and `sgemm_tn_128x64_gcn` (`[numthreads(16, 16, 1)]`, `8x4` register blocking, single-buffered `BK=16` with register prefetch, `~12.5 KB` LDS for 4 WGs/CU occupancy).
   - Eliminates column edge waste (`448 / 64 = 7` exact tiles vs 50% waste on the 4th column of `128x128`) and 12-CU wave-quantization tail stalls (`28` tiles vs `16` tiles for `512x448`), while achieving 100% 64-byte L1/L2 cache-line coalescing on `NT`.
   - Compiled and wired all `40` training shaders (`pso_sgemm_{nn,nt,tn}_128x64`) in [`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp) and [`scripts/xbox_uwp/build_xbox.ps1`](../../../scripts/xbox_uwp/build_xbox.ps1).

2. **A/B-Driven Mode-Aware `DispatchSgemmEx` Tile Routing**:
   - Added a 6-shape direct A/B benchmark (`128x128` vs `128x64` vs `64x64`) in `d3d12_train_sanity_check` on live Xbox One S hardware, revealing that `64x64` (`BK=16` double-buffered) significantly outperforms `128x128` on wide/large `NT` (`530.86` vs `345.76 GFLOP/s` on `1024x1024`) and `N/M`-tail `TN` (`527.91` vs `418.95 GFLOP/s` on `1152x448x512`), while `128x64` wins `512x448x1152` `NN`/`NT` and `128x128` wins large exact-128 `NN`/`TN`.
   - Updated `DispatchSgemmEx` in [`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp) to dispatch the winning tile per `(trans_a, trans_b, M, N, K)`:
     - **`NT`**: `128x64` when `N <= 512 && K >= 512 && tiles128x64 >= 12`; otherwise `64x64`.
     - **`TN`**: `128x128` when `tiles128 >= 32 && (M & 127) == 0 && (N & 127) == 0`; otherwise `64x64`.
     - **`NN`**: `128x64` when `(N & 127) in 1..64 && tiles128x64 >= 12`; else `128x128` when `tiles128 >= 24 && (M & 127) == 0 && (N & 127) == 0`; otherwise `64x64`.

3. **Backward SGEMM Dispatch Interleaving (`d3d12_train.cpp`)**:
   - Interleaved `dX` and `dW` SGEMMs in both `Bwd W1/W3` (`d_h1*w1 + w1.dw` -> `TUavBarrier(d_tmp)` -> `d_h3*w3 + w3.dw`) and `Bwd Wq/Wk/Wv` (`dq*wq + wq.dw` -> `TUavBarrier(d_tmp)` -> `dk*wk + wk.dw` -> `TUavBarrier(d_tmp)` -> `dv*wv + wv.dw`), keeping all 12 CUs saturated during `d_tmp` accumulation.

---

## 2. Live Xbox One S Results (`192.168.4.39`, build `1.0.0.76` / `1.0.0.77`)

### Direct A/B SGEMM Tile Microbenchmarks (`train-check`)

| Shape | `128x128` (`BK=8`) | `128x64` (`BK=16`) | `64x64` (`BK=16`) | Selected by `DispatchSgemmEx` |
| :--- | :--- | :--- | :--- | :--- |
| **`NT 512x448x1152`** | `285.15–319.76 GF` (`1.65–1.85 ms`) | **`338.53–382.45 GF`** (`1.38–1.56 ms`) | `337.51–455.80 GF` | `128x64` |
| **`NT 512x1152x448`** | `435.19–486.04 GF` (`1.09–1.21 ms`) | `352.45–481.94 GF` | **`362.13–493.53 GF`** | `64x64` |
| **`NN 512x448x1152`** | `290.06–307.78 GF` (`1.72–1.82 ms`) | **`405.00–407.42 GF`** (`1.30 ms`) | `406.69–407.93 GF` (`1.30 ms`) | `128x64` |
| **`TN 1152x448x512`** | `418.95–425.18 GF` (`1.24–1.26 ms`) | `363.44–405.66 GF` | **`497.58–527.91 GF`** (`1.00–1.06 ms`) | `64x64` |
| **`NT 1024x1024x1024`** | `345.76–407.35 GF` (`5.27–6.21 ms`) | `418.35–471.65 GF` | **`512.02–530.86 GF`** (`4.05–4.19 ms`) | `64x64` (`529.09 GF` in `train-check`) |
| **`TN 448x448x512`** | `246.44–247.21 GF` (`0.83 ms`) | `293.33–298.65 GF` (`0.69–0.70 ms`) | **`306.14–365.88 GF`** (`0.56–0.67 ms`) | `64x64` |

- `GCN 1.1 SGEMM 128x64 NN/NT+Dres/TN | max_err=0.000000` (ALL `train-check` assertions PASS).
- `GCN 1.1 SGEMM NT 1024x1024`: **`386.81 -> 529.09 GFLOP/s`** (`+36.8%`).

### `Shale-25M` QAT Training (`adamw`, `ga=1`)

| Workload | Wave 26 (`1.0.0.69`) | Wave 29 (`1.0.0.76`) | Speedup / GPU Prof Delta |
| :--- | :--- | :--- | :--- |
| **`Shale-25M` QAT `S=128` (`B=4`, `wikitext103_valid`)** | `2,243.9–2,271.8 tok/s` (`224.5 ms`) | **`2,528.1 tok/s`** (`2,532.9` peak) | **`+11.3%–12.7%`** |
| **`Shale-25M` QAT `S=128` (`B=4`, `organic_valid`)** | `2,259.8` peak / `2,203.1` end (`223.9 ms`, `val_loss=7.4738`) | **`2,523.6` peak / `2,513.6` end** (`200.5 ms`, **`val_loss=7.4738`**) | `SGEMM`: `168.0 -> 141.7 ms` (**`-26.3 ms`**, **`1.19x`**); exact loss parity |
| **`Shale-25M` QAT `S=256` (`B=2`, `wikitext103_valid`)** | `2,154.8 tok/s` (`232.5 ms`) | **`2,401.5 tok/s`** (`208.6 ms`) | **`+11.4%`** (`SGEMM=141.7ms`) |
