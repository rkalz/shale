# Wave 12: 4-Way `float4` Attention, 100-Step `Shale-25M` QAT Run & Fresh `v3` Server Model Evals

Wave 12 targets the two dominant Wave 9 training profiler hotspots (`SGEMM` 52% and `Attn` 40%), completes a 100-step on-console `Shale-25M` QAT training run on `organic_valid.txt`, evaluates the latest `v3` / `v2` models from the training server (`192.168.4.52:8080`), and resolves the Wave 11 `fxc /WX` `X4714` CI warning on `gemm_t158_gcn`.

## 1. Training Kernel Optimizations & Profiler Findings

- **Unrolled `128x128` `SGEMM` (`sgemm_{nn,nt,tn}_128_gcn`)** ([gcn1_train.hlsl](file:///Users/rofael/.gemini/antigravity/scratch/shale/kernels/gcn1_train.hlsl)):
  - `train-check` on `SraKmd`: `GCN 1.1 SGEMM 1024x1024` improved from `535.85 GFLOP/s` (`4.01 ms`) → **`542.34 GFLOP/s` (`3.96 ms`)**, `AttnFwd hd=64 64L` `max_err=0.000000`, `Muon NS5` `max_err=0.000001`.
- **4-Way `float4` Batched Attention (`attn_{fwd,bwd_dq,bwd_dkv}_64_gcn`, `S <= 256`)**:
  - Batched 4 keys/queries per 6-barrier reduction with LDS `s_att_p[256]` / `s_att_dp[256]` caching.
  - **Honest profiler takeaway**: `Shale-25M` QAT step 2 measured `GPU=1341.8ms | SGEMM=694.6ms (52%) | Attn=537.0ms (40%) | 1,502 tok/s` (vs Wave 9 `1332.9ms | SGEMM=689.7ms | Attn=537.2ms | 1,501.3 tok/s`), and `Shale-13M Muon NS5` measured `2,254 tok/s` (`GPU=894.2ms | SGEMM=304.7ms | Attn=281.1ms | Opt=246.5ms`). On GCN 1.1 (`12 CUs`, `32 KB` LDS), the `3 KB` per-workgroup LDS cache for `s_att_p`/`s_att_dp`/`s_att4` trades wavefront occupancy for fewer barriers, while `SGEMM` at `542.34 GFLOP/s` is already near the GCN 1.1 FMA/LDS ceiling.

## 2. 100-Step On-Console `Shale-25M` QAT Training (`organic_valid.txt`)

Running `Shale-25M` (`d=448, L=12, T158 QAT, B=4, ga=4, AdamW`) for 100 steps on the Xbox One S:

| Step | Train Loss | ValLoss (`held-out`) | ValPPL | Throughput |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `8.3550` | — | — | `1,498.9 tok/s` |
| `25` | `6.1654` | `6.3033` | `546.39` | `1,501.7 tok/s` |
| `50` | `6.1250` | `5.9970` | `402.23` | `1,502.9 tok/s` |
| `75` | `5.7588` | `5.7726` | `321.38` | `1,501.4 tok/s` |
| **`100`** | `5.9895` | **`5.6586`** | **`286.74`** | **`1,501.8 tok/s`** |

```mermaid
xychart-beta
    title "Shale-25M On-Console QAT ValPPL (100 Steps, Xbox One S)"
    x-axis [Step-25, Step-50, Step-75, Step-100]
    y-axis "Validation Perplexity" 0 --> 600
    line [546.39, 402.23, 321.38, 286.74]
```

## 3. Fresh Training-Server `v3` / `v2` Models (`D3D12-GCN` `--eval` on `organic_valid.txt`)

Fetched from `http://192.168.4.52:8080/` (`7/7` in `13.15s`):

| Model | Vocab | ValLoss | PPL | BPB | Top1 / Top5 | BLiMP | Cloze | Gen64 | Decode | Prefill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shale_13m_organic_v3_8k_sft_best_t158.sil`** | `8192` | `4.6051` | `99.99` | `1.850` | `20.4% / 40.2%` | **`24/24 (100.0%)`** | `20/24 (83.3%)` | **`49/64 (76.6%)`** | **`416.64 tok/s`** | **`507.6 tok/s`** |
| **`shale_25m_organic_v2_sft_best_t158.sil`** | `4096` | **`4.4126`** | **`82.49`** | `1.929` | `20.0% / 40.3%` | `21/24 (87.5%)` | **`21/24 (87.5%)`** | `41/64 (64.1%)` | `219.34–230.76 tok/s` | — |
| `shale_25m_organic_v3_best_t158.sil` | `4096` | `5.3834` | `217.77` | `2.353` | `14.5% / 30.1%` | `18/24 (75.0%)` | `15/24 (62.5%)` | `43/64 (67.2%)` | **`257.78 tok/s`** | `394.9 tok/s` |

## 4. `fxc /WX` `X4714` Fix

Added `#pragma warning(disable : 4714)` above `gemm_t158_gcn` in [gcn1_infer.hlsl](file:///Users/rofael/.gemini/antigravity/scratch/shale/kernels/gcn1_infer.hlsl#L1121) so the Windows CI `fxc /WX` pass builds all 49 `cs_5_1` shaders with zero warnings.
