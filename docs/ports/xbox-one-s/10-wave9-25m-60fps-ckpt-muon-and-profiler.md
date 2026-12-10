# Wave 9 — 60 FPS `Shale-25M` Split-Submit, `.silckpt` Resume, `ValLoss`/`PPL`, `Muon NS5`, GPU Profiler & Side-by-Side Web Task Manager

Wave 9 brings multi-session on-console training to Xbox One S: **split-submit** microbatches keep the TV UI smooth (`55.5 FPS` on `Shale-25M` QAT), **`.silckpt`** saves/resumes full FP32 weights + AdamW state across sessions, **on-GPU held-out validation** tracks `ValLoss` and `PPL`, **GCN 1.1 `Muon (NS5)`** runs alongside AdamW, **`D3D12_QUERY_HEAP_TYPE_TIMESTAMP`** profiles exact GPU kernel timings, and the LAN Web UI upgrades to a **full-width side-by-side Task Manager + auto-scrolling Live Console**.

---

## 1. Key Changes

### 1.1 Split-Submit Training (`src/backends/d3d12/d3d12_train.cpp`)
- For models with `n_layers >= 8`, each microbatch splits into separate **Forward** and **Backward** command lists (`SyncSubmit`), and for `d_model >= 400 && n_layers >= 10` (`Shale-25M`) splits Backward at `n_layers / 2` so individual `SraKmd` submits stay short (~100 ms), raising `Shale-25M` QAT `min_ui_fps` from `27 FPS` -> **`55.5 FPS`** with zero throughput loss (`1,501.3 tok/s`).

### 1.2 `.silckpt` Save/Resume & GPU Held-Out `ValLoss`/`PPL`
- **Checkpointing (`d3d12_train.cpp`, `xbox_runner.{h,c}`, `xbox_server.c`)**: Saves/resumes binary `SLCK` v1 `.silckpt` files (`shale_xbox_{2,13,25}m.silckpt`) atomically (`tmp` + `sil_atomic_replace_file`), preserving weights, AdamW `(m, v)`, RNG state, and `best_val_loss` across sessions.
- **Held-Out Validation**: Reserves the last `10%` (capped at `65,536` tokens) of the corpus as `val_toks` and evaluates 8 evenly-spaced windows on-GPU via `eval_val()` (`EvalGpuValLoss`), publishing `train_val_loss` and `train_val_ppl` to `xbox_ui.c` Train tab, `GET /status`, and `GET /perf`.

### 1.3 GCN 1.1 `Muon (NS5)` Optimizer (`kernels/gcn1_train.hlsl`, `d3d12_train.cpp`, `build_xbox.ps1`)
- Added 6 `cs_5_1` shaders (`muon_nesterov_prep_gcn`, `muon_frob_partial_gcn`, `muon_frob_inv_gcn`, `muon_scale_buf_gcn`, `muon_axpby_gcn`, `muon_apply_gcn`) totaling **`49` validated Xbox shaders** (`18` infer + `31` train).
- Applies 5-step Newton-Schulz orthogonalization (`DispatchMuonNS5`) to all 7 linear matrices per layer (`wq, wk, wv, wo, w1, w3, w2`) while keeping AdamW on embeddings and norms. Added CPU FP64 NS5 reference check to `d3d12_train_sanity_check`.

### 1.4 D3D12 Hardware Timestamp GPU Profiler & Side-by-Side Web Task Manager
- **Timestamp Profiler (`d3d12_train.cpp`)**: `ID3D12QueryHeap` (`D3D12_QUERY_HEAP_TYPE_TIMESTAMP`, `99.75 MHz` on `SraKmd`) measures exact GPU ms for `SGEMM`, `Attn`, `STE`, `CE`, `RMSNorm`, `RoPE/GLU/Emb`, and `Opt` when `profile=1`.
- **Web Task Manager + Auto-Scrolling Logs (`xbox_server.c`)**: Added `GET /perf` JSON ring-buffer endpoint and upgraded `GET /` to a full-width two-column layout (clickable 5-card Windows Task Manager with 6 per-core Jaguar `<canvas>` graphs on the left; Controls + auto-scrolling incremental `/logs?since=<seq>` console on the right).

---

## 2. Live Xbox One S Verification & Benchmarks

### 2.1 Multi-Session `Shale-25M` QAT & `Shale-13M` Muon (`B=4, S=128, ga=4, val=65,536 tok`)
| Run | Steps | Throughput | Min UI FPS | ValLoss (Start -> End) | Val PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Shale-25M` QAT (Session 1, AdamW)** | `1 -> 20` | **`1,501.3 tok/s`** | `37.5 FPS` | `6.7885 -> 6.4981` | `887.57 -> 663.87` |
| **`Shale-25M` QAT (Session 2, Resumed)** | `21 -> 35` | **`1,501.1 tok/s`** | **`55.5 FPS`** | `6.3211 -> 6.2993` | `556.16 -> 544.19` |
| **`Shale-13M` QAT (Muon `NS5`)** | `1 -> 30` | **`2,251.7 tok/s`** | **`45.8 FPS`** | `6.6106 -> 6.3319` | `742.96 -> 562.20` |

### 2.2 Hardware Timestamp GPU Breakdown (`[D3D12-PROF]`)
| Model / Opt | Total GPU (Step) | `SGEMM` | `Attn` | `RMSNorm` | `RoPE/GLU/Emb` | `STE` | `CE` | `Opt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`25M` QAT (AdamW)** | `1,332.9 ms` | `689.7 ms (52%)` | `537.2 ms (40%)` | `52.2 ms` | `25.5 ms` | `4.7 ms` | `4.8 ms` | `18.9 ms` |
| **`13M` QAT (Muon `NS5`)** | `892.4 ms` | `307.6 ms (34%)` | `278.2 ms (31%)` | `37.2 ms` | `16.6 ms` | `2.1 ms` | `4.2 ms` | `246.4 ms` |
