# Xbox One S Wave 3: Hybrid GCN 1.1 + Jaguar 6C Training, UMA `L0` Shared Buffers, Parallel DXBC Cache & Instant Chat

> **Wave 3** merges `origin/main` (`f1e2265`, asymmetric dual-accelerator training + `--eval-useful` + `WaitForSingleObject(INFINITE)`) and brings **simultaneous GCN 1.1 GPU + 5-Thread AMD Jaguar AVX1 CPU data-parallel training** (`4G + 2C` EMA auto-rebalanced, bit-exact `8.3048 -> 6.6430` loss parity, **`3,405.6 tok/s`** peak / **`+46.5%`** over GPU-only on `2M QAT ga=6`, **`+32.8%`** on `ga=8`, and **`+18.5%`** on `13M QAT ga=6`), **UMA `L0` zero-copy shared training buffers** (`UMA=1:CC`), **parallel 6-thread `D3DCompile` + FNV-1a DXBC bytecode cache**, **instant `ChatCache` (`130.45 tok/s` in `0.52s` wall, `611.86 tok/s` `13M`)**, **strict `.silbpe` vocab validation**, **`SystemNavigationManager::BackRequested`** (`B`-button fix), and `19/19` on-console `--self-test`.

---

## 1. Engineering Changes Implemented

### 1.1 Hybrid GCN 1.1 GPU + Jaguar AVX1 CPU Training ([`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp))
- **Multi-Microbatch `grad_accum` + Asymmetric Split**: Reuses `SilTrainOpts::{grad_accum, dual_gpu, hd4000_ga}` so the GCN 1.1 GPU runs `[0 .. ga_gpu - 1]` on the Async Compute Queue while a 5-thread AVX1 (`__m256`) `CpuTrainCtx` simultaneously computes `[ga_gpu .. grad_accum - 1]` on the pre-step FP32 weights, leaving 1 full Jaguar core free for GPU submission (`THREAD_PRIORITY_NORMAL`) and the `ABOVE_NORMAL` UI presenter.
- **Event-Driven Persistent Thread Pool & Zero-Copy UMA `dw` Sync**: Uses persistent `coord_th` + `workers[1..4]` woken by Win32 events (`0%` CPU idle spin between steps), points all `38` CPU `.dw` tensors directly into UMA `L0` `d_cpu_dw_all.cpu_ptr` (`256 B`-aligned `ParamOffs`, eliminating `pack_dw` + staging upload), merges via `vec_add_gcn` + `DispatchAdamW` + batched `CopyBufferRegion` into persistently mapped `stage_rb` in **one `SyncSubmit`**, and copies updated weights in parallel (`merge=3ms`, `rb=2ms` vs `~1,100ms` unoptimized tail stall).
- **Register/L2-Blocked AVX1 SGEMM, Fast AVX1 `expf` & `O(S^2*hd)` Attention Fix**:
  - `NT` (`NB=64` L2-blocked, `4x2` register-blocked, `4x` fewer DDR3 reads of `B`); `NN` (`4x16` register-blocked across `K`, zero `C` reloads); `TN` (`KB=256` `apack` eliminating `16 KB` power-of-2 L1D stride misses + `4x16`).
  - Parallel AVX1 `cross_entropy_fwd_bwd` using Cody-Waite `fast_exp256_avx1` (`3–5 ms` vs `~350 ms` scalar `1T`).
  - Fixed `O(S^2 * hd^2)` `dp` recomputation in `cpu_attn_dq_worker` (`32x` reduction) and vectorized `attn_{fwd,dq,dkv}` + parallelized `rmsnorm_{fwd,bwd}`, `rope`, `relu2_glu_{fwd,bwd}`, and `embed_fwd`.
- **EMA Auto-Rebalancer**: Measures per-microbatch `ema_gpu_mb` (`~221 ms/mb` on `2M`) vs `ema_cpu_mb` (`~450 ms/mb` on `2M`, down from `~1,250 ms/mb`) and converges by step 2 on **`4G + 2C`** (`ga=6`), **`6G + 2C`** (`ga=8`), and **`5G + 1C`** (`13M ga=6`).
- **UI & HTTP Controls ([`xbox_runner.{h,c}`](../../../src/ui/xbox_uwp/xbox_runner.c), [`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c), [`xbox_ui.c`](../../../src/ui/xbox_uwp/xbox_ui.c))**: Added `Hybrid: < GPU Only | GPU+CPU (6C) ga=6 >` on Tab 4 and `grad_accum` / `dual` / `cpu_ga` parameters on `POST /run {"cmd":"train", ...}`.

### 1.2 UMA `L0` Zero-Copy Shared Buffers ([`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp))
- Queries `D3D12_FEATURE_ARCHITECTURE` (`UMA=1:CC` confirmed on `SraKmd`) and allocates CPU↔GPU shared buffers (`d_toks`, `d_tgts`, `d_adam`, `losses`, `d_cpu_dw_all`) on persistently mapped `D3D12_HEAP_TYPE_CUSTOM` (`D3D12_CPU_PAGE_PROPERTY_WRITE_BACK`, `D3D12_MEMORY_POOL_L0`), eliminating staging copies and extra fence waits while keeping hot GPU-only compute buffers (`la[]`, `logits`, `p.wq`, `p.dw`) on `D3D12_HEAP_TYPE_DEFAULT`.

### 1.3 Parallel 6-Thread `D3DCompile` + DXBC Bytecode Cache ([`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp))
- Added `sil_d3d12_compile_batch`, hashing loaded HLSL source text with FNV-1a 64-bit (auto-invalidating on `LocalState` HLSL hot-reloads) and compiling all cache misses across up to `6` Jaguar cores in parallel.

### 1.4 Instant `ChatCache`, Tokenizer Validation, `rep_pen=1.15` & UI/OS Fixes
- **`ChatCache` & Double-Init Fix ([`xbox_runner.c`](../../../src/ui/xbox_uwp/xbox_runner.c))**: Removed duplicate `sil_engine_create_ex(m, "d3d12", ...)` creation before `d3d12_state_create_kv` and cached the active Chat `(model, bpe, engine)` across prompts (`load=0.000s` on warm prompts; cleared automatically before benchmarks/training).
- **Strict `.silbpe` Validation & `rep_pen=1.15f`**: Auto-matches `.silbpe` by `vocab_size` on rescan/model switch, flags mismatches in red on Tab 3 (`BPE(V=...)`), hard-blocks mismatched `generate` calls (`rc=1`), and applies `1.15f` repetition penalty over the last 64 tokens.
- **`BackRequested`, Writable CWD & UI Fixes ([`xbox_main.cpp`](../../../src/ui/xbox_uwp/xbox_main.cpp), [`xbox_ui.c`](../../../src/ui/xbox_uwp/xbox_ui.c))**: Handled `SystemNavigationManager::BackRequested` so `B` stays in-app; set cwd to `LocalState` in `xbox_runner_init` (fixing `--self-test` file writes); reset per-job & training counters on job start; fixed Tab 4 loss chart `head` offset, Tab 5 D-Pad log scrolling, and footer status clamping.

---

## 2. Verification Gate (`192.168.4.39` Live Xbox One S)

- **`--self-test` (`1.0.0.6`)**: **`ALL CHECKS PASSED`** (**`19/19`** in `0.53s`).
- **Tokenizer Validation Guard**: Mismatched `shale_13m_organic_sft_best_t158.sil` + `smollm2_135m.silbpe` rejected cleanly in `0.53s` (`rc=1`, `[ERROR] Tokenizer vocab mismatch: bpe=49152 vs model=4096`).
- **Instant Clean Chat**:
  - `SmolLM2-135M [Q4_0]` (`d3d12`, `rep_pen=1.15`): Cold `131.62 tok/s` (`load=7.108s`, `wall=7.43s`) -> Warm **`130.45 tok/s` (`load=0.000s`, `wall=0.52s`)** — **`67x`** faster wall-clock turnaround vs Wave 2 (`37.5s`).
  - `Shale-13M [T158]` (`d3d12`, cached DXBC): **`611.86 tok/s`** (`load=0.643s`, `wall=1.06s` vs `33.9s` in Wave 2).
- **Counter Reset**: Post-training `--self-test` cleanly cleared `train_step=0, train_loss=0.0`.

---

## 3. Controlled A/B Live Hybrid Training (`organic_valid.txt`, `B=4, S=128`, `1.0.0.7`)

### 3.1 `2M QAT` (`ga=6`, `20` Steps)
| Step | GPU-Only Loss | **Hybrid `4G+2C` Loss** | GPU-Only `tok/s` | **Hybrid `tok/s`** (`split`, `gpu` / `cpu` / `merge` / `rb`) |
|---:|---:|---:|---:|---|
| **1** | `8.3048` | **`8.3048`** | `2,327.3` | **`2,743.3`** (`5G+1C`, `1115` / `473` / `3` / `2 ms`) |
| **5** | `7.5972` | **`7.5972`** | `2,329.8` | **`3,183.7`** (`4G+2C`, `885` / `960` / `4` / `2 ms`) |
| **10** | `7.0172` | **`7.0172`** | `2,325.6` | **`3,383.6`** (`4G+2C`, `886` / `903` / `3` / `2 ms`) |
| **15** | `6.8707` | **`6.8707`** | `2,327.7` | **`3,405.6`** (`4G+2C`, `885` / `897` / `3` / `2 ms`, **`+46.3%`**) |
| **20** | `6.6430` | **`6.6430`** | `2,322.7` | **`3,317.8`** (`4G+2C`, `887` / `923` / `3` / `0 ms`, **`+42.8%`**) |

### 3.2 Scaling Check (`2M QAT ga=8` & `13M QAT ga=6`)
| Config | GPU-Only `tok/s` | **Hybrid `tok/s`** | Speedup | Loss Parity (Final Step) |
|---|---:|---:|---:|---|
| **`2M QAT` (`ga=6`, `20` steps)** | `2,322.7–2,329.8` | **`3,183.7–3,405.6`** (`4G+2C`) | **`+46.3%`** | `6.6430` vs **`6.6430`** (exact) |
| **`2M QAT` (`ga=8`, `20` steps)** | `2,325.7–2,329.7` | **`3,079.0–3,092.3`** (`6G+2C`) | **`+32.8%`** | `6.6456` vs **`6.6456`** (exact) |
| **`13M QAT` (`ga=6`, `10` steps)** | `670.1–672.3` | **`787.1–793.9`** (`5G+1C`) | **`+18.5%`** | `7.2745` vs **`7.2745`** (exact) |

```mermaid
xychart-beta
    title "Xbox One S 2M QAT Training (ga=6): GPU-Only vs Optimized Hybrid (tok/s)"
    x-axis ["Step 1", "Step 5", "Step 10", "Step 15", "Step 20"]
    y-axis "Tokens / Sec" 0 --> 3600
    bar [2327, 2330, 2326, 2328, 2323]
    bar [2743, 3184, 3384, 3406, 3318]
```
*Paired bars show `2M QAT` (`B=4, S=128, ga=6`) throughput for GPU-Only (`2,323–2,330 tok/s`) vs Optimized Hybrid (`2,743–3,406 tok/s`, converging to `4G+2C` by step 2 with zero late-step stall and bit-exact loss parity).*
