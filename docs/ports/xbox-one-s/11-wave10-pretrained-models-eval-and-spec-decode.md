# Wave 10: Pretrained Models, Fast D3D12 `--eval`, Speculative Decoding & Snappy Web UI

Wave 10 completes the four-track Xbox One S roadmap by bringing **D3D12 batched verification (`1..8` tokens)**, **fast GPU-accelerated `--eval`**, **real pretrained Q4_0 model evaluation** (`SmolLM2-135M`, `SmolLM2-360M`, `Baguettotron-321M`, `TinyLlama-1.1B`), **heterogeneous CPU+GPU Speculative Decoding** (`Jaguar-INT8` and `GCN-D3D12` drafts), and a **45x faster Web UI**.

## 1. D3D12 Batched Forward & `gemm_t158_gcn` Fix

In `src/backends/d3d12/d3d12_engine.{h,cpp}`, we added:
- `d3d12_forward_batch_tokens_submit`, `d3d12_forward_batch_tokens_wait`, and `d3d12_forward_batch_tokens` (`1 <= n_tokens <= 8`), reusing the batched prefill GEMMs in `d3d12_prefill_tokens` plus final `rmsnorm`, batched `lm_head` GEMM (`plogits`), optional `softcap_logits`, and readback of `[n_tokens, vocab_size]` logits.
- **Root-cause fix uncovered by `GCN 1.1 D3D12 Batch Verify (4-tok)`**:
  - `shale_xbox_13m_q4.sil` (`Q4_0`) passed immediately (`max_logit_err=0.000176`, `argmax=4/4`), while `shale_xbox_25m_t158.sil` (`T158-TMAC`) initially had `max_logit_err=2.266469` because `DispatchGemmPrefill` dispatched `(w->rows + 127) / 128` workgroups for `gemm_t158_gcn` (which processes `64` rows per workgroup, leaving the bottom half of every T158 matrix uncomputed), and `gemm_*_gcn` lacked a `GroupMemoryBarrierWithGroupSync()` at the end of the `br` reduction loop.
  - Fixing both reduced `shale_xbox_25m_t158.sil` 4-token batch error to **`max_logit_err=0.000027` (`argmax=4/4`, `100% EXACT`)**, and `smollm2_135m_q4.sil` passed all 9 backends including 4-token batch verify (`max_logit_err=0.026412`, `argmax=4/4`).

## 2. Pretrained `Q4_0` Suite on Xbox One S (`D3D12-GCN` `--eval` & `--generate`)

Using `eval_run_suite_d3d12` (`src/eval/eval.{h,c}`) with `wikitext103_valid.txt` and `BLiMP`/`Cloze`/`Gen64`:

| Model | Quant | ValLoss | PPL (`wikitext103_valid`) | BPB | Top1 / Top5 | BLiMP | Cloze | Gen64 | Decode | Prefill |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SmolLM2-135M** | `Q4_0` | `4.2914` | `73.07` | `1.477` | `28.6% / 51.2%` | `20/24 (83.3%)` | `24/24 (100.0%)` | `59/64 (92.2%)` | **`103.99 tok/s`** | `114.0 tok/s` |
| **SmolLM2-360M** | `Q4_0` | **`3.8613`** | **`47.53`** | **`1.329`** | `35.0% / 56.2%` | **`24/24 (100.0%)`** | **`24/24 (100.0%)`** | **`60/64 (93.8%)`** | **`71.29 tok/s`** | `58.0 tok/s` |
| **Baguettotron-321M** (`80L`) | `Q4_0` | `4.7111` | `111.17` | `1.641` | `29.2% / 47.5%` | `22/24 (91.7%)` | `24/24 (100.0%)` | `59/64 (92.2%)` | `42.77 tok/s` | `48.2 tok/s` |
| **TinyLlama-1.1B** | `Q4_0` | `4.1330` | `62.36` | `1.576` | **`37.5% / 55.7%`** | `22/24 (91.7%)` | `23/24 (95.8%)` | `57/64 (89.1%)` | **`34.87 tok/s`** | `26.8 tok/s` |

```mermaid
xychart-beta
    title "Pretrained Q4_0 Decode Throughput on Xbox One S (tok/s)"
    x-axis [SmolLM2-135M, SmolLM2-360M, Baguettotron-321M, TinyLlama-1.1B]
    y-axis "Tokens per Second" 0 --> 120
    bar [103.99, 71.29, 42.77, 34.87]
```

## 3. Heterogeneous Speculative Decoding (`Jaguar-INT8` & `GCN-D3D12` Drafts)

`D3d12SpecEngine` (`src/runtime/speculative.{h,c}`) runs `k` draft steps on either **Jaguar CPU (`jaguar_forward_token`)** or **GCN 1.1 (`d3d12_forward_token`)**, then verifies `[last_tok, d_0..d_{k-1}]` in a single `d3d12_forward_batch_tokens` call on the target model with exact KV position synchronization.

| Target <- Draft | Draft Device | `k` | Accepted | Spec `tok/s` | Target `tok/s` | Speedup | Greedy Match |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shale-25M <- Shale-2M** (`T158`) | **`Jaguar-INT8` (CPU)** | `2` | `42/44 (95.5%)` | `237.15` | `222.82` | `1.06x` | **`64/64 (100% EXACT)`** |
| **Shale-25M <- Shale-2M** (`T158`) | **`Jaguar-INT8` (CPU)** | `3` | `47/50 (94.0%)` | **`248.87`** | `226.83` | **`1.10x`** | **`64/64 (100% EXACT)`** |
| **Shale-25M <- Shale-2M** (`T158`) | **`Jaguar-INT8` (CPU)** | `4` | `50/54 (92.6%)` | `238.93` | `231.00` | `1.03x` | **`64/64 (100% EXACT)`** |
| **Shale-25M <- Shale-2M** (`T158`) | `GCN-D3D12` (GPU) | `4` | `50/54 (92.6%)` | `212.28` | `240.76` | `0.88x` | **`64/64 (100% EXACT)`** |
| **SmolLM2-360M <- 135M** (`Q4_0`) | `GCN-D3D12` (GPU) | `2` | `39/50 (78.0%)` | `27.06` | `63.93` | `0.42x` | **`64/64 (100% EXACT)`** |
| **SmolLM2-360M <- 135M** (`Q4_0`) | `Jaguar-INT8` (CPU) | `2` | `39/50 (78.0%)` | `12.65` | `61.16` | `0.21x` | **`64/64 (100% EXACT)`** |

**Key architectural takeaway**: On a small `2M` draft model (`d=160, 4L`), **Jaguar CPU (`248.87 tok/s`, `1.10x`) outperforms a GCN 1.1 GPU draft (`212.28 tok/s`, `0.88x`)** because CPU cache inference has zero D3D12 command-list/fence latency, whereas on `SmolLM2-135M -> 360M` the draft-to-target ratio (`1.6x`) is too narrow and per-token attention dispatches + `49K`-vocab logit readback dominate.

## 4. Web UI Layout & HTTP Latency Fixes

In `src/ui/xbox_uwp/xbox_server.c`:
- Fixed dead vertical space in the Split Task Manager view via flex-growing `.cv-wrap` / `.cores` / `.core-cv-wrap`, a `ResizeObserver` redraw hook, and a live `#sysBox` Xbox One S Overview card below the metric cards.
- Eliminated HTTP latency stalls by enabling `TCP_NODELAY`, coalescing headers + body into a single `send_all()` burst (`send_http_ex` / `send_http_parts`), and replacing `setInterval` with `AbortController`-guarded sequential polling:
  - `GET /`: `1.938s` -> **`0.043s` (45x faster)**
  - `GET /status`: `0.926s` -> **`0.030s` (31x faster)**
  - `GET /perf`: **`0.044s`** | `GET /logs?since=...`: **`0.032s`**
