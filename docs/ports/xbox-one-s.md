# Porting Shale to Xbox One S (UWP Dev Mode — AMD Jaguar 6C + GCN 1.1 D3D12)

> **Target**: Retail **Xbox One S** (`Durango` / `Edmonton` SoC) in Developer Mode (`UWP` AppContainer, `5120 MB` Game Mode)  
> **Build Host**: Apple Silicon MacBook Pro (`arm64` macOS) — 100% cross-compiled, packed, and signed on macOS with **zero Windows host**  
> **Peak Observed Performance**: **`807.22 tok/s`** (`Shale-13M` `T158` `generate`, Jaguar `6T SSSE3 INT8`), **`727.65 tok/s`** (`Shale-13M` `T158` `generate`, GCN 1.1 `d3d12_burst`), **`3,119.5 tok/s`** (`Shale-13M` `T158` `16`-tok prefill), **`1,969.2 tok/s`** (`Shale-25M` `T158` `16`-tok prefill), **`158.4 tok/s`** (`SmolLM2-360M` `Q4_0` `16`-tok prefill), **`69.9 tok/s`** (`TinyLlama-1.1B` `Q4_0` `16`-tok prefill), **`573.52 tok/s`** (`Shale-2M -> Shale-25M` Async SSD `k=4`), **`341.38 tok/s`** (`SmolLM2-135M` `T158` `2-Stream Aggr`), **`144.97 tok/s @ pos=512`** (`SmolLM2-135M` `Q4_0` Split-K, `141.46 tok/s` `KV-INT8`), **`189.71 tok/s`** (`SmolLM2-360M` `T158` `2-Stream Aggr`), **`115.53–116.78 tok/s`** (`SmolLM2-360M` `Q4_0` burst, `8.04 ms` GPU), **`49.66 tok/s`** (`TinyLlama-1.1B` `Q4_0` burst, `42.3%` DDR3 BW), **`31.95 GB/s` (`46.8%` DDR3 BW)** (`Qwen2.5-1.5B` `Q4_0`), **`29.07 tok/s`** (`Llama-3.2-3B` `T158`), **`14.61–14.98 tok/s`** (`Mistral-7B` `T158`), **`545.99 GFLOP/s`** (`1024x1024` `SGEMM` on GCN 1.1 `D3D12`), **`12.31x`** (`hd=32` `S=256` FlashAttention-2 LDS), **`17,577.2 tok/s`** (`2M QAT` `11G+1C`), and **`2,562.2 tok/s` (`S=128`) / `2,411.7 tok/s` (`S=256`)** on-console `Shale-25M QAT` training.

---

## 1. Wave 0 -> Wave 23 Snapshot (`SraKmd` GCN 1.1 + Jaguar `6C`)

| Workload / Model | Wave 0 (Bring-Up) | Wave 2 | **Wave 14–23 Peak** | Total Speedup |
|---|---:|---:|---:|---:|
| **`train-check` `1024x1024` `SGEMM`** | `292.62 GFLOP/s` | `352.40–372.90 GFLOP/s` | **`545.99 GFLOP/s`** (`3.93 ms`) | `1.87x` |
| **`Shale-13M` (`T158`) `bench` / `generate` / `prefill`** | `160.99` / `170.93` / `—` | **`597.13`** / **`727.65`** / `507.4` | **`597.13`** / **`727.65`** / **`3,119.5 tok/s`** | **`3.71x` / `4.26x` / `6.15x`** |
| **`SmolLM2-135M` (`T158` / `Q4_0`) `bench-shapes`** | `21.33` / `55.12` | `201.14` / `157.89` | **`341.38`** (`2-Stream`) / **`237.29 tok/s`** (`2-Stream`) | **`16.00x` / `4.31x`** |
| **`SmolLM2-135M` (`Q4_0`) Long-Ctx `@ pos=512`** | `16.18 tok/s` | `—` | **`144.97 tok/s`** (`FP16`) / **`141.46 tok/s`** (`INT8`) | **`8.96x`** |
| **`SmolLM2-360M` (`T158` / `Q4_0`) `bench-shapes`** | `9.21` / `25.90` | `132.49` / `76.86` | **`189.71`** (`2-Stream`) / **`115.53–116.78 tok/s`** (`Burst`) | **`20.60x` / `4.51x`** |
| **`Qwen2.5-0.5B` (`T158` / `Q4_0`) `bench-shapes`** | `6.03` / `19.54` | `115.19` / `66.68` | **`152.83`** (`2-Stream`) / **`97.46 tok/s`** (`2-Stream`) | **`25.34x` / `4.99x`** |
| **`TinyLlama-1.1B` (`T158` / `Q4_0`) `bench-shapes`** | `3.17` / `10.30` | `67.04` / `26.06` | **`86.13`** (`2-Stream`) / **`49.66 tok/s`** (`Burst`, `42.3%` BW) | **`27.17x` / `4.82x`** |
| **`Qwen2.5-1.5B` (`T158` / `Q4_0`) `bench-shapes`** | `—` | `—` | **`62.62`** (`2-Stream`) / **`36.79 tok/s`** (`31.95 GB/s`) | **`46.8% DDR3 BW`** |
| **`Llama-3.2-3B` (`T158`) GPU** | `—` | `—` | **`29.07 tok/s`** (`19.01 GB/s`, `32 MB` chunked) | **`3.32x` vs INT8** |
| **`Mistral-7B` (`T158`) `bench-shapes`** | `—` | `—` | **`14.61–14.98 tok/s`** (`21.63 GB/s`) | `31.7% DDR3 BW` |
| **`2M` / `25M` `QAT` GPU Training** | `156.6 tok/s` (`2M`) | `2,275.0 tok/s` (`2M`) | **`17,577.2`** (`2M`) / **`2,562.2`** (`25M S=128`) / **`2,411.7 tok/s`** (`25M S=256`) | **`112.2x`** (`2M`) / **`2.78x`** (`25M S=256`) |

---

## 2. Per-Wave Porting Logs

- [01 — Wave 0: UWP Bring-Up & Baselines](xbox-one-s/01-uwp-bringup-and-baselines.md)
- [02 — Wave 1: GCN 1.1 GEMV & `O(S^2)` Attention Backward](xbox-one-s/02-wave1-gcn1-gemv-and-attn-bwd.md)
- [03 — Wave 2: Fused GLU & `16-Tok` Decode Burst](xbox-one-s/03-wave2-fused-glu-and-decode-burst.md)
- [04 — Wave 3: Hybrid CPU+GPU Training & UMA `L0`](xbox-one-s/04-wave3-hybrid-cpu-gpu-training.md)
- [05 — Wave 4: Register-Resident Attention, Prefill & `1.5B–7B` Models](xbox-one-s/05-wave4-gcn1-attention-prefill-and-large-models.md)
- [06 — Wave 5: DDR3 Bandwidth, Hybrid Benchmarks, OOM Guard & Perf Telemetry](xbox-one-s/06-wave5-ddr3-bandwidth-hybrid-bench-and-perf-telemetry.md)
- [07 — Wave 6: `128x128` (`8x8`) SGEMM, `64`-Lane `hd=64` Attention, D3D11 UI + Core 0 Isolation, & `Shale-13M` QAT](xbox-one-s/07-wave6-8x8-sgemm-hd64-attn-and-13m-training.md)
- [08 — Wave 7: `Shale-25M` On-Console QAT, Zero-Sync `dw_beta` Training, `float4` 5-Barrier `Q4_0`, & CI Polish](xbox-one-s/08-wave7-25m-qat-zero-sync-train-and-5barrier-q4.md)
- [09 — Wave 8: DDR3 BW (`46.7%`), GCN 1.1 `KV-INT8`, & `pull-cso` Bundling](xbox-one-s/09-wave8-ddr3-bw-kv-int8-and-cso-pull.md)
- [10 — Wave 9: `55.5 FPS` `25M` QAT, `.silckpt` Resume, `ValLoss`/`PPL`, `Muon NS5`, & GPU Profiler](xbox-one-s/10-wave9-25m-60fps-ckpt-muon-and-profiler.md)
- [11 — Wave 10: Pretrained `Q4_0` Suite, Fast D3D12 `--eval`, Speculative Decoding & Snappy Web UI](xbox-one-s/11-wave10-pretrained-models-eval-and-spec-decode.md)
- [12 — Wave 11: De-Spilled `Q4_0`/`T158` GEMM, GPU `argmax` & Async SSD Speculative Decoding](xbox-one-s/12-wave11-batched-q4-gpu-argmax-and-async-ssd.md)
- [13 — Wave 12: 4-Way `float4` Attention, 100-Step `Shale-25M` QAT & Fresh `v3` Server Evals](xbox-one-s/13-wave12-4way-attn-sgemm-and-25m-training.md)
- [14 — Wave 13: Full 4-Tab Web UI Control Panel & LAN Resource Server Browser](xbox-one-s/14-wave13-full-web-control-panel.md)
- [15 — Wave 14: Batched `gemm_t158_gcn` / `gemm_q4_0_gcn` & `rmsnorm` / `ffn_act` Dispatch Fusion](xbox-one-s/15-wave14-batched-gemm-prefill-and-spec-decode.md)
- [16 — Wave 15: `float4` LDS `128x128` SGEMM (`545.99 GFLOP/s`) & 1-Wave Tiled FlashAttention-2 LDS](xbox-one-s/16-wave15-flashattn-lds-and-sgemm-tuning.md)
- [17 — Wave 16: Split-K FlashDecoding (`7.09x @ ctx=512`) & 4-Token Batched `gqa_attn_gcn`](xbox-one-s/17-wave16-splitk-flashdecoding-and-kv-int8.md)
- [18 — Wave 17: Fused `Wqkv` Dispatch, `gemv_q4_0_gcn` LDS A/B Study & Final Polish](xbox-one-s/18-wave17-ddr3-bw-wqkv-fusion-and-polish.md)
- [19 — Wave 18: Chunked `32 MB` Upload Staging, FP16 `token_emb` & `Llama-3.2-3B` GPU (`29.07 tok/s`)](xbox-one-s/19-wave18-chunked-upload-fp16-emb-and-3b-gpu.md)
- [20 — Wave 20: UI/HTTP Hangup Fix & 2D Batched `rope_kv` / `gqa_attn` Fusion (`573.52 tok/s` Async SSD)](xbox-one-s/20-wave20-2d-batched-rope-attn-and-ui-responsiveness.md)
- [21 — Wave 21: SGEMM Micro-Arch Study & `S=256` FlashAttention-2 Training (`3.61x`, `256x` Less `probs` VRAM)](xbox-one-s/21-wave21-sgemm-microarch-and-flashattn-training.md)
- [23 — Wave 23: `hd=32` FlashAttention-2 LDS (`11.11x` Speedup, `2,183.4 tok/s` `25M` QAT)](xbox-one-s/23-wave23-hd32-flashattn-training.md)
- [26 — Wave 26: Training Microarchitecture, Residual Fusion & Decode GPU Profiler (`2,271.8 tok/s` `25M` QAT)](xbox-one-s/26-wave26-training-microarch-and-residual-fusion.md)
- [27 — Wave 27: Inference Decode Deep-Dive: Wave64 `Q4_0` + Stride Rotation & Multi-Token `KV-FP16` Attention (`47.75 tok/s` `TinyLlama-1.1B`, `654.30 tok/s` `Shale-25M`)](xbox-one-s/27-wave27-q4-wave64-stride-rotation-and-fp16-attn.md)
- [28 — Wave 28: Inference Decode Polish (`111.62 tok/s` `SmolLM2-360M`, `48.51 tok/s` `TinyLlama-1.1B` @ `41.4%` DDR3 BW, `Split-K` `KV-FP16`)](xbox-one-s/28-wave28-q4-polish-and-splitk-fp16-attn.md)
- [29 — Wave 29: Training SGEMM `128x64` (`BK=16`), Mode-Aware Tile Routing & Backward Interleaving (`2,532.9 tok/s` `25M` QAT)](xbox-one-s/29-wave29-sgemm-128x64-and-bwd-interleaving.md)
- [30 — Wave 30: Speculative Decoding & Batched Prefill (`Q4_0` GLU + `ctx<=512` 2D Attention)](xbox-one-s/30-wave30-spec-decode-and-batched-prefill.md)
- [31 — Wave 31: Training Push (`64x64` Stride `66`, `float4` `STE`, `256T` `AdamW`, Submit Coalescing & `62`-CSO Pull)](xbox-one-s/31-wave31-64x64-stride66-ste-adamw-and-submit-coalescing.md)
- [32 — Wave 32: `hd=128` + `KV-INT8` Multi-Token Attention & Full `bench-shapes` Sweep](xbox-one-s/32-wave32-hd128-kv-int8-attn-and-bench-shapes.md)
- [33 — Wave 33: `16`-Token Batched Prefill (`chunk=16`) for `Q4_0` Models](xbox-one-s/33-wave33-16tok-q4-batched-prefill.md)
- [34 — Wave 34: Decode FFN / `W2` Saturation (`float2` `40`-Wave `Q4_0` + Wave64 `GLU` + `3-WG/CU` `Load4` `T158`)](xbox-one-s/34-wave34-q4-w64-glu-and-t158-3wg-decode.md)
- [35 — Wave 35: `16`-Token Batched Prefill (`chunk=16`) & Fused GLU for `T158` Models (`1,969.2` & `3,119.5 tok/s`)](xbox-one-s/35-wave35-16tok-t158-batched-prefill.md)

---

## 3. Quick-Start Build, Deploy & Zero-Reupload LAN Control

- **In-place upgrades**: [`build_xbox.sh`](../../scripts/xbox_uwp/build_xbox.sh) auto-increments `build/xbox/version_rev.txt` (`1.0.0.<REV>`) and [`xbox_deploy.py`](../../scripts/xbox_uwp/xbox_deploy.py) stops the running instance without uninstalling, preserving all `LocalState` models/corpora.
- **Hot-reload HLSL**: Uploading `gcn1_infer.hlsl` or `gcn1_train.hlsl` to `LocalState` overrides the packaged shaders immediately on the next run.
- **Direct LAN fetch & view switching**: `POST http://192.168.4.39:8080/fetch` streams `.sil`/`.silbpe`/`.txt` directly from a LAN HTTP server; `POST /view` (or `launch --view logs`) jumps straight to any TV UI tab (`dashboard`, `performance`, `perf-cpu`, `perf-membw`, `perf-gpu`, `perf-net`, `chat`, `train`, `logs`, `io`).

```bash
# 1. Build & sign MSIX on macOS (or Windows CI: pwsh -File scripts/xbox_uwp/build_xbox.ps1 via .github/workflows/ci.yml xbox-uwp job)
./scripts/xbox_uwp/build_xbox.sh

# 2. One-time: trust build/xbox/shale_xbox_dev.cer & enable Game Mode (needs 1 reboot)
python3 scripts/xbox_uwp/xbox_deploy.py force-game-mode --ip 192.168.4.39

# 3. Deploy (in-place, preserves LocalState) & launch directly into Logs view
python3 scripts/xbox_uwp/xbox_deploy.py deploy --ip 192.168.4.39
python3 scripts/xbox_uwp/xbox_deploy.py launch --ip 192.168.4.39

# 4. Run checks & upload models in parallel
python3 scripts/xbox_uwp/xbox_deploy.py self-test --ip 192.168.4.39 --follow
python3 scripts/xbox_uwp/xbox_deploy.py bench-shapes --ip 192.168.4.39 --follow
python3 scripts/xbox_uwp/xbox_deploy.py upload --ip 192.168.4.39 --workers 4 path/to/*.sil path/to/*.silbpe
```
