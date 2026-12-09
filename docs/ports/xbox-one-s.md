# Porting Shale to Xbox One S (UWP Dev Mode — AMD Jaguar 6C + GCN 1.1 D3D12)

> **Target**: Retail **Xbox One S** (`Durango` / `Edmonton` SoC) in Developer Mode (`UWP` AppContainer, `5120 MB` Game Mode)  
> **Build Host**: Apple Silicon MacBook Pro (`arm64` macOS) — 100% cross-compiled, packed, and signed on macOS with **zero Windows host**  
> **Peak Observed Performance**: **`807.22 tok/s`** (`Shale-13M` `T158` `generate`, Jaguar `6T SSSE3 INT8`), **`727.65 tok/s`** (`Shale-13M` `T158` `generate`, GCN 1.1 `d3d12_burst`), **`138.1 tok/s` prefill / `131.62 tok/s` decode** (`SmolLM2-135M` `Q4_0`), **`14.17 tok/s`** (`Mistral-7B` `T158`), **`352.40–372.90 GFLOP/s`** (`512x512` `SGEMM` on GCN 1.1 `D3D12`), and **`17,577.2 tok/s`** (`Hybrid 11G+1C` `ga=12`) / **`16,653.4 tok/s`** (`GPU-only`) on-console `2M QAT` training (`3,378.8 tok/s` `13M QAT`).

---

## 1. Wave 0 -> Wave 2 Snapshot (`SraKmd` GCN 1.1 + Jaguar `6C`)

| Workload / Model | Wave 0 (Bring-Up) | Wave 1 | **Wave 2 Peak** | Total Speedup |
|---|---:|---:|---:|---:|
| **`train-check` `512x512` `SGEMM`** | `292.62 GFLOP/s` | `327.56 GFLOP/s` | **`352.40–372.90 GFLOP/s`** (`0.72–0.76 ms`) | `1.20x–1.27x` |
| **`Shale-13M` (`T158`) `bench` / `generate`** | `160.99` / `170.93` | `493.60` / `170.93` | **`597.13`** (`16-tok`) / **`727.65 tok/s`** (`Burst`) | **`3.71x` / `4.26x`** |
| **`Stress-110M` (`T158` / `Q4_0`) `bench`** | `43.35` / `114.65` | `362.33` / `304.60` | **`413.17`** / **`346.54 tok/s`** (`16-tok Burst`) | **`9.53x` / `3.02x`** |
| **`SmolLM2-135M` (`T158` / `Q4_0`) `bench-shapes`** | `21.33` / `55.12` | `186.99` / `145.40` | **`201.14`** / **`157.89 tok/s`** (`16-tok Burst`) | **`9.43x` / `2.86x`** |
| **`SmolLM2-135M` (`Q4_0`) `generate` (`64` tok)** | `46.68 tok/s` | `106.12 tok/s` | **`115.28 tok/s`** (`0.555s`) | **`2.47x`** |
| **`SmolLM2-360M` (`T158` / `Q4_0`) `bench-shapes`** | `9.21` / `25.90` | `127.72` / `73.45` | **`132.49`** / **`76.86 tok/s`** (`16-tok Burst`) | **`14.39x` / `2.97x`** |
| **`Qwen2.5-0.5B` (`T158` / `Q4_0`) `bench-shapes`** | `6.03` / `19.54` | `109.34` / `63.01` | **`115.19`** / **`66.68 tok/s`** (`18.54 GB/s`) | **`19.10x` / `3.41x`** |
| **`TinyLlama-1.1B` (`T158` / `Q4_0`) `bench-shapes`** | `3.17` / `10.30` | `66.98` / `26.40` | **`67.04`** / **`26.06 tok/s`** | **`21.15x` / `2.53x`** |
| **`2M` `QAT` GPU Training (`B=4, S=128`)** | `156.6 tok/s` | **`2,281.0 tok/s`** | `2,275.0 tok/s` (exact loss parity) | **`14.57x`** |

---

## 2. Chronological Per-Wave Porting & Optimization Logs

- [01 — Wave 0: UWP Bring-Up, macOS Cross-Compile Pipeline & Baselines](xbox-one-s/01-uwp-bringup-and-baselines.md) — Hardware profile, `xwin` + `clang-cl -march=btver2` + `makemsix` pipeline, 9 AppContainer/UWP/`Q4_0`/Async Compute fixes, and verified baselines.
- [02 — Wave 1: GCN 1.1 `T2+T3` GEMV, `O(S^2)` `attn_bwd_dkv`, Zero-Reupload Workflow & Zero-Warning CI](xbox-one-s/02-wave1-gcn1-gemv-and-attn-bwd.md) — `64-row/TG` `T2+T3` LUT, `8 KB` LDS `Q4_0`, `UavBarrierBatch`, `O(S^2)` attention backward (**`14.57x`** training), in-place MSIX + HLSL hot-reload + `POST /fetch`, and `fxc /WX` CI.
- [03 — Wave 2: Fused GLU Kernels, `16-Tok` GPU Decode Burst, Multi-Core Setup & `--view` Launch Parameter](xbox-one-s/03-wave2-fused-glu-and-decode-burst.md) — Fused `W1+W3+Act` GLU, `16-tok` `d3d12_decode_burst` (**`727.65 tok/s`** `13M`, **`115.28 tok/s`** `135M`), `Load4`/`Store4` SGEMM (**`352.40–372.90 GFLOP/s`**), parallel CPU init + telemetry, and `--view` / `shale://` / `POST /view` UI routing.
- [04 — Wave 3: Hybrid GCN 1.1 + Jaguar 6C Training, UMA `L0` Shared Buffers, Parallel DXBC Cache & Instant Chat](xbox-one-s/04-wave3-hybrid-cpu-gpu-training.md) — Merged `origin/main`, optimized `4G+2C` GPU+CPU training (`3,405.6 tok/s`, `+46.3%` over GPU-only, bit-exact `8.3048 -> 6.6430` parity), `UMA=1:CC` zero-copy buffers, parallel 6-thread `D3DCompile` + DXBC cache, `0.52s` warm Chat (`130.45 tok/s`), `.silbpe` vocab guard, and `BackRequested` B-button fix.
- [05 — Wave 4: GCN 1.1 Register-Resident Attention (`7.15x` Training), Batched Prefill, `1.5B–7B` Models, Live Log Streaming & Parallel File I/O](xbox-one-s/05-wave4-gcn1-attention-prefill-and-large-models.md) — Register-resident `hd=32` attention (**`16,653.4 tok/s`** `2M QAT` GPU / **`17,577.2 tok/s`** `11G+1C` `ga=12`, **`3,378.8 tok/s`** `13M QAT`), `ci=0` auto-rebalance guard, `8`-tok batched prefill + `hd<=256` attention (`Mistral-7B T158` `14.17 tok/s`, real `321M–1.1B` models), live LAN log streaming (`GET /logs?since=`), `Tab 6 File I/O` with 4-slot concurrent progress bars + multithreaded HTTP uploads, cross-tab toasts, and training tokenizer auto-match/validation.

---

## 3. Quick-Start Build, Deploy & Zero-Reupload LAN Control

- **In-place upgrades**: [`build_xbox.sh`](../../scripts/xbox_uwp/build_xbox.sh) auto-increments `build/xbox/version_rev.txt` (`1.0.0.<REV>`) and [`xbox_deploy.py`](../../scripts/xbox_uwp/xbox_deploy.py) stops the running instance without uninstalling, preserving all `LocalState` models/corpora.
- **Hot-reload HLSL**: Uploading `gcn1_infer.hlsl` or `gcn1_train.hlsl` to `LocalState` overrides the packaged shaders immediately on the next run.
- **Direct LAN fetch & view switching**: `POST http://192.168.4.39:8080/fetch` streams `.sil`/`.silbpe`/`.txt` directly from a LAN HTTP server; `POST /view` (or `launch --view logs`) jumps straight to any TV UI tab (`dashboard`, `performance`, `perf-cpu`, `perf-gpu`, `chat`, `train`, `logs`, `io`).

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
