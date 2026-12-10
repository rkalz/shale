# Wave 6: `128x128` (`8x8`) SGEMM, `64`-Lane `hd=64` Attention, D3D11 UI + Core 0 Isolation, Pre-Compiled DXBC Cache & `Shale-13M` QAT Training

> **Date**: December 9, 2026  
> **Device**: Xbox One S (`SraKmd` GCN 1.1 `12 CUs`, Jaguar `6C` Game Mode, `5120 MB`, `68.3 GB/s` DDR3)  
> **Build Version**: `1.0.0.25` – `1.0.0.28` (cross-compiled from macOS ARM64 with `clang-cl` + `lld-link` + `makemsix`)

---

## 1. Summary of Wave 6 Changes

1. **`128x128` (`8x8` Register-Blocked, `BK=8` Double-Buffered) GCN 1.1 SGEMM (`kernels/gcn1_train.hlsl`, `src/backends/d3d12/d3d12_train.cpp`)**:
   - Added `sgemm_nn_128_gcn`, `sgemm_nt_128_gcn`, and `sgemm_tn_128_gcn` (`[numthreads(16, 16, 1)]`, `128x128` output tile per threadgroup, `8x8` register blocking per thread, double-buffered `s_A8[2][8][132]` and `s_B8[2][8][132]`).
   - Replaced inner `[unroll] for (uint kk ...)` with `[loop]` and removed the epilogue `[unroll]` to eliminate FXC SSA memory blowup (`>3 GB`), bringing `gcn1_train.hlsl` FXC compile RAM down to `~25 MB` per shader, with `#pragma warning(disable : 4714)` for `/WX`.
   - Dispatched when `tiles128 >= 24 && K >= 64 && (M & 3) == 0 && (N & 3) == 0 && (K & 7) == 0`.
2. **`64`-Lane Wavefront-Cooperative `hd=64/128` Attention (`kernels/gcn1_train.hlsl`, `src/backends/d3d12/d3d12_train.cpp`)**:
   - Added `attn_fwd_64_gcn`, `attn_bwd_dq_64_gcn`, and `attn_bwd_dkv_64_gcn` (`[numthreads(64, 1, 1)]`, ~16 VGPRs/thread) alongside the lean `hd=32` kernels, avoiding varying early `return` before `GroupMemoryBarrierWithGroupSync()` (FXC `X3663`).
3. **UI Responsiveness & Xbox Guide / Gamepad Hardening (`src/ui/xbox_uwp/xbox_main.cpp`, `src/ui/xbox_uwp/xbox_runner.c`, `src/ui/xbox_uwp/xbox_server.c`, `src/core/platform.h`, `src/backends/d3d12/d3d12_engine.cpp`, `src/backends/d3d12/d3d12_train.cpp`)**:
   - **Core 0 Exclusive UI Reservation**: Dynamically resolved `GetSystemCpuSetInformation` / `SetThreadSelectedCpuSets` (`8` logical CPU sets discovered on Xbox One S), pinning `ShaleApp::Run` exclusively to `cpu_sets[0]` (`id=256`) at `THREAD_PRIORITY_HIGHEST`, while confining runner, Jaguar compute, and `D3DCompile` workers to `cpu_sets[1..N-1]` at `THREAD_PRIORITY_BELOW_NORMAL`.
   - **D3D11 UI Presenter Isolation + `DIRECT` Queue Compute/Train**: Sharing an `ID3D12Device` / `COMPUTE` queue between `XboxPresenter` and D3D12 compute/train triggered a 5-second `SraKmd` TDR (`DXGI_ERROR_DEVICE_HUNG` `0x887A0006` -> `DXGI_ERROR_DEVICE_REMOVED` `0x887A0005`), freezing the display. Decoupling `XboxPresenter` onto an isolated `ID3D11Device` (with automatic `ReinitD3D11()` recovery on device lost) and switching both `d3d12_train.cpp` and `d3d12_engine.cpp` to `D3D12_COMMAND_LIST_TYPE_DIRECT` (with `device_removed` / `UINT64_MAX` fence guards and clean `jaguar_int8` fallback) eliminated all TDR stalls and kept the UI at **61–63 FPS** throughout FXC compilation, training, and inference.
   - **Multi-Pad WGI + Guide Focus Handling**: Added `GamepadAdded`/`GamepadRemoved` listeners, multi-controller aggregation across all connected pads, `CoreWindow::Activated` / `VisibilityChanged` state resets, and `VirtualKey::Gamepad*` (`195..214`) fallback.
   - **Telemetry**: Exported `ui_frame`, `pad_count`, `pad_events`, `win_active`, `win_visible`, and `pres_hr` in `/status`.
4. **Coupled Memory & DDR3 Bandwidth Performance UI (`src/ui/xbox_uwp/xbox_ui.c`)**:
   - Merged the standalone `Mem BW` card into `Memory (DDR3)` (5 left-pane resources: `CPU`, `Memory (DDR3)`, `GPU 0`, `Network`, `Shale Engine`), stacking `AppMemoryUsage` and `DDR3-2133 Bus Bandwidth (68.3 GB/s Peak)` in the `Memory (DDR3)` detail pane.
5. **macOS ARM64 Xbox Cross-Compile CI (`.github/workflows/ci.yml`, `scripts/github-actions-ci.yml`, `scripts/xbox_uwp/build_xbox.sh`)**:
   - Added `macos-arm64-xbox-cross` job on `macos-latest` (`make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`, Homebrew `llvm lld xwin osslsigncode`, `xwin splat`, `./scripts/xbox_uwp/build_xbox.sh`, and `shale_xbox.msix` artifact upload) plus `concurrency: cancel-in-progress: true` per branch.
6. **Pre-Compiled `.cso` Bundling & Persistent `LocalState\dxbc_cache\` (`src/backends/d3d12/d3d12_engine.cpp`, `scripts/xbox_uwp/build_xbox.ps1`, `scripts/xbox_uwp/build_xbox.sh`)**:
   - Keyed every compiled SM 5.1 DXBC shader by `<entry>_<fnv1a64_hex>.cso` so `/upload` HLSL hot-reload invalidates automatically.
   - Lookup order: RAM cache -> packaged `kernels\cso\` (`fxc.exe` pre-compiled in `build_xbox.ps1` or pass-through from `build/xbox/cso/` in `build_xbox.sh`) -> persistent `LocalState\dxbc_cache\` -> runtime `D3DCompile` (only loading `d3dcompiler_47.dll` on misses).

---

## 2. Verified On-Console Measurements (`1.0.0.25` – `1.0.0.28`)

### A. `TRAIN-CHECK` Kernel Verification (`SraKmd` `DIRECT` queue)

| Check | Result | Throughput / Latency | Max Error |
|---|---|---:|---:|
| `GCN 1.1 SGEMM 512x512` | `[PASS]` | `329.35 GFLOP/s` (`0.82 ms`) | `0.000000` |
| `GCN 1.1 SGEMM NT/TN 1024x512` | `[PASS]` | `128x128` path | `0.000000` (`NT` & `TN`) |
| `GCN 1.1 SGEMM TN 4096x160 b1` | `[PASS]` | `128x128` `beta=1` path | `0.000000` |
| `GCN 1.1 AttnFwd hd=64 64L` | `[PASS]` | `64`-lane wavefront | `0.000000` |
| `GCN 1.1 SGEMM 1024x1024` | `[PASS]` | **`532.07–541.20 GFLOP/s`** (`3.97–4.04 ms`) | `—` |

*UI frame rate during `TRAIN-CHECK`: **61–63 FPS** (`pres_hr=0x0`, 0 stalls).*

### B. On-Console QAT Training Benchmarks (`tokenizer_organic.silbpe`, `vocab=4096`, `B=4, S=128`)

| Run | Mode / Accum | Steps | Throughput | Loss (`step 1 -> final`) | Peak GPU / CPU | Min UI FPS |
|---|---|---:|---:|---:|---:|---:|
| **`Shale-2M` QAT** | GPU-only (`ga=4`) | `20` | **`15,289.6 tok/s`** | `8.3098 -> 6.5878` | `95.2%` / `15.6%` | `61 fps` |
| **`Shale-13M` QAT** | GPU-only (`ga=4`) | `30` | **`3,039.2 tok/s`** | `8.3269 -> 6.3411` | `99.8%` / `17.7%` | `54 fps` |
| **`Shale-13M` QAT Hybrid** | `7G+1C` (`ga=8`, `UMA=1:CC`) | `20` | **`1,538.6 tok/s`** | `8.3249 -> 6.6203` | `99.8%` / `92.8%` | `53 fps` |
| **`Shale-13M` QAT (100-step)** | GPU-only (`ga=4`) | `100` | **`3,056.0 tok/s`** (`69s`) | `8.3269 -> 5.2648` (`min@90`) / `5.8451` | `99.8%` / `12.5%` | `55 fps` |

### C. Exported `shale_xbox_13m_t158.sil` Verification & Generation (`1.0.0.27`, `D3D12 DIRECT` Queue)
- **`--verify` (all 8 backends `[PASS]` at `61 FPS` UI, zero stalls)**: `Jaguar AVX1 (6T 2-Cluster)`, `Portable C99 Scalar` (`max_logit_err=0.000001`), `CPU SSSE3 pshufb INT8` (`0.030687`), `CPU AVX1 KV-FP16` (`0.000086`), `CPU AVX1 KV-INT8` (`0.001249`), **`GCN 1.1 D3D12 (KV-FP32)`** (`0.000001`), **`GCN 1.1 D3D12 (KV-FP16)`** (`0.000931`), and **`Hybrid CPU+GPU (LM-Head Split)`** (`0.000931`) — all **`100% EXACT`**.
- **`--generate` (`d3d12`, `tokens=32`)**: **`425.03 tok/s`** decode (`0.075s`), **`445.1 tok/s`** prefill (`10 tok`), `rc=0`.
- **`--generate` (`jaguar_int8`, `tokens=32`)**: **`385.69 tok/s`**, `rc=0`.

### D. Pre-Compiled / Persistent Disk DXBC Cache (`1.0.0.28`, across full app relaunch)

| Shader Bundle | Cold (`D3DCompile`) | Warm Disk Cache (`dxbc_cache\`) | Speedup | Peak Process RAM |
|---|---:|---:|---:|---|
| **`gcn1_train.hlsl` (`25` shaders)** | `28,940.6 ms` | **`10.9 ms`** (`0 ram, 25 cso/disk, 0 compiled`) | **`2,655x`** | `1,105.3 MB -> 75.3 MB` |
| **`gcn1_infer.hlsl` (`16` shaders)** | `15,902.2 ms` | **`7.9 ms`** (`0 ram, 16 cso/disk, 0 compiled`) | **`2,013x`** | `180.1 MB -> 107.7 MB` |
