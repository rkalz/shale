# Xbox One S Wave 0: UWP Dev Mode Bring-Up, Cross-Compile Pipeline & Baselines

> **Wave 0** establishes the zero-Windows macOS `arm64` cross-compilation and `makemsix` packaging pipeline for retail **Xbox One S** (`Durango` / `Edmonton`) in Developer Mode, solves `9` Xbox AppContainer / UWP / `SraKmd` bring-up blockers, wires `cpu_jaguar` + `gcn1_{infer,train}.hlsl` (`cs_5_1`) + the interactive `1280x720` Task Manager TV UI and LAN `:8080` server, and records verified baseline hardware benchmarks.

---

## 1. Hardware Profile & Architecture

| Component | Xbox One S Specification (Game Mode) | Shale Backend / Strategy |
|---|---|---|
| **CPU** | AMD Jaguar x86-64, **6 usable cores** @ `1.75 GHz` (`4` exclusive in Cluster 0 + `2` shared in Cluster 1, `2 x 2 MB` shared L2, `32 KB` L1d, `AVX1 + F16C + SSSE3 + SSE4.2 + BMI1`) | [`cpu_jaguar.{h,c}`](../../../src/backends/cpu/cpu_jaguar.c) thin wrapper over [`cpu_avx1.c`](../../../src/backends/cpu/cpu_avx1.c) (`SIL_HAVE_JAGUAR`), `64 B` L2-aligned barriers, `SSSE3 pshufb` INT8 LUT (`--fast-int8`), `F16C` FP16 KV cache |
| **GPU** | AMD GCN 1.1 (`SraKmd`, `12` CUs / `768` shaders @ `914 MHz`) | [`d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp) + [`d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp) + [`gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl) + [`gcn1_train.hlsl`](../../../kernels/gcn1_train.hlsl) (`cs_5_1` HLSL) |
| **Memory** | Unified DDR3 (`68.3 GB/s` peak, **`5120 MB`** OS limit in Game Mode vs `1024 MB` in App Mode) | Split-SoA `T158` / `Q4_0` weights, `Windows.System.MemoryManager` telemetry |
| **Display / Input** | `1280x720` `DXGI_FORMAT_B8G8R8A8_UNORM` `CoreWindow` swapchain + Xbox Gamepad + USB Keyboard + LAN HTTP `:8080` | [`xbox_main.cpp`](../../../src/ui/xbox_uwp/xbox_main.cpp), [`xbox_ui.c`](../../../src/ui/xbox_uwp/xbox_ui.c), [`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c) |

### 1.1 Zero-Windows macOS Cross-Compile & Packaging Pipeline
Implemented in [`scripts/xbox_uwp/build_xbox.sh`](../../../scripts/xbox_uwp/build_xbox.sh):
1. **Windows SDK & CRT headers/libs**: `xwin --accept-license --arch x86_64 splat --output ~/.xwin`
2. **Compiler & Linker**:
   - `clang-cl --target=x86_64-pc-windows-msvc -march=btver2 -mtune=btver2 -mavx -mf16c -msse4.2 -mssse3 -mbmi -mpopcnt -mlzcnt /O2 /MT /W3`
   - `lld-link /SUBSYSTEM:WINDOWS,6.02 /OSVERSION:6.02 /ENTRY:wWinMainCRTStartup /APPCONTAINER /NODEFAULTLIB:libucrt.lib ... WindowsApp.lib d3d11.lib dxgi.lib ws2_32.lib libcmt.lib libvcruntime.lib ucrt.lib`
3. **PE Import Audit**: `llvm-readobj --coff-imports` fails the build if any forbidden desktop or non-App-Mode DLL appears (`KERNEL32.dll`, `USER32.dll`, `GDI32.dll`, `d3d12.dll`, `D3DCOMPILER_47.dll`, `api-ms-win-core-console*`, `api-ms-win-core-namedpipe*`, etc.).
4. **Signing & Official MSIX**: Authenticode-signs `shale_xbox.exe` and `AppxMetadata/CodeIntegrity.cat` ([`gen_code_integrity_cat.py`](../../../scripts/xbox_uwp/gen_code_integrity_cat.py)) with `osslsigncode`, packs with Microsoft's official `makemsix` compiled natively for macOS `arm64`, and signs `build/xbox/shale_xbox.msix`.

### 1.2 Porting Issues & Solutions

| Issue | Root Cause | Fix |
|---|---|---|
| **`0x8007000B` package open error** | Custom Python ZIP packager did not match Xbox's strict OPC/BlockMap expectations | Built Microsoft's official `makemsix` natively on macOS `arm64` and wired it into `build_xbox.sh` |
| **`0x8004090A` on launch** | Console had zero signed-in users (`{"Users":[]}`), blocking UWP activation | Created an isolated sandbox (`WGFKJL.58`) test account via `xbox test-account batch create` and signed in |
| **`0x80070002` (`ERROR_FILE_NOT_FOUND`) on launch** | Desktop `libucrt.lib` imported `api-ms-win-core-console-l1-1-0.dll`; hard imports on `d3d12.dll`, `d3dcompiler_47.dll`, and `GetProcessTimes` (`api-ms-win-core-processthreads-l1-1-0.dll`) failed Xbox AppContainer loader resolution | Switched to `/SUBSYSTEM:WINDOWS,6.02 /OSVERSION:6.02` + OS-inbox `ucrt.lib`, removed `CreatePipe`, and dynamically resolved `d3d12.dll`, `d3dcompiler_47.dll`, and `GetProcessTimes` |
| **App Mode 1 GB cap & no D3D12** | Xbox Dev Mode defaults sideloaded UWP packages to App Mode (`mem_limit_mb: 1024`, `d3d12_hw: false`) | Enabled `DefaultUWPContentTypeToGame = true` via `PUT /ext/settings/DefaultUWPContentTypeToGame` (`xbox_deploy.py force-game-mode`) -> permanent **`5120 MB` Game Mode + `D3D12=YES`** |
| **UCRT `_dup2` crash & missing `/logs`** | Under `/SUBSYSTEM:WINDOWS`, `_fileno(stdout) == -2`, crashing `_dup2`; `freopen_s` opened `shale_stdout.log` without `FILE_SHARE_READ` | Registered `_set_invalid_parameter_handler`, opened logs via `CreateFile2(..., FILE_SHARE_READ \| FILE_SHARE_WRITE \| FILE_SHARE_DELETE, ...)`, bound via `freopen_s("NUL", ...)` + `_open_osfhandle` + `_dup2` + `_IONBF` ([`xbox_log.c`](../../../src/ui/xbox_uwp/xbox_log.c)) |
| **Relative `"kernels"` failing in UWP** | `bench.c` passes relative `"kernels"`, failing when UWP cwd is not `<install_dir>` | Added `sil_d3d12_set_default_kernel_dir("<install_dir>\\kernels")` called from `xbox_runner_init` |
| **`SmolLM2-135M Q4_0` D3D12 mismatch (`max_logit_err=70.51`)** | `UploadMatrix` uploaded 1 FP16 scale per row instead of 1 per 32-weight block, and `gemv_q4_0_gcn` indexed split-half `(j, j+16)` instead of interleaved `(2j, 2j+1)` | Fixed per-block `sbytes` in `d3d12_engine.cpp` and `gemv_q4_0_gcn` indexing/scaling in `gcn1_infer.hlsl` -> **`max_logit_err=0.000017`, `100% EXACT`** |
| **`.sil` header probe & `/status` UTF-8** | `probe_sil_header` skipped 4 extra bytes before `SilConfig`; `ttail` could slice mid-UTF-8 or raw BPE bytes broke `json.loads` | Read `SilConfig` from offset 0 (`xbox_runner.c`) and sanitize high bytes / continuation boundaries in `xbox_server.c` |
| **UI freeze at `100%` GPU load** | UI swapchain presentation and ML compute shared `D3D12_COMMAND_LIST_TYPE_DIRECT` on `SraKmd` | Moved ML inference (`d3d12_engine.cpp`) and training (`d3d12_train.cpp`) to `D3D12_COMMAND_LIST_TYPE_COMPUTE` (GCN 1.1 Async Compute, `DIRECT` fallback), set UI queue to `D3D12_COMMAND_QUEUE_PRIORITY_HIGH`, and added `Sleep(4)`/step |

---

## 2. Verification Gate & Baseline Hardware Results

- `--self-test`: **`ALL CHECKS PASSED`** (`19/19`: SIL round-trip, Scalar, Jaguar `AVX1` `FP32`/`Q4_0`/`T158`, `F16C` `KV-FP16`, `SSE4.1` `KV-INT8`, `SSSE3` `INT8`, `SubLN+QKNorm+VRes+Cap`, SiLU, BPE1, BPE2 GPT-2 & SentencePiece).
- `--train-check` (`SraKmd`): **`GCN 1.1 SGEMM 512x512 | 292.62 GFLOP/s (0.92 ms) | max_err=0.000000`**.

| Workload / Model | Backend | Baseline `tok/s` | Notes |
|---|---|---:|---|
| **`Shale-13M` (`T158`) `generate`** | Jaguar SSSE3 INT8 (`6T`) | **`807.22`** | Real `shale_13m_organic_sft_best_t158.sil` |
| **`Shale-13M` (`T158`) `bench` / `generate`** | GCN 1.1 D3D12 (`12 CU`) | `160.99` / `170.93` | Pre-Wave-1 baseline |
| **`Stress-110M` (`T158` / `Q4_0`) `bench`** | GCN 1.1 D3D12 (`12 CU`) | `43.35` / `114.65` | Pre-Wave-1 baseline |
| **`SmolLM2-135M` (`T158` / `Q4_0`) `bench-shapes`** | GCN 1.1 D3D12 (`12 CU`) | `21.33` / `55.12` | `generate` real `Q4_0`: `46.68 tok/s` |
| **`SmolLM2-360M` (`T158` / `Q4_0`) `bench-shapes`** | GCN 1.1 D3D12 (`12 CU`) | `9.21` / `25.90` | Pre-Wave-1 baseline |
| **`Qwen2.5-0.5B` (`T158` / `Q4_0`) `bench-shapes`** | GCN 1.1 D3D12 (`12 CU`) | `6.03` / `19.54` | Pre-Wave-1 baseline |
| **`TinyLlama-1.1B` (`T158` / `Q4_0`) `bench-shapes`** | GCN 1.1 D3D12 (`12 CU`) | `3.17` / `10.30` | Pre-Wave-1 baseline |
| **`2M QAT` GPU Training (`B=4, S=128`)** | GCN 1.1 D3D12 (`SraKmd`) | `156.6` | `O(S^3)` `attn_bwd_dkv_gcn` bottleneck |
