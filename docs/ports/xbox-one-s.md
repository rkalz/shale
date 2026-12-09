# Porting Shale to Xbox One S (UWP Dev Mode — AMD Jaguar 6C + GCN 1.1 D3D12)

> **Target**: Retail **Xbox One S** (`Durango` / `Edmonton` SoC) in Developer Mode (`UWP` AppContainer)  
> **Build Host**: Apple Silicon MacBook Pro (`arm64` macOS) — 100% cross-compiled, packed, and signed on macOS with **zero Windows host**  
> **Peak Observed Performance**: **`807.22 tok/s`** (`Shale-13M` `T158` `generate`, Jaguar `6T SSSE3 INT8`), **`493.60 tok/s`** (`Shale-13M` `T158` `bench`, GCN 1.1 `D3D12`), **`106.12 tok/s`** (`SmolLM2-135M` `Q4_0` `generate`, GCN 1.1 `D3D12`), **`327.56 GFLOP/s`** (`512x512` `SGEMM` on GCN 1.1 `D3D12`), and **`2,281.0 tok/s`** on-console `QAT` GPU training (`B=4, S=128, d=160, L=4`).

---

## 1. Hardware Profile

| Component | Xbox One S Specification (Game Mode) | Shale Backend / Strategy |
|---|---|---|
| **CPU** | AMD Jaguar x86-64, **6 usable cores** @ `1.75 GHz` (`4` exclusive in Cluster 0 + `2` shared in Cluster 1, `2 x 2 MB` shared L2, `32 KB` L1d, `AVX1 + F16C + SSSE3 + SSE4.2 + BMI1`) | [`cpu_jaguar.{h,c}`](../../src/backends/cpu/cpu_jaguar.c) thin wrapper over [`cpu_avx1.c`](../../src/backends/cpu/cpu_avx1.c) (`SIL_HAVE_JAGUAR`), `64 B` L2-aligned barriers, `SSSE3 pshufb` INT8 LUT (`--fast-int8`), `F16C` FP16 KV cache |
| **GPU** | AMD GCN 1.1 (`SraKmd`, `12` CUs / `768` shaders @ `914 MHz`) | [`d3d12_engine.cpp`](../../src/backends/d3d12/d3d12_engine.cpp) + [`d3d12_train.cpp`](../../src/backends/d3d12/d3d12_train.cpp) + [`gcn1_infer.hlsl`](../../kernels/gcn1_infer.hlsl) + [`gcn1_train.hlsl`](../../kernels/gcn1_train.hlsl) (`cs_5_1` HLSL) |
| **Memory** | Unified DDR3 (`68.3 GB/s` peak, **`5120 MB`** OS limit in Game Mode vs `1024 MB` in App Mode) | Split-SoA `T158` / `Q4_0` weights, `Windows.System.MemoryManager` telemetry |
| **Display / Input** | `1280x720` `DXGI_FORMAT_B8G8R8A8_UNORM` `CoreWindow` swapchain + Xbox Gamepad + USB Keyboard + LAN HTTP `:8080` | [`xbox_main.cpp`](../../src/ui/xbox_uwp/xbox_main.cpp), [`xbox_ui.c`](../../src/ui/xbox_uwp/xbox_ui.c), [`xbox_server.c`](../../src/ui/xbox_uwp/xbox_server.c) |

---

## 2. Zero-Windows macOS Cross-Compile & Packaging Pipeline

Implemented in [`scripts/xbox_uwp/build_xbox.sh`](../../scripts/xbox_uwp/build_xbox.sh):

1. **Windows SDK & CRT headers/libs**: `xwin --accept-license --arch x86_64 splat --output ~/.xwin`
2. **Compiler & Linker**:
   - `clang-cl --target=x86_64-pc-windows-msvc -march=btver2 -mtune=btver2 -mavx -mf16c -msse4.2 -mssse3 -mbmi -mpopcnt -mlzcnt /O2 /MT`
   - `lld-link /SUBSYSTEM:WINDOWS,6.02 /OSVERSION:6.02 /ENTRY:wWinMainCRTStartup /APPCONTAINER /NODEFAULTLIB:libucrt.lib ... WindowsApp.lib d3d11.lib dxgi.lib ws2_32.lib libcmt.lib libvcruntime.lib ucrt.lib`
3. **PE Import Audit**: `build_xbox.sh` runs `llvm-readobj --coff-imports` and fails the build if any forbidden desktop or non-App-Mode DLL appears (`KERNEL32.dll`, `USER32.dll`, `GDI32.dll`, `d3d12.dll`, `D3DCOMPILER_47.dll`, `api-ms-win-core-console*`, `api-ms-win-core-namedpipe*`, etc.).
4. **Signing & Official MSIX**:
   - Authenticode-signs `shale_xbox.exe` with `osslsigncode`
   - Generates `AppxMetadata/CodeIntegrity.cat` via [`gen_code_integrity_cat.py`](../../scripts/xbox_uwp/gen_code_integrity_cat.py) and signs it
   - Packs with Microsoft's official `makemsix` (`microsoft/msix-packaging`, compiled natively for macOS `arm64` with Homebrew `llvm` + `lld@22`)
   - Signs `build/xbox/shale_xbox.msix` with `osslsigncode`

---

## 3. Code Architecture

- **CPU (`src/backends/cpu/cpu_jaguar.{h,c}`)**: Thin Jaguar specialization over `cpu_avx1.c` (zero duplicated kernels; assumes AVX1 is always present under `SIL_HAVE_JAGUAR`), adding Jaguar prefetch hints (`SIL_JAGUAR_PREFETCH_4/2`), `6`-thread Game Mode default (`4 + 2` cluster split), and per-core QPC telemetry (`sil_jaguar_read_core_qpc`).
- **GPU (`src/backends/d3d12/`, `kernels/gcn1_{infer,train}.hlsl`)**:
  - `10` `cs_5_1` inference shaders (`embed_lookup`, `rmsnorm_gcn`, `gemv_{fp32,q4_0,t158}_gcn`, `rope_kv_write_gcn`, `gqa_attn_gcn`, `ffn_act_gcn`, `softcap_logits_gcn`, `argmax_gcn`)
  - `19` `cs_5_1` training shaders (`sgemm_{nn,nt,tn}_gcn`, `quantize_ste_t158_gcn`, `embed_{fwd,bwd}_gcn`, `rmsnorm_{fwd,bwd_dx,bwd_dw}_gcn`, `rope_fwd_bwd_gcn`, `attn_{fwd,dq,dkv}_gcn`, `relu2_glu_{fwd,bwd}_gcn`, `vec_add_gcn`, `zero_buf_gcn`, `cross_entropy_fwd_bwd_gcn`, `adamw_step_gcn`)
  - Dynamic `LoadLibraryExW`/`LoadPackagedLibrary` resolution for `d3d12.dll` and `d3dcompiler_47.dll` so the same binary boots cleanly even if launched in App Mode (`D3D12=NO`, fallback to `jaguar_int8` + D3D11 presenter).
- **UI & LAN Control (`src/ui/xbox_uwp/`)**:
  - `CoreApplication` / `CoreWindow` WinRT shell (`xbox_main.cpp`) + software `1280x720` renderer (`xbox_ui.c`) with Windows 11 Task Manager-style per-core CPU, Memory, GPU 0 Compute, and `tok/s` graphs, model/BPE/corpus selectors, controller QWERTY OSK + USB keyboard input, and an embedded HTTP server on `:8080` (`xbox_server.c`) for remote file upload, run triggers, `/status`, and live `/logs`.

---

## 4. Porting Issues & Solutions

| Issue | Root Cause | Fix |
|---|---|---|
| **`0x8007000B` package open error** | Custom Python ZIP packager did not match Xbox's strict OPC/BlockMap expectations | Built Microsoft's official `makemsix` natively on macOS `arm64` and wired it into `build_xbox.sh` |
| **`0x8004090A` on launch** | Console had zero signed-in users (`{"Users":[]}`), which blocks UWP activation | Created an isolated sandbox (`WGFKJL.58`) test account via `xbox test-account batch create` and signed in |
| **`0x80070002` (`ERROR_FILE_NOT_FOUND`) on launch** | Desktop `libucrt.lib` imported `api-ms-win-core-console-l1-1-0.dll`; hard imports on `d3d12.dll`, `d3dcompiler_47.dll`, and `GetProcessTimes` (`api-ms-win-core-processthreads-l1-1-0.dll`) failed Xbox AppContainer loader resolution | Switched to `/SUBSYSTEM:WINDOWS,6.02 /OSVERSION:6.02` + OS-inbox `ucrt.lib`, removed `CreatePipe`, and dynamically resolved `d3d12.dll`, `d3dcompiler_47.dll`, and `GetProcessTimes` |
| **App Mode 1 GB cap & no D3D12** | Xbox Dev Mode defaults sideloaded UWP packages to App Mode (`mem_limit_mb: 1024`, `d3d12_hw: false`) | Enabled `DefaultUWPContentTypeToGame = true` via `PUT /ext/settings/DefaultUWPContentTypeToGame` (available via `xbox_deploy.py force-game-mode`) -> permanent **`5120 MB` Game Mode + `D3D12=YES`** |
| **UCRT `_dup2` crash & missing `/logs`** | Under `/SUBSYSTEM:WINDOWS`, `_fileno(stdout) == -2`, crashing `_dup2`; `freopen_s` also opened `shale_stdout.log` without `FILE_SHARE_READ`, causing sharing violations in `tail_one_file` | Registered `_set_invalid_parameter_handler`, opened `shale_stdout.log`/`shale_stderr.log` via `CreateFile2(..., FILE_SHARE_READ \| FILE_SHARE_WRITE \| FILE_SHARE_DELETE, ...)`, bound via `freopen_s("NUL", ...)` + `_open_osfhandle` + `_dup2` + `_IONBF` ([`xbox_log.c`](../../src/ui/xbox_uwp/xbox_log.c)) |
| **Relative `"kernels"` failing in UWP** | `bench.c` passes relative `"kernels"`, which fails when UWP cwd is not `<install_dir>` | Added `sil_d3d12_set_default_kernel_dir("<install_dir>\\kernels")` called from `xbox_runner_init` |
| **`SmolLM2-135M Q4_0` D3D12 mismatch (`max_logit_err=70.51`)** | `UploadMatrix` uploaded 1 FP16 scale per row instead of 1 per 32-weight block, and `gemv_q4_0_gcn` indexed split-half `(j, j+16)` instead of interleaved `(2j, 2j+1)` | Fixed per-block `sbytes` in `d3d12_engine.cpp` and `gemv_q4_0_gcn` indexing/scaling in `gcn1_infer.hlsl` -> **`max_logit_err=0.000017`, `100% EXACT`** |
| **`.sil` header probe & `/status` UTF-8** | `probe_sil_header` skipped 4 extra bytes before reading `SilConfig`; `ttail` could slice mid-UTF-8 or raw BPE bytes broke `json.loads` | Read `SilConfig` directly from offset 0 (`xbox_runner.c`) and sanitize high bytes / continuation boundaries in `xbox_server.c` |
| **UI freeze at `100%` GPU load** | Both UI swapchain presentation and ML compute shared `D3D12_COMMAND_LIST_TYPE_DIRECT` on `SraKmd` | Moved ML inference (`d3d12_engine.cpp`) and training (`d3d12_train.cpp`) to `D3D12_COMMAND_LIST_TYPE_COMPUTE` (GCN 1.1 Async Compute, with `DIRECT` fallback), set UI queue to `D3D12_COMMAND_QUEUE_PRIORITY_HIGH`, and added `Sleep(4)` per training step |

---

## 5. Observed Xbox One S Hardware Results

### 5.1 `--self-test` & `--train-check`
- `--self-test`: **`ALL CHECKS PASSED`** (19/19 checks: SIL round-trip, Scalar, Jaguar `AVX1` `FP32`/`Q4_0`/`T158`, `F16C` `KV-FP16`, `SSE4.1` `KV-INT8`, `SSSE3` `INT8`, `SubLN+QKNorm+VRes+Cap`, SiLU, BPE1, BPE2 GPT-2 & SentencePiece).
- `--train-check` (`SraKmd`): **`GCN 1.1 SGEMM 512x512 | 292.62 GFLOP/s (0.92 ms) | max_err=0.000000`**.

### 5.2 `--bench-shapes` (Jaguar `6C` + GCN 1.1 `D3D12`)

| Shape & Quant | Backend | `tok/s` | `ms/tok` | `GB/s` |
|---|---|---:|---:|---:|
| **SmolLM2-135M** (`T158`) | Jaguar SSSE3 INT8 (`6T 2-Cluster`) | **`114.91`** | `8.70` | `3.45` |
| **SmolLM2-135M** (`T158`) | Jaguar AVX1 (`6T 2-Cluster`) | `41.10` | `24.33` | `1.24` |
| **SmolLM2-135M** (`T158`) | GCN 1.1 D3D12 (`12 CU`) | `21.33` | `46.88` | `0.64` |
| **SmolLM2-135M** (`Q4_0`) | Jaguar AVX1 (`6T 2-Cluster`) | **`59.52`** | `16.80` | `4.51` |
| **SmolLM2-135M** (`Q4_0`) | GCN 1.1 D3D12 (`12 CU`) | `55.12` | `18.14` | `4.18` |
| **SmolLM2-360M** (`T158`) | GCN 1.1 D3D12 (`12 CU`) | **`127.72`** | `7.83` | `9.36` |
| **SmolLM2-360M** (`Q4_0`) | GCN 1.1 D3D12 (`12 CU`) | **`73.45`** | `13.62` | `14.96` |
| **Qwen2.5-0.5B** (`T158`) | GCN 1.1 D3D12 (`12 CU`) | **`109.34`** | `9.15` | `11.54` |
| **Qwen2.5-0.5B** (`Q4_0`) | GCN 1.1 D3D12 (`12 CU`) | **`63.01`** | `15.87` | `17.52` |
| **TinyLlama-1.1B** (`T158`) | GCN 1.1 D3D12 (`12 CU`) | **`66.98`** | `14.93` | `14.13` |
| **TinyLlama-1.1B** (`Q4_0`) | GCN 1.1 D3D12 (`12 CU`) | **`26.40`** | `37.88` | `15.37` |
| **SmolLM2-135M** (`T158`) | GCN 1.1 D3D12 (`12 CU`) | **`186.99`** | `5.35` | `5.62` |
| **SmolLM2-135M** (`Q4_0`) | GCN 1.1 D3D12 (`12 CU`) | **`145.40`** | `6.88` | `11.02` |
| **SmolLM2-135M** (`T158`) | Jaguar SSSE3 INT8 (`6T 2-Cluster`) | `118.87` | `8.41` | `3.57` |
| **TinyLlama-1.1B** (`T158`) | Jaguar SSSE3 INT8 (`6T 2-Cluster`) | `30.18` | `33.13` | `6.37` |

### 5.3 GCN 1.1 Optimization Wave (`Before vs After`)

Implemented across [`gcn1_infer.hlsl`](../../kernels/gcn1_infer.hlsl), [`gcn1_train.hlsl`](../../kernels/gcn1_train.hlsl), [`d3d12_engine.cpp`](../../src/backends/d3d12/d3d12_engine.cpp), and [`d3d12_train.cpp`](../../src/backends/d3d12/d3d12_train.cpp):
- **`gemv_t158_gcn`**: `64` output rows/threadgroup (`4` lanes/row), division-free cooperative `T2+T3` LDS LUT, and `16 B` `Load4` weight reads (`11.25 KB` LDS).
- **`gemv_q4_0_gcn`**: `32` output rows/threadgroup (`8` lanes/row), `8 KB` LDS-cached `x` via `Load4`, keeping all 64 lanes saturated even at `d=576`.
- **Concurrent Projection Barriers**: Batched `UavBarrierBatch` across `Q/K/V` and `W1/W3` so independent projections overlap across the 12 CUs.
- **Training Kernels**: Bank-conflict-free `s_A[16][65]`/`s_B[16][65]` with `Load4` + `[unroll]` SGEMM, and `O(S^3) -> O(S^2)` `attn_bwd_dkv_gcn` via cached `d_attn_dot`.

| Benchmark (`GCN 1.1 D3D12`) | Before | After | Speedup |
|---|---:|---:|---:|
| `train-check` `512x512` SGEMM | `292.62 GFLOP/s` | **`327.56 GFLOP/s`** | `1.12x` |
| `Shale-13M` (`T158`) `bench` | `160.99 tok/s` | **`493.60 tok/s`** | **`3.07x`** |
| `Stress-110M` (`T158`) `bench` | `43.35 tok/s` | **`362.33 tok/s`** | **`8.36x`** |
| `Stress-110M` (`Q4_0`) `bench` | `114.65 tok/s` | **`304.60 tok/s`** | **`2.66x`** |
| `SmolLM2-135M` (`T158`) `bench-shapes` | `21.33 tok/s` | **`186.99 tok/s`** | **`8.77x`** |
| `SmolLM2-135M` (`Q4_0`) `bench-shapes` | `55.12 tok/s` | **`145.40 tok/s`** | **`2.64x`** |
| `SmolLM2-135M` (`Q4_0`) `generate` (`64` tok) | `46.68 tok/s` | **`106.12 tok/s`** | **`2.27x`** |
| `SmolLM2-360M` (`T158`) `bench-shapes` | `9.21 tok/s` | **`127.72 tok/s`** | **`13.87x`** |
| `SmolLM2-360M` (`Q4_0`) `bench-shapes` | `25.90 tok/s` | **`73.45 tok/s`** | **`2.84x`** |
| `Qwen2.5-0.5B` (`T158`) `bench-shapes` | `6.03 tok/s` | **`109.34 tok/s`** | **`18.13x`** |
| `Qwen2.5-0.5B` (`Q4_0`) `bench-shapes` | `19.54 tok/s` | **`63.01 tok/s`** | **`3.22x`** |
| `TinyLlama-1.1B` (`T158`) `bench-shapes` | `3.17 tok/s` | **`66.98 tok/s`** | **`21.13x`** |
| `TinyLlama-1.1B` (`Q4_0`) `bench-shapes` | `10.30 tok/s` | **`26.40 tok/s`** | **`2.56x`** |
| `2M` `QAT` GPU Training (`B=4, S=128`) | `156.6 tok/s` | **`2,281.0 tok/s`** | **`14.57x`** |

### 5.4 Real Pretrained Models (`Shale-13M` & `SmolLM2-135M`)
- **`shale_13m_organic_sft_best_t158.sil` (`T158-TMAC`, `d=320, L=10`)**:
  - `--verify`: `Jaguar AVX1` (`max_err=0.000005`), `GCN 1.1 D3D12 KV-FP32` (`max_err=0.000002`), and `GCN 1.1 D3D12 KV-FP16` (`max_err=0.002678`) all **`100% EXACT`**.
  - `--bench`: **`692.23–705.88 tok/s`** (`Jaguar SSSE3 INT8 6T`), `429.23 tok/s` (`Jaguar AVX1 6T`), **`493.60 tok/s`** (`GCN 1.1 D3D12`).
  - `--generate`: **`807.22 tok/s`** (`jaguar_int8`), **`170.93 tok/s`** (`d3d12` pre-opt).
- **`smollm2_135m_q4.sil` (`Q4_0`, `d=576, L=30`)**:
  - `--verify`: `Jaguar AVX1` (`max_err=0.000025`), `GCN 1.1 D3D12 KV-FP32` (`max_err=0.000025`), and `GCN 1.1 D3D12 KV-FP16` (`max_err=0.025157`) all **`100% EXACT`**.
  - `--bench`: **`118.43 tok/s`** (`GCN 1.1 D3D12`), `30.69 tok/s` (`Jaguar AVX1 6T`).
  - `--generate` (`d3d12`, 64 tokens): **`106.12 tok/s`**.

### 5.5 On-Console GPU Training (`organic_valid.txt`, `B=4, S=128, d=160, L=4`, `QAT=1`)
- `step 1/30`: `loss=8.3283 | 2242.6 tok/s` -> `step 20/30`: `loss=6.6182 | 2247.8 tok/s` -> `step 30/30`: `loss=6.6983 | 2281.0 tok/s`, saving `shale_xbox_2m_{fp32,q4,t158}.sil` directly to `LocalState`.

---

## 6. Quick-Start Build, Deploy & Zero-Reupload LAN Control

- **In-place upgrades**: `build_xbox.sh` auto-increments `build/xbox/version_rev.txt` (`1.0.0.<REV>`) and `xbox_deploy.py deploy` stops the running instance without uninstalling, preserving all `LocalState` models/corpora.
- **Hot-reload HLSL**: Uploading `gcn1_infer.hlsl` or `gcn1_train.hlsl` to `LocalState` (`upload`) overrides the packaged shaders immediately on the next run.
- **Direct LAN fetch**: `POST http://192.168.4.39:8080/fetch` with `{"url":"http://<host>:<port>/path/model.sil"}` streams directly into `LocalState` without a Mac double-hop.

```bash
# 1. Build & sign MSIX on macOS (or Windows CI: pwsh -File scripts/xbox_uwp/build_xbox.ps1 via .github/workflows/ci.yml xbox-uwp job)
./scripts/xbox_uwp/build_xbox.sh

# 2. One-time: trust build/xbox/shale_xbox_dev.cer & enable Game Mode (needs 1 reboot)
python3 scripts/xbox_uwp/xbox_deploy.py force-game-mode --ip 192.168.4.39

# 3. Deploy (in-place, preserves LocalState) & launch
python3 scripts/xbox_uwp/xbox_deploy.py deploy --ip 192.168.4.39
python3 scripts/xbox_uwp/xbox_deploy.py launch --ip 192.168.4.39

# 4. Run checks & upload models
python3 scripts/xbox_uwp/xbox_deploy.py self-test --ip 192.168.4.39 --follow
python3 scripts/xbox_uwp/xbox_deploy.py bench-shapes --ip 192.168.4.39 --follow
python3 scripts/xbox_uwp/xbox_deploy.py upload --ip 192.168.4.39 path/to/model.sil
```
