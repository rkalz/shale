# 01 — Bring-Up, Wave-1 RDNA 3 / WMMA Tuning & Baselines

> Hardware bring-up and first optimization pass for the unified Native Windows + WSL2 port (`desktop-rdna3` branch).

## 1. Self-Contained Zero-Admin Toolchain
- `DirectX-Headers v1.621.0` (shared across Windows & WSL2; includes `wsl/winadapter.h`)
- `DirectXShaderCompiler v1.10.2611` (Win `dxc.exe` + `dxil.dll`, Linux `dxc` + `libdxil.so`)
- `llvm-mingw 20261215` UCRT `x86_64` (Windows `clang`/`clang++ 23.1.8`)
- `Khronos glslang 16.7.0` (`glslang.exe` compiling `kernels/rdna3_wmma.comp` -> SPIR-V 1.3)
- `Khronos Vulkan-Headers vulkan-sdk-1.4.363.0` (matches system Vulkan Loader `1.4.363`)

## 2. Key Bring-Up Findings & Pitfalls Solved
1. **WSL2 `D3D12CreateDevice(nullptr, ...)` fails with `0x887a0004` (`DXGI_ERROR_UNSUPPORTED`)**:
   - Always enumerate adapters explicitly via `DXCoreCreateAdapterFactory` + `DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS` and pass `IDXCoreAdapter*`.
2. **Wave-Size Divergence (`RX 7900 XTX` vs `Intel UHD 770`)**:
   - Verified via `D3D12_FEATURE_D3D12_OPTIONS1`: RX 7900 XTX exposes `minLane=32, maxLane=64, totalLanes=6144`; Intel UHD 770 exposes **`minLane=16, maxLane=16, totalLanes=512`**.
   - Solved by compiling dual SM 6.6 DXIL binaries: `*_w32.dxil` (`[WaveSize(32)]`) for RDNA 3 and `*_wave.dxil` (wave-size-agnostic `WaveGetLaneCount()`) for UHD 770.
3. **`DirectX-Headers v1.621.0` under WSL2 GCC**:
   - Avoids `__wsl_stub_uuidof()` errors using explicit `SIL_PPV(T, pp)` + shared `src/backends/d3d12_pc/d3d12_pc_guids.cpp` (`INITGUID`).
4. **Windows Standalone Link**:
   - Linking with `-static` removed `libc++.dll` and `libunwind.dll`; `llvm-readobj --coff-imports` confirms only `KERNEL32.dll` + UCRT remain.
5. **`cpu_avx2.c` Sparse `W3` INT8 Fix**:
   - Initial `--self-test` flagged `AVX2 vpshufb INT8 T158` (`max_err=0.308819`) because `TASK_FFN_RELU2_W3` fell through to the unpopulated FP32 `t158_lut` when `fast_vnni=1`. Reading directly from `i8_lut_u8` dropped error to **`0.016143` (`8/8` EXACT)**.
6. **Wave-1 RDNA 3 & WMMA Speedups**:
   - `rdna3_infer.hlsl`: Wave32 zero-barrier 4-row/WG GEMV (`WaveActiveSum`, 0 `groupshared`, 0 barriers) + division-free reciprocal base-3 split (`(t * 0xAAABu) >> 17`) lifted `SGEMM NT` slightly (`4.45 -> 4.66 TFLOP/s` WSL2 / `4.67 TFLOP/s` Win) and kept `0.000000` parity across `Q4_0`/`T158`.
   - `rdna3_wmma.comp` + `vk_wmma_engine.cpp`: Moving buffers to `DEVICE_LOCAL` VRAM + `uvec4` 128-bit coalesced loads lifted `2048x2048` hardware WMMA Tensor-Core throughput:
     - **NN**: `4.07 -> 49.22 TFLOP/s` (**`12.1x`** speedup, `max_err=0.000017`)
     - **NT**: `2.47 -> 45.97 TFLOP/s` (**`18.6x`** speedup, `max_err=0.000013`)

## 3. Exact Verification Gate Summary
- `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`: **ALL CHECKS PASSED**
- `./build/wsl/shale --self-test`: **ALL CHECKS PASSED** (`max_err=0.000000` on RX 7900 XTX & UHD 770 `T158`/`Q4_0`/`KV-INT8`)
- `.\build\win\shale.exe --self-test`: **ALL CHECKS PASSED** (identical)
- `./build/wsl/shale --train-check` & `.\build\win\shale.exe --train-check`: **ALL CHECKS PASSED**
- End-to-end `Shale-13M QAT` (`25 steps`, `B=8, S=128`): `loss=6.1814 -> 0.8204` @ **`19,685.9 tok/s` peak** (`18,232.8 tok/s` end); exported `smoke_13m_t158.sil` verified **`100% EXACT`** (`tokens[0..3]: 47 47 47 47`, `0.000000` GPU error) identically on **both Windows and WSL2**.
