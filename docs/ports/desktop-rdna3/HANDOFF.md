# Desktop PC (`desktop-rdna3`) Port Handoff & Next Optimization Waves

## 1. Current State
- **Branch**: `desktop-rdna3` (off `main` @ `14f7ac1`). **Not merged to `main`.**
- **Build & Test**: Both `build/win/shale.exe` (standalone, `-static`) and `build/wsl/shale` compile cleanly with `0` warnings (`-Werror`, `dxc -WX`, `glslang`), and `make PORTABLE=1 WERROR=1` stays green.
- **Verified Backends**: `scalar`, `avx2`, `avx2_vnni`, `rdna3`, `rdna3_burst`, `xe`, `cpu`, `cpu_int8`, plus Windows-only `vk_wmma` (`VK_KHR_cooperative_matrix`).

## 2. Quick-Start Commands
```powershell
# Windows build & verify
powershell -ExecutionPolicy Bypass -File .\scripts\desktop\build_desktop.ps1
.\build\win\shale.exe --self-test
.\build\win\shale.exe --train-check
.\build\win\shale.exe --bench-shapes
```
```bash
# WSL2 build & verify
bash scripts/desktop/build_desktop.sh
./build/wsl/shale --self-test
./build/wsl/shale --train-check
./build/wsl/shale --bench-shapes
```

## 3. Ranked Next Optimization Waves (Wave 2 Candidates)
1. **`T2+T3` Split-Byte `groupshared` LUT for `T158` on RX 7900 XTX (`rdna3_infer.hlsl`)**:
   - Observed bottleneck: `TinyLlama-1.1B T158` is currently `271.79 tok/s` (`57.34 GB/s`, `6.0%` BW) vs `Q4_0`'s `615.89 tok/s` (`358.59 GB/s`, `37.4%` BW) because `dot_t158_byte` computes 5-trit unpacking per weight instead of caching a `9 + 27` float `T2+T3` LUT in LDS (`groupshared`) like `gk208_infer.cl`.
2. **Wave32 Fused `QKV`, Fused `W1+W3+Act` GLU, & Residual `Wo`/`W2` Dispatch Fusion**:
   - Cuts per-layer D3D12 dispatches and UAV barriers roughly in half (huge gain on `13M`/`135M`/`360M` latency-bound models and `Shale-13M` burst!).
3. **Dual-Wave/Multi-Row `Q4_0` Burst + `dot4add_i8packed` DP4a Saturation**:
   - Target pushing `TinyLlama-1.1B Q4_0` from `358.59 GB/s` (`37.4%` BW) toward `650+ GB/s` (`~68–75%` of `960 GB/s` GDDR6).
4. **Integrate `vk_wmma` `16x16x16` Tensor Cores Into Prefill & Training SGEMM (Windows)**:
   - Leverage the verified **`49.22 TFLOP/s`** WMMA kernel for batched `Q4_0`/`T158` dequant-in-LDS prefill and FP16/BF16 mixed-precision training (10x faster than FP32 `sgemm_128_rdna3` @ `4.67 TFLOP/s`).
5. **D3D12 Training SGEMM `float4` Vectorization + `128x64` / `64x64` Routing**:
   - RX 7900 XTX FP32 peak is `~61 TFLOP/s`; current `sgemm_128_rdna3` scalar-load kernel reaches `4.67 TFLOP/s` (`~7.6%` peak). Adding `float4` LDS loads + double-buffering should unlock `25–45+ TFLOP/s` FP32 on BOTH Windows and WSL2.
6. **Intel UHD 770 `Wave16` Split-Byte `T2+T3` & `CPU AVX2` Core Pinning**:
   - Fix `WSL2` thread-scheduling variance on `16T` (`Stress-110M Q4_0` `414.50` vs Win `1,321.42 tok/s`) by pinning worker threads to physical P-cores via `pthread_setaffinity_np` on Linux.
