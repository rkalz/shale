# Wave-1 Bugfixes, Architecture Upgrades & Baselines

Bringing multi-backend Kepler PTX, Intel SLM, and AVX1 kernels into `100% EXACT` agreement surfaced four subtle hardware/compiler bugs — each documented here with its root cause and fix.

## Hardware & Compiler Bugs Discovered

1. **NVVM Non-Volatile Inline PTX `shfl.down.b32` / `shfl.idx.b32` Sinking**
   - *Symptom*: `rmsnorm_sm35` produced `max_err = 12.586` and `cross_entropy_fwd_bwd` produced `loss = -1.6652, gnorm = nan`.
   - *Root cause*: Plain `asm("shfl...")` without `volatile` allowed NVVM's optimizer to treat the warp instruction as side-effect-free and sink it into `if (lane == 0)`, causing partial warp execution (dead/garbage lanes during shuffle).
   - *Fix*: Marked every `shfl.down.b32` and `shfl.idx.b32` `asm volatile(...)`, used distinct output variables for broadcasts, and added explicit `mem_fence(CLK_GLOBAL_MEM_FENCE)` barriers in global softmax passes.
2. **Kepler Non-Coherent Texture Cache (`ld.global.nc`) in Persistent Megakernels**
   - *Symptom*: Standalone GT 740M Fused passed (`max_err=0.000002`), while `gk208_megakernel` `Q4_0` diverged with `max_logit_err = 0.703`.
   - *Root cause*: GK208's read-only texture cache (`ld.global.nc`) is **not coherent** with global writes within the same kernel launch! Loading dynamic layer-to-layer activations through `ld.global.nc` returned stale data across `global_sync`.
   - *Fix*: Restricted `ld.global.nc` inside `gk208_megakernel` strictly to immutable weights (`qs`), read dynamic activations coherently, and zero-padded activation buffers to multiples of 160 floats.
3. **Missing `cl_khr_fp16` on GT 740M & HD 4000**
   - *Fix*: Replaced `#pragma OPENCL EXTENSION cl_khr_fp16` / `vload_half` with `asm("cvt.f32.f16 ...")` on Kepler and IEEE-754 bitwise unpack on HD 4000.
4. **Architectural Upgrade: BitNet b1.58 `ReLU^2-GLU` + 4 KB Page Alignment**
   - Replaced SwiGLU (`silu(x) * y`) with BitNet's sparse-friendly `ReLU^2(x) * y` (`fmax(g, 0)^2 * u`), simplifying gradients and unlocking later zero-skipping sparsity.
   - Aligned host buffers to `4096` bytes so HD 4000 `CL_MEM_USE_HOST_PTR` maps directly without driver bounce copies.

## Why Windows Task Manager Shows `Compute 0` (and `0%` on `Compute 1`)
Kepler GK208 has a single 3D/Compute command hardware engine (`Compute 0` in WDDM). Windows displays a `Compute 1` slot for newer multi-engine architectures, which GK208 does not possess — `Compute 0` saturation is full hardware compute utilization.

## Wave-1 `--bench` Baseline (`13M T158-TMAC` & `Stress-110M`)
- `13M T158` CPU AVX1 (4T HT): `197.19 tok/s` (`1T: 75.83`, `2T: 128.59`)
- `13M T158` Intel HD 4000: `14.35 tok/s` | GT 740M Fused: `185.41 tok/s` | GT 740M Megakernel: `212.92 tok/s`
- `13M Q4_0` GT 740M Fused: `362.59 tok/s` | GT 740M Megakernel: `309.12 tok/s`
- `13M FP32` GT 740M Megakernel: `163.52 tok/s` | CPU 4T: `332.11 tok/s`
- `Stress-110M T158` CPU 4T HT: `41.39 tok/s` | HD 4000: `3.08 tok/s` | GT 740M Fused: `61.04 tok/s`
- `Stress-110M Q4_0` GT 740M Fused: `148.68 tok/s` | GT 740M Megakernel: `90.90 tok/s`
- Toy `--train-check`: `3,235 tok/s` (92 blocking `clEnqueueReadBuffer` calls/step for grad norm clipping).
