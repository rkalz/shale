# Hardware Characterization (Toshiba 2013 Ivy Bridge + Kepler Platform)

Before writing any model or kernel code, we benchmarked all three compute engines inside this exact machine to expose every architectural boundary and runtime constraint.

## Measured Hardware Profile

| Component | Exact Model | Peak Compute | Memory / Bandwidth | Notes & Constraints |
| :--- | :--- | :--- | :--- | :--- |
| **CPU** | Intel Core i5-3337U (Ivy Bridge, 2C/4T, 1.8–2.7 GHz) | AVX1 + F16C + SSE4.2 (NO AVX2, NO FMA3) | 7.88 GB DDR3, 32 KB L1d / 256 KB L2 / 3 MB L3 | Intel OpenCL CPU runtime measured only `1.88 GB/s` and `0.1 GFLOP/s` -> bypassed in favor of native C + AVX1/F16C. |
| **dGPU** | NVIDIA GeForce GT 740M (Kepler GK208, `sm_35`, 2 SMX / 384 cores @ 1032 MHz) | **618.2 GFLOP/s** FP32 FMA | 2 GB 64-bit DDR3, **12.83 GB/s** measured read BW | Driver 425.31 / OpenCL 1.2 CUDA 10.1. `19.1 us` batched launch, `183.2 us` WDDM sync. Single `Compute 0` queue. |
| **iGPU** | Intel HD Graphics 4000 (Ivy Bridge GT2, 16 EUs @ 1100 MHz) | **137.7 GFLOP/s** FP32 | 1.4 GB shared DDR3, **12.59 GB/s** measured read BW, 64 KB SLM | OpenCL 1.2. `26.7 us` batched launch, `103.3 us` sync. Supports true 4 KB page zero-copy. |

## Key Engineering Decisions From Characterization

1. **Dynamic `OpenCL.dll` + Inline Kepler PTX instead of CUDA Toolkit / Driver API**:
   - `cuInit(0)` returned `999` (`CUDA_ERROR_UNKNOWN`) in the sandboxed environment and required CUDA SDK linkage.
   - `LoadLibraryA("OpenCL.dll")` works universally without an SDK, runs on NVIDIA GT 740M, Intel HD 4000, and compiles inline `sm_35` PTX (`ld.global.nc.v4.u32`, `shfl.down.b32`, `shfl.idx.b32`, `fma.rn.f32`, `cvt.f32.f16`) straight to native GK208 cubin/PTX.
2. **CPU vs GPU Memory Wall Reality**:
   - The GT 740M has `618 GFLOP/s` of math but only `12.83 GB/s` off a 64-bit DDR3 bus (an extreme ~48 FLOP/byte compute-to-bandwidth ratio).
   - For single-token autoregressive decoding (`M = 1`), dense FP32 is completely DRAM-bound. Squeezing weights to 4-bit (`Q4_0`) and 1.58-bit ternary (`T158`), plus exploiting CPU L1/L2/L3 caches and activation sparsity, becomes mandatory.
3. **Reversible OS Power & Timer Tuning (`scripts/tune_silicon.ps1`)**:
   - `HIGH_PRIORITY_CLASS` + `timeBeginPeriod(1)` stabilizes spin-barrier wakeups and Windows timer resolution.
   - `scripts/tune_silicon.ps1` provides `-Status`, `-Apply`, and `-Restore` to toggle High Performance power plan, 100% CPU minimum frequency, and PCIe Link State PM Off cleanly and reversibly without touching firmware or drivers.

## Platform Hardware & Memory Bus Topology

```mermaid
flowchart LR
    HOST["System RAM (7.88 GB DDR3)"] -->|"12.59 GB/s Zero-Copy (4 KB pages)"| IGPU["Intel HD 4000 (16 EUs @ 1100 MHz, 137.7 GFLOP/s, 64 KB SLM)"]
    HOST -->|"AVX1 + F16C + 3 MB L3"| CPU["Core i5-3337U (2C/4T @ 1.8-2.7 GHz, No AVX2/FMA3)"]
    HOST -->|"PCIe Link"| DGPU["GT 740M GK208 (2 SMX / 384 Cores @ 1032 MHz, 618.2 GFLOP/s)"]
    VRAM["2 GB 64-bit DDR3 (12.83 GB/s Read BW)"] <-->|"~48 FLOP/Byte Compute-to-BW Ratio"| DGPU
```
