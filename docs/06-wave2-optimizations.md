# Wave-2 Optimizations: LUT Elimination, Parallel CPU T-MAC, 128x64 SGEMM & Zero-Sync Training

Profiling Wave-1 exposed the dominant bottlenecks: repeated per-tile `T158` Half-LUT rebuild barriers on GPU, single-threaded LUT setup + branchy decode on CPU, smaller `64x64` SGEMM tiles, and `92` blocking `clEnqueueReadBuffer` host syncs per training step.

## Implemented Optimizations

1. **Zero-Barrier GPU `T158` (`__constant uint T158_TRITS[243]` + `sx[2048]` + `x_sum` bias folding)** on both GT 740M and Intel HD 4000:
   - Replaced per-80-weight-tile `build_t158_half_lut` (6 integer divisions + 2 barriers per tile = 50 barriers on `110M`) with one-time activation caching into `sx[2048]`, computing `x_sum = sum(x)`, accumulating unsigned trits `{0, 1, 2}` from `__constant uint T158_TRITS[243]`, and subtracting `x_sum` once at the end (`acc - x_sum`).
2. **Parallel Branchless CPU `T158-TMAC` & Blocked Workers**:
   - Parallelized LUT construction across worker threads with a power-of-2 stride (`256` floats/group, replacing branchy half-LUT logic) + `4`-row blocked `T158` GEMV and `2`-row blocked `Q4_0` GEMV sharing `x` vector loads.
3. **128x64 (`8x4` Register-Tiled) Kepler SGEMM**:
   - Upgraded `gk208_train.cl` from `64x64` (`4x4` register tile, 16 FMAs/k) to `128x64` (`8x4` register tile, 32 FMAs/k), hitting **`131.1 GFLOP/s`** (`max_err=0.000000`).
4. **Zero-Sync GPU Gradient-Norm Clipping**:
   - Moved global L2 norm reduction + scale factor computation onto the GPU (`grad_sq_norm` + `compute_grad_scale`), eliminating all 92 blocking PCIe readbacks per optimizer step.

## Wave-1 -> Wave-2 Measured Results

| Workload / Backend | Wave-1 | Wave-2 | Speedup |
| :--- | :---: | :---: | :---: |
| **`13M T158` CPU AVX1 (1T)** | `75.83 tok/s` | `308.10 tok/s` | **4.06x** |
| **`13M T158` CPU AVX1 (4T HT)** | `197.19 tok/s` | `472.79 tok/s` | **2.40x** |
| **`13M T158` Intel HD 4000** | `14.35 tok/s` | `70.21 tok/s` | **4.89x** |
| **`13M T158` GT 740M Megakernel** | `212.92 tok/s` | `239.10 tok/s` | **+12.3%** |
| **`13M Q4_0` GT 740M Megakernel** | `309.12 tok/s` | `333.32 tok/s` | **+7.8%** |
| **`13M FP32` GT 740M Megakernel** | `163.52 tok/s` | `188.42 tok/s` (`76.3% HW BW`) | **+15.2%** |
| **`Stress-110M T158` CPU 4T HT** | `41.39 tok/s` | `105.41 tok/s` | **2.55x** |
| **`Stress-110M T158` Intel HD 4000** | `3.08 tok/s` | `28.97 tok/s` | **9.41x** |
| **`Stress-110M Q4_0` GT 740M Megakernel** | `90.90 tok/s` | `118.78 tok/s` | **+30.7%** |
| **Speculative `HD 4000 + GT 740M`** | `33.77 tok/s` | `72.81 tok/s` | **2.16x** |
| **Toy `--train-check` Throughput** | `3,235 tok/s` | `8,865 tok/s` | **2.74x** |
| **`13M` QAT Training (`855.3s`, 500 steps)** | `542 tok/s` | `599-666 tok/s` | **+11-23%** |

*(Tradeoff discovered in Wave-2: adding shared-memory `sx[2048]` + `sx_bias[64]` slowed standalone Fused `Q4_0` from `362.59 -> 244.41 tok/s` on `13M` because small independent workgroups paid barrier/reduction overhead per launch — fixed in Wave-3.)*

### Wave-1 -> Wave-2 `13M T158` Inference Jump (tok/s)

```mermaid
xychart-beta
    title "13M T158 Inference Speedup (tok/s): Wave-1 vs Wave-2"
    x-axis ["CPU 1T", "CPU 4T HT", "Intel HD 4000", "GT 740M Megakernel"]
    y-axis "Tokens / Sec" 0 --> 520
    bar [75.8, 197.2, 14.4, 212.9]
    bar [308.1, 472.8, 70.2, 239.1]
```
*Bars (left to right): **Bar 1** = Wave 1, **Bar 2** = Wave 2.*

## `SiliconLM-13M-v2` Quality (`500` QAT Steps)

| Model (`13M`, `T158` 1.60 bpw) | Steps | Train Time / Speed | Val Loss | PPL | Top-1 | Top-5 | BLiMP | StoryCloze |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-13M-v1` (Wave-1)** | `240` | `453.3s` (`542 tok/s`) | `4.5046` | `90.43` | `25.2%` | `45.2%` | `15/24 (62.5%)` | `16/24 (66.7%)` |
| **`SiliconLM-13M-v2` (Wave-2)** | `500` | `855.3s` (`599 tok/s`) | **`3.8169`** | **`45.46`** | **`32.4%`** | **`53.4%`** | **`19/24 (79.2%)`** | `16/24 (66.7%)` |

- Greedy CPU generation: `282.00 tok/s`; GT 740M Megakernel: `173.03 tok/s` (coherent dialogue quotes and multi-clause sentences emerging at just `0.16` epochs).
