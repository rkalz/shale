# Shale Cross-Architecture Porting Playbook

> Lessons distilled from **Waves 1–15** pushing zero-dependency LLM training and inference across our three implemented 2013 laptop backends: an **Intel Core i5-3337U** (`AVX1`/`SSSE3`), an **`NVIDIA GeForce GT 740M`** (`Kepler sm_35`), and an **`Intel HD Graphics 4000`** (`Gen7` `1-WG` SLM megakernel). Use this playbook for proven hardware rules from those backends alongside exploratory notes for future targets. For full measurements of approaches we tested and rejected, reverted, or kept strictly opt-in, see [`DEAD-ENDS.md`](DEAD-ENDS.md).

> [!NOTE]
> **Implementation Status & Target Scope**: Only the **Ivy Bridge `AVX1`/`SSSE3` CPU**, **NVIDIA Kepler (`GT 740M`)**, and **Intel `HD 4000`** backends are implemented and tested today. Every other CPU ISA, 3D-API-only GPU, mobile SoC, and console discussed in Sections 2–2D is strictly a **hypothetical future target** — exploratory hardware notes recorded before any porting work begins, **not** implemented backends or verified step-by-step plans. In addition, **inference-only vs. train+inference scope is decided per target on an arbitrary basis**: on constrained, battery-powered, or legacy inference devices, future ports may focus solely on inference rather than both inference and training (cleanly separated by [`src/train/`](../src/train/) vs. [`src/core/`](../src/core/), [`src/backends/`](../src/backends/), and [`src/runtime/`](../src/runtime/)).

---

## 1. Seven Hardware-First Design Rules

1. **Split-SoA Weights First (`SIL1`)**: Separate hot packed nibbles/trits (`qs[]`, 128-byte aligned) from FP16 block scales (`scales[]`) instead of Array-of-Structs (`ggml` `block_q4_0`). Every SIMD lane / GPU warp loads contiguous `128-bit` vectors without bit-unaligned stride math or bank conflicts.
2. **Replace Multiplies with Hardware-Matched LUTs**:
   - On CPUs **without** native ternary/INT4 dot products (`AVX1`, `SSSE3`, `ARMv8 NEON` pre-i8mm, `RVV`), map `2`-trit (`0..8`, `16`-entry) or `5`-trit (`243`-entry) nibbles to precomputed activation partial sums in **registers first** (`pshufb` / `vtbl1q_u8`), falling back to L1d (`<= 16 KB` blocked) LUTs only for exact FP32 accumulation.
   - On GPUs without tensor cores (`sm_35` Kepler, Intel Gen7/Gen9, Mali, Adreno, RDNA1/2): keep a **Split-Byte SLM LUT (`T2+T3`, `9 + 27` floats)** inside local shared memory rather than a 243-entry float LUT that spills caches or burns constant-cache read ports (`0` FMAs, `(b * 228u) >> 11` base-9 split).
3. **Never Trust Register Pressure Blindly (Specialize Hot Kernels)**: Monolithic megakernels that switch across `T158` / `Q4_0` / `FP32` blow per-thread register caps (e.g. Kepler's `64` regs/thread at `lws=1024`) and silently spill to off-chip DRAM. Always split into quant-specialized persistent kernels and verify `--nv-verbose` / compiler spill reports = `0` bytes.
4. **Amortize Host Dispatch & Sync Latency**: On OSes with heavy driver queues (Windows WDDM ~`200 us/launch`) or thin embedded devices, run a single-launch persistent decode megakernel AND wrap multi-step autoregressive decoding (`gpu_forward_tokens_mega`, `n_steps` loop with `__global volatile int* out_tok`) whenever greedy/verification steps run sequentially.
5. **Measure Sparsity & Compression Crossover Empirically**:
   - Column-major `int8_t` sparse `W2^T` (`8 bpw`) only beats dense `1.60 bpw` `T158-TMAC` once activation sparsity exceeds **`60%`** (`na * 5 <= d_ff * 2`). Gate it dynamically per layer (`13M-3K` `79.6%` -> fast sparse `W2^T`; `Stress-110M` `50.2%` -> dense `T158`).
   - Similarly, measure weight zero-fraction `z` before changing disk formats (`BITCOS` bitmap coding beats `5-trit/byte` `1.60 bpw` only when `z > 40%`; dense `13M-3K` at `31.48%` zeros is denser in `T158`).
6. **Hardware Speculative Heterogeneity (`SSD`)**: Let the lower-bandwidth co-processor or CPU draft `K` tokens while the higher-bandwidth engine runs batched `Vec-LUT` verify (`K+1` tokens amortized over one weight sweep) and immediately overlaps the next async draft (`SSD`) before host readback completes.
7. **Maximize Whole-Silicon Utilization (Legacy) vs. Efficiency & Dedicated AI Accelerators (Modern)**:
   - On outdated or obsolete hardware, aim to leverage **every available compute unit on the board** (CPU SIMD, iGPU, dGPU, vector/geometry co-processors, and 3D or fixed-function pipelines) rather than discarding components as a fallback — following Shale's existing heterogeneous CPU + `HD 4000` + `GT 740M` design.
   - On modern hardware, optimize for **usefulness per watt and battery life**: inspired by Shale's strong local inference on low-power Intel silicon alone (**`1,187–1,224 tok/s`** on `13M T158` and **`428–448 tok/s`** on `Stress-110M T158` via `i5-3337U`, plus **`380–384 tok/s`** on `13M` / **`109.77 tok/s`** on `110M` via **`HD 4000 1-WG Burst`** at only **`2.2%` CPU utilization / `17,749 tok/CPU-s`** without waking the discrete `GT 740M`), future ports on modern battery-powered devices should prioritize low-power dedicated AI accelerators (`ANE`/`AMX`, `NPU`s) and power-efficient CPU/iGPU paths over power-hungry discrete GPUs.
   - **Inference-Only vs. Training Scope**: Some hardware targets will focus **solely on inference rather than both inference and training** (decided per target as an arbitrary practical boundary rather than a fixed rule); keeping [`src/train/`](../src/train/) decoupled from [`src/core/`](../src/core/), [`src/backends/`](../src/backends/), and [`src/runtime/`](../src/runtime/) lets inference-only ports ship without implementing on-device training kernels.

---

## 2. Implemented Reference Backends vs. Hypothetical Future Targets

| Architecture / Target | Status | Weight Layout & `T158` Lookup Concept | Key Memory / Sync Mechanism | Architecture Notes |
| :--- | :---: | :--- | :--- | :--- |
| **x86-64 Legacy (`SSSE3` / `AVX1` / `F16C`)** | **Implemented** | 4-bit pair-packed `[rb][quad][16]` + `_mm_shuffle_epi8` + `_mm_maddubs_epi16` (16-way INT8 LUT); `16 KB` L1d 5-trit fallback | Thread pool pinned to physical cores (spin-barrier); align hot rows `64 B` | Uses `_mm256_zeroupper()` between AVX1 and SSE; gates sparse `W2^T` at `na * 5 <= d_ff * 2`; delivers battery-friendly local inference without dGPU wakeup |
| **Intel HD Graphics 4000 (`Gen7` OpenCL)** | **Implemented** *(Gen9+/Arc hypothetical)* | `T2+T3` Split-Byte SLM LUT (`9`-tile `720`-col in SLM) + `CL_MEM_USE_HOST_PTR` `4 KB`-aligned zero-copy | Persistent `1-WG` megakernel (`lws = 256`, `42.25 KB` SLM < `64 KB`) + `Burst` + `9.22 KB` multi-WG fallback | Eliminates `103/104` WDDM launches (`380–384 tok/s` `13M`, `109.8 tok/s` `110M`) at **`2.2%` CPU (`dGPU=NO`)** |
| **NVIDIA Kepler (`sm_35` GT 740M OpenCL/PTX)** | **Implemented** *(Maxwell+ hypothetical)* | `T2+T3` SLM LUT + `ld.global.nc.v4.u32` (`__ldg`) + **non-volatile** `shfl.down.b32`; specialized `2-SMX` megakernels | L2-coherent `atom_add` global barrier (`__global volatile int*`) + `n_steps` decode burst | Splits `FP32`/`Q4`/`T158` megakernels (`64`-reg limit -> `0` spills) |
| **x86-64 Modern (`AVX2` / `VNNI` / `AVX-512`)** | *Hypothetical* | Same pair layout promoted to 256-bit `_mm256_shuffle_epi8` (`32` rows/iter) or 512-bit `vpdpbusd` | `32`-row & `64`-row L2 tiling; `prefetcht0` ahead by `2` quads | Would widen `_mm256_cvtph_ps` (`8` scales/op) |
| **ARM64 (`NEON` / `SVE` — Apple M-series, Snapdragon, Pi)** | *Hypothetical* | Same `[rb][quad][16]` layout + `vqtbl1q_u8` (`tbl`) 16-byte in-register LUT + `vpaddl`/`vpadal` | `32`-row NEON pairs share LUT registers | `32` × 128-bit NEON regs may allow `4`-block (`64`-row) register unrolling |
| **Apple Silicon (`ANE` / `AMX` + `Metal`)** | *Hypothetical* | Primary focus on **Apple Neural Engine (`ANE`)** / `AMX` matrix blocks + `T2+T3` Metal GPU compute (`MTLStorageModeShared`) | CoreML / `ANE` graph dispatch or persistent Metal `simdgroup` command buffer | Prioritizes `ANE`/`AMX` for high useful-tokens-per-watt & minimal battery drain ahead of general-purpose GPU shader fallback |
| **Modern `NPU`s (`Qualcomm Hexagon`, `Intel/AMD XDNA`, `CoreML`/`NNAPI`)** | *Hypothetical* | Hardware INT4/INT8/ternary tensor arrays fed from Split-SoA weights | Graph-compiled async NPU dispatch overlapped with CPU embeddings/sampling | Targets sustained local responsiveness without thermal throttling or destroying laptop/handheld battery life |
| **AMD `GCN` / `RDNA` (`Vulkan` / `ROCm`)** | *Hypothetical* | `T2+T3` Split-Byte in `LDS` (`32 KB`–`64 KB`/CU), coalesced `uint4` loads aligned to `wave64` / `wave32` | `__ds_swizzle` / subgroup ballot reductions | Watch VGPR pressure on `RDNA` `wave32` |
| **RISC-V Vector (`RVV 1.0`, `vrgather`)** | *Hypothetical* | Pair-packed nibbles + `vrgather.vv` on `LMUL=1` / `LMUL=2` (`VLEN=128/256`) + `vwaddu`/`vwredsum` | `vsetvli` per row tile; `lut_u8` aligned to `VLEN/8` | Would need pairing across row groups to hide `vrgather` latency |

---

## 2B. Hypothetical CPU & Co-Processor Targets (Complementing On-Board GPUs)

> *Status: **Hypothetical / Unimplemented.** None of the targets below have been built or tested yet. Rather than replacing on-board GPUs, these CPU SIMD / co-processor notes (`AltiVec`, `Cell SPU`, `NEON`, `Jaguar`, `WASM`) are meant to work alongside 3D-API or fixed-function GPU offload (Sections 2C–2D) to utilize as much of the hardware as possible, using Shale's `bias = 63` `16`-entry `T158` LUT.*

| Hypothetical Target | Candidate SIMD ISA | Possible `pshufb` Analogue | Possible Horizontal Add | Memory / Endianness Consideration |
| :--- | :--- | :--- | :--- | :--- |
| **x86-64 Ivy Bridge *(Implemented Reference)*** | `SSSE3` + `AVX1` + `F16C` | `_mm_shuffle_epi8(lut, idx)` | `_mm_add_epi8(s0, s1)` -> `_mm_maddubs_epi16(pair, 1)` | Little-endian; shipped hybrid `n_blocks >= 9` kernel in [`src/backends/cpu/cpu_avx1.c`](../src/backends/cpu/cpu_avx1.c) |
| **PowerPC G4 / G5 & Xbox 360 / Wii U** | `AltiVec` / `VMX` / `VMX128` | `vec_perm(lut, lut, idx)` | `vec_adds` -> `vec_sum4s` | **Big-endian**: a loader would likely byte-swap `SilConfig`, `FP32` floats, and `FP16` `scales[]` at load time, while 1-byte packed `qs[]` arrays are endian-neutral |
| **PS3 Cell Broadband Engine (`SPU`)** | `Cell SPU` (`256 KB` LS) | `spu_shuffle(lut, lut, pattern)` | `spu_add` + `spu_sumb` | Could potentially stream `16`-row `qs` tiles into `256 KB` Local Store via double-buffered MFC DMA |
| **Android / Mobile CPU-Only (`NDK`)** | `ARMv8-A NEON` | `vqtbl1q_u8(lut, idx)` (`vtbl2_u8` `ARMv7`) | `vaddq_u8` -> `vpaddlq_u8` -> `vpadalq_u16` | Might bypass broken/missing vendor OpenCL/Vulkan drivers cleanly |
| **PS4 / Xbox One (`AMD Jaguar`)** | x86-64 `AVX1` + `SSSE3` + `F16C` | `_mm_shuffle_epi8(lut, idx)` | Same `16`-row `paddb` path | Little-endian `x86-64`; hardware ISA aligns directly with [`src/backends/cpu/cpu_avx1.c`](../src/backends/cpu/cpu_avx1.c) |
| **Nintendo Switch (`Tegra X1`)** | `ARMv8 Cortex-A57` (`NEON`) | `vqtbl1q_u8(lut, idx)` | `vaddq_u8` + `vpadalq_u8` | Might run CPU-only using `4` cores and `32` NEON registers |
| **Nintendo Wii (`PowerPC 750CL`)** | Scalar `PPC` + Paired-Singles | L1-cached `uint8_t[16]` / `256`-entry LUT | `ps_add` paired-single accumulation | Big-endian; `2.57 MB` active weights fits numerically inside Wii's `24 MB` `MEM1` SRAM |
| **Browser / Edge (`WebAssembly`)** | `WASM SIMD128` | `i8x16.swizzle(lut, idx)` | `i8x16.add` -> `i16x8.extadd_pairwise_u8x16` | Could potentially run multi-worker browser inference via `SharedArrayBuffer` |

Because Wave 13's `bias = 63` packing (`build_t158_int8_lut`) bounds every pair sum to `[1, 125]`, summing two LUT bytes remains unsigned `[2, 250] <= 255` without wraparound — a property that could translate directly to unsigned byte-add instructions on non-x86 ISAs if/when ported.

---

## 2C. Hypothetical 3D-API-Only GPU Targets (No Compute Libraries)

> *Status: **Hypothetical / Unimplemented.** Recorded as high-level concepts for devices whose GPUs lack OpenCL/CUDA/Vulkan Compute and expose only graphics pipelines (fragment/pixel shaders, textures, and FBO/MRT render targets).*

Because `.sil` Split-SoA stores `qs[]` and `scales[]` in contiguous `128`-byte rows, matrices might map onto immutable 2D textures paired with `RGBA32F`/`RGBA16F` framebuffer ping-pong passes (`4× MRT` emitting up to `16` channels/pixel):

| Hypothetical 3D API / Hardware Class | Possible Texture & FBO Mapping | Exploratory Ideas & Unknowns |
| :--- | :--- | :--- |
| **`OpenGL ES 3.0` / `WebGL 2.0`** *(Android Adreno/Mali, Browsers)* | `RGBA8UI` / `R32UI` weight textures + `R16F`/`R32F` `scales`; `RGBA32F` `4× MRT` FBOs | Might allow GPU offload without OpenCL/WebGPU using `texelFetch`, scissored `1`-px KV appends, and `4 B` reduced argmax readback |
| **`OpenGL 2.1` (`GLSL 120`) / `Direct3D 9` (`PS 3.0`) / `PS3 RSX`** | `RGBA8 UNORM` (`0..242`) weight textures + `256 × n_groups` `NEAREST` `R32F` LUT texture | Legacy GPUs without integer textures might sample `u_lut256` directly via TMU hardware (`0` integer ALU), subject to precision/driver checks |
| **`Direct3D 10/11` (PS `FL 10_0+`) / `Xbox 360 Xenos` / `Wii U GX2`** | `Texture2D<uint4>` (`80` trits/fetch) + `4× MRT` `RGBA32F` RTVs | Quad-width `[ceil(rows/4), K+1]` draws could mimic `Vec-LUT`; Xbox 360 `memexport` might bypass `10 MB` eDRAM resolves |
| **`OpenGL ES 2.0` + Extensions** *(Legacy Mobile)* | `RGBA8 UNORM` + `OES_texture_float` | Requires float FBO extensions (`EXT_color_buffer_float`); where float FBOs are absent, fixed-point GPU offload (Section 2D) would still be explored alongside CPU SIMD rather than leaving the GPU unused |
| **Fixed-Function / Pre-SM3.0 GPUs** *(Xbox `NV2A`, PS2 `GS`/`VU1`, GC/Wii `TEV`, `3DS PICA200`)* | Palette `CLUT`/`TLUT`, combiners, or vertex/vector units (`VS 1.1`/`VU1`) | Lacks `FP32` FBOs for `exp()`/`RMSNorm` -> would likely need a **CPU `FP32` + GPU GEMV hybrid** (Section 2D) |

Other speculative ideas for future 3D-API ports — such as Early-Z / `Hi-Z` `discard` culling for `ReLU^2` `W3` row skipping, or `64 -> 1` fragment argmax reductions — are unmeasured until an actual shader prototype is built and profiled.

---

## 2D. Hypothetical Sixth-Gen & Fixed-Function GPU Offload (Original Xbox, PS2, GameCube/Wii, 3DS)

> *Status: **Hypothetical / Unimplemented.** None of these console hybrids have been prototyped; precision, saturation, and DMA/readback overhead on real hardware remain unmeasured.*

On sixth-gen and handheld consoles lacking `SM 3.0` float render targets, `Shale-2M` (`~3 MB`) and `Shale-13M` (`~8.1 MB` total, `2.57 MB` active) fit within main RAM budgets. In principle, the host CPU could keep `FP32` `RMSNorm`, `RoPE`, `exp()` Softmax, `Q·K^T`, and row `scales[r]` scaling, while potentially exploring the console GPU for `T158` GEMV offload:

| Hypothetical Console Target | Memory / Endianness Fit | Candidate GPU / Vector Mechanism | Key Unverified Hypotheses & Risks |
| :--- | :--- | :--- | :--- |
| **Original Xbox** (`NV2A`, `Pentium III 733 MHz`) | `64 MB` **UMA DDR**, little-endian | `8`-stage Register Combiners (`DOT3`/signed) and/or dual `FP32` `VS 1.1` (`96` `float4` constants = `384` floats) | Whole `d = 320` vector fits inside `VS 1.1` constants; fixed-function pixel path would need careful overflow-free chunking or split-sign `RGBA8` packing |
| **PlayStation 2** (`GS` `4 MB` eDRAM + `VU0`/`VU1`, `EE`) | `32 MB` RDRAM, little-endian | `GS` `256`-entry `IDTEX8` `CLUT` palette + additive blend (`Cs + Cd`) and/or `VU1` (`16 KB` Mem, `ADD.xyzw`) | `IDTEX8` maps conceptually to `5`-trit `T-MAC` LUTs in `4 MB` eDRAM, or `VU1` could run `FP32` GEMV; `GS` readback speed (`RDRAM` stall) and `RGBA8` clamping require benchmarking |
| **GameCube (`Flipper`) & Wii (`Hollywood`)** | `24 MB` `1T-SRAM` (+ `64 MB` `MEM2`), big-endian | `CI8` `256`-entry `TLUT` + `16`-stage `S10` (`[-1024..+1023]`) `TEV` combiners | Signed `11-bit` `TEV` stages might accumulate small `80`-col chunks before `EFB` blend and CPU `Paired-Singles` rescaling, subject to `EFB` readback latency |
| **Nintendo 3DS** (`DMP PICA200`) | `6 MB` VRAM + `128 MB` FCRAM, little-endian | `4× FP24` programmable vertex shaders (`96` `float4` regs) + `6`-stage `TEV` | `2.57 MB` active weights fits inside `6 MB` VRAM, though fixed-point `TEV` precision and `FP24` vertex throughput are untested |

---

## 3. Five-Step Bring-Up Checklist for Any New Backend

1. **Format & Parity Reference**: Run `--verify` against existing CPU AVX1 reference logits; require `max_logit_err <= 0.00001` and **`100% EXACT`** greedy match over `12` steps before optimizing speed (or `<= 0.05` & `--eval` delta `< 0.1` PPL for INT8 approximate paths).
2. **Compiler & Spill Audit**: Inspect compiler assembly / PTXAS output (`-cl-nv-verbose` / `objdump` / Metal GPU counters) and confirm **`0` stack/local memory spills** in hot GEMV, Attention, and SGEMM kernels.
3. **Measure Raw Roofline vs Active Traffic & Efficiency**: Record active bytes/token (`sil_model_active_bytes`) vs measured DRAM bandwidth (`% HW BW`) across both small (`13M`) and memory-bound (`Stress-110M`) models, and on battery-powered modern targets track power efficiency (`tokens/watt`, battery drain, and avoiding unnecessary dGPU wakeups).
4. **Profile Kernel Buckets & Barriers**: Verify launch/sync overhead (`1-step` vs `Mega Burst`) and attention/SGEMM kernel shares before rewriting math.
5. **Run `--eval` Held-Out Suite**: Confirm final quantized/accelerated inference and training runs against `ValLoss`, `PPL`, `BLiMP (24)`, and `StoryCloze (24)` on strictly disjoint data.
