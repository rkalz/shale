# Shale Cross-Architecture Porting Playbook

Lessons distilled from **Waves 1–13** pushing zero-dependency LLM training and inference across a 2013 Ivy Bridge CPU (`AVX1`/`SSSE3`), a `64-bit DDR3` Kepler dGPU (`GT 740M`), a `4 KB` zero-copy `Intel HD 4000` iGPU, **CPU-only ISAs** (PowerPC/consoles/Android NDK/WASM), and **3D-API-only GPUs lacking compute libraries** (OpenGL/GLES/WebGL 2.0/D3D9–11 fragment & pixel shaders). Use this playbook when porting Shale's `SIL1` format and dual-path engines to another CPU ISA, game console, retro workstation, mobile SoC, iGPU, NPU, or discrete GPU. For full measurements of approaches we tested and rejected, reverted, or kept strictly opt-in, see [`DEAD-ENDS.md`](DEAD-ENDS.md).

---

## 1. Six Hardware-First Design Rules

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

---

## 2. Target Architecture Porting Matrix

| Architecture / Target | Primary Weight Layout & `T158` Lookup Primitive | Key Memory / Sync Primitive | Attention & Normalization Notes |
| :--- | :--- | :--- | :--- |
| **x86-64 Legacy (`SSSE3` / `AVX1` / `F16C`)** | 4-bit pair-packed `[rb][quad][16]` + `_mm_shuffle_epi8` + `_mm_maddubs_epi16` (16-way INT8 LUT); `16 KB` L1d 5-trit fallback | Thread pool pinned to physical cores (`WaitOnAddress` or spin-barrier); align hot rows `64 B` | Keep `_mm256_zeroupper()` between AVX1 and SSE; gate sparse `W2^T` at `na * 5 <= d_ff * 2` |
| **x86-64 Modern (`AVX2` / `VNNI` / `AVX-512`)** | Same pair layout promoted to 256-bit `_mm256_shuffle_epi8` (`32` rows/iter) or 512-bit `vpdpbusd` | `32`-row & `64`-row L2 tiling; `prefetcht0` ahead by `2` quads | Use `_mm256_cvtph_ps` (8 scales/op); keep NUMA pinning for `>1` socket |
| **ARM64 (`NEON` / `SVE` — Apple M-series, Snapdragon, Pi)** | Same `[rb][quad][16]` layout + `vqtbl1q_u8` (`tbl`) 16-byte in-register LUT + `vaddl`/`vpaddl` (or `vudotq_u32` on DotProd) | `32`-row NEON pairs share LUT registers (avoid spilling 32 `v0..v31` SIMD regs) | ARM64 gives 32 × 128-bit NEON regs -> unroll 4 × 16-row blocks (`64` rows) per LUT load |
| **Apple Silicon Metal (`M1`–`M4` Unified RAM)** | `T2+T3` Split-Byte (`uchar` loads, `threadgroup` `9 + 27` float LUT) or `ushort4` coalesced loads; no host/device copies (`MTLStorageModeShared`) | `simd_sum` / `simdgroup_barrier`; single persistent compute encoder (`n_steps` command buffer loop) | Unified LPDDR5/Ultra bandwidth (`100–800 GB/s`) flips bottlenecks from DRAM to ALU; keep `T2+T3` bank-free |
| **AMD `GCN` / `RDNA` (`Vulkan` / `ROCm`)** | `T2+T3` Split-Byte in `LDS` (`32 KB`–`64 KB`/CU), coalesced `uint4` loads aligned to 64-lane wavefront (`GCN`/`CDNA`) or `wave32` (`RDNA`) | `__ds_swizzle` / subgroup ballot reductions; persistent workgroups = CU count (`workgroupMemory`) | Watch VGPR count on `RDNA` (`wave32` halves LDS per thread compared to `wave64`) |
| **Intel iGPU / Arc (`Gen7`–`Xe2` OpenCL / Level Zero)** | `T2+T3` Split-Byte SLM LUT + `CL_MEM_USE_HOST_PTR` `4 KB`-aligned zero-copy (`HD 4000`–`Arc`) | Subgroup `intel_sub_group_shuffle` (Gen9+) or half-warp SLM reduction (`Gen7.5`); avoid huge WGs (`lws = 64–256`) | On Gen7/GT2 with `lws=1024`, keep SLM under `38 KB` so 2+ subslice threads stay resident |
| **Legacy NVIDIA (`Kepler sm_30`–`Maxwell sm_52`)** | `T2+T3` SLM LUT + `ld.global.nc.v4.u32` (`__ldg`) + **non-volatile** `shfl.down.b32`; specialized persistent megakernels (`2-SMX`) | L2-coherent `atom_add` global barrier (`__global volatile int*`) + multi-step `n_steps` decode loop | Never mix FP32/Q4/T158 in one megakernel (`64` reg limit); keep `0` local spills |
| **RISC-V Vector (`RVV 1.0`, `vrgather`)** | Pair-packed nibbles + `vrgather.vv` on `LMUL=1` / `LMUL=2` register groups (`VLEN=128/256`) + `vwaddu`/`vwredsum` | Single `vsetvli` per row tile (`vl = 16` or `32`); align `lut_u8` to `VLEN/8` | Pair LUT loads across 2+ row groups to hide `vrgather` multi-cycle latency on narrow pipes |

---

## 2B. CPU-Only & No-GPU-Compute Porting Blueprint (Consoles, PowerPC, Android NDK, WASM)

A central advantage of Shale's `16`-entry `bias = 63` in-register `T158` LUT (`build_t158_int8_lut` + 2-quad `paddb` accumulation in [`src/cpu_avx1.c`](../src/cpu_avx1.c)) is that it requires **zero FPU tensor cores, zero OpenCL/Vulkan compute shaders, and zero external math libraries** — only a single `16`-byte hardware table lookup (`pshufb` equivalent) and byte/short integer adds. Even `Shale-13M` (`2.57 MB` active weights/tok) fits cleanly inside tight console SRAM/RAM budgets.

### Cross-ISA 16-Byte LUT Equivalence Table

| Platform / Device Class | Primary SIMD ISA | `pshufb` 16-Byte LUT Instruction | Byte-Pair (`2`-Quad) Horizontal Add | Memory / Threading / Endianness Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **x86-64 Ivy Bridge (Reference)** | `SSSE3` + `AVX1` + `F16C` | `_mm_shuffle_epi8(lut, idx)` | `_mm_add_epi8(s0, s1)` -> `_mm_maddubs_epi16(pair, 1)` | Little-endian; hybrid `4`-block (`n_blocks >= 9`) + `2`-block microkernel (`1,112.93 tok/s` `13M`, `435.38 tok/s` `110M`) |
| **PowerPC G4 / G5 & Xbox 360 / Wii U** | `AltiVec` / `VMX` / `VMX128` | `vec_perm(lut, lut, idx)` | `vec_adds` (`uint8_t`, capped `<= 252`) -> `vec_sum4s` (`i32` partial sums!) | **Big-endian `.sil` byte-swap loader** (`SilConfig` `64 B`, FP32 `token_emb`/`rms_*`, FP16 `scales[]`; packed `qs[]` bytes stay **untouched**!) |
| **PS3 Cell Broadband Engine (`SPU`)** | `Cell SPU` (`128`-reg SIMD, `256 KB` LS) | `spu_shuffle(lut, lut, pattern)` | `spu_add` + `spu_sumb` (sum bytes into 16-bit/32-bit slots!) | Stream `16`-row `qs` tiles into `256 KB` Local Store via double-buffered MFC DMA (`13M` `q_bytes` streams `1` row-block = `~5.1 KB`/block across `6` SPUs) |
| **Android / Mobile CPU-Only (`NDK`)** | `ARMv8-A NEON` (even pre-`i8mm`/`DotProd`) | `vqtbl1q_u8(lut, idx)` (or `vtbl2_u8` on `ARMv7` 32-bit) | `vaddq_u8` -> `vpaddlq_u8` -> `vpadalq_u16` | Zero Vulkan/OpenCL driver dependency (sidesteps OEM Mali/Adreno compute bugs); pin workers to performance cores (`sched_setaffinity`) |
| **PS4 / Xbox One (`AMD Jaguar`)** | x86-64 `AVX1` + `SSSE3` + `F16C` | `_mm_shuffle_epi8(lut, idx)` | Identical to [`src/cpu_avx1.c`](../src/cpu_avx1.c) `--fast-int8` | Direct binary port of `src/cpu_avx1.c` using Orbis / Durango pthreads across `6–7` game-accessible CPU cores; `2.57 MB` fits in `4 MB` L2 slice |
| **Nintendo Switch (`Tegra X1`)** | `ARMv8 Cortex-A57` (`4` cores, `NEON`) | `vqtbl1q_u8(lut, idx)` | `vaddq_u8` + `vpadalq_u8` | Run CPU-only without NVN shader compilation; `32` NEON 128-bit regs allow `4`-block (`64`-row) register unrolling with zero stack spills |
| **Nintendo Wii (`PowerPC 750CL`)** | Scalar `PPC` + Paired-Singles (`ps_*`) | L1-cached `uint8_t[16]` scalar/paired unroll or `256`-entry FP32 LUT | `ps_add` paired-single accumulation (`2` FP32 lanes/cycle) | `2.57 MB` active weights fits comfortably inside Wii's **`24 MB` `MEM1` SRAM** (`64 MB` `MEM2` free for tokenizer/text buffers) |
| **Browser / Edge (`WebAssembly`)** | `WASM SIMD128` (`v128`) | `i8x16.swizzle(lut, idx)` | `i8x16.add` -> `i16x8.extadd_pairwise_u8x16` | Compile C99 + `simd128` (`clang --target=wasm32 -msimd128`); share model memory across `WebWorkers` via `SharedArrayBuffer` |

### Big-Endian `.sil` Loader Rules (PowerPC / Xbox 360 / PS3 / Wii)

All `.sil` disk files store scalars in little-endian order (`SIL1`), **but** packed weight arrays (`T158` `5-trit` `uint8_t` bytes, `Q4_0` nibble `uint8_t` bytes, and runtime-repacked `4`-bit pair `uint8_t` bytes) are single-byte arrays and require **zero** endianness swapping. A big-endian loader only byte-swaps multi-byte headers and float arrays at load time:

```c
static inline uint32_t sil_bswap32(uint32_t x) {
    return ((x >> 24) & 0xFFu) | ((x >> 8) & 0xFF00u) | ((x << 8) & 0xFF0000u) | (x << 24);
}
static inline uint16_t sil_bswap16(uint16_t x) { return (uint16_t)((x >> 8) | (x << 8)); }

// 1. Read 64-byte SilConfig -> bswap32 every int32_t/uint32_t/float field (magic becomes 0x314C4953u in BE host word).
// 2. token_emb, rms_final, rms_att, rms_ffn, (optional rms_sub_*): bswap32 each FP32 word in-place.
// 3. SilMatrix (T158 / Q4_0): fread(qs) verbatim (1-byte arrays are endian-neutral!), then bswap16(scales[0..s_count-1]).
```

> **Note on `bias = 63` Unsigned Overflow Safety**: In [`src/cpu_avx1.c`](../src/cpu_avx1.c), `build_t158_int8_lut` maps every pair sum to `[1, 125]` (`bias = 63`, max `|dx| = 62`, so `63 - 62 = 1` and `63 + 62 = 125`). Summing two LUT outputs (`s0 + s1`) produces an unsigned `uint8_t` in **`[2, 250]`** — strictly `<= 255` with zero wraparound, so **any** CPU ISA with 8-bit unsigned add + pairwise horizontal sum (`AltiVec vec_sum4s`, `Cell spu_sumb`, `NEON vpadalq_u8`, `WASM i16x8.extadd_pairwise_u8x16`) executes exact `T158` GEMV with zero branching.

---

## 2C. 3D-API-Only GPGPU Blueprint (Fragment / Pixel Shaders Without Compute Libraries)

Many devices — retro PowerPC workstations (e.g., G5 + Radeon X800 / GeForce 7800), older consoles (PS3 RSX, Xbox 360 Xenos, Wii U GX2), locked-down Android GPUs without OpenCL/Vulkan Compute, and WebGL-only browsers — expose **programmable fragment/pixel shaders, textures, and FBO/MRT render targets** even when compute queues (`CL_DEVICE_TYPE_GPU`, compute shaders, CUDA) do not exist.

### Core Pattern: Split-SoA Weight Textures + Zero-Integer `NEAREST` LUT Sampling

Because `.sil` separates quantized weights (`qs[]`) from scales (`scales[]`) in contiguous `128`-byte rows, every matrix maps directly to immutable 2D textures paired with floating-point framebuffer ping-pong targets (`RGBA32F` / `RGBA16F`):

1. **Integer-Capable 3D APIs (`GLES 3.0`, `WebGL 2.0`, `D3D10/11`, `GX2`)**: Upload `qs[]` (`[rows, padded_cols / 5]`) as `R8UI` / `RGBA8UI` (`texelFetch` reads `4` or `16` bytes = `20` or `80` trits per fetch) and `scales[]` as `R16F`/`R32F`. Store `T2+T3` partial sums (`9 + 27` floats/group) or `256`-entry `T158` sums in a tiny 2D `R32F` activation LUT texture (`[256, cols/5]`), and render a full-screen quad into `4× MRT` (`RGBA32F`) render targets emitting up to **`16` output channels per pixel** while reusing every fetched activation LUT texel across all `16` rows.
2. **Zero-Integer `NEAREST` LUT Trick (`OpenGL 2.1 / GLSL 120`, `GLES 2.0`, `D3D9 PS 3.0`, `PS3 RSX`)**: Legacy GPUs lacking integer textures or bitwise ops still execute `T158` LUT-GEMM with **zero integer ALU**! Upload `qs[]` (`0..242`) as an **`RGBA8 UNORM`** texture (`texel` returns `[b0/255, b1/255, b2/255, b3/255]`) and bind a **`NEAREST`-filtered `256 × n_groups` `R32F`/`LUMINANCE32F` LUT texture**:
   ```glsl
   // Legacy GLSL 120 / GLES 2.0 T158 5-trit LUT GEMV via TMU hardware (0 integer ops):
   vec4 q = texture2D(u_qs_unorm, vec2(u_group, v_row)); // 4 bytes = 20 trits in [0, 242/255]
   vec4 u = q * (255.0 / 256.0) + (0.5 / 256.0);         // Exact bin center in 256-wide LUT
   acc += texture2D(u_lut256, vec2(u.r, v_g0)).r + texture2D(u_lut256, vec2(u.g, v_g1)).r
        + texture2D(u_lut256, vec2(u.b, v_g2)).r + texture2D(u_lut256, vec2(u.a, v_g3)).r;
   ```
   Here the GPU's **Texture Mapping Unit (TMU)** decodes all `5` trits and sums them in a single `NEAREST` texture fetch.

### 3D-API Target Porting Matrix

| 3D API / Hardware Class | Weight & Scale Textures | Per-Token LUT & MRT Strategy | Caveats & Fallback Rule |
| :--- | :--- | :--- | :--- |
| **`OpenGL ES 3.0` / `WebGL 2.0`** *(Android Adreno/Mali, Browsers)* | `RGBA8UI` (`16` trits/fetch) or `R32UI`; `R16F`/`R32F` `scales` | `RGBA32F` `4× MRT` FBOs (`EXT_color_buffer_float`); `T2+T3` or `256`-wide LUT texture | Ideal when OpenCL/Vulkan Compute is absent or broken on vendor mobile drivers |
| **`OpenGL 2.1` (`GLSL 120`) / `Direct3D 9` (`PS 3.0`) / `PS3 RSX`** | `RGBA8 UNORM` (`20` trits/fetch); `LUMINANCE32F`/`R32F` `scales` | Zero-integer `256 × n_groups` `NEAREST` LUT texture + `4× MRT` `RGBA32F` FBOs | On PS3 (`RSX` G70-class + `256 MB` GDDR3), pair with `Section 2B` Cell `SPU` attention/LUT |
| **`Direct3D 10/11` (PS `FL 10_0+`) / `Xbox 360 Xenos` / `Wii U GX2`** | `Texture2D<uint4>` (`80` trits/fetch, exact `.sil` alignment); `Buffer<float>` | `4× MRT` `RGBA32F` RTVs (`16` rows/draw); **Xbox 360**: use `memexport` in vertex/pixel shader to scatter-write activations directly to DDR3 bypassing `10 MB` eDRAM | `memexport` avoids eDRAM resolve/copy stalls on every Transformer layer |
| **`OpenGL ES 2.0` + Extensions** *(Legacy Mobile)* | `RGBA8 UNORM` + `OES_texture_float` | Single `RGBA32F` RT (`EXT_color_buffer_float` required; `WEBGL_draw_buffers` for MRT) | If float render targets are unsupported by device, auto-fallback to `Section 2B` CPU `NEON` |
| **Fixed-Function / Pre-SM3.0 GPUs** *(Xbox `NV2A`, PS2 `GS`/`VU1`, GameCube/Wii `TEV`, `3DS PICA200`)* | `IDTEX8`/`CI8` `256`-entry `CLUT`/`TLUT` palette, `S10`/Reg Combiners, or `VS`/`VU` units | Lacks `FP32` FBOs for `exp()`/`RMSNorm` -> **offload `T158` GEMV to GPU, keep `FP32` norms/attention on CPU (`Section 2D`)** | Zero pixel-shader float precision loss while still saturating console VRAM/eDRAM bandwidth |

### Four Practical 3D-Pipeline Primitives for Transformers

1. **Scissored KV-Cache Append**: Allocate `k_cache` and `v_cache` as persistent `RGBA32F` textures (`[max_seq_len, (n_kv_heads * head_dim) / 4]` per layer). On step `pos`, write `K` and `V` directly into column `x = pos` via a `1`-pixel-wide `glScissor` / `Viewport` draw (`2× MRT`) — zero full-buffer copies.
2. **Two-Pass `4`-Byte Argmax Readback**: Never `glReadPixels` all `4096` logits (`16 KB` GPU->CPU stall). Run a `4096 -> 64` fragment max-index reduction followed by a `64 -> 1` draw into a `1×1` `R32F`/`RGBA32F` pixel (`4 B` readback, analogous to `argmax_batch_sm35`).
3. **Batched `K+1` Speculative Verify via Quad Width**: For speculative verification, simply expand the draw quad width from `1` pixel to `K+1` pixels (`[ceil(rows/4), K+1]`). Every weight fetch from `qs` stays hot in the TMU L1 cache across all `K+1` draft tokens simultaneously (`Vec-LUT` via rasterizer!).
4. **Exact `ReLU^2` Sparse `W3` Skipping via `discard` / Early-Z**: Write active FFN indices (`W1 xb > 0`) as `1.0` vs `0.0` depth (`gl_FragDepth` or `discard`) in an active-neuron mask pass, then render `W3` with **Early-Z / `Hi-Z` culling enabled** so inactive neurons skip `W3` weight texture fetches automatically.

---

## 2D. Sixth-Gen & Fixed-Function GPU Offload (Original Xbox, PS2, GameCube/Wii, 3DS)

Even **sixth-generation and handheld GPUs** lacking `SM 3.0` float render targets (`FP16`/`FP32` FBOs) can accelerate the `>90%` matrix-multiply bottleneck of `Shale-2M` (`~3 MB`) and **`Shale-13M-12K`** (`~8.1 MB` total, `2.57 MB/tok` active).

### The Hybrid Split Rule

Keep `RMSNorm`, `RoPE`, `exp()` Softmax, `Q·K^T` Attention, and per-row `scales[r]` rescaling in scalar/SIMD `FP32` on the host CPU over `d = 160..320` elements (`< 5%` of FLOPs), while **offloading `T158` ternary GEMV** to the console GPU's fixed-function combiners, hardware palette LUTs (`CLUT` / `TLUT`), and programmable vertex/vector units (`VS 1.1` / `VU1`):

| Console / Fixed-Function GPU | RAM & Endianness | Hardware `T158` Primitive | GPU Offload & Vertex/Vector Synergy |
| :--- | :--- | :--- | :--- |
| **Original Xbox** (`NVIDIA NV2A`, `233 MHz`, `Pentium III 733 MHz`) | `64 MB` **UMA DDR** (`6.4 GB/s`), **little-endian** (zero `.sil` byte-swap or PCIe copy) | **8-stage Register Combiners** (`EXPAND_NORMAL` signed `[-1,+1]` + `DOT3`) + additive blend | **`NV2A` Dual `FP32` Vertex Shaders (`VS 1.1`, `96` `float4` constants = `384` floats)**: hold the entire `Shale-13M` `d_model = 320` (`80` `float4`s) vector resident on-chip for `dp4` dot products; pair pixel-shader combiners with `SSE1` + `16 KB` L1d CPU norms/attention |
| **PlayStation 2** (`GS` `48 GB/s` `4 MB` eDRAM + `VU0`/`VU1`, `EE R5900`) | `32 MB` RDRAM (`3.2 GB/s`), **little-endian** (loads `.sil` verbatim) | **`GS` `256`-entry `IDTEX8` `CLUT` hardware palette** = **native `5`-trit `T-MAC`!** | Index `T158` bytes (`0..242`) directly into per-group `RGBA32` `CLUT` entries in `4 MB` eDRAM + hardware additive blend (`Cs + Cd`, `16` px/clk) — **AND/OR** run **`VU1`** (`16 KB` VU Mem + `VIF1` `XTOP` double-buffering) `4`-wide `FP32` `ADD.xyzw`/`MADD` GEMV microcode ahead of `EE` `16 KB` Scratchpad (`SPR`) norms (`rms_eps = 1e-5` / `--softcap` fit PS2 non-IEEE FPU cleanly) |
| **GameCube (`Flipper`) & Wii (`Hollywood`)** (`GX` + `PowerPC 750`) | `24 MB` `1T-SRAM` (+ `64 MB` `MEM2` Wii), **big-endian** (Section 2B bswap) | **`CI8` `256`-entry `TLUT` hardware palette** + **`16`-stage `S10` `TEV`** | Map `T158` bytes (`0..242`) through `CI8` `TLUT` into fixed-point sums accumulated inside `TEV`'s **signed `11-bit` (`S10`, `[-1024..+1023]`) registers** across `16` chained stages before `EFB` blend and compact `d_model` readback to PowerPC Paired-Singles (`ps_*`) |
| **Nintendo 3DS** (`DMP PICA200`, `4×` `FP24` VS + `6`-stage `TEV`) | `6 MB` VRAM + `128 MB` FCRAM, **little-endian** | **`4× FP24` Programmable Vertex Shaders** (`96` `float4` regs) + **`6`-stage `TEV`** | Run `d = 160` (`40` `float4`s) or `d = 320` (`80` `float4`s) `FP24` vertex shader GEMVs or `TEV` fixed-point combiners into `6 MB` VRAM (`2.57 MB` active weights fits entirely in VRAM) |

### Avoiding `8`-Bit Fixed-Point Saturation (`NV2A` / `GS` / `TEV`)

Because fixed-function `RGBA8` blenders clamp each channel to `[0, 255]`:
1. **Split-Sign `R+G` / `B+A` Encoding**: Encode positive partial sums into `R` (low byte) + `G` (carry/high bits) and negative partial sums into `B` + `A` across additive blend passes, subtracting `(pos - neg)` on CPU before multiplying by row `scales[r]`.
2. **Bounded `80`-Column Chunks**: Quantize activations dynamically per `80`-column block (identical to Wave 9/13 `--fast-int8`) so each tile's partial sum stays strictly within signed/unsigned integer bounds over `4–8` passes before CPU rescaling.

---

## 3. Five-Step Bring-Up Checklist for Any New Backend

1. **Format & Parity Reference**: Run `--verify` against existing CPU AVX1 reference logits; require `max_logit_err <= 0.00001` and **`100% EXACT`** greedy match over `12` steps before optimizing speed (or `<= 0.05` & `--eval` delta `< 0.1` PPL for INT8 approximate paths).
2. **Compiler & Spill Audit**: Inspect compiler assembly / PTXAS output (`-cl-nv-verbose` / `objdump` / Metal GPU counters) and confirm **`0` stack/local memory spills** in hot GEMV, Attention, and SGEMM kernels.
3. **Measure Raw Roofline vs Active Traffic**: Record active bytes/token (`sil_model_active_bytes`) vs measured DRAM bandwidth (`% HW BW`) across both small (`13M`) and memory-bound (`Stress-110M`) models.
4. **Profile Kernel Buckets & Barriers**: Verify launch/sync overhead (`1-step` vs `Mega Burst`) and attention/SGEMM kernel shares before rewriting math.
5. **Run `--eval` Held-Out Suite**: Confirm final quantized/accelerated inference and training runs against `ValLoss`, `PPL`, `BLiMP (24)`, and `StoryCloze (24)` on strictly disjoint data.
