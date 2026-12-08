# Shale Cross-Architecture Porting Playbook

Lessons distilled from **Waves 1–13** pushing zero-dependency LLM training and inference across a 2013 Ivy Bridge CPU (`AVX1`/`SSSE3`), a `64-bit DDR3` Kepler dGPU (`GT 740M`), a `4 KB` zero-copy `Intel HD 4000` iGPU, and CPU-only / console / PowerPC targets without GPU compute libraries. Use this playbook when porting Shale's `SIL1` format and dual-path engines to another CPU ISA, game console, retro workstation, mobile SoC, iGPU, NPU, or discrete GPU. For full measurements of approaches we tested and rejected, reverted, or kept strictly opt-in, see [`DEAD-ENDS.md`](DEAD-ENDS.md).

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

## 3. Five-Step Bring-Up Checklist for Any New Backend

1. **Format & Parity Reference**: Run `--verify` against existing CPU AVX1 reference logits; require `max_logit_err <= 0.00001` and **`100% EXACT`** greedy match over `12` steps before optimizing speed (or `<= 0.05` & `--eval` delta `< 0.1` PPL for INT8 approximate paths).
2. **Compiler & Spill Audit**: Inspect compiler assembly / PTXAS output (`-cl-nv-verbose` / `objdump` / Metal GPU counters) and confirm **`0` stack/local memory spills** in hot GEMV, Attention, and SGEMM kernels.
3. **Measure Raw Roofline vs Active Traffic**: Record active bytes/token (`sil_model_active_bytes`) vs measured DRAM bandwidth (`% HW BW`) across both small (`13M`) and memory-bound (`Stress-110M`) models.
4. **Profile Kernel Buckets & Barriers**: Verify launch/sync overhead (`1-step` vs `Mega Burst`) and attention/SGEMM kernel shares before rewriting math.
5. **Run `--eval` Held-Out Suite**: Confirm final quantized/accelerated inference and training runs against `ValLoss`, `PPL`, `BLiMP (24)`, and `StoryCloze (24)` on strictly disjoint data.
