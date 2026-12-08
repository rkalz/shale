# Wave-1 Architecture & Heterogeneous Inference Engines

Inspired by retro 1990s-hardware LLM inference (table lookups replacing floating-point multiplies) and modern BitNet b1.58 / T-MAC papers, Wave 1 built four independent execution backends that match bit-for-bit on argmax token output:

## 1. CPU AVX1 + F16C + SSE4.2 (`src/cpu_avx1.c`)
- Uses spin-barrier Win32 worker threads (`HIGH_PRIORITY_CLASS`, `timeBeginPeriod(1)`), with physical-core pinning (`LP 0` and `LP 2`) in 2T mode and full 4T Hyper-Threading support.
- Employs `_mm256_zeroupper()` on AVX1 exits and F16C `_cvtsh_ss()` hardware FP16->FP32 conversion.
- **T158-TMAC LUT Engine**: Instead of multiplying weights by activations, packs every 5 input activations `x[0..4]` into precomputed partial sums in L1 cache and indexes directly by packed ternary byte `[0..242]`. Zero floating-point multiplications in the inner GEMV loop!

## 2. NVIDIA GT 740M Fused `sm_35` PTX (`kernels/gk208_infer.cl`)
- Compiles OpenCL C with inline Kepler `sm_35` PTX (`ld.global.nc.v4.u32`, `shfl.down.b32`, `fma.rn.f32`, `cvt.f32.f16`).
- Uses 80-weight `uint4` coalesced loads (`16 bytes = 16 groups of 5 trits`) and batched `K`-token verification GEMM for speculative decoding.

## 3. NVIDIA GT 740M Persistent 2-SMX Megakernel (`gk208_megakernel`)
- The GT 740M has `2` SMX units (`1024` threads/SMX max) and pays ~`19 us` per WDDM kernel dispatch (dozens of kernels per token!).
- `gk208_megakernel` launches `2048` persistent threads (`2 x 1024`) **once per token** and synchronizes all layers, RoPE, GQA online-softmax attention, FFN, final RMSNorm, LM-head, and argmax via an L2-coherent atomic `global_sync` barrier (`bar_cnt` / `bar_gen`), eliminating ~100 host-to-GPU launch roundtrips per token.

## 4. Intel HD 4000 Zero-Copy (`kernels/hd4000_infer.cl`) & Heterogeneous Speculative Decoding
- Intel HD 4000 (`16` EUs, `64 KB` SLM) runs zero-copy `CL_MEM_USE_HOST_PTR` over the 4 KB page-aligned model weights.
- **Heterogeneous Speculative Decoding (`src/speculative.c`)**: Generates `K` draft tokens quickly on a tiny `2M` model running on either the i5-3337U CPU or Intel HD 4000 iGPU, then verifies all `K+1` tokens in a single batched pass on the GT 740M.
