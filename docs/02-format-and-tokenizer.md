# Split-SoA `.sil` Format & Byte-Level BPE Tokenizer

## 1. Split-SoA Binary Weight Format (`SIL1`)

Traditional GGUF-style Array-of-Structs (`[scale, packed_weights]` interleaved inside each block) breaks GPU 128-bit memory coalescing across warps. Shale uses **Split Structure-of-Arrays (Split-SoA)** aligned cleanly to 128-byte cache lines and 4096-byte OS memory pages (`_aligned_malloc(..., 4096)`). *(For the exact byte-by-byte binary layout, header offsets, and quantization bit-packing spec, see [`SIL-FORMAT.md`](SIL-FORMAT.md).)*

```mermaid
flowchart TD
    HDR["SilConfig Header (64 Bytes, Magic SIL1, Version 1)"] --> EMB["token_emb [V x d_model] (FP32, 4 KB aligned)"]
    EMB --> RMSF["rms_final [d_model] (FP32)"]
    RMSF --> LMH["lm_head [V x d_model] (FP32 / Q4_0 / T158, Split-SoA)"]
    LMH --> LAYERS["n_layers x SilLayer"]
    LAYERS --> NORMS["Layer Norms: rms_att, rms_ffn (+ optional SubLN weights)"]
    LAYERS --> MATS["7 Weight Matrices: wq, wk, wv, wo, w1, w3, w2"]
    MATS --> QS["Contiguous qs Array (128B row-aligned: Q4_0 4-bit nibbles or T158 5 trits/byte = 80 weights/uint4)"]
    MATS --> SC["Separate scales Array (64x uint16 FP16 = 128B aligned)"]
```

- **All quantized nibbles/trits** (`qs`) are stored in one contiguous array padded per row to multiples of 128 bytes.
- **All FP16 block/row scales** (`scales`) are stored in a separate contiguous array padded to multiples of 64 `uint16_t`s (128 bytes).
- Benefits:
  - GPU warps issue contiguous `ld.global.nc.v4.u32` (128-bit read-only texture cache loads) across `qs` without striding past embedded FP16 scale headers.
  - Intel HD 4000 uses `CL_MEM_USE_HOST_PTR` on 4 KB-aligned host buffers for **true zero-copy** DMA access over shared system DDR3.

### Supported Quantizations

| Mode | Packing Layout | Bits / Weight | Primary Strength |
| :--- | :--- | :---: | :--- |
| **`FP32`** | Standard 32-bit float | `32.00 bpw` | Reference baseline & training master weights |
| **`Q4_0`** | 32 weights/block (16 bytes packed 4-bit nibbles `[-8..+7]`) + 1 FP16 scale/block | `4.50 bpw` | Saturates GPU coalesced `uint4` loads cleanly |
| **`T158`** | BitNet b1.58 ternary `{-1, 0, +1}`, 5 trits/byte (`3^5 = 243 <= 256`), 16 bytes = 80 weights per `uint4` + 1 FP16 row scale | `1.60 bpw` | Zero-multiply LUT-GEMM (T-MAC) on CPU & minimal DRAM footprint on GPU |

## 2. Byte-Level BPE Tokenizer

- **Vocabulary Size**: `4096` tokens (`256` base bytes + `<EOS> = 0` special handling / `3,839` learned merges saved in `models/tokenizer.silbpe`).
- **Corpus**: `TinyStoriesV2-GPT4-valid.txt` (`22,502,601` bytes).
  - Default training slice: first `12 MB` -> **`3,205,936` tokens**.
  - Held-out evaluation slice: `64 KB` starting at byte offset **`15 MB`**, strictly disjoint from the default training slice.
