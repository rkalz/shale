# Shale `.sil`, `.silckpt`, and `.silbpe` Binary Format Specification

`.sil` (`SIL1`) is Shale's bespoke, zero-dependency **Split Structure-of-Arrays (Split-SoA)** weight format defined in [`src/silicon_format.h`](../src/silicon_format.h) and [`src/silicon_format.c`](../src/silicon_format.c). All multi-byte fields are **little-endian IEEE-754 / two's-complement**, matching native x86-64 / Kepler / Ivy Bridge memory representation so files stream cleanly without byte-swapping or external parser libraries.

---

## 1. Design Rationale: Why Split-SoA `.sil` vs. Interleaved GGUF

Standard GGUF `Q4_0` packs each 32-weight block as `[uint16_t scale (2B), uint8_t nibbles[16] (16B)]` (**18 bytes per block**). Because `18` is not divisible by `16`, GPU warps loading `uint4` (128-bit) vectors straddle cache lines and cannot issue clean coalesced `ld.global.nc.v4.u32` texture loads across consecutive weights.

`.sil` eliminates this hardware penalty via three layout guarantees:

1. **Separated `qs` and `scales` arrays (128-byte aligned)**: Quantized nibbles/trits live in one contiguous `qs` buffer (`128 B` row-aligned), while all FP16 scales live in a separate `scales` buffer (`64 * uint16_t = 128 B` aligned). GPU warps stream pure 128-bit `uint4` chunks with zero header striding.
2. **Dense Base-3 `T158` (`5` trits/byte = `1.60 bpw`, `80` weights per `uint4`)**: Packs `3^5 = 243 <= 256` states per byte with one FP16 scale per matrix row, mapping 1:1 to 256-entry L1 LUT lookups on CPU AVX1 (`T-MAC`) and `__constant uint T158_TRITS[243]` in OpenCL SLM.
3. **4 KB OS Page Alignment (`_aligned_malloc(..., 4096)`)**: In-memory buffers align to 4096-byte pages so Intel HD Graphics 4000 maps host buffers directly via `CL_MEM_USE_HOST_PTR` zero-copy without driver bounce buffers.

---

## 2. On-Disk `.sil` Binary Layout (`SIL_VERSION = 1`)

```mermaid
flowchart TD
    CFG["SilConfig Header (64 Bytes, Magic 0x314C4953 'SIL1', Version 1)"] --> EMB["token_emb [vocab_size x d_model] (FP32)"]
    EMB --> RFN["rms_final [d_model] (FP32)"]
    RFN --> LMH["lm_head SilMatrix [vocab_size, d_model]"]
    LMH --> LYR["Loop l = 0 .. n_layers - 1"]
    LYR --> RN["rms_att [d_model] + rms_ffn [d_model] (FP32)"]
    RN --> SLN{"cfg.use_subln != 0?"}
    SLN -->|"Yes (--subln)"| RSUB["rms_sub_att [n_heads * head_dim] + rms_sub_ffn [d_ff] (FP32)"]
    SLN -->|"No (0)"| W7
    RSUB --> W7["7 SilMatrix Blocks: wq, wk, wv, wo, w1, w3, w2"]
    W7 --> QF["FP32 (0): rows * cols floats | Quantized (1 or 2): qs[q_bytes] bytes + scales[s_count] uint16"]
```

### `SilConfig` 64-Byte Header (`#pragma`-free natural C alignment = `64` bytes)

| Byte Offset | Size | C Type | Field | Description / Valid Values |
| :---: | :---: | :--- | :--- | :--- |
| `0x00` | `4` | `uint32_t` | `magic` | `0x314C4953u` (`"SIL1"` in little-endian ASCII) |
| `0x04` | `4` | `uint32_t` | `version` | `1u` (`SIL_VERSION`) |
| `0x08` | `4` | `int32_t` | `vocab_size` | Vocabulary size (e.g., `4096`) |
| `0x0C` | `4` | `int32_t` | `d_model` | Hidden width (`160` for `2M`, `320` for `13M`, `768` for `110M`) |
| `0x10` | `4` | `int32_t` | `n_layers` | Number of transformer blocks (`4`, `10`, `12`) |
| `0x14` | `4` | `int32_t` | `n_heads` | Query heads (`5`, `10`, `12`) |
| `0x18` | `4` | `int32_t` | `n_kv_heads` | Key/Value GQA heads (`1`, `2`, `4`) |
| `0x1C` | `4` | `int32_t` | `head_dim` | Dimension per head (`32`, `64`) |
| `0x20` | `4` | `int32_t` | `d_ff` | `ReLU^2-GLU` inner dimension (`480`, `960`, `2048`) |
| `0x24` | `4` | `int32_t` | `max_seq_len` | Maximum context length (`256`) |
| `0x28` | `4` | `float` | `rope_theta` | RoPE base frequency (e.g., `10000.0f`) |
| `0x2C` | `4` | `float` | `rms_eps` | RMSNorm epsilon (e.g., `1e-5f`) |
| `0x30` | `4` | `int32_t` | `quant_type` | `0` = `FP32`, `1` = `Q4_0`, `2` = `T158` |
| `0x34` | `4` | `int32_t` | `tied_embeddings` | `1` if `lm_head` shares trained `token_emb`, else `0` |
| `0x38` | `4` | `int32_t` | `use_subln` | `0` = Pre-Norm (v1 backwards-compatible); `1` = BitNet `SubLN` (`--subln`) |
| `0x3C` | `4` | `uint32_t` | `arch_flags` | Bitmask (`0` in pre-Wave-13 models): `SIL_FLAG_QKNORM` (`1<<0`), `SIL_FLAG_VRES` (`1<<1`), `SIL_FLAG_SOFTCAP` (`1<<2`, cap `30.0f`) |

> **Backwards Compatibility**: `use_subln` (`0x38`) and `arch_flags` (`0x3C`) occupy the former `reserved[0..1]` slots (always `0` in earlier `.sil` files), so all pre-Wave-13 checkpoints load and verify bit-identically under `SIL_VERSION = 1`.

---

## 3. Weight Tensors & `SilMatrix` Quantization Encoding

Right after `SilConfig`:
1. **`token_emb`**: `vocab_size * d_model` × `float` (always `FP32` for fast direct row gather without per-step dequantization).
2. **`rms_final`**: `d_model` × `float` (`FP32`).
3. **`lm_head`**: `SilMatrix(vocab_size, d_model, cfg.quant_type)`.
4. **For each layer `l = 0 .. n_layers - 1`** (let `q_dim = n_heads * head_dim`, `kv_dim = n_kv_heads * head_dim`):
   - `rms_att`: `d_model` × `float`
   - `rms_ffn`: `d_model` × `float`
   - *(Only if `cfg.use_subln != 0`)* `rms_sub_att`: `q_dim` × `float`
   - *(Only if `cfg.use_subln != 0`)* `rms_sub_ffn`: `d_ff` × `float`
   - `wq`: `SilMatrix(q_dim, d_model)`
   - `wk`: `SilMatrix(kv_dim, d_model)`
   - `wv`: `SilMatrix(kv_dim, d_model)`
   - `wo`: `SilMatrix(d_model, q_dim)`
   - `w1`: `SilMatrix(d_ff, d_model)` (`ReLU^2` gate)
   - `w3`: `SilMatrix(d_ff, d_model)` (up projection)
   - `w2`: `SilMatrix(d_model, d_ff)` (down projection)

### Inside Each `SilMatrix(rows, cols, quant_type)`

Let `align_up(v, a) = (v + a - 1) & ~(a - 1)`:

| Field / Serialization | `SIL_QUANT_FP32` (`0`) | `SIL_QUANT_Q4_0` (`1`) | `SIL_QUANT_T158` (`2`) |
| :--- | :--- | :--- | :--- |
| **`padded_cols`** | `cols` | `align_up(cols, 32)` | `((cols + 79) / 80) * 80` (`16 B` = 1 `uint4`) |
| **Raw `qs` payload** | `rows * cols` × `float` | `rows * (padded_cols / 2)` bytes | `rows * (padded_cols / 5)` bytes |
| **Serialized `qs` bytes (`q_bytes`)** | `rows * cols * 4` *(on disk)*; RAM padded to `128 B` | `align_up(rows * (padded_cols / 2), 128)` | `align_up(rows * (padded_cols / 5), 128)` |
| **Scale count (`s_count`)** | `0` (`scales` omitted on disk) | `align_up(rows * (padded_cols / 32), 64)` | `align_up(rows, 64)` |
| **Disk write order** | `f32[rows * cols]` | `qs[q_bytes]` then `scales[s_count]` (`uint16_t` IEEE-754 FP16) | `qs[q_bytes]` then `scales[s_count]` (`uint16_t` IEEE-754 FP16) |

#### `Q4_0` Encoding & Decode (`32` weights / block)
- **Quantize**: For each block `b` of `32` weights in row `r`:
  1. `amax = max_{i=0..31} |w[i]|` (zero for `col >= cols`), `d = amax / 7.0f`, stored as IEEE-754 FP16 in `scales[r * nb + b]` and re-read as `d_q = fp16_to_fp32(scales[...])`.
  2. For each pair `(2k, 2k+1)` (`k = 0..15`):
     `q = clamp(round(w / d_q), -8, 7)`, `u = q + 8` (`0..15`), packed as `qs[b * 16 + k] = (u_even & 0x0F) | ((u_odd & 0x0F) << 4)`.
- **Decode**: `w_even = ((byte & 0x0F) - 8) * d_q`, `w_odd = (((byte >> 4) & 0x0F) - 8) * d_q`.

#### `T158` Encoding & Decode (`5` trits / byte, row-wise `absmean`)
- **Quantize**: For each row `r`:
  1. `gamma = max((sum_{c=0..cols-1} |w[r, c]|) / cols, 1e-7f)`, stored as IEEE-754 FP16 in `scales[r]`, `inv_g = 1.0f / fp16_to_fp32(scales[r])`.
  2. For each 5-weight group `(c + 0..4)` (`c = 0, 5, ..., padded_cols - 5`):
     Each weight maps to ternary code `t in {0, 1, 2}` meaning `{-1, 0, +1}`:
     - `v = w * inv_g`: if `v > 0.5f` -> `t = 2` (`+1`); else if `v < -0.5f` -> `t = 0` (`-1`); else -> `t = 1` (`0`). Padding (`c + k >= cols`) encodes `t = 1` (`0`).
     - Packed byte `B = t0 + 3*t1 + 9*t2 + 27*t3 + 81*t4` (`0 <= B <= 242`).
- **Decode**: Extract base-3 digits `t_k = (B / 3^k) % 3`, signed weight `= ((float)t_k - 1.0f) * fp16_to_fp32(scales[r])`.

```c
// Reference T158 byte decode:
float gamma = fp16_to_fp32(scales[r]);
uint32_t code = qs[r * (padded_cols / 5) + group_idx]; // 0..242
for (int k = 0; k < 5; k++) {
    int trit = (int)(code % 3u) - 1; // -1, 0, +1
    code /= 3u;
    float w = (float)trit * gamma;
}
```

---

## 4. Companion Binary Files (`.silckpt` & `.silbpe`)

### Training Checkpoint (`.silckpt`) — Defined in [`src/train.c`](../src/train.c)
Atomic checkpoint written via `*.silckpt.tmp` + `MoveFileExA(..., MOVEFILE_REPLACE_EXISTING)`:
1. **`SilCkptHeader`**: `magic = 0x4B434C53u` (`"SLCK"`), `version = 1u`, `SilConfig cfg`, `int32_t step`, `int32_t total_steps`, `int32_t qat_t158`, `int32_t lr_sched`, `uint32_t rng_state`, `double best_val_loss`, `double total_elapsed_sec`.
2. **Parameters**: Full FP32 triples `[w, m, v]` (weights + AdamW first/second moments) in order:
   - `p_emb` (`[V, d_model]`), `p_rms_final` (`[d_model]`)
   - Per layer `l = 0 .. n_layers - 1`: `rms_att`, `rms_ffn`, *(optional `rms_sub_att`, `rms_sub_ffn` if `cfg.use_subln != 0`)*, `wq`, `wk`, `wv`, `wo`, `w1`, `w3`, `w2`.

### Tokenizer Table (`.silbpe`) — Defined in [`src/bpe.h`](../src/bpe.h) / [`src/bpe.c`](../src/bpe.c)
- `uint32_t magic = 0x31455042u` (`"BPE1"`), `int32_t vocab_size` (default `4096`), `int32_t num_merges`, followed by `uint16_t merge_left[num_merges]` and `uint16_t merge_right[num_merges]`. ID `0` is reserved for `<EOS>`, IDs `1..256` represent raw bytes `0x00..0xFF`, and IDs `257..vocab_size-1` hold learned BPE merges.
