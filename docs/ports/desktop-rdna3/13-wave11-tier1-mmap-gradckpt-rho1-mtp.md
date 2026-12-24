# Wave 11: Zero-Copy >2B-Token `mmap`, `--grad-ckpt`, Rho-1 Selective Token Loss & Curriculum `t+2` MTP

> **Branch**: `desktop-rdna3` (isolated from `main`)  
> **Hardware**: AMD Radeon RX 7900 XTX (`24 GB GDDR6`, `VK_KHR_cooperative_matrix`), Intel Core i7-13700K, `5 TB` USB3 HDD (`F:\shale-data\v7\`)  
> **Shaders**: `74 DXIL + 48 SPIR-V` (`OP_RHO_MASK` added; `OP_SCALE_ROWS_F16` extended with `per_tok=1`)  
> **Checkpoint Format**: `VK_CKPT_VERSION = 2` (backward-compatible reader for `v1`; explicit `pad_reserved` fixes 4-byte trailing padding alignment)

---

## 1. Upgrades Delivered

1. **Zero-Copy `>2B`-Token `.siltok` / `.silloss` `mmap` & Iterative Stage Controls (`src/core/platform.h`, `src/cli/main.c`, `src/backends/vulkan_wmma/vk_wmma_train.cpp`):**
   - Added cross-platform read-only `SilMmapFile` (`CreateFileMappingA`/`MapViewOfFile` on Windows — zero new PE imports; `mmap` on Linux/POSIX; clean fallback for `PORTABLE=1`) and shared `sil_fseek64`/`sil_ftell64` (removing duplicates in `src/compat/gguf.c`).
   - Lifted the `2B`-token cap in `load_tok_cache_mmap` and added optional `.silloss` (`SLLS` v1) mmap loading (`--rho-ref-loss`).
   - Added `--data-offset <U64>`, `--data-len <U64>`, `--lr-sched constant|decay` (`3` / `2`, stage-relative linear cooldown `lr -> min_lr` with no warmup), 64-bit `.siltok`/`.txt` `vk_load_eval_tail`, and final-step `.silckpt` saving so 12–24h stages chain seamlessly across the full `6.998B`-token `v7` pool.
   - Raised CLI `--seq-len` and `--max-seq` max clamps to `4096`.

2. **Activation Checkpointing (`--grad-ckpt`, `vk_wmma_train.cpp`):**
   - Factored per-layer transient activations into `VkLayerAct`; with `--grad-ckpt`, allocates only **1 shared `scratch_act`** plus compact per-layer inputs (`x_in` or `ar_p_att` for `AttnRes`), recomputing each layer's forward pass right before its backward pass (stopping before `w2`/residual commit so `v0_saved`, `d_in`, `d_tmp`, `d_p`, `d_ar_pool`, `dv0_acc`, and `ctx.f16_A` remain untouched).
   - Sized `ctx.f16_B/C/D` to body dimensions while only `ctx.f16_A` holds `[BS, V_pad]` dlogits (saving `~1.2 GB` VRAM at `BS=8192, V=32,768`).

3. **Rho-1-Style Selective Excess-Loss Masking (`--rho-keep`, `--rho-after`, `--rho-ref-loss`):**
   - Added single-workgroup, zero-CPU-sync `OP_RHO_MASK` (256-bin GPU histogram over `losses - ref_losses` with optional outlier trim `drop_top_frac=0.02` when running online without a reference `.silloss` file) and extended `OP_SCALE_ROWS_F16` with `per_tok=1`.
   - Exact kept-token count (`rho_kept_toks`) overrides `total_valid_toks` for gradient normalization (`inv_tok = 1 / rho_kept_toks`).

4. **Curriculum `t+2` Multi-Token Prediction Head (`--mtp`, `--mtp-weight`, `--mtp-warmup`):**
   - DeepSeek-V3-style auxiliary `t+2` head (`RMSNorm(x_f)`, `RMSNorm(emb(tok_{t+1}))`, `wh`/`we` projections in FP16, `RMSNorm`, shared tied `lm_head`, reusing `logits` & `f16_A/B` for zero extra vocab-sized VRAM).
   - Included in global grad-norm, AdamW optimizer step, and `VK_CKPT_VERSION=2` checkpoints (`--resume` validates `mtp_enabled` and consumes the full `sizeof(VkCkptHdr)` including explicit `pad_reserved`).

---

## 2. Observed Verification Results

### 2.1 Builds & Hardware Sanity Checks
- **Windows (`build_desktop.ps1`):** `0` warnings (`74 DXIL + 48 SPV`), PE imports clean (`KERNEL32.dll` + UCRT on `shale.exe`; `WS2_32.dll` + `KERNEL32.dll` + UCRT on `shale_monitor.exe`).
- **WSL2 (`SKIP_DXIL=1 bash scripts/desktop/build_desktop.sh`):** `0` warnings, `--self-test` **ALL PASS**.
- **Portable ISO C99 (`make PORTABLE=1 WERROR=1`):** `0` warnings, `--self-test` **ALL PASS**.
- **`shale.exe --self-test` & `--wmma-check`:** **ALL PASS**, including:
  - `VK 1-Pass Online OP_CE V=32768 (cap, mask)`: `loss_e=0.000001 dg16_e=0.00046`
  - `VK OP_RHO_MASK + SCALE_ROWS(per_tok) ref=0`: `kept=54/90 (stats=54) bad=0`
  - `VK OP_RHO_MASK + SCALE_ROWS(per_tok) ref=1`: `kept=54/90 (stats=54) bad=0`
  - `VK --grad-ckpt Exact Parity (6 steps, AttnRes+VRes+QKNorm+NorMuon)`: **`max_diff=0.0000000`**
  - `VK Wave 11 Combined Overfit (grad_ckpt+Rho-1+MTP+AttnRes+NorMuon)`: `loss 4.1839 -> 0.7617`, `mtp 4.1749 -> 0.7324` (`35,676.7 tok/s`)

### 2.2 Real `v7` `6,998,753,444`-Token Corpus Smoke & Resume Tests (`Shale-300M`, `V=32,768`, `F:\shale-data\v7\`)

All runs used `--grad-ckpt --rho-keep 0.70 --mtp --qat --qat-after 100 --opt normuon --qknorm --vres --softcap --attnres`:

| Test | Shape | Window (`offset` / `len`) | mmap Open | Loss Trajectory | MTP Trajectory | LR | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 (`steps 1..6`)** | `S=1024, B=4, ga=8` | `0 / 1B` | `0.0002s` (`0.0793s` cold) | `10.4022 -> 9.3075` | `10.4538 -> 9.0104` | `0.00025` (constant) | `12,608.0 tok/s` |
| **Stage 2 (`--resume`, `7..10`)** | `S=1024, B=4, ga=8` | `1B / 1B` | `0.0001s` | `9.0917 -> 8.6934` | `8.7830 -> 8.4250` | `0.00025 -> 0.00003` (decay) | `12,208.6 tok/s` |
| **`S=2048` Fit (`steps 1..4`)** | `S=2048, B=2, ga=8` | `2B / 1B` | `0.0002s` | `10.4089 -> 9.7449` | `10.4612 -> 9.5829` | `0.00025` (constant) | `9,724.9 tok/s` |

> [!NOTE]
> The Stage 2 `--resume` smoke test caught a real 4-byte trailing struct padding bug in `VkCkptHdr` v2 (`double prior_elapsed` aligned `VkCkptHdr` to 8 bytes after `int32_t mtp_enabled`, shifting loaded weights by 1 float and producing `NaN` at step 10). Adding explicit `int32_t pad_reserved` and reading `sizeof(VkCkptHdr) - v1_hdr_sz` resolved it completely.

---

## 3. Next Step (Wave 12)
Implement **Fine-Grained Sparse MoE** (`~1.5B–1.8B` total / `~300M` active; Layer 0 dense + Layers `1..L-1` `1` shared + `16` routed experts, top-2, aux-loss-free bias balancing for `NorMuon`) and launch `v7` Stage 1 (`12–24h`).
