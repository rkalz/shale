# Wave 13: CPU `SSSE3 INT8` Microkernel Sprint, `arch_flags` Ablations, `Muon` Crossover & `Shale-13M-12K` (`PPL = 9.71`)

Wave 13 pushed Shale simultaneously on four fronts: microarchitectural tuning of the CPU-only `--fast-int8` microkernel (critical for no-GPU-compute targets), backwards-compatible `arch_flags` (`--qknorm`, `--vres`, `--softcap`, `--seed`), a controlled `2,000`-step optimizer crossover study (`AdamW` vs `--subln` vs `--opt muon`), and scaling our flagship ternary model to **`12,000` steps (`PPL = 9.71`, single-digit perplexity on a 2013 GT 740M)**.

---

## 1. CPU `SSSE3 INT8` Microkernel Sprint (`src/cpu_avx1.c`)

To push CPU-only `T158` inference without GPU compute libraries, we ran five controlled A/B variants on the Ivy Bridge Core i5-3337U (`SSSE3` + `AVX1` + `F16C`):

| Variant | Key Design | `13M-6K` INT8 (`1T / 2T / 4T`) | `Stress-110M` INT8 (`1T / 2T / 4T`) | `max_logit_err` (`13M-6K`) | Disposition |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Wave 12 Baseline** (`2`-block `bias=127`) | Pair-packed `4`-bit LUT (`0..254`), `maddubs` every quad | `802.88 / 962.24 / 1169.68` | `253.67 / 392.19 / 407.99` | `0.072734` | Baseline |
| **Exp A** (`Port-5` even/odd split, `bias=127`) | Split even/odd quads to balance `pshufb` Port-5 pressure | `823.02 / 1011.53 / 1166.73` | `245.12 / 267.92 / 392.76` | `0.072734` | **Reverted** (`8` vs `6` uops regressed `110M`) |
| **Exp A2** (`4`-block `maddubs`, `bias=127`) | Share `lut_u8` across `4` row-blocks (`64` rows/iter) | `886.08 / 1222.70 / 1171.92` | `257.55 / 392.59 / 418.21` | `0.072734` | Superseded by `bias=63` |
| **Exp B** (`4`-block `bias=63` `2`-quad `paddb`) | Halve `maddubs` via `[2..250]` unsigned `paddb` pairs | `817.26 / 1091.36 / 1138.32` | `267.58 / 389.46 /` **`446.71`** | `0.104724` | Fast on wide `110M`, heavy on small `13M` |
| **Exp B2** (`2`-block `bias=63` `2`-quad `paddb`) | `2` row-blocks (`32` rows) + `bias=63` `2`-quad `paddb` | `869.48 / 1141.81 /` **`1216.89`** | `280.17 / 378.57 / 428.94` | `0.104724` | Fast on small `13M`, lighter ILP on `110M` |
| **Shipped Hybrid** (`n_blocks >= 9` gate) | `4`-block (`cols >= 720`), `2`-block (`< 720`), `bias=63` `paddb` | **`876.84 / 1112.93 / 988.25`** *(on `13M-12K`: `850.85 / 1138.09 / 1184.81`)* | **`289.98 / 366.46 / 435.38`** *(on `13M-12K`: `284.45 / 401.94 / 436.21`)* | `0.104724` (`13M-6K`) / `0.146488` (`13M-12K`) | **Shipped (`100% EXACT` `12/12`, `ValLoss 2.2725` vs `2.2729`)** |

```mermaid
xychart-beta
    title "Stress-110M CPU SSSE3 INT8 Throughput Across Wave 13 Variants (tok/s, 4T)"
    x-axis ["W12 Base", "Exp A (Split)", "Exp A2 (4B-127)", "Exp B (4B-63)", "Exp B2 (2B-63)", "Shipped Hybrid"]
    y-axis "Tokens / Sec" 350 --> 460
    bar [408.0, 392.8, 418.2, 446.7, 428.9, 436.2]
    line [408.0, 392.8, 418.2, 446.7, 428.9, 436.2]
```
*Series: **Bar 1 / Line 1** = `Stress-110M T158` `4T` INT8 throughput (`tok/s`).*

---

## 2. Backwards-Compatible `arch_flags` & Controlled `1,000`-Step `Shale-2M` Bake-Off

Wave 13 replaced `SilConfig.reserved[1]` at byte offset `0x3C` with `uint32_t arch_flags` (`SIL_FLAG_QKNORM = 1<<0`, `SIL_FLAG_VRES = 1<<1`, `SIL_FLAG_SOFTCAP = 1<<2`, cap `30.0f`) plus `--seed <U>`, implemented across OpenCL training ([`kernels/gk208_train.cl`](../kernels/gk208_train.cl), `--train-check`: `qk=0.000000`, `vres=0.000000`, `softcap=0.000004`), CPU `AVX1`/`INT8`, `Intel HD 4000`, and `GT 740M` Fused/Batched/2-SMX Megakernels (`100% EXACT`, `max_logit_err <= 0.000003` across all GPU backends).

Testing `Shale-2M` (`d=160, L=4`, `WSD`, `seed=1337`, `12 MB` `data/corpus.txt`, `1,000` steps) in a fair controlled ablation:

| Variant | Flags | Step `500` `ValLoss` (`PPL`) | Step `1000` `ValLoss` | Step `1000` `PPL` | `Top-1 / Top-5` | `BLiMP` / `Cloze` | Elapsed | Disposition |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ab_2m_base`** | Pre-Norm baseline | `3.8005` (`44.72`) | **`3.3892`** | **`29.64`** | `34.55% / 57.53%` | `18/24` / **`21/24`** | **`152.39s`** | **Best at `1,000` steps** |
| **`ab_2m_softcap`** | `--softcap` (`30.0 * tanh(z/30)`) | `3.7965` (`44.55`) | `3.3929` | `29.75` | `34.60% /` **`58.46%`** | **`19/24`** / `20/24` | `163.58s` | Opt-in (`-0.0040` at `500`, `+0.0037` final) |
| **`ab_2m_vres`** | `--vres` (`0.5*(v_l + v_0)`) | **`3.7788` (`43.76`)** | `3.3956` *(INT8 `3.3963`)* | `29.83` | **`35.73%`** `/ 57.78%` | `15/24` / `20/24` | `163.17s` | Opt-in (`-0.0217` at `500`, `+0.0064` final) |
| **`ab_2m_qknorm`** | `--qknorm` | `3.7970` (`44.57`) | `3.4078` | `30.20` | `34.84% / 57.48%` | `16/24` / `19/24` | `160.67s` | Opt-in (`+0.0186` final at `2M` width) |

*(Note: During cross-backend `--verify`, `ab_2m_qknorm` initially exposed a missing key writeback in `rope_kv_write_hd4000` and `rope_kv_batch_sm35` when computing QKNorm on `st->d_k`; patching both to store rotated `k` raised HD 4000 parity from `10.069454` mismatch to **`max_logit_err = 0.000002` `100% EXACT`**.)*

---

## 3. `2,000`-Step `SubLN` & `Muon NS5` Long-Horizon Crossover (`Shale-2M`)

Testing whether longer WSD horizons invert short-run rankings (`--size 2m --steps 2000 --qat --seed 1337`):

| Step | `AdamW` `ValLoss` (`PPL`) | `--subln` `ValLoss` (`PPL`) | `--opt muon` `ValLoss` (`PPL`) | Key Observation |
| :---: | :---: | :---: | :---: | :--- |
| **`500`** | `3.8005` (`44.72`) | `4.0088` (`55.08`, `+0.2083`) | **`3.7454` (`42.33`, `-0.0551`)** | `Muon` leads early; `SubLN` gates damp early gradients |
| **`1000`** | `3.4733` (`32.24`) | `3.6356` (`37.92`, `+0.1623`) | **`3.4061` (`30.15`, `-0.0672`)** | `Muon` widens plateau advantage |
| **`1500`** | `3.3225` (`27.73`) | `3.4125` (`30.34`, `+0.0900`) | **`3.2640` (`26.15`, `-0.0585`)** | `SubLN` gap halves vs `500`, still trails |
| **`2000`** | `3.0870` (`21.91`, `38.14%` Top-1, `17/24` BLiMP, `314.39s`) | `3.1802` (`24.05`, `38.29%` Top-1, **`20/24`** BLiMP, `338.11s`) | **`3.0458` (`21.03`, `39.47%` Top-1, `22/24` Cloze, `466.47s`)** | **`Muon` beats `AdamW` at every step (`-0.88` PPL)** at `1.48x` GPU time |

```mermaid
xychart-beta
    title "Shale-2M 2,000-Step Optimizer Crossover: Held-Out ValLoss (lower is better)"
    x-axis ["Step 500", "Step 1000", "Step 1500", "Step 2000"]
    y-axis "Validation Loss" 2.9 --> 4.1
    line [3.8005, 3.4733, 3.3225, 3.0870]
    line [4.0088, 3.6356, 3.4125, 3.1802]
    line [3.7454, 3.4061, 3.2640, 3.0458]
```
*Lines (top to bottom at Step 500): **Line 1** = `--subln` (`AdamW`), **Line 2** = Pre-Norm `AdamW`, **Line 3** = Pre-Norm `--opt muon` (`NS5`).*

---

## 4. `Shale-2M-6K` Draft & Flagship `Shale-13M-12K` Scaling (`60 MB` TinyStoriesV2)

Warm-starting from Wave 11 (`shale_2m_3k_best_fp32.sil`) and Wave 12 (`shale_13m_6k_best_fp32.sil`) onto `data/tinystories_train_60m.txt` (`62,914,560` bytes / `16,084,362` BPE tokens) with WSD decay:

| Milestone Model | Steps / Data | `ValLoss` (Exact / `INT8`) | `PPL` (Exact / `INT8`) | `Top-1 / Top-5` | `BLiMP` / `Cloze` | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Shale-2M-3K`** *(Wave 11)* | `3,000` (`12 MB`) | `2.9336` | `18.79` | `40.3% / 64.9%` | `21/24` / `21/24` | `464.1s` |
| **`Shale-2M-6K`** *(Wave 13)* | `+3,000` (`60 MB`, `lr=1e-3 -> 5e-5`, `seed=2674`) | **`2.7272` / `2.7272`** | **`15.29` / `15.29`** | `42.9% / 67.5%` | `19/24` *(INT8 `20/24`)* / **`23/24`** | `482.62s` |
| **`Shale-13M-3K`** *(Wave 5)* | `3,000` (`12 MB`) | `2.7256` / `2.7254` | `15.27` / `15.26` | `43.4% / 68.2%` | `18/24` / `23/24` | `2,466.2s` |
| **`Shale-13M-6K`** *(Wave 12)* | `+3,000` (`60 MB`, `lr=6e-4 -> 5e-5`) | `2.5032` *(CSV `2.4959`)* / `2.5028` | `12.22` | `46.3% / 71.8%` | `21/24` / `23/24` | `2,527.7s` |
| **`Shale-13M-12K`** *(Wave 13)* | `+6,000` (`60 MB`, `lr=4e-4 -> 2e-5`, `seed=4052`) | **`2.2729` / `2.2725`** | **`9.71` / `9.70`** | **`49.0% / 75.1%`** | `20/24` *(peak `22/24` @ `4K`)* / **`23/24`** | `5,014.60s` |

Notice how **`Shale-2M-6K` (`PPL = 15.29`, `Cloze = 23/24`)** nearly caught the entire **`Shale-13M-3K` (`PPL = 15.27`)** model at `6.5x` fewer parameters, while **`Shale-13M-12K`** crossed single-digit perplexity (**`PPL = 9.71`**, `9.70` under CPU `SSSE3 INT8`), with all `7` `--verify` backend tests passing `100% EXACT` (`CPU INT8 = 12/12`, `GT 740M Fused = 0.000006`, `2-SMX Megakernel = 0.000004`, `Burst 9/9`, `Intel HD 4000 = 0.000005`, `Speculative CPU+GT740M = 5/13`).

### Sample Greedy / Nucleus (`--temp 0.7 --top-p 0.9 --rep-pen 1.15`) Generations (`Shale-13M-12K` on `2-SMX Mega`)
- **Prompt `"Once upon a time, there was a little "` (`304.24 tok/s`, `120` tokens)**:
  > `er named Bob. He loved to eat carrots and play with his friends. One day, he found a big basket of corn in the garden. It was very big and had many seeds.`
  > `Bob went to his friend, Sam, to help him pick the perfect corn. He used a small cup of corn to make them look nice. Bob put some corn on top of the green corn, so Sam gave it to Tim. "Wow! You can use the new corn for me and your friends."`
- **Prompt `"Lily wanted to build a "` (`461.13 tok/s`, `101` tokens)**:
  > `igloo, so she used her big red car to make it zoom. She thought it would be fun to make the igloo feel better.`
  > `As Lily put on her blue hat, something unexpected happened! The eraser started to move! It was not just a little girl! It was just right for a little girl. Lily and the x-ray became best friends forever. And they played together every day, even though it was hard to be done.`
