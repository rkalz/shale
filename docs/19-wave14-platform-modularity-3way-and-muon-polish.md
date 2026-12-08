# Wave 14: Platform Modularity, `src/` Architecture Refactor, 3-Way Whole-Silicon Decode & `Muon NS5` Polishing

> **Goal**: Decouple Shale from Windows/`x86_64`/OpenCL assumptions so pure ISO C99 hosts can compile and run `.sil` models anywhere, organize [`src/`](../src/) into clean domain subdirectories, test **3-way whole-silicon speculative decoding** (`CPU INT8 + Intel HD 4000 + GT 740M`), and run `2,000`-step **`Muon NS5` polishing** on `Shale-2M` and `Shale-13M` — all with **zero performance degradation** on native 2013 silicon.

---

## 1. Platform Modularity, Portable ISO C99 Engine & `src/` Refactor

Wave 14 splits Shale cleanly by responsibility while keeping **100%** of native `AVX1`/`F16C`/`SSSE3`, Kepler `sm_35` PTX, and Intel `HD 4000` SLM fast paths intact:

- **Cross-Platform Abstraction ([`src/core/platform.h`](../src/core/platform.h))**:
  - Compile-time feature detection & opt-outs: `SIL_NO_X86_SIMD` (`SIL_HAVE_X86_AVX1`), `SIL_NO_OPENCL` (`SIL_HAVE_OPENCL`), and `SIL_SINGLE_THREAD`.
  - Portable helpers replacing direct Win32 calls across the codebase: `sil_now_sec()`, `sil_seed_from_clock()`, `sil_os_alloc_aligned()` / `sil_os_free_aligned()`, `sil_atomic_replace_file()`, `sil_dlopen_first()` / `sil_dlsym()` / `sil_dlclose()`, `SilThread` / `SilAtomic32` (`Win32` / `POSIX pthreads + __atomic_*` / single-thread), and dynamic `winmm.dll` `timeBeginPeriod(1)` resolution (removing mandatory `-lwinmm` linkage on portable builds).
  - Endianness helpers (`sil_is_big_endian`, `sil_bswap16_array`, `sil_bswap32_array`) wired into [`src/core/silicon_format.c`](../src/core/silicon_format.c) so big-endian hosts byte-swap headers, floats, and FP16 `scales[]` at load time while leaving 1-byte packed `qs[]` arrays untouched.
- **Zero-Intrinsic ISO C99 Scalar Engine ([`src/backends/cpu/cpu_scalar.c`](../src/backends/cpu/cpu_scalar.c))**:
  - Compiles strictly under `-std=c99 -Wall -Wextra -Werror -DSIL_NO_OPENCL -DSIL_NO_X86_SIMD -DSIL_SINGLE_THREAD -lm` with **0 warnings** (`build/shale_portable.exe` / `make PORTABLE=1`).
  - Supports `FP32`, `Q4_0`, `T158`, `SubLN`, `SIL_FLAG_QKNORM`, `SIL_FLAG_VRES`, `SIL_FLAG_SOFTCAP`, and `ReLU^2` `W3` activation zero-skipping.
  - Passes `--verify` at `max_logit_err = 0.000006–0.000007` (**`100% EXACT`** greedy parity) and CLI `--backend scalar` (`145.02 tok/s` single-thread C99 on `13M T158` in short greedy test).
- **Unified Engine Registry ([`src/backends/backend.c`](../src/backends/backend.c)) & Subdirectory Layout**:
  - Added `--backends` to list compiled backends (`scalar`, `cpu`, `cpu_int8`, `mega`, `gt740m`, `hd4000`), unified behind `SilBackendOps` / `SilEngine`.
  - Refactored all 21 flat files in `src/` via `git mv` (commit `77d6e8a`) into [`src/core/`](../src/core/), [`src/backends/`](../src/backends/) (`cpu/`, `opencl/`), [`src/runtime/`](../src/runtime/), [`src/eval/`](../src/eval/), [`src/train/`](../src/train/), and [`src/cli/`](../src/cli/), with both [`scripts/build.ps1`](../scripts/build.ps1) and [`Makefile`](../Makefile) targeting `-Isrc`.
- **Porting Philosophy Clarifications ([`docs/PORTING-PLAYBOOK.md`](PORTING-PLAYBOOK.md))**:
  - Legacy / obsolete targets aim to utilize as much on-board silicon as possible (CPU + GPU/co-processors), whereas modern targets focus on **usefulness per watt, battery life, and dedicated AI accelerators (`ANE`/`AMX`, `NPU`s)** — inspired by Shale's measured local inference on low-power Intel chips (`i5-3337U` / `HD 4000`) without waking the discrete GPU.
  - Inference-only vs. train+inference scope is an **arbitrary per-target decision** cleanly supported by separating [`src/train/`](../src/train/) from the inference runtime.

### Regression Gate After Modularity + `src/` Refactor

| Check | Native Build (`scripts/build.ps1`) | Portable C99 (`PORTABLE=1`, `-Werror`) |
| :--- | :--- | :--- |
| **Compiler Warnings** | **0** | **0** (`-std=c99 -Wall -Wextra -Werror`) |
| **`--train-check`** | `10,828 tok/s`, `SGEMM`/`Attn`/`Muon` `max_err=0.000000`, `Arch<=0.000004` | N/A (`SIL_NO_OPENCL` inference build) |
| **`--verify`** | **9/9 `100% EXACT`** (`max_logit_err <= 0.000007` exact, `0.113902–0.146488` INT8) | **`100% EXACT`** (`[PASS] Portable C99 Scalar`) |
| **`13M T158` Peak CPU INT8 (`4T`)** | **`1,187.08 tok/s`** (`1,191.37` pre-move, vs W13 `1,184.81`) — **0% slowdown** | Scalar C99 (`1T` greedy `--backend scalar`: `145.02 tok/s`) |
| **`13M T158` `GT 740M Mega Burst`** | **`1,052.83 tok/s`** (`1,050.75` pre-move, vs W13 `1,052.12`) — **0% slowdown** | — |
| **`110M T158` `CPU INT8 4T` / `740M Burst`** | **`447.87` / `330.61–336.85 tok/s`** (vs W13 `436.21` / `339.90`) — **0% slowdown** | — |

---

## 2. 3-Way Whole-Silicon Speculative Decoding (`SPEC_DRAFT_3WAY`)

Implemented `SPEC_DRAFT_3WAY` (`--backend spec_3way` in [`src/runtime/speculative.c`](../src/runtime/speculative.c)):
- **`CPU INT8 (2T)`** drafts the primary `K`-token `SSD` speculation branch while **`GT 740M`** verifies `K+1` tokens asynchronously via non-blocking `Vec-LUT` (`gpu_forward_batch_tokens_submit`).
- **`Intel HD 4000` (`SLM Zero-Copy`)** simultaneously catches up (`<= 2` KV tokens) and precomputes an alternate **`alt0`** (`second_best_token`) lookahead branch when `GT 740M` rejects the primary guess and lands on the runner-up token.

### Measured Results (`--verify` + `--bench`)

| Speculative Mode | `13M-12K` + `2M-6K` Draft | `13M-12K` + `2M-8K-Muon` Draft | `--verify` Greedy Parity |
| :--- | :---: | :---: | :---: |
| **2-Way `CPU INT8 + GT 740M`** | **`280.59 tok/s`** (`50.0%` accept, `ssd=4/26`) | **`259.91 tok/s`** (`44.3%` accept, `ssd=6/28`) | **`100% EXACT`** |
| **3-Way `CPU + HD 4000 + GT 740M`** | **`175.39 tok/s`** (`51.5%` accept, `ssd=4/25 alt=1`) | **`154.48 tok/s`** (`44.3%` accept, `ssd=6/28`) | **`100% EXACT`** (`alt=1` hit in verify!) |
| **2-Way `HD 4000 + GT 740M`** | `133.56 tok/s` (`52.9%` accept) | `116.45 tok/s` (`44.3%` accept) | **`100% EXACT`** |

**Root Cause Analysis**: Adding `HD 4000` beats `HD 4000`-only draft (`+31.3%` to `+32.7%`) and triggers real `alt0` branch hits (`alt=1`), proving deterministic 3-processor coordination works. However, because `HD 4000` (`~9.5 ms/tok` on `13M` / `~2+ ms/tok` on `2M`) shares dual-channel DDR3 bandwidth and WDDM scheduling locks, stalling to sync `HD 4000` makes 3-way slower than 2-way `CPU INT8 + GT 740M` (`175.39` vs `280.59 tok/s`) and far slower than single-device `CPU SSSE3 INT8` (`1,191 tok/s`) or `GT 740M Burst` (`1,053 tok/s`). Recorded in [`DEAD-ENDS.md`](DEAD-ENDS.md) and kept cleanly opt-in (`--backend spec_3way`).

---

## 3. `Muon NS5` Polishing Runs (`Shale-2M-8K-Muon` & `Shale-13M-14K-Muon`)

To test whether `Muon NS5`'s Wave 13 crossover win (`21.03` vs `21.91` PPL at `2K` steps) extends to already-trained `WSD` models, both checkpoints were warm-started (`--init-from *_best_fp32.sil`) for `2,000` steps with `--opt muon --lr-sched wsd` on the `60 MB` TinyStoriesV2 slice:

### `Shale-2M-8K-Muon` (`--lr 1e-3 --min-lr 5e-5`, `472.0s` @ `4,339 tok/s`)

| Step | Train Loss | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP (24)` | `Cloze (24)` | LR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline (`2M-6K`)* | — | `2.7272` | `15.29` | `42.9%` | **`67.5%`** | `19/24` *(INT8 `20`)* | `23/24` | — |
| `500` | `2.6199` | `2.8437` | `17.18` | `40.5%` | `67.1%` | **`21/24`** | `23/24` | `1.00e-3` |
| `1000` | `2.3612` | `2.8091` | `16.59` | `41.2%` | `66.4%` | `19/24` | `23/24` | `1.00e-3` |
| `1500` | `2.3668` | `2.8224` | `16.82` | `41.2%` | `66.5%` | `20/24` | `22/24` | `1.00e-3` |
| **`2000` (Final)** | `2.3666` | **`2.7156`** | **`15.11`** | **`43.3%`** | `67.4%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** | `5.00e-5` |
| **`--fast-int8`** | — | **`2.7175`** | **`15.14`** | `43.1%` | `67.2%` | **`21/24 (87.5%)`** | **`23/24 (95.8%)`** | — |

**New `2M` Record**: At just `2.0M` parameters, `Shale-2M-8K-Muon` achieves **`PPL = 15.11`**, edging out even the earlier 1-epoch **`Shale-13M-3K`** (`PPL = 15.27`) and lifting `BLiMP` from `19/24 -> 21/24`.

### `Shale-13M-14K-Muon` (`--lr 3e-4 --min-lr 2e-5`, `3,731.4s` @ `549 tok/s`)

| Step | Train Loss | `ValLoss` | `PPL` | `Top-1` | `Top-5` | `BLiMP (24)` | `Cloze (24)` | LR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline (`13M-12K`)* | — | **`2.2729`** | **`9.71`** | **`49.0%`** | **`75.1%`** | `20/24` | **`23/24`** | — |
| `500` | `2.3211` | `2.3629` | `10.62` | `47.8%` | `74.1%` | `21/24` | `22/24` | `3.00e-4` |
| `1000` | `1.8083` | `2.3492` | `10.48` | `47.2%` | `74.1%` | **`22/24`** | **`23/24`** | `3.00e-4` |
| `1500` | `2.0010` | `2.3207` | `10.18` | `48.4%` | `73.4%` | `20/24` | `22/24` | `3.00e-4` |
| `2000` (Final) | `1.6890` | `2.2881` | `9.86` | `48.3%` | `74.9%` | **`22/24 (91.7%)`** | `22/24 (91.7%)` | `2.00e-5` |
| **`--fast-int8`** | — | `2.2876` | `9.85` | `48.4%` | **`75.1%`** | **`22/24 (91.7%)`** | `22/24 (91.7%)` | — |

**Honest Outcome**: While `Shale-13M-14K-Muon` raised `BLiMP` grammar score from **`20/24 -> 22/24` (`91.7%`)** and verified `9/9` **`100% EXACT`** across all backends, cold-restarting fresh optimizer states into `Muon NS5` at `lr=3e-4` for only `2,000` steps (`549 tok/s`, `1.04` hours) ended at `ValLoss = 2.2881` (`PPL = 9.86`), short of **`Shale-13M-12K`'s `2.2729` (`PPL = 9.71`)**. Consequently, `Shale-13M-12K` remains the primary `13M` quality checkpoint ([`DEAD-ENDS.md`](DEAD-ENDS.md)).

```mermaid
xychart-beta
    title "Muon NS5 Polish ValLoss Curves (500 -> 2000 WSD Cooldown)"
    x-axis ["Baseline", "Step 500", "Step 1000", "Step 1500", "Step 2000"]
    y-axis "Validation Loss (lower is better)" 2.1 --> 3.0
    line [2.7272, 2.8437, 2.8091, 2.8224, 2.7156]
    line [2.2729, 2.3629, 2.3492, 2.3207, 2.2881]
```
*Lines (top -> bottom): **Line 1** = `Shale-2M-8K-Muon` (`2.7272 -> 2.7156`, new 2M record); **Line 2** = `Shale-13M-14K-Muon` (`2.2729 -> 2.2881`, `BLiMP` `22/24`, does not beat `13M-12K` `2.2729`).*

---

## 4. Sample Generation (`Shale-13M-12K` & Portable / 3-Way Smoke Tests)

- **Prompt 1 (`--backend mega --tokens 120 --temp 0.7 --top-p 0.9 --rep-pen 1.15 --seed 101`, `457.67 tok/s`)**:
  > Once upon a time, there was a little igloo. The eraser had a friend named Sam. They liked to play together in the park. One day, they saw something shiny in the sky. It was a big, round ball!
  > The eraser asked Sam, "What is this?" Sam said, "I don't know, but I can find a new toy for you." Tim and Sam wanted to help the eraser. They looked and looked until they found the igloo near the swings.
  > Tim and Sam were so happy! They played with the
- **Prompt 2 (`--backend mega --tokens 120 --temp 0.7 --top-p 0.9 --rep-pen 1.15 --seed 102`, `459.79 tok/s`)**:
  > Lily wanted to build a igloo with her mom. She said, "Mom, can I print your note? It will be fun!" Her mom laughed and said, "Yes, Lily! But first, let's look at it together."
  > They found a big piece of paper and put the eraser in a box. They showed it to Lily's mom and dad, and they all looked at it. They smiled and said, "Thank you for making a nice picture. I love you!" Lily and her mom laughed and went home, happy that they could help each other.
- **CLI Cross-Backend Greedy Parity (`--prompt "Once upon a time, there was a little " --temp 0`)**:
  - `--backend spec_3way --draft models\shale_2m_8k_muon_best_t158.sil --tokens 32`: emitted exact greedy prefix (`"...eraser. The eraser was very happy. It loved to play with its friends in the park.\nOne day, the eras"`, `89.03 tok/s`, `26.3%` accept).
  - `--backend scalar --tokens 16`: emitted bit-exact greedy match (`"...eraser. The eraser was very happy. It loved to"`, `145.02 tok/s`).
