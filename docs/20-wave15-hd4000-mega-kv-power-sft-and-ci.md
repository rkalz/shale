# Wave 15: HD 4000 `1-WG` Megakernel (`380 tok/s` @ `2.2%` CPU), `KV-FP16/INT8`, `--bench-power`, `Shale-13M-15K` (`PPL = 9.34`), `--sft`, & Cross-Platform `--self-test` CI

> **Goal**: Execute the four-part Wave 15 roadmap (`2 -> 3 -> 1 -> 4`) spanning: (1) unlocking **Intel HD Graphics 4000** throughput via persistent `1-WG` SLM megakernels, (2) runtime ergonomics & battery/CPU efficiency (`--ctx`, hardware `F16C` `KV-FP16` / `SSE4.1` `KV-INT8`, `--seed`, `--bench-power`), (3) pushing model quality & utility (**`Shale-13M-15K` `PPL = 9.34`**, prompt-masked `--sft`, `--size 25m`, `--chat-fmt`), and (4) self-contained `--self-test` verification and cross-platform CI (`GCC`/`Clang` Linux + Windows MinGW).

---

## 1. Phase 1 — Unlocking Intel HD Graphics 4000 Throughput (`3.68x` on `13M`, `2.66x` on `110M`)

Previously, Intel HD Graphics 4000 (`Gen7`, `16` EUs, `64 KB` SLM, `12.59 GB/s` `4 KB` zero-copy) lagged far behind its memory roofline (`103–120 tok/s` on `13M`, `41–50 tok/s` on `110M`) because:
1. Per-kernel Shared Local Memory (`SLM`) buffers over-allocated (`49.15 KB` / workgroup -> only `1` active workgroup on the `64 KB` SLM), starving EU occupancy.
2. Each transformer token dispatched `104` separate WDDM OpenCL kernel launches for `13M` (`10` layers × ~`10` dispatches + final RMSNorm/LM Head), paying ~`10 ms/tok` in Windows WDDM host launch & synchronization latency.

Wave 15 solved both bottlenecks in [`kernels/hd4000_infer.cl`](../kernels/hd4000_infer.cl) and [`src/backends/opencl/gpu_engine.c`](../src/backends/opencl/gpu_engine.c):
1. **SLM Tile Reduction (`49.15 KB -> 9.22 KB`)**: Shrinking per-workgroup SLM tiles lets multiple workgroups co-reside inside Gen7's `64 KB` SLM, lifting the multi-dispatch `SLM Zero-Copy` path immediately from `103.28` (`W14`) to **`162.63–175.19 tok/s`** (`+57%–70%`) with zero algorithm changes.
2. **1-Workgroup Persistent Megakernels (`hd4000_megakernel_{t158,q4,fp32}`)**: A single `256`-thread (`lws = 256`) workgroup stays resident on the iGPU for all `L` transformer layers (`42.25 KB` SLM < `64 KB`), eliminating **`103` of `104` WDDM launches**:
   - Holds `x[d]`, `xb[d]`, `q[d_q]`, `k[d_kv]`, `v[d_kv]`, and a **`9`-tile (`720`-col) `T2+T3` SLM LUT** directly inside fast on-chip SLM (`barrier(CLK_LOCAL_MEM_FENCE)` instead of global driver fences).
   - Computes `5:1` GQA attention with **online softmax** inside SLM (zero global `d_att` buffer -> supports arbitrary `--ctx` context lengths up to `4096`).
   - Wraps sequential greedy decoding in **`hd4000` `1-WG Mega Burst`** (`gpu_forward_tokens_mega`), eliminating per-token WDDM readback/launch stalls completely.

### Measured HD 4000 & Heterogeneous Speculative Results (`--verify` + `--bench`)

| Benchmark (`2M-8K-Muon` draft, `13M-12K` & `Stress-110M` targets) | Wave 14 Baseline | `SLM Zero-Copy` (`9.22 KB`) | **`1-WG Megakernel`** | **`1-WG Mega Burst`** | Gain vs Wave 14 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`13M T158` (`Intel HD 4000`)** | `103.28 tok/s` | `162.63` *(P2 `175.19`)* | **`254.71–261.00`** (`5.4%–5.6%` BW) | **`380.32 tok/s`** *(P2 `384.17`)* (`2.63 ms`) | **3.68x** |
| **`Stress-110M T158` (`Intel HD 4000`)** | `41.19 tok/s` | `41.19–47.49` | **`79.11–86.34`** | **`108.67–109.77 tok/s`** (`12.4%` BW) | **2.66x** |
| **`Stress-110M Q4_0` (`Intel HD 4000`)** | `33.52 tok/s` | `33.52–33.76` | **`40.45–40.49`** | **`41.68–41.72 tok/s`** (`13.3%` BW) | **1.24x** |
| **Speculative `HD 4000 + GT 740M`** | `116.45 tok/s` | — | **`169.41–170.44 tok/s`** | — | **+46.4%** |
| **Speculative `3-Way Whole-Silicon`** | `154.48 tok/s` | — | **`179.46–183.35 tok/s`** | — | **+18.7%** |

All HD 4000 paths pass `--verify` with **`100% EXACT`** greedy parity (`T158`: `13/13`, `max_err = 0.000004`; `Q4_0`: `8/8`, `max_err = 0.000021`; `FP32`: `8/8`, `max_err = 0.000080`).

---

## 2. Phase 2 — Long Context (`--ctx`), `KV-FP16`/`KV-INT8`, `--seed`, & `--bench-power`

To make local inference both memory-lightweight and battery-aware on portable hardware without sacrificing compatibility:
- **`--ctx <32..4096>`**: Runtime context-length override across CPU Scalar, CPU AVX1, GT 740M, and HD 4000 (dynamically reallocating RoPE trig tables and attention scratchpad buffers).
- **Hardware-Accelerated KV Cache Quantization (`--kv fp32|fp16|int8`)**:
  - `SIL_KV_FP16`: `uint16_t` keys/values packed/unpacked via Ivy Bridge **`F16C`** intrinsics (`_mm256_cvtps_ph` / `_mm256_cvtph_ps`) on CPU AVX1 (`--verify`: `max_logit_err = 0.000439–0.000741`, `12/12 100% EXACT`) and bit-exact IEEE-754 software helpers on Portable C99 Scalar (`max_logit_err = 0.004942`, `12/12 100% EXACT`). Cuts KV RAM **`2.0x`**.
  - `SIL_KV_INT8`: Symmetric per-(head, position) `int8_t` + `float` scale (`absmax / 127.0f`), dequantized via **`SSE4.1`** `_mm_cvtepi8_epi32` + `_mm_cvtepi32_ps` (`--verify`: `max_logit_err = 0.013414–0.017088`, `12/12 100% EXACT`). Cuts KV RAM **`3.6x`**.

| `Shale-13M` KV Config (`L=10, H_kv=2, hd=32`) | `ctx = 256` | `ctx = 512` | `ctx = 1024` | `--verify` Parity |
| :--- | :---: | :---: | :---: | :--- |
| **`KV-FP32`** (`--kv fp32`) | `1.25 MB` | `2.50 MB` | `5.00 MB` | Reference |
| **`KV-FP16`** (`--kv fp16`, `F16C`) | `0.62 MB` | `1.25 MB` | `2.50 MB` (`2.0x`) | `12/12 100% EXACT` (`max_err = 0.000439–0.000741`) |
| **`KV-INT8`** (`--kv int8`, `SSE4.1`) | `0.35 MB` | `0.70 MB` | `1.41 MB` (`3.6x`) | `12/12 100% EXACT` (`max_err = 0.013414–0.017088`) |

- **Long-Context `--generate` Smoke Checks**: `--backend cpu_int8 --kv fp16 --ctx 512` (`107.85 tok/s` short story), `--backend cpu_int8 --kv int8 --ctx 1024 --tokens 512` (**`960.62 tok/s`**), `--backend hd4000 --ctx 512` (`137.70 tok/s`).

### Battery & CPU-Utilization Telemetry (`--bench-power models\shale_13m_12k_best_t158.sil 2`)

Measured with [`src/core/platform.h`](../src/core/platform.h) `sil_process_cpu_sec()` + OS power state (`Host Power State: AC Online`):

| Backend (`Shale-13M T158`, `2s` Sustained Loop) | Throughput | Latency | `CPU_util` | `tok / CPU-s` | `dGPU` Awake? | Efficiency Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CPU AVX1 (1T)` / `(2T)` / `(4T)`** | `343.88` / `405.92` / `434.23` | `2.91` / `2.46` / `2.30 ms` | `100.0%` / `199.2%` / `395.1%` | `343.9` / `203.7` / `109.9` | **NO** | Exact FP32 LUT |
| **`CPU SSSE3 INT8 (1T)` / `(2T)` / `(4T)`** | `509.45` / **`589.33`** / `564.48` | `1.96` / **`1.70`** / `1.77 ms` | `96.0%` / `198.2%` / `397.6%` | `530.7` / `297.4` / `142.0` | **NO** | Fastest CPU (`1T` best CPU-efficiency) |
| **`CPU INT8 (2T, KV-FP16 ctx512)`** | `400.69 tok/s` | `2.50 ms` | `195.9%` | `204.5` | **NO** | `2.0x` KV savings |
| **`CPU INT8 (2T, KV-INT8 ctx512)`** | `386.31 tok/s` | `2.59 ms` | `198.3%` | `194.8` | **NO** | `3.6x` KV savings |
| **`Intel HD 4000 (1-WG Mega)`** | `166.92 tok/s` | `5.99 ms` | **`7.0%`** | **`2,375.1`** | **NO** | iGPU-only `1-step` |
| **`Intel HD 4000 (1-WG Burst)`** | **`384.17 tok/s`** | **`2.60 ms`** | **`2.2%`** | **`17,749.3`** | **NO** | **Best efficiency (`dGPU=NO`, 98% idle CPU!)** |
| **`GT 740M (2-SMX Mega)`** | `581.94 tok/s` | `1.72 ms` | `94.5%` | `615.7` | YES | Wakes discrete GPU |
| **`GT 740M (2-SMX Burst)`** | **`1,073.94 tok/s`** | **`0.93 ms`** | `98.7%` | `1,088.6` | YES | Peak raw speed (`dGPU=YES`) |

```mermaid
xychart-beta
    title "Wave 15 Efficiency Snapshot (13M T158 --bench-power): tok/s vs CPU Efficiency"
    x-axis ["CPU INT8 1T", "CPU INT8 2T", "HD4K 1-WG Mega", "HD4K 1-WG Burst", "GT740M Burst"]
    y-axis "Tokens / Sec" 0 --> 1150
    bar [509.5, 589.3, 166.9, 384.2, 1073.9]
    line [509.5, 589.3, 166.9, 384.2, 1073.9]
```
*Series: **Bar 1 / Line 1** = Sustained `tok/s`; **`Intel HD 4000 1-WG Burst`** achieves **`384.17 tok/s`** at just **`2.2%` CPU utilization** (**`17,749.3 tok/CPU-s`**) without powering on the discrete `GT 740M` (`dGPU = NO`).*

---

## 3. Phase 3 — Model Quality: `Shale-13M-15K` (`PPL = 9.34`), Prompt-Masked `--sft`, `--size 25m`, & `--chat-fmt`

### A. Single-Digit Perplexity Push: `Shale-13M-15K` (`ValLoss = 2.2347 | PPL = 9.34`)

Rather than cold-restarting the optimizer (which caused Wave 14's `13M-14K-Muon` run to drift slightly up from `2.2729 -> 2.2881`), we resumed [`models/shale_13m_12k.silckpt`](../src/train/train.c) directly with preserved **`AdamW` 1st/2nd moments** and a lower late-stage WSD decay (`6000 -> 9000` steps, `--lr 2.5e-4 --min-lr 2e-5`, `1,167 tok/s`, `7,635.2s` cumulative):

| Step | Train `PPL` (Cumulative) | Held-Out `ValLoss` | Held-Out `PPL` | `Top-1` | `Top-5` | `BLiMP (24)` | `StoryCloze (24)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6000` *(Wave 13 `13M-12K`)* | — | `2.2729` | `9.71` | `49.0%` | `75.1%` | `20/24` | `23/24 (95.8%)` |
| `6500` | — | `2.3385` | `10.37` | — | — | `21/24 (87.5%)` | `22/24` |
| `7000` | — | `2.3109` | `10.08` | `49.5%` | — | **`22/24 (91.7%)`** | `23/24 (95.8%)` |
| `7500` | — | `2.3214` | `10.19` | — | — | `22/24 (91.7%)` | `22/24` |
| `8000` | — | `2.2955` | `9.93` | — | `75.3%` | `21/24` | `23/24 (95.8%)` |
| `8500` | — | `2.2416` | `9.41` | `49.5%` | **`76.0%`** | `20/24` | `23/24 (95.8%)` |
| **`9000` (`Shale-13M-15K` Best)** | — | **`2.2347`** | **`9.34`** | **`49.6%`** | `75.7%` | `19/24 (79.2%)` | **`23/24 (95.8%)`** |
| **`9000` (`CPU-INT8` `--fast-int8`)** | — | **`2.2357`** | **`9.35`** | **`49.7%`** | **`75.9%`** | `19/24 (79.2%)` | **`23/24 (95.8%)`** |

### B. Prompt-Masked `--sft`, `--size 25m`, & `--chat-fmt`

- **Prompt-Masked `--sft` ([`kernels/gk208_train.cl`](../kernels/gk208_train.cl), [`src/train/train.c`](../src/train/train.c), [`src/cli/main.c`](../src/cli/main.c))**:
  - Added a 5-line mask in `cross_entropy_fwd_bwd`: when `tgt < 0 || tgt >= V`, the kernel outputs zero loss and zeros `d_logits[row]`.
  - Added `load_sft_dataset()` in `src/cli/main.c` parsing `User:` / `Assistant:` blocks separated by blank lines into `(x, tgt)` sequences of `S=128`, masking `User:\n...\nAssistant:\n` prompt tokens with `-1` and training strictly on assistant tokens + trailing `EOS` (`BPE_EOS_ID = 0`).
  - Added **`--size 25m`** (`d=448, L=12, H=14, H_kv=2, hd=32, ff=1280`, default `lr=5e-4, seed=3026`) and **`--chat-fmt`** (`--chat` enables it by default), wrapping prompts in `"User: <prompt>\nAssistant:\n"` and stopping cleanly on `EOS` or `"\nUser:"`.
- **`Shale-13M-SFT` Proof-of-Concept Run**:
  - Initialized from `shale_13m_15k_best_fp32.sil` and fine-tuned for `300` QAT steps (`--sft --qat --lr 3e-4 --min-lr 3e-5`, `258.5s` @ `1,188 tok/s`) over a small `93`-pair local proof-of-concept `User:`/`Assistant:` corpus (`data/shale_sft.txt`, kept untracked).
  - Masked train loss dropped **`5.0788 -> 0.0155`**, held-out TinyStories eval measured `ValLoss=2.7418 | PPL=15.52 | Top1=43.3% | Top5=70.0% | BLiMP=20/24 (83.3%) | Cloze=23/24 (95.8%)`, `--verify` passed **`13/13` `100% EXACT`**, and `--chat-fmt` produced clean `EOS`-terminated responses across both `cpu_int8` (`kv=fp16`) and `hd4000`:
    - `"Who are you?"` (`cpu_int8`, `kv=fp16`, `ctx=512`): *"I am Shale, a tiny language model built in pure C and OpenCL for efficient local inference."* (`33` tok, `671.04 tok/s`).
    - `"Write a short story about a brave little dog."` (`hd4000`, `ctx=512`): *"Once upon a time, there was a little brown dog named Max..."* (`78` tok, `92.53 tok/s`).
    - `"Why is the sky blue?"` (`cpu_int8`, `kv=fp16`, `ctx=512`): *"Sunlight scatters in the air around Earth, and blue light scatters more than red light, making the sky look blue."* (`29` tok, `618.36 tok/s`).
  - *Scope Note*: Because `Shale-13M-SFT` used a `93`-pair proof-of-concept dataset, it validates the end-to-end masked SFT trainer, `--chat-fmt` stop logic, and EOS emission rather than open-domain instruction generalization.

---

## 4. Phase 4 — Cross-Platform `--self-test` & CI Readiness

To let external contributors and automated runners verify binary builds without committing large binary `.sil` / `.silbpe` checkpoints:
1. **Strict Linux `-Werror` & POSIX Fixes**:
   - [`src/core/bpe.c`](../src/core/bpe.c): Checked every `fread()` return value and header bounds inside `bpe_load()` to satisfy `_FORTIFY_SOURCE` `-Werror=unused-result` under Ubuntu GCC/Clang.
   - [`src/core/platform.h`](../src/core/platform.h): Replaced `SilThread t = 0;` with `memset(&t, 0, sizeof(t));` in POSIX `sil_thread_create()` for portable GCC/Clang/macOS `pthread_t` compatibility.
2. **Self-Contained `--self-test` (`src/cli/main.c`)**:
   - Generates tiny synthetic `FP32`, `Q4_0`, `T158`, and `SubLN+QKNorm+VRes+Softcap` models (`d=160, L=2, V=256`), validates `.sil` save/load round-trips (`max_err = 0.000000`, `6/6`), verifies `KV-FP16` (`max_err = 0.000109` scalar / `0.000106` `F16C`, `8/8`) & `KV-INT8` (`max_err = 0.003272`, `8/8`), checks `AVX1` vs Scalar (`<= 0.000001`, `100%` exact) and `SSSE3 INT8` (`max_err = 0.016493`, `7/8`), and tests BPE train/save/load/encode/decode byte-exact round-trip (`51` tokens / `77` bytes).
   - **Observed Verification (`-std=c99 -Wall -Wextra -Werror` & Native Windows GCC)**:
     - Portable `shale_portable.exe --self-test`: **5/5 `[PASS] ALL CHECKS PASSED`** (`0` compiler warnings).
     - Native `shale.exe --self-test`: **12/12 `[PASS] ALL CHECKS PASSED`** (`0` compiler warnings).
     - Real checkpoint regression (`--verify models\shale_13m_15k_best_t158.sil models\shale_2m_8k_muon_best_t158.sil`): **13/13 `[PASS] 100% EXACT`**.
3. **Makefile & Cross-Platform GitHub Actions CI ([`scripts/github-actions-ci.yml`](../scripts/github-actions-ci.yml))**:
   - Updated [`Makefile`](../Makefile) with `NO_OPENCL=1`, `WERROR=1`, and `make test` (`--backends` + `--self-test`).
   - Authored a 4-job GitHub Actions matrix (`linux-portable-c99` `gcc`/`clang`, `linux-x86-avx1` `gcc`/`clang`, `windows-mingw` portable + AVX1, and `docs-lint` checking Mermaid `xychart-beta` syntax) saved at [`scripts/github-actions-ci.yml`](../scripts/github-actions-ci.yml) (copy to `.github/workflows/ci.yml` when pushing with GitHub `workflow` scope).
