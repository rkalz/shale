# Wave-11: Aligned Speculative Decoding (`INT8` Draft + `argmax_batch` + `Shale-2M-3K`)

Wave 11 removes both bottlenecks holding back heterogeneous speculative decoding — CPU draft latency (`AVX1` -> `4T SSSE3 INT8`), host-side verification `argmax` download (`80 KB`/step logits -> `argmax_batch_sm35`), and target/draft distribution mismatch (`SiliconLM-2M-v2` -> **`Shale-2M-3K`**) — pushing **100% bit-exact** speculative decoding on `Shale-13M-3K` up by **`+46%` (to `322.63 tok/s`)**:

| Stage / Configuration | Acceptance Rate | `SSD` Lookahead Hit Rate | `CPU + GT 740M` | `HD 4000 + GT 740M` |
| :--- | :---: | :---: | :---: | :---: |
| **Wave 6 Baseline** (`2M-v2` FP32 LUT) | `~44%` | `—` | `157.86 tok/s` | `86.69 tok/s` |
| **Wave 7 (`Vec-LUT` + `SSD`)** (`2M-v2`) | `44.0%` | `4/28` | `220.58 tok/s` (`225.66` peak) | `113.13 tok/s` |
| **Wave 9 (`13M-3K` + `2M-v2`)** | `44.0% (51/116)` | `4/28` | `231.35 tok/s` | `116.37 tok/s` |
| **Wave 11 (Engine Only: `INT8` Draft + GPU `argmax_batch`)** | `44.0% (51/116)` | `4/28` | `258.94 tok/s` | `124.69 tok/s` |
| **Wave 11 (Aligned `Shale-2M-3K` Draft + Engine)** | **`63.3% (57/90)`** | **`10/22` (`45.5%`)** | **`322.63 tok/s`** | **`146.39 tok/s`** |

```mermaid
xychart-beta
    title "Heterogeneous Speculative Decoding Progression on 13M T158 (tok/s)"
    x-axis ["Wave 6", "Wave 7 (SSD)", "Wave 9", "W11 (Engine)", "W11 (Shale-2M-3K)"]
    y-axis "Tokens / Sec" 0 --> 350
    bar [157.9, 220.6, 231.4, 258.9, 322.6]
    bar [86.7, 113.1, 116.4, 124.7, 146.4]
```
*Bars (left to right): **Bar 1** = `CPU + GT 740M`, **Bar 2** = `Intel HD 4000 + GT 740M` (all `100% EXACT` greedy match against `Shale-13M-3K`).*

---

## 1. Engine Upgrades (`argmax_batch_sm35` & `4T INT8` Draft)

1. **`argmax_batch_sm35` (`kernels/gk208_infer.cl`) & `gpu_forward_batch_tokens_submit` (`src/gpu_engine.c`)**:
   - Previously, each batched speculative verification step downloaded `K * vocab_size` (`5 * 4096 * 4 B = 80 KB`) logits back over PCIe and ran scalar `argmax_f32` on CPU.
   - `argmax_batch_sm35` launches `K` workgroups of `256` threads (`shfl.down.b32` + 8-warp shared reduction with lowest-index tie-breaking matching CPU `argmax`) and downloads only `K * 4 B = 20 B` (`4,000x` less PCIe readback traffic), cleanly sharing `gpu_forward_batch_core` with logit-returning `gpu_forward_batch_submit`.
2. **`4T SSSE3 pshufb INT8` Draft (`src/speculative.c`)**:
   - `spec_engine_create` switches CPU draft execution from `2T AVX1` (`~608 tok/s` on `13M`) to `4T SSSE3 INT8` (`cpu_state_create_ex(draft, 4, 1)`). Even if an occasional token differs in INT8 draft approximation, target `GT 740M` exact verification guarantees **`100% EXACT` greedy token parity**.
   - Together, these engine-only changes boosted `CPU + GT 740M` (`231.35 -> 258.94 tok/s`) and `HD 4000 + GT 740M` (`116.37 -> 124.69 tok/s`) even on the unaligned `2M-v2` draft!

---

## 2. Aligned `Shale-2M-3K` Draft Model (`3,000` Steps BitNet QAT WSD)

Training `models/shale_2m_3k` for `3,000` steps (`464.1s`, `6,620 tok/s` on GT 740M) over the same `3,205,936`-token corpus slice (`WSD` `1.5e-3 -> 1e-4`, BitNet QAT) dramatically improved both `2M` quality and speculative draft alignment:

| `2M` Ternary Model (`1.60 bpw`) | Schedule | Val Loss | PPL | Top-1 | Top-5 | BLiMP | StoryCloze |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SiliconLM-2M-v2`** (Wave 3) | `400` steps WSD (`94.9s`) | `3.8896` | `48.89` | `30.6%` | `51.8%` | `16/24 (66.7%)` | `18/24 (75.0%)` |
| **`Shale-2M-3K`** (Wave 11) | `3,000` steps WSD (`464.1s`) | **`2.9336`** | **`18.79`** | **`40.3%`** | **`64.9%`** | **`21/24 (87.5%)`** | **`21/24 (87.5%)`** *(peak `23/24`)* |

- **Alignment Payoff**: Acceptance on `Shale-13M-3K` jumped **`44.0% -> 63.3%` (`57/90`)** and `SSD` bonus-token lookahead hit rate tripled from **`4/28` (`14.3%`) -> `10/22` (`45.5%`)**, lifting `CPU + GT 740M` to **`322.63 tok/s`** and `HD 4000 + GT 740M` to **`146.39 tok/s`** with **`100% EXACT`** `--verify` match.
