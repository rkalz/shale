# Wave 18: Industry Small-LLM Shape Benchmarks (`135M` to `1.1B`) on 2013 Silicon (`--bench-shapes`)

> **Goal**: Measure real hardware memory/compute throughput and cross-backend parity across four modern open-weight small-LLM architectures (**`SmolLM2-135M`**, **`SmolLM2-360M`**, **`Qwen2.5-0.5B`**, and **`TinyLlama-1.1B`**) on 2013 laptop silicon (**Core i5-3337U**, **NVIDIA GT 740M 2 GB**, and **Intel HD Graphics 4000**) in both **`T158` (`1.60 bpw`)** and **`Q4_0` (`4.50 bpw`)** via `./build/shale --bench-shapes`.
>
> *Scope Note*: `--bench-shapes` initializes compact quantized weights directly in memory via `sil_model_create_synthetic_direct()` (bypassing FP32 staging buffers so `TinyLlama-1.1B` allocates `456.71 MB` rather than `>4 GB`). These runs measure exact hardware execution speed, memory footprint, and cross-backend numerical parity rather than pretrained open-weight task quality.

---

## 1. Tested Industry Model Shapes & Memory Footprints (`ctx = 128`)

| Shape | Non-Emb / Total Params (`d, L, H/H_kv, hd, ff, V`) | `T158` Active / Total (`1.60 bpw`) | `Q4_0` Active / Total (`4.50 bpw`) | Fits 2 GB `GT 740M`? |
| :--- | :--- | :---: | :---: | :---: |
| **`SmolLM2-135M`** | `134.5M` (`576, 30, 9/3, 64, 1536, 49152`) | `28.68 MB` / **`142.30 MB`** | `72.28 MB` / `185.90 MB` | **Yes (`T158` + `Q4_0` + HD4K 1-WG)** |
| **`SmolLM2-360M`** | `361.8M` (`960, 32, 15/5, 64, 2560, 49152`) | `69.86 MB` / **`259.86 MB`** | `194.30 MB` / `384.30 MB` | **Yes (`T158` Mega + `Q4_0` Fused)** |
| **`Qwen2.5-0.5B`** | `494.0M` (`896, 24, 14/2, 64, 4864, 151936`) | `100.63 MB` / **`622.94 MB`** | `265.15 MB` / `787.46 MB` | **Yes (`GT 740M` yes; HD4K skips `544.5 MB` emb > `512 MB` limit)** |
| **`TinyLlama-1.1B`** | `1,034.5M` (`2048, 22, 32/4, 64, 5632, 32000`) | `201.21 MB` / **`456.71 MB`** | `555.27 MB` / `810.77 MB` | **Yes (`T158 < 460 MB`; `Q4_0 = 810.77 MB`)** |

- **30-Layer Cross-Backend Parity Check (`SmolLM2-135M T158`)**:
  - `GT 740M 2-SMX Mega`: `max_logit_err = 0.000005` (`greedy = EXACT`)
  - `Intel HD 4000 1-WG Mega`: `max_logit_err = 0.000007` (`greedy = EXACT`)
  - `CPU SSSE3 INT8`: `max_logit_err = 0.354644` (`greedy = EXACT`)

---

## 2. Observed Hardware Decode Speed (`tok/s` & `ms/tok`)

| Model & Quant | `CPU AVX1` (`4T`) | `CPU SSSE3 INT8` (`1T` / `2T` / `4T`) | `Intel HD 4000` (`SLM` / `1-WG Burst`) | `GT 740M` (`Fused` / `2-SMX Mega` / `Burst`) | Peak Hardware Efficiency |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM2-135M T158`** | `68.50` (`14.60 ms`) | `137.17` / `203.79` / **`212.09`** (`4.72 ms`) | `22.94` / **`51.26`** (`19.51 ms`) | `93.70` / `158.52` / **`167.79`** (`5.96 ms`) | `CPU INT8 4T`: `6.38 GB/s`; `740M`: `39.3%` BW |
| **`SmolLM2-135M Q4_0`** | `43.55` (`22.96 ms`) | — | `17.80` / `25.20` (`39.68 ms`) | **`94.71`** / `80.90` / `85.64` | `GT 740M Fused`: `7.18 GB/s` (`55.9%` BW) |
| **`SmolLM2-360M T158`** | `28.51` (`35.07 ms`) | `67.30` / `104.17` / **`109.60`** (`9.12 ms`) | `15.81` (`SLM`) | `41.28` / `88.68` / **`94.13`** (`10.62 ms`) | `CPU INT8 4T`: `8.03 GB/s`; `740M`: `53.7%` BW |
| **`SmolLM2-360M Q4_0`** | `16.52` (`60.53 ms`) | — | — | **`51.81`** (`19.30 ms`) | `GT 740M Fused`: `10.56 GB/s` (`82.3%` BW) |
| **`Qwen2.5-0.5B T158`** | `21.48` (`46.55 ms`) | `43.71` / `79.60` / **`83.18`** (`12.02 ms`) | *SKIP (`544.5 MB > 512 MB` alloc)* | `30.64` / `69.77` / **`71.98`** (`13.89 ms`) | `CPU INT8 4T`: `8.78 GB/s`; `740M`: `59.2%` BW |
| **`Qwen2.5-0.5B Q4_0`** | `11.22` (`89.13 ms`) | — | — | **`37.18`** (`26.89 ms`) | `GT 740M Fused`: `10.34 GB/s` (`80.6%` BW) |
| **`TinyLlama-1.1B T158`** | `10.04` (`99.64 ms`) | `26.44` / `41.57` / **`47.88`** (`20.89 ms`) | `6.90` (`SLM`) | `17.59` / `28.75` / **`28.93`** (`34.56 ms`) | `CPU INT8 4T`: **`10.10 GB/s`** (`8.37x` vs `Q4`!) |
| **`TinyLlama-1.1B Q4_0`** | `5.72` (`174.96 ms`) | — | — | **`21.96`** (`45.55 ms`) | **`12.78 GB/s = 99.6%` GT 740M HW BW Roof!** |

---

## 3. Key Takeaways on Decade-Old 64-Bit Mobile Silicon

1. **`TinyLlama-1.1B` Runs Faster Than Reading Speed on a 2013 Dual-Core i5**: Using `T158` (`1.60 bpw`) + `SSSE3 pshufb` INT8 + `ReLU^2` `W3` zero-skipping, a `1.1B`-class transformer hits **`47.88 tok/s`** (`20.89 ms/tok`, `10.10 GB/s`) inside `456.71 MB` RAM — **`8.37x` faster** than `Q4_0` on the same CPU (`5.72 tok/s`) and `2.18x` faster than `Q4_0` on the GT 740M (`21.96 tok/s`).
2. **GT 740M Saturates 99.6% of Physical DDR3 Bandwidth on `TinyLlama-1.1B Q4_0`**: The zero-barrier `ldg_f4` Fused `Q4_0` kernel hits **`12.78 GB/s` out of `12.83 GB/s`** (`99.6%` physical memory pin ceiling!) at `21.96 tok/s`, whereas `T158` drops active weights `2.76x` (`555.27 -> 201.21 MB`) so GT 740M `Mega Burst` reaches **`28.93 tok/s`**.
3. **Why Huge Embeddings Hurt Legacy iGPUs (`Qwen2.5-0.5B`)**: `Qwen2.5-0.5B`'s `151,936`-token vocabulary makes its FP32 `token_emb` table **`519.31 MB`** (`544.5 MB` clCreateBuffer), tripping Intel HD 4000's `512 MB` `CL_DEVICE_MAX_MEM_ALLOC_SIZE` limit cleanly (handled gracefully via `clCreateBuffer` failure guard in `gpu_engine.c`), while fitting on the `2 GB` GT 740M at **`71.98 tok/s`**.

```mermaid
xychart-beta
    title "Industry Small-LLM Decode Speed on 2013 Hardware (tok/s): T158 vs Q4_0"
    x-axis ["SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B", "TinyLlama-1.1B"]
    y-axis "Tokens / Sec" 0 --> 225
    bar [212.1, 109.6, 83.2, 47.9]
    bar [167.8, 94.1, 72.0, 28.9]
    bar [94.7, 51.8, 37.2, 22.0]
```
*Bars (left to right): **Bar 1** = `CPU SSSE3 INT8 4T (T158)`, **Bar 2** = `GT 740M Mega Burst (T158)`, **Bar 3** = `GT 740M Fused (Q4_0)`.*
