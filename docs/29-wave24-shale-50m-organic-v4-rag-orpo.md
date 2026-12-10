# Wave 24 — BM25 RAG Engine, Zero-Reference ORPO Trainer, `85M` VRAM Ceiling & `v1.0.0` Model Release

## 1. Summary

Wave 24 wraps up the 2013 Ivy Bridge + Kepler GK208 + Intel HD 4000 engineering sprint with zero-dependency retrieval-augmented generation (**BM25 `--rag`**), **zero-reference `--orpo`** (`arXiv:2403.07691`) preference alignment, `--no-repeat-ngram` decoding, an empirical **`85M` (`2 GB` VRAM) training ceiling** + `85M T158` inference roofline, `Shale-50M-Organic-v4-8K` Phase A validation (`step 400` `ValLoss = 5.3469 / BPB = 2.148`, `290 tok/s` Dual-GPU), and the **`v1.0.0` GitHub Release** shipping all flagship `T158` models and `.silbpe` tokenizers.

---

## 2. Shipped Engineering Features

1. **Zero-Dependency ISO C99 BM25 Retriever (`src/runtime/rag.h`, `src/runtime/rag.c`)**:
   - In-memory FNV-1a open-addressed inverted index (`sil_rag_load`, `sil_rag_load_buffer`, `sil_rag_query`, `sil_rag_free`) with conversational prompt stopword filtering and `IDF^2` topical weighting (`k1 = 1.2, b = 0.75`).
   - Wired into `--generate`, `--chat` (`--rag <corpus.txt> --rag-k <1..4>`), `--eval-useful --rag` (`[USEFUL+RAG]`), and `--self-test` (`[PASS] BM25 RAG index & top-k query`).
2. **Zero-Reference Odds Ratio Preference Optimization (`--orpo`, `src/train/train.c`, `kernels/gk208_train.cl`)**:
   - Computes paired chosen/rejected sequence average log-likelihoods in a single `2*p / 2*p+1` batch without allocating a frozen reference model in `2 GB` VRAM, applying exact row-wise ORPO odds-ratio gradient scaling (`scale_rows_by_seq`) across single-GPU and Dual-GPU (`GT 740M + HD 4000`, verified at `1,479 tok/s` on `13M`, `loss 4.4448 -> 4.1724`).
   - Added automatic `S > 256` Dual-GPU fallback guard (`S = 512` `--sft --grad-ckpt` verified at `203 tok/s` on `13M`).
3. **N-Gram Blocking (`--no-repeat-ngram N`) & `Organic v4` Suite (`scripts/fetch_organic_corpus.ps1 -V4`)**:
   - Exact n-gram repeat blocking (default `4` in `--chat`, `0` in `--generate`) eliminates small-model greedy repetition loops without distorting calibration.
   - Built `Organic v4`: `128.52 MB` pretraining corpus (`37.22M` `8K` tokens), `27.11 MB` factual cooldown, `24,581` SFT pairs, `4,254` human-ranked `OASST2` ORPO pairs, and `7,901`-passage `organic_rag_v4.txt` (`2.52 MB`).

---

## 3. `85M` VRAM Training Wall & `85M` / `50M` Hardware Measurements

- **True `2 GB` GT 740M Training Ceiling (`--size 85m`, `d=704, L=16, H=22/2, d_ff=1920`)**:
  - Even at `B=1, S=256, --grad-ckpt`, `85M` hits `[OCL] clEnqueueNDRangeKernel err=-4` (`CL_MEM_OBJECT_ALLOCATION_FAILURE`), establishing **`Shale-50M` (`d=576, L=14`)** as the exact on-device FP32/QAT training ceiling for `2 GB` WDDM Kepler silicon (`B=4, S=256, ga=8, --dual-gpu --grad-ckpt`, `279–290 tok/s` sustained over `600` steps with `0` OpenCL errors, reaching `loss = 4.7282` and step-400 `ValLoss = 5.3469 / BPB = 2.148`).
- **`Shale-85M T158` Inference Throughput (`active = 17.35 MB/tok`)**:
  - **CPU `AVX1` (`1T / 2T / 4T`)**: `56.93 / 92.25 / 104.05 tok/s` (`49.8%` exact `ReLU^2` sparsity)
  - **CPU `SSSE3 INT8` (`1T / 2T / 4T`)**: `192.45 / 253.12 /` **`262.87 tok/s`** (`3.80 ms/tok`, `4.78 GB/s`)
  - **GT 740M (`Fused / Mega / Burst`)**: `142.91 / 223.80 /` **`249.93 tok/s`** (`35.5%` HW DDR3 BW)
  - **Intel HD 4000 (`SLM / Mega / Burst`)**: `50.62 / 79.65 /` **`85.14 tok/s`**
