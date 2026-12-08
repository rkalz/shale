# Wave-10: Hybrid GPU `Muon` (`NS5`) & Cross-Hardware Porting Playbook

Wave 10 adds an **in-GPU, zero-sync Hybrid `Muon` (`NS5`, RMS-matched) optimizer** (`--opt muon`) to Shale's OpenCL trainer alongside a comprehensive cross-architecture [`PORTING-PLAYBOOK.md`](PORTING-PLAYBOOK.md) summarizing all hardware lessons from Waves 1–10.

---

## 1. Hybrid GPU `Muon` (`NS5`, RMS-Matched) Architecture

Following **Jordan (2024)** and **Moonshot AI's Moonlight scaling formula (`arXiv:2502.16982`)**, `--opt muon` separates parameter updates cleanly:
- **1D vectors & Embeddings (`token_emb`, `rms_final`, `rms_att`, `rms_ffn`, optional `rms_sub_*`)**: Updated via `float4` **`AdamW`** (`lr`, `beta1=0.9`, `beta2=0.999`).
- **2D Hidden Weight Matrices (`Wq, Wk, Wv, Wo, W1, W3, W2`)**: Updated via zero-sync GPU **Muon (`NS5`)**:
  1. **`muon_nesterov_prep`**: Applies the clipped gradient scale `d_scale_norm[0]`, updates momentum buffer `M = 0.95 * M + g`, computes Nesterov update `X = g + 0.95 * M`, and zeroes `dW` on-chip.
  2. **Zero-Sync Frobenius Normalization (`grad_sq_norm -> muon_frob_inv -> muon_scale_buf`)**: Computes `1 / (||X||_F + 1e-7)` via L2/SMEM warp reduction without any host synchronization.
  3. **Zero-Transpose Quintic Newton-Schulz (`run_muon_ns5`, 5 steps, `a=3.4445, b=-4.7750, c=2.0315`)**:
     - Wide/square (`M <= N`, e.g., `W2` `[d x d_ff]`): left-Gram `A = X @ X^T` (`[M, M]`), `B = b*A + c*A^2`, `X <- a*X + B @ X`.
     - Tall (`M > N`, e.g., `W1, W3` `[d_ff x d]`): **right-Gram directly in `sgemm_tn`/`sgemm_nn`** `A = X^T @ X` (`[N, N]`), `B = b*A + c*A^2`, `X <- a*X + X @ B` — **zero transpose copies** and **at most `max(d, q_dim)^2` Gram VRAM** (`400 KB` on `13M`, `100 KB` on `2M`).
  4. **RMS-Matched Update (`muon_apply_update`)**: Applies decoupled weight decay and scales orthogonalized step by `0.2 * sqrt(max(M, N))` ([`arXiv:2502.16982`](REFERENCES.md#4-training-schedules-optimizers--data-constrained-scaling)).

### Numerical Parity (`--train-check`)
Verified bit-exact against a CPU `double`-precision quintic NS5 reference in `verify_muon_ns5`:
- **`sgemm128_nn` (`512^3`)**: **`210.9 GFLOP/s`**, `max_err = 0.000000`
- **`Attention` (`B=2,S=48,H=6/2,D=32`)**: `O/dQ/dK/dV` `max_err = 0.000000`
- **`Muon NS5` (`64x160` wide & `160x64` tall)**: **`max_err_wide = 0.000000`**, **`max_err_tall = 0.000000`**
- **Toy overfit (`80` steps)**: `loss = 0.0984`, **`10,865 tok/s`**

---

## 2. Controlled `2M` BitNet QAT A/B Benchmark (`--opt adamw` vs `--opt muon`)

Identical conditions: `data\corpus.txt` (`3,205,936` BPE tokens), `--size 2m --steps 200 --qat --lr-sched wsd`, identical seed `1337`, evaluated on strictly disjoint held-out `T158` (`1.60 bpw`):

| Optimizer | Train Speed | Elapsed (`200` steps) | Step `100` Loss | Step `200` Loss | Held-Out `ValLoss` | Held-Out `PPL` | `Top-1 / Top-5` | `BLiMP` | `StoryCloze` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AdamW`** (`--opt adamw`) | **`7,763 tok/s`** | `26.4 s` | `5.0529` | `4.2235` | `4.3977` | `81.26` | `26.5% / 45.3%` | `15/24` | `15/24` |
| **`Muon NS5`** (`--opt muon`) | `4,929 tok/s` | `41.6 s` | **`4.7536`** | **`4.1942`** | **`4.3891`** | **`80.57`** | `24.0% /` **`46.3%`** | `14/24` | `15/24` |

**Empirical Trade-Off on Kepler GK208**:
- `Muon NS5` converges **faster per step** (`-0.30` loss ahead at step `100`, **`-0.69` lower held-out BitNet `T158` PPL** `80.57` vs `81.26`, `+1.0%` `Top-5`).
- However, `5` NS5 iterations issue `15` extra small SGEMMs per 2D matrix per step (`~420` small GEMMs/step on `2M`), adding GPU kernel time (`7,763 -> 4,929 tok/s`). `AdamW` stays the faster default for wall-clock tiny-GPU runs, while `--opt muon` gives higher per-token sample efficiency when data/step count is the bottleneck.

```mermaid
xychart-beta
    title "2M BitNet QAT (200 Steps WSD): AdamW vs Muon NS5 Held-Out PPL & Train Loss"
    x-axis ["Step 100 Loss", "Step 200 Loss", "Held-Out ValLoss", "Held-Out PPL / 20"]
    y-axis "Metric Value (lower is better)" 0 --> 5.5
    bar [5.05, 4.22, 4.40, 4.06]
    bar [4.75, 4.19, 4.39, 4.03]
```
*Bars (left to right): **Bar 1** = `AdamW`, **Bar 2** = `Muon NS5` (PPL scaled by `1/20`: `81.26 -> 4.06` vs `80.57 -> 4.03`).*
