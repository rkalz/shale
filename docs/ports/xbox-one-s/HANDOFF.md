# Xbox One S Port: Handoff (as of Waves 34–35, merged to `main` @ `7ca4189`)

## 1. State

- Branch `xbox-one` merged into `main`; CI green (8/8) on the Wave 35 commit (`3f6bb82`).
- Device `192.168.4.39` (Dev Mode UWP `Rkalz.ShaleXbox`): running build `1.0.0.100` (Wave 35, clean), TV on `--view logs`, 64 bundled `.cso` shaders (24 infer + 40 train), `LocalState` intact (19 `.sil`, 7 `.silbpe`, 3 corpora).
- A newer local MSIX (`1.0.0.101`, built from merged `main`) exists in `build/xbox/` but was **not** deployed.
- Working tree clean. Wave docs: `docs/ports/xbox-one-s/01..35-*.md`; index in `docs/ports/xbox-one-s.md` and `docs/TOC.md`.

## 2. Wave 36 (training vectorization): ABANDONED, nothing committed

Goal was to speed up the `Shale-25M` QAT step (baseline 2,552 avg / 2,562 peak tok/s at S=128; 2,412 at S=256; val_loss parity 7.4582/7.4738) by vectorizing small kernels in `kernels/gcn1_train.hlsl`:

1. `cross_entropy_fwd_bwd_gcn`: 3 scalar passes over 512x4096 floats. Plan: register-cache 4 `float4`/thread (V<=4096), skip the gradient store when `f0 == 0` (validation passes `f0 = 0`), unrolled reductions.
2. `rmsnorm_bwd_dw_gcn`: scalar, 28 WGs at d=448. Plan: `[numthreads(8,32,1)]` with `float4` (14 WGs, covers all 12 CUs).
3. `embed_fwd_gcn`, `vec_add_gcn`: `float4` paths.
4. `rmsnorm_fwd`/`bwd_dx`: unroll the 64-lane reduction (-1 barrier each, ~50/step).
5. Skip `DispatchZero(dx)` via a `p2` overwrite flag in `rmsnorm_bwd_dx` (only valid for the first dx write of a backward).

Result of the live run (`1.0.0.99`): all existing `train-check` checks PASSED (SGEMM, FlashAttn), but my new self-test `Vec4 Emb/RMS/CE/Add` reported `emb=0 rdx=1.5e-5 ce=1e-6 add=0` and **`rdw=99.599`**. The `rdw` failure is almost certainly a test/harness artifact, not (necessarily) a kernel bug: the test uploaded `dDW` zero-initialized, and `99.0` was the sentinel I put in `dDX`, so a value of ~99.6 suggests `rmsnorm_bwd_dw` consumed `dDX`/wrong buffer or the row t=7 (`tok=-1`, `inv=316`) blows up rather than an indexing bug. Python checks showed expected |dW| <= ~3.8 and per-row partials <= 1.3, so 99.6 is not explained by the math. I ran out of budget before bisecting. All edits were reverted (`git checkout`), so none of this is in the repo.

If you retry: (a) bisect by dispatching `rmsnorm_bwd_dw` alone with a freshly zeroed `dW`; (b) note the test used `TUavBarrier`-less back-to-back dispatches (rms_dx -> rms_dw -> ce -> vec_add without barriers between dependent ones); that alone could explain nondeterminism; (c) the test's `t=7` row (`tok=-1`) has `inv_rms = 316`, which amplifies any difference; use a nonzero embedding for it.

Also observed on `1.0.0.99`: cold DXBC compile of the 40 train shaders took **107 s** (no `.cso` yet). Any change to `gcn1_train.hlsl` requires: deploy, run `train-check`, `pull-cso`, rebuild MSIX, redeploy (target: `40 cso/disk, 0 compiled`).

Observed SGEMM A/B (`train-check`, `1.0.0.99`, noisy): NT 512x448x1152 64x64 438 GF vs 128x64 336; TN 448x448x512 366 GF (49 WGs on 12 CUs = 4 full rounds + 1 straggler). Idea not tried: the 64x64 tile uses 16,896 B LDS, just over 16 KB, so 1 WG/CU. Shrinking by ~512 B (e.g. stride 65 gives 16,640 B, still over; stride 64 gives exactly 16,384 B but risks bank conflicts) could permit 2 WG/CU. Needs an A/B.

## 3. How to work on this

```bash
cd /Users/rofael/.gemini/antigravity/scratch/shale
make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test   # must cd to repo root first
bash scripts/xbox_uwp/build_xbox.sh                              # MSIX, bumps version
python3 scripts/xbox_uwp/xbox_deploy.py deploy --ip 192.168.4.39 --msix build/xbox/shale_xbox.msix
python3 scripts/xbox_uwp/xbox_deploy.py launch --ip 192.168.4.39 --view logs
curl -s -X POST http://192.168.4.39:8080/run -d '{"cmd":"train-check"}'
python3 scripts/xbox_uwp/xbox_deploy.py status --ip 192.168.4.39 ; ... logs --ip 192.168.4.39
python3 scripts/xbox_uwp/xbox_deploy.py pull-cso --ip 192.168.4.39   # then rebuild MSIX
```

Other `/run` cmds: `self-test`, `verify`, `bench-shapes`, `generate`, `train` (JSON fields: `size`, `steps`, `qat`, `batch`, `seq_len`, `opt`, `profile`, `corpus`, `bpe`, ...).

Rules:
- New entry point in `gcn1_infer.hlsl` / `gcn1_train.hlsl` must also be added to `$InferEntries` / `$TrainEntries` in `scripts/xbox_uwp/build_xbox.ps1` (Windows CI runs `fxc /WX`), and to the entry list + PSO arrays in `d3d12_engine.cpp` / `d3d12_train.cpp` (train array size is hard-coded 40).
- Zero warnings: `clang-cl /W3`, `fxc /WX`, `make PORTABLE=1 WERROR=1`.
- Never reboot the console or uninstall `Rkalz.ShaleXbox`; leave TV on `--view logs`.
- `192.168.4.39` and GitHub need unsandboxed commands from the agent.
- Commits: `--author="Rofael Aleezada <me@rofael.com>"` plus `Co-authored-by: Google Antigravity <antigravity@google.com>`.
- Keep only changes that measurably win on hardware with exact parity.

## 4. Hardware lessons that mattered (full detail in the wave docs)

- Compute LDS is 32 KB/CU: >16 KB per WG drops 256T WGs to 1/CU; <=16 KB gives 2; <=~10.9 KB gives 3; <=3.2 KB gives full 10 (40 waves). Caching large `x`/LUT in LDS regressed TinyLlama 2x (Wave 34a).
- DDR3 bandwidth is the decode ceiling (~68 GB/s peak; Q4_0 at ~42% in Wave 34).
- Don't route `TN 1152x448x512` to 128x64 (Wave 31 A/B: 64x64 wins).

## 5. Candidate next steps (ranked)

1. Retry Wave 36 per section 2, bisecting the `rdw` failure first; keep only if `Shale-25M` QAT tok/s improves with identical `val_loss`.
2. SGEMM 64x64 LDS shrink for 2 WG/CU (section 2), A/B on the six `train-check` shapes.
3. Deploy `1.0.0.101` (merged main) if you want the device on the same code as `main`.
