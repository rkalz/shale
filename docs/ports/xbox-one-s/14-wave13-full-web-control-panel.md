# Wave 13: Full Web UI Control Panel & LAN Resource Server Browser

Wave 13 turns the Xbox One S Web UI (`http://192.168.4.39:8080/`) from a basic status/log page into a full **4-tab Control Panel** paired side-by-side with the real-time Task Manager and auto-scrolling Live Console.

## 1. Backend API Additions ([xbox_server.c](file:///Users/rofael/.gemini/antigravity/scratch/shale/src/ui/xbox_uwp/xbox_server.c))

- **Extended `GET /models`**: Now includes `"corpora":[...]` alongside `"models":[...]` and `"bpes":[...]` (`19` models, `7` tokenizers, `2` corpora verified on Xbox).
- **Added `GET /lan-catalog?url=http://...`**: CORS-free server-side HTTP proxy (5s socket timeout, 64 KB cap) that fetches a LAN manifest (e.g. `http://192.168.4.52:8080/manifest.txt`) and returns `{"ok":true,"urls":[...]}` JSON (`109` URLs verified).

## 2. Four-Tab Control Panel (`g_index_parts[]`)

| Tab | Controls | Verified Endpoints |
| :--- | :--- | :--- |
| **Run & Chat** | Model, Tokenizer, Backend (`d3d12`, `jaguar_int8`, `jaguar`, `scalar`), Max Tokens, Prompt + Generate, Streaming Chat Transcript box, `Self-Test`, `Bench Shapes`, `Bench`, `Verify`, `Eval`, `Train Check`, `Stop` | `POST /run`, `GET /status`, `GET /models` |
| **Train** | Size (`2M`/`13M`/`25M`), Steps, Batch, Grad Accum, Optimizer (`AdamW`/`Muon`), `QAT` / `Resume` / `Profile` toggles, Corpus & Tokenizer selectors, live `Step / Loss` badge | `POST /run {"cmd":"train",...}` |
| **Spec Decode** | Target Model, Draft Model, Tokenizer, Draft Device (`Jaguar CPU` / `GCN D3D12`), `k`, `Verify` toggle, Prompt + `Run Spec Decode` | `POST /run {"cmd":"spec",...}` |
| **Models & LAN** | Multi-file parallel Upload + LAN Server URL input (`http://192.168.4.52:8080/manifest.txt`), live filter box, and one-click `Fetch` buttons | `POST /upload`, `GET /lan-catalog`, `POST /fetch` |

## 3. Rebase onto `origin/main` (Wave 22) & D3D12 `--eval-useful`

After rebasing `xbox-one` cleanly onto `origin/main` (`7840ae3`, bringing in `scripts/serve_files.ps1` and Wave 22's `--eval-useful` suite), we ported `eval_run_useful` ([eval.c](file:///Users/rofael/.gemini/antigravity/scratch/shale/src/eval/eval.c)) to `SilD3d12State` (`SIL_KV_FP16`, `d3d12_forward_batch_tokens` + `d3d12_forward_token`) and wired **Eval Useful** into the Web UI, `xbox_runner.c`, and `xbox_deploy.py eval-useful`:

| Model | `InBPB` (`organic_valid`) | `OodBPB` (`wikitext103_test`) | `Gap` | `ECE` | `RealUse (32)` | `D2% / D3%` | `Rep4%` | `Noise` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`shale_13m_organic_v3_8k_sft_best_t158.sil`** | **`1.836`** | **`2.156`** | **`+0.320`** | `0.0335` | `16/32 (50.0%)` | `28.5% / 38.5%` | `45.6%` | `0/12` |
| **`shale_25m_organic_v2_sft_best_t158.sil`** | `1.911` | `2.375` | `+0.464` | **`0.0333`** | **`17/32 (53.1%)`** | **`34.4% / 45.4%`** | **`36.5%`** | `0/12` |
| `shale_25m_organic_v3_best_t158.sil` | `2.344` | `2.780` | `+0.436` | `0.0815` | `17/32 (53.1%)` | `4.5% / 8.2%` | `68.4%` | `0/12` |
| **`smollm2_360m_q4.sil`** | `1.445` | `1.108` | `-0.337` | `0.0409` | `30/32 (93.8%)` | `35.3% / 44.8%` | `49.5%` | `0/12` |
