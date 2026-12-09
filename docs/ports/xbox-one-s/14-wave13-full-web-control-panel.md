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
