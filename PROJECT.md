# PROJECT.md — CollabChat

## What
CollabChat adalah aplikasi Desktop macOS (bergaya LM Studio & Unsloth Studio) untuk menjalankan Local LLM di GPU Google Colab (`T4`, `L4`, `G4`, `A100`, `H100`) menggunakan kuota Compute Units via `google-colab-cli`, lengkap dengan penyimpanan model permanen di Google Drive (`MyDrive/CollabChat/models`), downloader via CPU VM murah (~0.10 CU/jam), dual inference engine (`llama.cpp` + `vLLM`), verifikasi permission otomatis (OAuth2 + DriveFS `dfs_ephemeral` + Ed25519 SSH key), telemetry GPU & CU real-time, serta OpenAI-compatible local API server (`http://127.0.0.1:1234/v1`).

## Stack & Tools
- **Desktop Shell**: Electron (`v34.5.8`, native macOS frameless window `hiddenInset`, Python FastAPI sidecar manager, Compute Unit Quit Guard)
- **Frontend**: React 19 + TypeScript + Vite 6 + Tailwind CSS v4 + Lucide Icons + `react-markdown` / KaTeX / `rehype-highlight`
- **Backend Sidecar**: Python 3.12 (`uv`), FastAPI, Uvicorn, `aiosqlite`, `httpx`, `huggingface-hub`, `google-colab-cli==0.8.1` (in-process bridge + OpenSSH `-L` port forwarding via `colab ssh --proxy-mode`)
- **Remote GPU Engines**: `llama.cpp` (`llama-server`, default untuk GGUF & Unsloth Dynamic 2.0, binary CUDA ter-cache di Google Drive) + `vLLM` (safetensors / FP8 / AWQ)
- **GitHub Remote**: `https://github.com/nauvalrajwaa/CollabChat`

## Key Paths
- `backend/collabchat_backend/` — FastAPI sidecar, `colab_bridge.py`, `ssh_tunnel.py`, `engine_manager.py`, `drive_models.py`, `hf_hub.py`, `openai_proxy.py`, `db.py`
- `backend/tests/` — Automated pytest suite (`17` tests)
- `frontend/src/` — React UI (TopLoaderBar, SidebarRail, DriveConsentModal, LoadModelModal, MarkdownMessage, 6 workspace views)
- `electron/` — Electron `main.cjs`, `preload.cjs`, `assets/icon.svg`
- `docs/ARCHITECTURE.md` — System architecture & verified `google-colab-cli` token lifecycle matrix
- `design-system/collabchat/MASTER.md` — UI/UX design tokens & rules
- `start.sh` — 1-command launcher (`./start.sh`, `./start.sh --dev`, `./start.sh --web`)

## Run / Test
- Install all deps: `npm run install:all`
- Launch macOS Desktop App: `./start.sh` (or `./start.sh --dev` / `./start.sh --web`)
- Build macOS bundle: `npm run build:mac`
- Backend lint & tests: `cd backend && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -v`
- Frontend typecheck & build: `cd frontend && npm run build`
