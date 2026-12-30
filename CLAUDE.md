# CollabChat

macOS desktop app (LM Studio-like) that runs LLMs on the user's Google Colab GPUs through `google-colab-cli`. Electron shell + React UI + FastAPI sidecar.

@TODO.md

More context: `PROJECT.md` (goal, architecture, decisions), `docs/ARCHITECTURE.md` (token lifetimes, data flow) and the top of `PROGRESS.md` (history). Read them only when needed.

## Commands
- Setup: `npm run install:all`
- Test everything: `npm test` (backend only: `cd backend && uv run pytest -q`; Electron only: `npm run test:electron`)
- Lint/format: `cd backend && uv run ruff check . && uv run ruff format .`; types: `cd frontend && npx tsc -b`
- Run: `./start.sh` (`--dev` for hot reload, `--web` for the browser)
- Package: `npm run build:mac` → `electron/release/mac-arm64/CollabChat.app` and `electron/release/CollabChat.dmg` (~40 s)
- Test data apart from the real one: set `COLLABCHAT_DATA_DIR`

## Layout
- `backend/collabchat_backend/`: `colab_bridge` (auth, VMs, Drive mount), `engine_manager` (load, idle guard), `remote_jobs` (scripts that run on the VM), `drive_models` (downloads, library), `ssh_tunnel`, `openai_proxy`, `hf_hub`, `llama_release`, `db`
- `frontend/src/`: `App.tsx`, `lib/useAppState.ts` (all server state, SSE), `components/ui.tsx` (shared controls), `views/`
- `electron/`: `main.cjs` (window, menu, quit guard), `backend.cjs` (sidecar process)

## Conventions & gotchas
- UI text is English and plain; colors come only from the tokens in `frontend/src/index.css`.
- Port 8080 on a Colab VM belongs to Colab. The engine uses 28080.
- A llama.cpp CUDA build must not be newer than the driver, minor version included. A newer one lists the GPU, then crashes on a T4.
- Stopping a VM before Drive is flushed loses files. Always stop through `colab_bridge.stop_session`.
- VMs cost compute units. After a live test, confirm that no VM is running.
- Tests must patch colab_cli's `_store` and `_history`, or they touch the user's real session file.
- The packaged app must not write into itself (this breaks the signature), so Python runs with `PYTHONDONTWRITEBYTECODE`.
