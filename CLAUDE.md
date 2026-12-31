# CollabChat

macOS desktop app (LM Studio-like) that runs LLMs and image models on the user's Google Colab GPUs through `google-colab-cli`, or online with their own API keys. Electron shell + React UI + FastAPI sidecar.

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
- `backend/collabchat_backend/`: `chat` (all replies, per API format), `web_tools` (search and page reading for the chat), `providers` (API keys, online models), `attachments`, `image_models`, `colab_bridge` (auth, VMs, Drive mount), `vm_request` (asks Google for a VM), `engine_manager` (load, idle guard), `remote_jobs` (scripts that run on the VM), `drive_models` (downloads, library), `drive_layout` (folders on Drive), `gpu_code` (compiled T4 kernels on Drive), `ssh_tunnel`, `openai_proxy`, `hf_hub`, `llama_release`, `db`; for agents: `mcp_server` (separate stdio process), `agent_api`, `agents` (approval), `agent_actions`, `agent_clients` (other apps' config files); for recommendations: `model_shape` (reads GGUF/config), `model_plan` (memory, context, picks)
- `frontend/src/`: `App.tsx`, `lib/useAppState.ts` (all server state, SSE), `lib/activeModel.ts` (which model answers), `components/ui.tsx` (shared controls), `views/`
- `electron/`: `main.cjs` (window, menu, quit guard), `backend.cjs` (sidecar process)

## Conventions & gotchas
- UI text is English and plain; colors come only from the tokens in `frontend/src/index.css`.
- Port 8080 on a Colab VM belongs to Colab. The engine uses 28080.
- Google asks for Drive approval on every new VM, so reuse one that has Drive mounted. A waiting mount blocks its kernel; use `in_background` when other work must go on.
- API keys live only in the Keychain. Never write them to SQLite, logs or test fixtures.
- A llama.cpp CUDA build must not be newer than the driver, minor version included. A newer one lists the GPU, then crashes on a T4.
- Stopping a VM before Drive is flushed loses files. Always stop through `colab_bridge.stop_session`.
- Agent calls must answer within ~45 s, because Claude Desktop drops slower ones. Longer work goes on under a `call_id`.
- `mcp_server` speaks MCP on stdout, so never print there.
- Test the Agents screen with a fake `HOME`; Connect edits the real Claude Desktop and Antigravity settings.
- Google cuts off the CLI's way of asking for a VM after 30 s (HTTP 502-504), often before an L4 or better is ready, and the VM may still start. `vm_request` asks once and looks for a late VM; never retry in a loop. With a Google Cloud project set, it uses the official Colab API.
- VMs cost compute units. After a live test, confirm that no VM is running.
- Tests must patch colab_cli's `_store` and `_history`, or they touch the user's real session file.
- The packaged app must not write into itself (this breaks the signature), so Python runs with `PYTHONDONTWRITEBYTECODE`.
