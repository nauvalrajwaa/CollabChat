# TODO.md — CollabChat

## In Progress
- [ ] Uji live end-to-end pertama oleh user di GPU Colab (`./start.sh`)

## To Do
- [ ] Download 1 model awal (misal `unsloth/Qwen3-8B-GGUF`) ke Google Drive via CPU VM, lalu load di T4/L4 dan uji chat + `http://127.0.0.1:1234/v1`
- [ ] Opsional: paketkan `.dmg` macOS (`npm run build:mac`) setelah uji live

## Done
- [x] 2026-12-30 Commit dan push implementasi awal CollabChat ke `https://github.com/nauvalrajwaa/CollabChat`
- [x] 2026-12-30 Audit `google-colab-cli` v0.8.1 auth, token expiry, Drive mount (`dfs_ephemeral`), dan SSH proxy-mode
- [x] 2026-12-30 Bangun backend FastAPI lengkap (`colab_bridge`, `ssh_tunnel`, `engine_manager`, `drive_models`, `hf_hub`, `openai_proxy`, `db`, `main`) + 17 unit/API tests
- [x] 2026-12-30 Bangun frontend React/TypeScript/Tailwind v4 ala LM Studio & Unsloth Studio (6 views + modals + SSE realtime)
- [x] 2026-12-30 Bungkus macOS Electron Desktop App (`main.cjs`, `preload.cjs`, Compute Unit Quit Guard) & `./start.sh`
- [x] 2026-12-30 Main-Agent Review Gate + full lint, pytest (`17/17`), live read-only Auth/CU smoke test, & production frontend build
