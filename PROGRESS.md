# PROGRESS.md — CollabChat

## Status
MVP Desktop App lengkap dibangun, diaudit, lulus seluruh test (`17/17` pytest, `0` ruff issues, `tsc -b && vite build` clean, live read-only smoke test Auth/Usage lulus), dan siap dipush ke GitHub (`nauvalrajwaa/CollabChat`).

## Log (newest first)
- 2026-12-30 Selesai membangun full-stack **CollabChat Desktop App** (Electron v34 + React/Tailwind v4 + FastAPI sidecar + `google-colab-cli` v0.8.1):
  - Backend: in-process `colab_bridge` (Auth & Permission Health Center, in-app OAuth2 login, Ed25519 SSH keygen, live CU meter, non-terminal `dfs_ephemeral` Drive mount + consent bridge), `ssh_tunnel` watchdog, dual engine `engine_manager` (`llama.cpp` Drive-cached CUDA `sm_75/80/89/90` + `vLLM`, `stage_nvme` vs `direct_drive`, auto-idle CU guard), `drive_models` (SQLite offline cache + cheap CPU VM HF->Drive downloader with `hf_transfer`), `hf_hub` (curated Unsloth Dynamic 2.0 + live HF search + split-GGUF VRAM fit aggregator), & `openai_proxy` (`localhost:1234/v1` standalone server + `<think>` stream buffer).
  - Frontend & Electron: 6 workspace views ala LM Studio & Unsloth Studio (`Chat`, `Discover`, `My Drive`, `GPU Studio`, `Developer`, `Auth & Perms`), `DriveConsentModal`, `LoadModelModal`, `TopLoaderBar`, frameless macOS Electron shell dengan Compute Unit Quit Guard, dan `./start.sh`.
  - Validasi: `ruff check` & `ruff format --check` clean, `17/17` pytest lulus (`0.83s`), live read-only smoke test memverifikasi `nauvalrajwaa@gmail.com` + `634.59 CU` (`~131.7h L4` / `~53.9h A100`), `tsc -b && vite build` clean (`2.03s`), Electron `v34.5.8` terpasang & syntax-checked.
- 2026-12-30 Audit `google-colab-cli` v0.8.1 selesai (`auth.py`, `commands/automation.py`, `commands/ssh.py`, `client.py`, `common.py`).
- 2026-12-30 Initialized PROJECT.md, PROGRESS.md, and TODO.md.

## Decisions
- Bentuk aplikasi: Electron Desktop App (`main.cjs` + `preload.cjs`) + React/Vite/Tailwind + FastAPI Python sidecar.
- Inference engine: Dual Engine (`llama.cpp` default untuk GGUF & Unsloth Dynamic 2.0 + `vLLM` untuk safetensors/FP8/AWQ).
- Storage: Hybrid Smart Storage (`MyDrive/CollabChat/models` + cheap CPU VM downloader + NVMe `/content/models` staging + SQLite local cache).
