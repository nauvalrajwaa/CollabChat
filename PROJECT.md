# PROJECT.md — CollabChat

## What
CollabChat adalah aplikasi Desktop macOS (bergaya LM Studio & Unsloth Studio) untuk menjalankan Local LLM di GPU Google Colab (`T4`, `L4`, `G4`, `A100`, `H100`) menggunakan kuota Compute Units via `google-colab-cli`, lengkap dengan penyimpanan model permanen di Google Drive (`MyDrive/CollabChat/models`), downloader via CPU VM murah (~0.10 CU/jam), tiga mesin (`llama.cpp`, `vLLM`, `stable-diffusion.cpp` untuk gambar), lampiran gambar/audio/video/dokumen, model online lewat API key user, verifikasi permission otomatis (OAuth2 + DriveFS `dfs_ephemeral` + Ed25519 SSH key), telemetry GPU & CU real-time, serta OpenAI-compatible local API server (`http://127.0.0.1:1234/v1`).

## Stack & Tools
- **Desktop Shell**: Electron (`v34.5.8`, native macOS frameless window `hiddenInset`, Python sidecar manager, quit guard; paket `.app` membawa Python 3.13 sendiri)
- **Frontend**: React 19 + TypeScript + Vite 6 + Tailwind CSS v4 + Lucide Icons + `react-markdown` / KaTeX / `rehype-highlight`
- **Backend Sidecar**: Python 3.12 (`uv`), FastAPI, Uvicorn, `aiosqlite`, `httpx`, `huggingface-hub`, `google-colab-cli==0.8.1` (in-process bridge + OpenSSH `-L` port forwarding via `colab ssh --proxy-mode`)
- **Remote GPU Engines**: `llama.cpp` (`llama-server`, default untuk GGUF & Unsloth Dynamic 2.0, binary CUDA disimpan di Google Drive) + `vLLM` (safetensors / FP8 / AWQ)
- **GitHub Remote**: `https://github.com/nauvalrajwaa/CollabChat`

Perintah, tata letak kode, dan jebakan: lihat `CLAUDE.md`. Diagram dan masa berlaku token: `docs/ARCHITECTURE.md`.

## Decisions
- 2026-12-30 - Electron + React + FastAPI sidecar - colab_cli adalah Python dan UI chat butuh Markdown/KaTeX (ditolak: SwiftUI)
- 2026-12-30 - `llama.cpp` default, `vLLM` opsional - GGUF Unsloth paling hemat VRAM
- 2026-12-30 - Model permanen di Drive, disalin ke disk VM saat dimuat; unduhan lewat CPU VM - GPU tidak terpakai untuk mengunduh
- 2026-12-30 - App membawa Python sendiri - app dari Finder tidak punya PATH ke uv atau Python user
- 2026-12-30 - UI grafit netral, font sistem, satu aksen biru; hijau hanya untuk "berjalan/muat" - menggantikan tema slate + hijau
- 2026-12-31 - `stable-diffusion.cpp` untuk membuat gambar - muat di T4 dan API-nya meniru OpenAI (ditolak: diffusers, instalasi berat dan boros RAM di VM 12 GB)
- 2026-12-31 - Agent masuk lewat server MCP stdio milik app, persetujuan di app - Claude Desktop dan Antigravity sama-sama mendukungnya, dan agent tidak perlu login Colab sendiri (ditolak: skill `colab` langsung, login dan Drive-nya butuh terminal manusia)
- 2026-12-31 - Kode GPU T4 disimpan di Drive sebagai satu arsip per GPU, driver, dan build mesin - Drive lambat untuk banyak berkas kecil, dan kode hanya cocok untuk kombinasi itu
- 2026-12-31 - Rekomendasi dihitung dari header GGUF/config.json, bukan ukuran berkas - jendela geser dan lapisan hibrida membuat context jauh lebih murah dari taksiran lama
- 2026-12-31 - API key di Keychain, bukan SQLite - key tidak ikut terbaca dari berkas data app
