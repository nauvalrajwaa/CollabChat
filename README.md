# CollabChat

**LM Studio & Unsloth-inspired macOS Desktop App powered by Google Colab GPUs (`T4`, `L4`, `G4`, `A100`, `H100`) via `google-colab-cli`.**

Manfaatkan kuota Google Colab Compute Units Anda untuk menjalankan model LLM lokal yang sangat variatif (7B hingga 70B+ GGUF / Unsloth Dynamic 2.0 / FP8 / AWQ) dengan penyimpanan permanen di Google Drive, verifikasi permission otomatis, telemetry GPU & Compute Units real-time, serta OpenAI-compatible Local API Server (`http://127.0.0.1:1234/v1`).

## Key Features

- **Native macOS Desktop App (Electron + React + FastAPI Sidecar)**:
  - Window native bergaya LM Studio & Unsloth Studio (Obsidian Dark + Emerald Studio accent, plus Light mode toggle).
  - **Compute Units Quit Guard**: mencegah Anda tidak sengaja menutup aplikasi saat VM GPU Colab (misal A100) masih menyala.
- **Dual Inference Engine di GPU Google Colab**:
  - **`llama.cpp` (`llama-server`)**: Default untuk semua GGUF & **Unsloth Dynamic 2.0 GGUF**, caching binary CUDA otomatis di `MyDrive/CollabChat/bin/` agar sesi berikutnya menyala dalam hitungan detik, dukungan `mmproj` vision, Flash Attention, KV Cache quantization, dan `<think>` reasoning trace.
  - **`vLLM`**: Opsional untuk safetensors / FP8 / AWQ throughput tinggi di L4, A100, dan H100.
- **Hybrid Smart Google Drive Storage (`MyDrive/CollabChat/models`)**:
  - **Download langsung dari Hugging Face ke Google Drive** dengan opsi **Cheap CPU VM (~0.07–0.26 CU/jam)** dan `hf_transfer` kecepatan datacenter agar tidak memboroskan CU GPU hanya untuk download model besar, plus auto-stop CPU VM begitu selesai.
  - **Stage ke NVMe VM (`/content/models`)** atau stream langsung dari Google Drive saat load di GPU.
  - Katalog model Drive ter-cache lokal di SQLite sehingga daftar model tetap terlihat walau VM sedang mati.
- **Automated Auth & Permission Health Center**:
  - Preflight otomatis untuk `google-colab-cli`, OAuth2 token + auto-refresh test + audit scopes, Ed25519 SSH key (1-klik auto-generate), Compute Units balance, dan Google Drive Mount (`dfs_ephemeral`).
  - **In-App OAuth2 Login** & **In-App Google Drive Consent Modal** (tanpa perlu buka terminal atau menekan Enter manual).
  - **Token & Access Expiration Matrix** langsung di UI.
- **OpenAI-Compatible Local Server (`http://127.0.0.1:1234/v1`)**:
  - Tunneled aman melalui `colab ssh --proxy-mode` + OpenSSH `-L` dengan auto-reconnect watchdog (otomatis refresh runtime-proxy token 1 jam tanpa mematikan model di GPU).
  - Langsung kompatibel dengan Cursor, Cline, OpenCode, Continue, Python `openai` SDK, dan klien OpenAI lainnya.

## Token & Access Expiration Reference (`google-colab-cli` v0.8.1)

| Layer | Lifetime | Auto-Refresh | Detail |
| :--- | :--- | :--- | :--- |
| **OAuth2 Access Token** | 1 jam (`3600s`) | Ya | Di-refresh otomatis oleh `google-colab-cli` menggunakan refresh token di macOS Keychain. |
| **OAuth2 Refresh Token** | Jangka panjang (maks 6 bulan idle) | N/A | `google-colab-cli` memakai production OAuth client resmi Google Cloud SDK (`764086051850-...`), **bukan** GCP app status "Testing" (7 hari). Berlaku jangka panjang kecuali tidak dipakai >6 bulan, ganti password, dicabut, atau dibatasi kebijakan akun Workspace. |
| **Runtime Proxy Token** | 1 jam (`3600s`) | Ya | `google-colab-cli` v0.8.1 me-refresh otomatis 5 menit sebelum expired; CollabChat menambahkan SSH tunnel watchdog untuk auto-reconnect. |
| **Google Drive Mount (`dfs_ephemeral`)** | Per-VM (~12–24 jam / 90m idle) | Auto-propagate jika sudah disetujui | Persetujuan Drive di sisi akun Colab bertahan jangka panjang (`dryrun=true` otomatis mount tanpa popup). Jika Google meminta re-consent, modal 1-klik muncul langsung di CollabChat. |

## Prerequisites

- macOS with **Python 3.12+**, **`uv`**, **Node.js 20+**, and **OpenSSH**
- **`google-colab-cli >= 0.8.1`** (`uv tool install google-colab-cli`)

## Quick Start

```bash
# 1. Install semua dependency (backend, frontend, electron)
npm run install:all

# 2. Jalankan Desktop App (Electron + FastAPI sidecar)
./start.sh

# Atau mode development dengan Vite HMR + Electron
./start.sh --dev

# Atau jalankan di browser tanpa Electron
./start.sh --web
```

## Build macOS `.app` / `.dmg`

```bash
npm run build:mac
```

## Testing & Linting

```bash
npm test
```
