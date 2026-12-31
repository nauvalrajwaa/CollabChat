# CollabChat

Aplikasi macOS untuk menjalankan LLM di GPU Google Colab milik Anda (T4, L4, G4, A100, H100). Tampilannya mirip LM Studio, backend-nya `google-colab-cli`, dan modelnya tersimpan di Google Drive Anda.

## Fitur

- **Chat** dengan Markdown, rumus, kode, dan isi "Thoughts" dari model yang bernalar.
- **Lampiran**: gambar, audio, video, dan dokumen (PDF, Word, teks). App hanya mengirim jenis yang bisa dibaca model yang aktif, dan memberi tahu bila tidak bisa.
- **Membuat gambar**: FLUX.2 klein (juga mengedit gambar) dan Z-Image Turbo, di GPU Colab. Buka Discover, lalu Image creation.
- **Model online**: pakai API key sendiri dari OpenAI, Anthropic, Google Gemini, OpenRouter, Groq, Mistral, DeepSeek, xAI, Together AI, atau server lain yang kompatibel. Key disimpan di Keychain macOS.
- **Discover**: cari model di Hugging Face (termasuk Unsloth), lihat versi mana yang muat di GPU pilihan, lalu simpan ke Drive atau jalankan langsung.
- **Models**: model di `My Drive/CollabChat/models`. Unduhan memakai VM CPU murah yang berhenti sendiri setelah Drive selesai menyimpan.
- **GPUs**: VM yang menyala, pemakaian VRAM, sisa compute unit, dan perkiraan jam per GPU.
- **Hemat compute unit**: model dilepas dan VM dihentikan otomatis saat menganggur (bawaan 45 menit). Saat keluar, app menanyakan nasib VM yang masih menyala.
- **Settings**: status login Google, akses Drive, kunci SSH, dan masa berlaku tiap akses. Login dan persetujuan Drive dilakukan dari app, tanpa terminal.
- **Developer**: API yang kompatibel dengan OpenAI di `http://127.0.0.1:1234/v1`, untuk Cursor, Cline, Continue, atau SDK `openai`.
- **Tiga mesin**: `llama.cpp` untuk GGUF, `vLLM` untuk safetensors, `stable-diffusion.cpp` untuk gambar.

VM T4 baru butuh sekitar 4 menit sampai model siap, karena driver-nya mengompilasi kode GPU dulu. Model berikutnya di VM yang sama lebih cepat.

## Token & Access Expiration Reference (`google-colab-cli` v0.8.1)

| Layer | Lifetime | Auto-Refresh | Detail |
| :--- | :--- | :--- | :--- |
| **OAuth2 Access Token** | 1 jam (`3600s`) | Ya | Di-refresh otomatis oleh `google-colab-cli` menggunakan refresh token di macOS Keychain. |
| **OAuth2 Refresh Token** | Jangka panjang (maks 6 bulan idle) | N/A | `google-colab-cli` memakai production OAuth client resmi Google Cloud SDK (`764086051850-...`), **bukan** GCP app status "Testing" (7 hari). Berlaku jangka panjang kecuali tidak dipakai >6 bulan, ganti password, dicabut, atau dibatasi kebijakan akun Workspace. |
| **Runtime Proxy Token** | 1 jam (`3600s`) | Ya | `google-colab-cli` v0.8.1 me-refresh otomatis 5 menit sebelum expired; CollabChat menambahkan SSH tunnel watchdog untuk auto-reconnect. |
| **Google Drive Mount (`dfs_ephemeral`)** | Selama VM hidup (~12–24 jam / 90m idle) | Tidak | Google meminta persetujuan sekali untuk setiap VM baru. Dialognya muncul di CollabChat; setelah Anda menyetujui di browser, app melanjutkan sendiri. VM yang sudah punya akses dipakai ulang bila bisa. |

## Membuat aplikasinya

Perlu macOS (Apple silicon), [`uv`](https://docs.astral.sh/uv/), dan Node.js 20+.

```bash
npm run install:all
npm run build:mac
```

Hasilnya `electron/release/CollabChat.dmg` dan `electron/release/mac-arm64/CollabChat.app`. App ini membawa Python sendiri. Tanda tangannya ad-hoc: cukup untuk Mac ini, tetapi untuk dibagikan ke Mac lain perlu Developer ID dan notarisasi.

## Pengembangan

```bash
./start.sh          # app desktop dari source
./start.sh --dev    # dengan hot reload
./start.sh --web    # di browser
npm test            # lint, tes backend dan Electron, build UI
```

Arsitektur: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Panduan UI: [design-system/collabchat/MASTER.md](design-system/collabchat/MASTER.md).
