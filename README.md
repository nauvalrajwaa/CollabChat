# CollabChat

Aplikasi macOS untuk menjalankan LLM di GPU Google Colab milik Anda (T4, L4, G4, A100, H100). Tampilannya mirip LM Studio, backend-nya `google-colab-cli`, dan modelnya tersimpan di Google Drive Anda.

## Fitur

- **Chat** dengan Markdown, rumus, kode, dan isi "Thoughts" dari model yang bernalar. Panjang balasan tidak dibatasi kecuali Anda mengaturnya.
- **Akses web di chat**: model bisa mencari di web dan membuka halaman atau PDF, tanpa API key. Nyalakan atau matikan dengan ikon globe di kotak pesan. Kata pencarian dikirim dari Mac ini ke mesin pencari umum.
- **Lampiran**: gambar, audio, video, dan dokumen (PDF, Word, teks). App hanya mengirim jenis yang bisa dibaca model yang aktif, dan memberi tahu bila tidak bisa.
- **Membuat gambar**: FLUX.2 klein dan FLUX.3 Image klein (keduanya juga mengedit gambar) serta Z-Image Turbo, di GPU Colab. Buka Discover, lalu Creates images. Untuk FLUX.3, tulis deskripsi adegan yang lengkap.
- **Model online**: pakai API key sendiri dari OpenAI, Anthropic, Google Gemini, OpenRouter, Groq, Mistral, DeepSeek, xAI, Together AI, atau server lain yang kompatibel. Key disimpan di Keychain macOS.
- **Agents**: Claude Desktop, Antigravity, Claude Code, dan app MCP lain bisa memakai GPU Colab lewat CollabChat, dengan persetujuan Anda di app.
- **Discover**: cari model di Hugging Face (termasuk Unsloth), dengan kategori: memakai tool, berpikir dulu, koding, membaca gambar, dan membuat gambar. Setiap model diberi tanda kemampuannya. Untuk chat, agent, atau dokumen panjang, app menyarankan versi, GPU, dan context yang paling hemat, serta menampilkan context terpanjang yang muat di tiap GPU.
- **Models**: model di `My Drive/CollabChat/models`. Unduhan memakai VM CPU murah yang berhenti sendiri setelah Drive selesai menyimpan.
- **GPUs**: VM yang menyala, pemakaian VRAM, sisa compute unit, dan perkiraan jam per GPU.
- **Hemat compute unit**: model dilepas dan VM dihentikan otomatis saat menganggur (bawaan 45 menit). Saat keluar, app menanyakan nasib VM yang masih menyala.
- **Settings**: status login Google, akses Drive, kunci SSH, dan masa berlaku tiap akses. Login dan persetujuan Drive dilakukan dari app, tanpa terminal.
- **Developer**: API yang kompatibel dengan OpenAI di `http://127.0.0.1:1234/v1` (Cursor, Cline, Continue, SDK `openai`), dan format Anthropic di `/v1/messages` (Claude Code).
- **Tiga mesin**: `llama.cpp` untuk GGUF, `vLLM` untuk safetensors, `stable-diffusion.cpp` untuk gambar.

VM T4 yang baru harus menyiapkan kode GPU dulu, sekitar 4 menit. App menyimpan hasilnya (sekitar 27 MB) di Drive Anda, sehingga di VM T4 berikutnya tahap itu selesai dalam kurang dari satu menit. Google meminta persetujuan Drive untuk setiap VM baru; bila dilewati, model tetap dimuat, hanya lebih lama. Fitur ini bisa dimatikan di Settings.

## Isi Google Drive

```
My Drive/CollabChat/
├── README.txt           penjelasan tiap folder
├── models/              model Anda, satu folder per model
├── engines/llama.cpp/   mesin yang menjalankan model, diperbarui tiap dua minggu
└── gpu-code/T4/         kode GPU yang sudah siap pakai
```

`engines` dan `gpu-code` boleh dihapus kapan saja; app membuatnya lagi.

## Lampiran dan privasi

- Lampiran disimpan hanya di Mac ini, di `~/.collabchat/attachments`, dan terhapus bersama pesan atau chat-nya. Tidak ada yang masuk ke Google Drive.
- Agar model bisa membacanya, lampiran dikirim bersama pesan, dan dikirim lagi pada pesan berikutnya di chat yang sama. Dengan model di Colab, tujuannya VM Anda lewat SSH, dan app tidak menyimpannya di sana.
- Dengan model online, lampiran dikirim ke provider itu dan mengikuti aturan penyimpanan mereka.

## AI agent

Buka **Agents**, klik **Connect** di sebelah Claude Desktop atau Antigravity, lalu mulai ulang app itu. Untuk Claude Code dan app lain tersedia perintah atau konfigurasi untuk disalin.

Agent bisa menyalakan dan menghentikan VM, menjalankan Python atau perintah terminal di VM, menyalin berkas, menghubungkan Drive, mencari dan memuat model, serta bertanya ke model itu. Setiap permintaan yang memakai compute unit atau mengubah sesuatu muncul sebagai dialog di CollabChat: **Allow**, **Allow until I quit**, atau **Deny**. Izin permanen diatur per jenis di layar Agents.

Persetujuan ini berlaku untuk agent yang masuk lewat CollabChat. Agent yang punya terminal sendiri di Mac ini tetap bisa menjalankan perintah `colab` langsung.

**Terminal, tool, dan skill.** Model hanya meminta sebuah tool; aplikasi agent yang menjalankannya. Pilih model bertanda "Calls tools" dengan setelan **Agents** (context 64K), lalu hubungkan ke app agent lewat alamat di layar Agents. Chat di dalam CollabChat sendiri hanya punya pencarian web dan pembaca halaman, tanpa terminal.

**VM baru selalu kosong.** App memasang mesinnya lagi secara otomatis di setiap VM baru. Selama VM itu masih menyala, mesin dan model yang sudah ada dipakai ulang.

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
