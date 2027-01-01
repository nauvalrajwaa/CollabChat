# PROGRESS.md — CollabChat

## 2027-01-01 - Kategori lengkap di Discover
- Kategori: All, Calls tools, Thinks first, Coding, Reads images, Creates images, Unsloth, vLLM. Tiap baris menyebut kemampuan model.
- Sebab kebingungan user: pencarian "flux" diam-diam membuang model pembuat gambar, sehingga hanya "pup" yang tersisa. Kini tampil dan diberi tanda; yang bisa dijalankan berada paling atas.
- "Thinks first" dibaca dari chat template, bukan dari nama (Qwen3-Coder dulu salah tanda). Berkas LoRA tidak lagi ditawarkan sebagai model.
- Uji: 194 pytest dan 5 tes Electron lulus, app terpasang, pencarian nyata di Hugging Face, layar dilihat di salinan uji. Hermes Agent memakai alamat `:1234/v1` menurut dokumentasinya; BELUM dicoba nyata.

## 2027-01-01 - Balasan panjang, akses web di chat, model gambar
- Balasan terpotong: batas bawaan 2.048 token ikut terpakai "thinking". Kini tanpa batas; thinking di llama.cpp paling banyak separuh sisa ruang. Chat lama dengan batas 2.048 ikut dilepas.
- Baru `web_tools.py`: `web_search` (ddgs, tanpa API key) dan `open_page`, berjalan di Mac, dengan sakelar globe. Alamat jaringan lokal ditolak; hanya alamat dari user, pencarian, atau halaman yang dibuka.
- "Empty reply" FLUX-3 "pup": itu model teks penulis prompt, jawabannya tertahan di reasoning. Kini tampil, dan app menyebut bahwa model itu tidak membuat gambar. FLUX.3 Image klein ditambahkan ke Image creation.
- Uji nyata di T4 (Qwen3.5-9B, pup IQ4_XS, FLUX.3): cerita 2.425 token selesai, harga emas dan Wikipedia cocok dengan halamannya, gambar ~60 detik, 8,3 GB. VM dimatikan. Edit gambar FLUX.3, vLLM, dan provider online dengan tool BELUM diuji nyata.
- 187 pytest dan 5 tes Electron lulus; app terpasang di /Applications.

## 2026-12-31 - GPU di atas T4: permintaan VM ditulis ulang, API resmi Colab
- Koreksi catatan di bawah: 503 bukan selalu berarti GPU habis. Jalur CLI diputus Google setelah 30 detik (issue google-colab-cli 273, 282, 398). Di akun ini L4 lancar sampai 15 Des, lalu 503 pada 24 Des; G4 dan A100 503 pada 31 Des. H100 tidak termasuk paket.
- Baru `vm_request.py`: satu permintaan, lalu 60 detik mencari VM yang datang terlambat (dilaporkan bisa tetap berbayar). L4 ke atas memakai API resmi (`colaboratory.googleapis.com`) bila Settings berisi ID project Google Cloud.
- Uji nyata di app terpasang: A100 lewat jalur lama ditolak, tanpa VM terlambat; T4 siap dalam 6 detik lalu dimatikan. API resmi BELUM diuji nyata (butuh project user), begitu juga Qwen4 di A100.
- Tes mount Drive ternyata membaca Keychain asli; sudah diisolasi. 160 pytest dan 5 tes Electron lulus; app terpasang di /Applications.

## 2026-12-31 - GPU tidak tersedia (HTTP 503) dan taksiran memori Qwen4
- Sebab laporan user: Google tidak memberi G4 (503, dua kali; client Colab sudah mencoba 4x per permintaan). App kini menjelaskannya dan menawarkan GPU lain yang muat, plus "Try again".
- Taksiran memori salah untuk model dengan tabel per layer: 20,3 dari 55,3 GiB Qwen4-35B-A3B Q8_0 tidak masuk GPU. Kini A100 muat sampai 87K context. Gemma 4 E4B 128K: 10,4 menjadi 7,7 GiB, nyata 7,3.
- Berkas pembantu (Dflash2, engram) tidak lagi tampil sebagai model; bentuk model sebelumnya terbaca dari berkas pembantu itu.
- 139 pytest dan 5 tes Electron lulus; layar diuji dengan backend tiruan. Qwen4 di A100 asli BELUM diuji, app baru BELUM dipasang (user sedang memakai app).

## 2026-12-31 - Kode GPU T4 disimpan di Drive, folder Drive dirapikan
- Baru: `gpu_code.py` menyimpan hasil kompilasi T4 (27 MB) ke `CollabChat/gpu-code/T4/`; mesin pindah dari `bin/llama-cpp` ke `engines/llama.cpp`; ada `README.txt` di Drive dan saklar di Settings.
- Uji nyata Qwen3.5-9B Q6_K di T4 baru, dari mulai memuat sampai siap: 47 detik dengan kode tersimpan, 3 menit 46 detik tanpa. Folder biasa di VM dipakai sebagai pengganti Drive.
- Dialog Drive asli muncul saat model diunduh; tidak disetujui dalam 5 menit, dan model tetap siap. Simpan dan pulihkan lewat Drive asli BELUM diuji.
- Lampiran: gambar yang dikirim ke llama-server tidak ada di berkas mana pun di VM. Tersimpan hanya di Mac.
- 127 pytest dan 5 tes Electron lulus; app terpasang di /Applications.

## 2026-12-31 - Agent lewat MCP, rekomendasi context, uji tool call
- Baru: server MCP milik app (12 tool) dengan dialog persetujuan, layar Agents (Claude Desktop, Antigravity, Claude Code), dan rekomendasi per tujuan yang dihitung dari header GGUF/config.
- Uji nyata di T4 (0,39 unit, 0 VM tersisa): muat model, terminal, Python, salin berkas, dan stop VM lewat MCP. Claude Code dengan Qwen3.5-9B lokal memakai skill, Bash, dan Write dalam 46 detik.
- Waktu: VM T4 baru ±6 menit (pasang mesin 37 detik, sisanya unduh dan kompilasi GPU); muat ulang di VM yang sama 32-42 detik.
- Kalibrasi: Qwen3.5-9B Q6 256K dihitung 13,7 GiB, nyata 13,2; Gemma 4 E4B 128K 10,4 vs 7,3. Kecepatan diturunkan (17-20 token/detik nyata, semula ditaksir 26).
- Bug dari uji nyata: semua streaming lewat `:1234` gagal sejak `3418d36`; pesan `system` di tengah percakapan ditolak template Qwen; event `agent_call` tidak sampai ke UI. 111 pytest dan 5 tes Electron lulus.

## 2026-12-31 - Lampiran, pembuatan gambar, model online, uji Drive
- Uji Drive nyata lulus: simpan Qwen3-0.6B, muat dari Drive di T4 (152 token/detik), hapus. Ternyata Google meminta persetujuan untuk tiap VM baru; app kini mendeteksinya sendiri dan mengutamakan VM yang sudah punya akses.
- Baru: lampiran (gambar, audio, video, dokumen), mesin `stable-diffusion.cpp` (FLUX.2 klein, Z-Image Turbo), provider dengan API key di Keychain (format OpenAI dan Anthropic).
- Uji nyata di T4: FLUX.2 klein 1216x832 15 detik, edit gambar 32 detik; Gemma 4 E4B membaca gambar, audio, dan video dengan benar.
- Provider hanya diuji dengan server palsu lokal: key salah, chat, lampiran, gambar, edit. 81 pytest dan 5 tes Electron lulus.
- Bug dari uji nyata: "Connection was lost" saat memulai job (kini diulang), symlink rusak saat zip sd-server dibuka dengan zipfile.

## 2026-12-30 - UI baru, app macOS mandiri, uji nyata di T4
- UI ditulis ulang di atas satu set komponen (grafit netral, tata letak ala LM Studio); 6 layar: Chat, Developer, Models, Discover, GPUs, Settings.
- `CollabChat.app` membawa Python sendiri (482 MB, dmg 227 MB, tanda tangan ad-hoc); origin `app://collabchat`, quit guard, backend ikut berhenti bila app mati.
- Backend: job jarak jauh dengan progres, flush Drive sebelum VM berhenti, penjaga VM menganggur, penolakan origin asing, tunnel yang pulih sendiri.
- Uji nyata Qwen3-0.6B di T4: 4 menit dari nol sampai siap, 135 token/detik, token pertama 0,9 detik; API `:1234`, stop, regenerate, dan "Stop VM and Quit" bekerja; 0 VM tersisa.
- Bug yang hanya ketahuan dari uji nyata: port 8080 milik Colab, build CUDA 13.5 di driver 13.0, kompilasi kernel T4 menahan pesan pertama 79 detik.

## 2026-12-30 - MVP pertama (`e2d324d`)
- Backend FastAPI (`colab_bridge`, `ssh_tunnel`, `engine_manager`, `drive_models`, `hf_hub`, `openai_proxy`), UI React, shell Electron, `start.sh`; 17 pytest lulus.
- Audit `google-colab-cli` v0.8.1: masa berlaku token, mount Drive (`dfs_ephemeral`), SSH proxy-mode (lihat `docs/ARCHITECTURE.md`).
