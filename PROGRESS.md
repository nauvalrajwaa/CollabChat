# PROGRESS.md — CollabChat

## 2026-12-30 - UI baru, app macOS mandiri, uji nyata di T4
- UI ditulis ulang di atas satu set komponen (grafit netral, tata letak ala LM Studio); 6 layar: Chat, Developer, Models, Discover, GPUs, Settings.
- `CollabChat.app` membawa Python sendiri (482 MB, dmg 227 MB, tanda tangan ad-hoc); origin `app://collabchat`, quit guard, backend ikut berhenti bila app mati.
- Backend: job jarak jauh dengan progres, flush Drive sebelum VM berhenti, penjaga VM menganggur, penolakan origin asing, tunnel yang pulih sendiri.
- Uji nyata Qwen3-0.6B di T4: 4 menit dari nol sampai siap, 135 token/detik, token pertama 0,9 detik; API `:1234`, stop, regenerate, dan "Stop VM and Quit" bekerja; 0 VM tersisa.
- Bug yang hanya ketahuan dari uji nyata: port 8080 milik Colab, build CUDA 13.5 di driver 13.0, kompilasi kernel T4 menahan pesan pertama 79 detik.

## 2026-12-30 - MVP pertama (`e2d324d`)
- Backend FastAPI (`colab_bridge`, `ssh_tunnel`, `engine_manager`, `drive_models`, `hf_hub`, `openai_proxy`), UI React, shell Electron, `start.sh`; 17 pytest lulus.
- Audit `google-colab-cli` v0.8.1: masa berlaku token, mount Drive (`dfs_ephemeral`), SSH proxy-mode (lihat `docs/ARCHITECTURE.md`).
