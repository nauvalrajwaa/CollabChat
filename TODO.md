# TODO.md — CollabChat

Status: active. App versi terbaru terpasang. ID project Google Cloud sudah tersimpan; GPU di atas T4 lewat API resmi belum diuji.
Updated: 2027-01-01

## Now
- [ ] Uji GPU di atas T4 lewat API resmi (hanya bila user meminta): Check di Settings, muat Qwen4-35B-A3B Q8_0 (HF dealignai) di A100 dengan context 64K (taksiran 38,1 dari 40 GB), ukur memori, stop VM, pastikan 0 VM

## Next
- [ ] Uji kode GPU lewat Drive asli: muat model di T4 baru, user menyetujui Drive, stop VM, ulangi di T4 baru (butuh persetujuan Google dua kali)
- [ ] Coba dari Claude Desktop dan Antigravity asli setelah user mengklik Connect (baru diuji dengan klien MCP dan Claude Code)
- [ ] Uji edit gambar dengan FLUX.3 Image klein di T4
- [ ] Coba satu provider asli dengan API key user, termasuk akses web (baru diuji dengan server palsu di Mac ini)
- [ ] Uji vLLM di L4, termasuk input gambar/video
- [ ] Opsional: Developer ID + notarisasi bila app akan dibagikan ke Mac lain
