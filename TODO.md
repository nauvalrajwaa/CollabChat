# TODO.md — CollabChat

Status: active. Agent lewat MCP, rekomendasi context, dan simpanan kode GPU T4 sudah jalan; versi dengan pilihan GPU pengganti sudah dibangun tetapi belum terpasang di /Applications.
Updated: 2026-12-31

## Now
- (kosong)

## Next
- [ ] Pasang versi baru di /Applications setelah user menutup app, lalu uji Qwen4-35B-A3B Q8_0 di A100 (taksiran 38,1 dari 40 GB pada context 64K, belum diukur)
- [ ] Uji kode GPU lewat Drive asli: muat model di T4 baru, user menyetujui Drive, stop VM, ulangi di T4 baru (butuh persetujuan Google dua kali)
- [ ] Coba dari Claude Desktop dan Antigravity asli setelah user mengklik Connect (baru diuji dengan klien MCP dan Claude Code)
- [ ] Coba satu provider asli dengan API key user (baru diuji dengan server palsu di Mac ini)
- [ ] Uji vLLM di L4, termasuk input gambar/video
- [ ] Opsional: Developer ID + notarisasi bila app akan dibagikan ke Mac lain
