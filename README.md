# Voxel Builder

Bangun balok hologram 3D dengan tangan lewat webcam. Tangan dilacak MediaPipe Hands, lalu balok neon semi-transparan digambar melayang di atas gambar kamera dengan OpenCV + NumPy (proyeksi perspektif dan painter's algorithm, tanpa engine 3D).

## Mode dan validator

Saat dibuka aplikasi **terkunci**. Tahan gestur selama **2,5 detik** untuk mengganti mode. Selama ditahan, cincin progres muncul di telapak tangan.

| Gestur (tahan 2,5 detik, tangan diam) | Mode |
|---|---|
| Tangan terbuka penuh (jari lurus dan renggang), kiri atau kanan | **Bangun** |
| Tangan kanan digenggam penuh | **Orbit** |

Validator tidak jalan untuk mode yang sedang aktif, dan berhenti sebentar setelah ada cubitan, supaya tidak terpicu tanpa sengaja.

## Gerakan

**Mode bangun**

| Gerakan | Hasil |
|---|---|
| Cubit kiri (jempol + telunjuk) | Taruh balok di titik cubitan, melayang di udara atau menempel ke sisi balok lain |
| Tahan cubit kiri lalu seret | Taruh banyak balok di sepanjang jalur seret |
| Cubit kiri di atas kotak warna | Ganti warna |
| Cubit kanan | Hapus balok yang ditunjuk |
| Tahan cubit kanan lalu seret | Hapus semua balok yang dilewati |

**Mode orbit**

| Gerakan | Hasil |
|---|---|
| Cubit kanan + geser | Putar sudut pandang (orbit) |
| Cubit kiri + geser | Geser (pan) balok tanpa mengubah orbit |
| Cubit kiri + kanan bareng, lalu jauhkan / dekatkan | Zoom in / zoom out |

## Tombol

`1-8` warna · `U` undo · `C` hapus semua · `S` simpan · `L` buka (`dunia.json`) · `M` ganti mode · panah orbit · `+`/`-` zoom · `R` reset kamera · `V` latar kamera · `H` tukar tangan · `Q` keluar

Tanpa tangan, mouse juga bisa dipakai di mode bangun: klik/seret kiri untuk taruh, klik/seret kanan untuk hapus.

## Menjalankan (Windows)

Klik dua kali `jalankan.bat`. Waktu pertama kali dijalankan, library dipasang ke `%USERPROFILE%\.venvs\voxel-builder` (Python 3.11).

```
jalankan.bat               :: pakai webcam
jalankan.bat --kamera 1    :: kamera lain
jalankan.bat --tanpa-kamera  :: mouse dan keyboard saja
```

## Kode

- `main.py`: kamera, mode dan validator, taruh/hapus, orbit, pan, zoom, HUD
- `dunia.py`: data balok, kamera orbit, raycast kursor, renderer hologram, simpan/buka
- `tangan.py`: deteksi cubit, tangan terbuka, genggam, dan validator tahan

Pengaturan yang bisa diubah ada di bagian atas tiap file, misalnya `CUBIT_TUTUP`, `TAHAN_DETIK`, `ZOOM_SENSITIF`, `PAN_TUNDA`, `TRANSPARAN`, dan `NYALA`.

**Teknologi:** Python 3.11, MediaPipe Hands, OpenCV, NumPy
