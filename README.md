# Voxel Builder

Bangun balok hologram 3D dengan tangan lewat webcam. Tangan dilacak MediaPipe Hands, lalu balok berupa kerangka (isi tipis, glow redup) digambar melayang di atas gambar kamera dengan OpenCV + NumPy (proyeksi perspektif dan painter's algorithm, tanpa engine 3D).

## Tampilan (HUD)

Panel gelap semi-transparan dengan font Segoe UI, supaya gambar kamera tetap dominan:

- **Kiri atas:** mode aktif (Terkunci / Bangun / Orbit)
- **Atas tengah:** palet 4 warna, nomor jarinya, dan nama warna aktif
- **Kanan atas:** jumlah balok dan FPS
- **Bawah tengah:** petunjuk singkat sesuai mode
- **Tombol `I`:** panel bantuan lengkap (semua gestur dan tombol)

## Mode dan validator

Saat dibuka aplikasi **terkunci**. Tahan gestur selama **2,5 detik** untuk mengganti mode. Selama ditahan, cincin progres muncul di telapak tangan.

| Gestur (tahan 2,5 detik, tangan diam) | Mode |
|---|---|
| Tangan terbuka penuh (jari lurus dan renggang), kiri atau kanan | **Bangun** |
| Tangan kanan digenggam penuh | **Orbit** |
| Tangan kiri digenggam penuh | **Coret** |

Validator tidak jalan untuk mode yang sedang aktif, dan berhenti sebentar setelah ada cubitan, supaya tidak terpicu tanpa sengaja.

## Gerakan

**Mode bangun**

| Gerakan | Hasil |
|---|---|
| Cubit kiri (jempol + telunjuk) | Taruh balok di titik cubitan, melayang di udara atau menempel ke sisi balok lain |
| Tahan cubit kiri lalu seret | Taruh banyak balok di sepanjang jalur seret |
| Cubit kanan | Hapus balok yang ditunjuk |
| Tahan cubit kanan lalu seret | Hapus semua balok yang dilewati |

**Ganti warna** (mode apa saja, tangan kiri atau kanan)

Acungkan jari berurutan dari telunjuk dengan **jempol dilipat**, tahan **1 detik** dengan tangan diam:

| Gestur | Warna |
|---|---|
| 1 jari (telunjuk) | Biru |
| 2 jari (telunjuk + tengah) | Hitam |
| 3 jari (telunjuk + tengah + manis) | Putih |
| 4 jari (jempol dilipat) | Merah |

Kalau jempol ikut keluar, gestur tidak dihitung (supaya tidak tertukar dengan tangan terbuka atau ancang-ancang cubit). Lama tahan diatur lewat `TAHAN_WARNA` di `tangan.py`.

**Mode coret**

Coretan 2D di atas layar (tidak ikut berputar saat orbit), bergaya neon tipis dengan aura oren dan percikan ala Doctor Strange.

| Gerakan | Hasil |
|---|---|
| Tahan cubit kiri lalu gerakkan | Mencoret (warna inti dari palet 1-4 jari, aura selalu oren) |
| Cubit kanan di atas coretan lalu seret | Menggeser coretan |
| Seret coretan ke tepi layar lalu lepas | Membuang coretan (layar diberi bingkai merah) |
| Seret coretan sampai tangan keluar frame di dekat tepi | Membuang coretan juga (seperti melempar keluar layar) |

Deteksi yang tersendat sesaat (cubitan terbaca lepas atau tangan hilang kurang dari 0,3 detik) tidak melepas coretan yang sedang dipegang. Pengaturannya di `coretan.py`: `LEPAS_TENGGANG`, `RADIUS_PILIH`, `TANGKAP_AWAL`, `TEPI_BUANG`, `TEPI_HILANG`.

Supaya cubitan tangan kanan tidak ikut mencoret: kalau cuma satu tangan terlihat, label kiri/kanan dari MediaPipe di-voting selama tangan itu dilacak (`VOTING_PUDAR`, `VOTING_GANTI` di `main.py`), pena baru turun setelah tangan kiri terlihat stabil 0,15 detik (`PENA_STABIL`), dan coretan yang lebih pendek dari 12 px dibatalkan (`PANJANG_MIN`).

Di mode coret, `U` membatalkan coretan terakhir dan `C` menghapus semua coretan. Coretan ikut tersimpan di `dunia.json`. Gaya diatur di bagian atas `coretan.py`: `TEBAL_INTI`, `AURA`, `AURA_SEBAR`, `PERCIK_PENA`, `PERCIK_CAHAYA`, `BARA_PER_DETIK`.

**Mode orbit**

| Gerakan | Hasil |
|---|---|
| Cubit kanan + geser | Putar sudut pandang (orbit) |
| Cubit kiri + geser | Geser (pan) balok tanpa mengubah orbit |
| Cubit kiri + kanan bareng, lalu jauhkan / dekatkan | Zoom in / zoom out |

## Tombol

`1-4` warna · `U` undo · `C` hapus semua · `S` simpan · `L` buka (`dunia.json`) · `M` ganti mode · panah orbit · `+`/`-` zoom · `R` reset kamera · `V` latar kamera · `H` tukar tangan · `I` bantuan · `Q` keluar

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
- `hud.py`: komponen tampilan (panel membulat, chip, teks halus dengan Pillow)
- `coretan.py`: data coretan, geser/buang, aura, dan percikan
- `tangan.py`: deteksi cubit, tangan terbuka, genggam, jumlah jari, dan validator tahan

Pengaturan yang bisa diubah ada di bagian atas tiap file, misalnya `CUBIT_TUTUP`, `TAHAN_DETIK`, `ZOOM_SENSITIF`, `PAN_TUNDA`, `TRANSPARAN`, `NYALA`, `TERANG_GARIS`, dan `TEBAL_GARIS`.

**Teknologi:** Python 3.11, MediaPipe Hands, OpenCV, NumPy, Pillow
