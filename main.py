"""Voxel Builder: membangun balok hologram 3D dengan tangan lewat webcam.

Tangan kiri  : cubit jempol + telunjuk untuk menaruh balok. Tahan cubitan lalu seret
               untuk menaruh banyak balok sekaligus.
Tangan kanan : cubit jempol + telunjuk untuk menghapus balok. Tahan lalu seret untuk
               menghapus banyak balok.
Ganti warna  : acungkan 1-4 jari (jempol dilipat) selama 1 detik:
               1 biru, 2 hitam, 3 putih, 4 merah.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Harus sebelum import cv2: tanpa ini kamera MSMF di Windows bisa lama sekali terbuka.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from dunia import GARIS_PALET, NAMA_PALET, PALET, Dunia, Kamera
from tangan import TAHAN_WARNA, TULANG, Tangan, Validator

JENDELA = "Voxel Builder"
LEBAR, TINGGI = 1280, 720
LEBAR_PROSES = 640  # deteksi tangan memakai gambar kecil supaya lancar
FILE_SIMPAN = "dunia.json"
PUTIH = (255, 255, 255)
MERAH = (80, 80, 255)
CYAN = (230, 220, 40)
ORANYE = (40, 160, 255)

# Zoom dua tangan (mode orbit). Makin kecil ZOOM_SENSITIF makin pelan zoom-nya.
ZOOM_SENSITIF = 0.5  # tangan 2x lebih jauh -> zoom ~1.4x
ZOOM_ZONA_MATI = 0.05  # perubahan jarak tangan di bawah 5% diabaikan
ZOOM_HALUS = 0.25  # 0..1, makin kecil makin halus meluncurnya
JEDA_SETELAH_CUBIT = 1.0  # detik; validator diam sebentar setelah cubitan dilepas
PAN_TUNDA = 0.15  # detik cubit kiri ditahan sendirian sebelum mulai menggeser (pan)
UKURAN_KOTAK, JARAK_KOTAK, ATAS_KOTAK = 46, 56, 14

# Kode tombol panah dari cv2.waitKeyEx di Windows
KIRI, ATAS, KANAN, BAWAH = 2424832, 2490368, 2555904, 2621440


def tulis(layar, teks, posisi, skala=0.55, warna=PUTIH):
    posisi = (int(posisi[0]), int(posisi[1]))
    cv2.putText(layar, teks, posisi, cv2.FONT_HERSHEY_SIMPLEX, skala, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(layar, teks, posisi, cv2.FONT_HERSHEY_SIMPLEX, skala, warna, 1, cv2.LINE_AA)


def kotak_palet(i, lebar):
    """Posisi kotak warna ke-i (1..4) di atas layar."""
    jumlah = len(PALET) - 1
    x = lebar // 2 - jumlah * JARAK_KOTAK // 2 + (i - 1) * JARAK_KOTAK
    return x, ATAS_KOTAK, x + UKURAN_KOTAK, ATAS_KOTAK + UKURAN_KOTAK


def buka_kamera(nomor):
    # MSMF biasanya lebih cepat dari DSHOW di laptop Windows.
    daftar_api = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
    for api in daftar_api:
        kamera = cv2.VideoCapture(nomor, api)
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, LEBAR)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, TINGGI)
        kamera.set(cv2.CAP_PROP_FPS, 30)
        if kamera.isOpened() and kamera.read()[0]:
            return kamera
        kamera.release()
    return None


class Penunjuk:
    """Kursor + status tahan dari satu tangan, atau dari mouse kalau tangannya tidak ada."""

    def __init__(self, kursor, tahan, mulai):
        self.kursor, self.tahan, self.mulai = kursor, tahan, mulai


class Aplikasi:
    def __init__(self, pakai_kamera):
        self.dunia = Dunia()
        self.kamera = Kamera()
        self.kiri, self.kanan = Tangan(), Tangan()
        self.warna = 1
        self.tukar = False  # tombol H: tukar peran tangan kiri/kanan
        self.latar_kamera = True
        self.pesan, self.waktu_pesan = "", 0.0
        # Seret taruh: kedalaman bidang tempat balok disusun dan titik seret terakhir.
        self.seret_kedalaman = None
        self.seret_titik = None
        # Mode: None (terkunci), "bangun" (taruh + hapus), atau "orbit".
        # Tanpa kamera langsung mode bangun supaya mouse bisa dipakai.
        self.mode = None if pakai_kamera else "bangun"
        self.val_buka = Validator()  # tangan terbuka -> mode bangun
        self.val_genggam = Validator()  # tangan kanan digenggam -> mode orbit
        self.val_warna = Validator(TAHAN_WARNA)  # 1-4 jari diacungkan -> ganti warna
        self.zoom_awal = None  # (jarak tangan, jarak kamera) saat zoom dua tangan dimulai
        self.terakhir_cubit = -1e9  # waktu terakhir ada cubitan, untuk jeda validator
        self.pan_mulai = None  # waktu cubit kiri dimulai di mode orbit (untuk pan)
        # Mouse dipakai kalau tangan tidak terlihat: kiri = taruh, kanan = hapus.
        self.mouse = None
        self.tombol_mouse = {"kiri": False, "kanan": False}
        self.klik_mouse = {"kiri": False, "kanan": False}
        self.tangan = None
        self.pekerja = ThreadPoolExecutor(1)
        if pakai_kamera:
            import mediapipe as mp

            self.tangan = mp.solutions.hands.Hands(
                max_num_hands=2, model_complexity=0,
                min_detection_confidence=0.6, min_tracking_confidence=0.6,
            )

    # ---------- input ----------
    def info(self, teks):
        self.pesan, self.waktu_pesan = teks, time.monotonic()

    def saat_mouse(self, kejadian, x, y, *_):
        self.mouse = np.array([x, y], float)
        for turun, naik, nama in ((cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP, "kiri"),
                                  (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_RBUTTONUP, "kanan")):
            if kejadian == turun:
                self.tombol_mouse[nama] = self.klik_mouse[nama] = True
            elif kejadian == naik:
                self.tombol_mouse[nama] = False

    def penunjuk(self, tangan, nama):
        if tangan.ada:
            return Penunjuk(tangan.kursor, tangan.cubit, tangan.mulai)
        mulai, self.klik_mouse[nama] = self.klik_mouse[nama], False
        return Penunjuk(self.mouse, self.tombol_mouse[nama] or mulai, mulai)

    def mulai_deteksi(self, frame):
        if self.tangan is None:
            return None
        tinggi, lebar = frame.shape[:2]
        kecil = cv2.resize(frame, (LEBAR_PROSES, round(tinggi * LEBAR_PROSES / lebar)))
        return self.pekerja.submit(self.tangan.process, cv2.cvtColor(kecil, cv2.COLOR_BGR2RGB))

    def pilah_tangan(self, hasil):
        """Kembalikan (titik kiri, titik kanan), masing-masing (21, 2) atau None."""
        kiri = kanan = None
        if hasil is not None and hasil.multi_hand_landmarks:
            semua = [np.array([(p.x, p.y, getattr(p, "z", 0.0)) for p in t.landmark])
                     for t in hasil.multi_hand_landmarks]
            label = [h.classification[0].label for h in hasil.multi_handedness]
            if len(semua) == 2:
                # Dua tangan: yang di kiri layar (gambar sudah dicermin) adalah tangan kiri.
                kiri, kanan = sorted(semua, key=lambda t: t[0, 0])
            elif label[0] == "Left":
                kiri = semua[0]
            else:
                kanan = semua[0]
        return (kanan, kiri) if self.tukar else (kiri, kanan)

    def tombol(self, kode):
        """Mengembalikan False kalau aplikasi harus ditutup."""
        if kode == -1:
            return True
        huruf = chr(kode & 0xFF).lower() if kode < 256 else ""
        if huruf == "q" or kode == 27:
            return False
        if huruf and "1" <= huruf <= str(len(PALET) - 1):
            self.warna = int(huruf)
            self.info(f"Warna: {NAMA_PALET[self.warna]}")
        elif huruf == "u":
            self.info("Undo" if self.dunia.undo() else "Tidak ada yang bisa di-undo")
        elif huruf == "c":
            self.dunia.kosongkan()
            self.info("Semua balok dihapus (U untuk batal)")
        elif huruf == "s":
            self.dunia.simpan(FILE_SIMPAN)
            self.info(f"Tersimpan ke {FILE_SIMPAN}")
        elif huruf == "l":
            try:
                self.dunia.buka(FILE_SIMPAN)
                self.info(f"Dibuka dari {FILE_SIMPAN}")
            except (OSError, ValueError, KeyError) as e:
                self.info(f"Gagal membuka: {e}")
        elif huruf == "r":
            self.kamera.reset()
        elif huruf == "v":
            self.latar_kamera = not self.latar_kamera
        elif huruf == "m":
            self.ganti_mode({"bangun": "orbit"}.get(self.mode, "bangun"))
        elif huruf == "h":
            self.tukar = not self.tukar
            self.info("Peran tangan ditukar" if self.tukar else "Peran tangan normal")
        # Orbit dan zoom sementara lewat keyboard saja.
        elif kode == KIRI:
            self.kamera.putar(0.12, 0)
        elif kode == KANAN:
            self.kamera.putar(-0.12, 0)
        elif kode == ATAS:
            self.kamera.putar(0, 0.08)
        elif kode == BAWAH:
            self.kamera.putar(0, -0.08)
        elif huruf and huruf in "=+":
            self.kamera.zoom(0.9)
        elif huruf == "-":
            self.kamera.zoom(1.1)
        return True

    # ---------- taruh dan hapus ----------
    def tangan_taruh(self, p):
        """Tangan kiri. Mengembalikan sel bayangan untuk digambar."""
        lebar, tinggi = LEBAR, TINGGI
        if p.kursor is None:
            self.seret_kedalaman = None
            return None
        x, y = p.kursor
        if p.mulai:
            sel, _ = self.dunia.tembak(self.kamera, *self.kamera.sinar(x, y, lebar, tinggi))
            if sel is None:
                return None
            self.dunia.taruh(sel, self.warna)
            # Selama cubitan ditahan, balok berikutnya disusun di bidang sejajar layar
            # sejauh balok pertama. Jadi balok tidak menumpuk ke arah kamera.
            self.seret_kedalaman = self.kamera.kedalaman(np.add(sel, 0.5))
            self.seret_titik = self.kamera.di_kedalaman(x, y, lebar, tinggi, self.seret_kedalaman)
            return sel

        if p.tahan and self.seret_kedalaman is not None:
            titik = self.kamera.di_kedalaman(x, y, lebar, tinggi, self.seret_kedalaman)
            jarak = np.linalg.norm(titik - self.seret_titik)
            sel = None
            # Isi celah kalau tangan bergerak cepat: telusuri garis dari titik seret terakhir.
            for s in np.linspace(0, 1, int(jarak / 0.25) + 2):
                sel = tuple(int(v) for v in np.floor(self.seret_titik + s * (titik - self.seret_titik)))
                if self.dunia.dalam(sel) and not self.dunia.blok[sel]:
                    self.dunia.taruh(sel, self.warna, gabung=True)
            self.seret_titik = titik
            return sel

        if not p.tahan:
            self.seret_kedalaman = None
        return self.dunia.tembak(self.kamera, *self.kamera.sinar(x, y, lebar, tinggi))[0]

    def tangan_hapus(self, p):
        """Tangan kanan. Selama cubitan ditahan, balok yang ditunjuk terus dihapus."""
        if p.kursor is None:
            return None
        sel = self.dunia.tembak(self.kamera, *self.kamera.sinar(*p.kursor, LEBAR, TINGGI))[1]
        if p.tahan and sel is not None:
            self.dunia.hapus(sel, gabung=not p.mulai)
            return None
        return sel

    # ---------- satu frame ----------
    def zoom_dua_tangan(self):
        """Kedua tangan mencubit: dijauhkan = zoom in, didekatkan = zoom out."""
        jarak_tangan = float(np.linalg.norm(self.kiri.kursor - self.kanan.kursor)) + 1e-6
        if self.zoom_awal is None:
            # Patokan: jarak tangan dan jarak kamera saat kedua cubitan mulai.
            self.zoom_awal = (jarak_tangan, self.kamera.jarak)
            return
        tangan_awal, kamera_awal = self.zoom_awal
        perubahan = np.log(jarak_tangan / tangan_awal)
        # Zona mati: gerakan kecil (getaran tangan) diabaikan.
        perubahan = np.sign(perubahan) * max(0.0, abs(perubahan) - np.log(1 + ZOOM_ZONA_MATI))
        # Diredam: tangan 2x lebih jauh -> zoom sekitar 2 ** ZOOM_SENSITIF kali.
        target = kamera_awal * np.exp(-perubahan * ZOOM_SENSITIF)
        self.kamera.atur_jarak(self.kamera.jarak + ZOOM_HALUS * (target - self.kamera.jarak))

    def tangan_warna(self):
        """Tangan yang sedang menunjukkan gestur 1-4 jari (kiri didahulukan), atau None."""
        for tangan in (self.kiri, self.kanan):
            if tangan.ada and tangan.jari is not None:
                return tangan
        return None

    def ganti_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            self.seret_kedalaman = None
            self.info(f"MODE {mode.upper()} AKTIF")

    def frame(self, gambar_kamera, hasil, waktu=None):
        waktu = time.monotonic() if waktu is None else waktu
        kiri, kanan = self.pilah_tangan(hasil)
        self.kiri.perbarui(kiri, LEBAR, TINGGI)
        self.kanan.perbarui(kanan, LEBAR, TINGGI)

        # Validator: gestur harus ditahan beberapa detik untuk mengganti mode.
        # - Mode yang sudah aktif tidak divalidasi lagi (tangan terbuka di sela-sela
        #   membangun tidak memunculkan cincin).
        # - Tidak jalan selama, dan sebentar setelah, ada cubitan (sedang bekerja).
        if self.kiri.cubit or self.kanan.cubit:
            self.terakhir_cubit = waktu
        boleh = waktu - self.terakhir_cubit > JEDA_SETELAH_CUBIT
        if self.val_buka.perbarui(boleh and self.mode != "bangun"
                                  and (self.kiri.terbuka or self.kanan.terbuka), waktu):
            self.ganti_mode("bangun")
        if self.val_genggam.perbarui(boleh and self.mode != "orbit" and self.kanan.genggam, waktu):
            self.ganti_mode("orbit")
        # Ganti warna: jumlah jari dari tangan mana saja (kiri didahulukan).
        tangan = self.tangan_warna()
        jari = tangan.jari if tangan else None
        if self.val_warna.perbarui(jari if boleh else None, waktu):
            self.warna = jari
            self.info(f"Warna: {NAMA_PALET[jari]}")

        if gambar_kamera is not None and self.latar_kamera:
            # Sedikit diredupkan supaya hologram lebih nyala.
            layar = cv2.convertScaleAbs(gambar_kamera, alpha=0.85)
        else:
            layar = np.full((TINGGI, LEBAR, 3), (28, 22, 18), np.uint8)

        bayangan = target_hapus = None
        if self.mode == "bangun":
            bayangan = self.tangan_taruh(self.penunjuk(self.kiri, "kiri"))
            target_hapus = self.tangan_hapus(self.penunjuk(self.kanan, "kanan"))
        elif self.mode == "orbit":
            if self.kiri.cubit and self.kanan.cubit:
                self.zoom_dua_tangan()
                self.pan_mulai = None
            else:
                self.zoom_awal = None
                if self.kanan.cubit:
                    dx, dy = self.kanan.geser
                    self.kamera.putar(-dx * 0.008, dy * 0.006)
                    self.pan_mulai = None
                elif self.kiri.cubit:
                    # Tunda sebentar: saat mau zoom, satu tangan sering mencubit duluan.
                    if self.pan_mulai is None:
                        self.pan_mulai = waktu
                    elif waktu - self.pan_mulai >= PAN_TUNDA and np.linalg.norm(self.kiri.geser) < 80:
                        # Lompatan besar dalam satu frame = deteksi meleset, abaikan.
                        self.kamera.geser(*self.kiri.geser, LEBAR)
                else:
                    self.pan_mulai = None

        self.dunia.gambar(layar, self.kamera)
        if not self.kiri.cubit:
            self.dunia.gambar_kotak(layar, self.kamera, bayangan, GARIS_PALET[self.warna], 2)
        self.dunia.gambar_kotak(layar, self.kamera, target_hapus, MERAH, 2)
        self.gambar_tangan(layar, waktu)
        if self.mode == "orbit" and self.zoom_awal is not None:
            a, b = (tuple(t.kursor.astype(int)) for t in (self.kiri, self.kanan))
            cv2.line(layar, a, b, ORANYE, 2, cv2.LINE_AA)
            tengah = ((a[0] + b[0]) // 2 - 60, min(a[1], b[1]) - 30)
            tulis(layar, f"ZOOM {self.zoom_awal[1] / self.kamera.jarak:.2f}x", tengah, 0.7, ORANYE)
        self.gambar_hud(layar)
        return layar

    def gambar_tangan(self, layar, waktu):
        if self.mode == "bangun":
            peran = ((self.kiri, GARIS_PALET[self.warna], "KIRI: taruh"), (self.kanan, MERAH, "KANAN: hapus"))
        elif self.mode == "orbit" and self.zoom_awal is not None:
            peran = ((self.kiri, ORANYE, ""), (self.kanan, ORANYE, ""))  # tulisan ZOOM saja
        elif self.mode == "orbit":
            peran = ((self.kiri, ORANYE, "KIRI: cubit = geser, bareng kanan = zoom"),
                     (self.kanan, ORANYE, "KANAN: cubit = orbit"))
        else:
            peran = ((self.kiri, (150, 150, 150), ""), (self.kanan, (150, 150, 150), ""))
        for tangan, warna, nama in peran:
            if not tangan.ada:
                continue
            # Cincin progres validator di telapak tangan.
            jari = tangan.jari if tangan.jari == self.val_warna.nilai else None
            for validator, syarat, w, teks in (
                (self.val_buka, tangan.terbuka, CYAN, "tahan terbuka: mode bangun"),
                (self.val_genggam, tangan is self.kanan and tangan.genggam, ORANYE,
                 "tahan genggam: mode orbit"),
                (self.val_warna, jari is not None and tangan is self.tangan_warna(),
                 GARIS_PALET[jari or 1], f"{jari} jari: {NAMA_PALET[jari or 1]}"),
            ):
                p = validator.progres(waktu)
                if syarat and p is not None:
                    pusat = tuple(tangan.telapak.astype(int))
                    cv2.circle(layar, pusat, 42, (60, 60, 60), 4, cv2.LINE_AA)
                    cv2.ellipse(layar, pusat, (42, 42), -90, 0, 360 * p, w, 5, cv2.LINE_AA)
                    tulis(layar, f"{teks} {p * 100:.0f}%", (pusat[0] - 110, pusat[1] + 66), 0.5, w)
            titik = tangan.titik.round().astype(int)
            for a, b in TULANG:
                cv2.line(layar, tuple(titik[a]), tuple(titik[b]), (230, 220, 40), 2, cv2.LINE_AA)
            for x, y in titik:
                cv2.circle(layar, (int(x), int(y)), 3, PUTIH, -1, cv2.LINE_AA)
            x, y = tangan.kursor.astype(int)
            cv2.circle(layar, (x, y), 9 if tangan.cubit else 6, warna, -1 if tangan.cubit else 2, cv2.LINE_AA)
            cv2.circle(layar, (x, y), 10, PUTIH, 1, cv2.LINE_AA)
            if nama:
                tulis(layar, nama, (x + 16, y - 12), 0.5)

    def gambar_hud(self, layar):
        tinggi, lebar = layar.shape[:2]
        for i in range(1, len(PALET)):
            x1, y1, x2, y2 = kotak_palet(i, lebar)
            cv2.rectangle(layar, (x1, y1), (x2, y2), PALET[i], -1)
            tepi = PUTIH if i == self.warna else (110, 110, 110)
            cv2.rectangle(layar, (x1, y1), (x2, y2), tepi, 3 if i == self.warna else 1)
            tulis(layar, str(i), (x1 + 4, y2 - 6), 0.45)
        x1 = kotak_palet(1, lebar)[0]
        tulis(layar, "acungkan 1-4 jari (jempol dilipat) 1 dtk = ganti warna",
              (x1 - 120, ATAS_KOTAK + UKURAN_KOTAK + 22), 0.45, (200, 200, 200))
        tulis(layar, f"Warna: {NAMA_PALET[self.warna]}  |  Balok: {self.dunia.jumlah()}",
              (14, tinggi - 44))
        bantuan = {
            "bangun": "Kiri: cubit = taruh, tahan + seret = banyak balok  |  "
                      "Kanan: cubit = hapus, tahan + seret = hapus banyak",
            "orbit": "Kanan cubit = putar  |  Kiri cubit = geser  |  Kiri + kanan cubit: "
                     "jauhkan/dekatkan = zoom  |  buka tangan 2.5 dtk = mode bangun",
        }.get(self.mode, "Buka tangan 2.5 detik = mode bangun  |  genggam tangan kanan 2.5 detik = mode orbit")
        tulis(layar, bantuan, (14, tinggi - 16), 0.45)
        tulis(layar, "1-4 warna  U undo  C hapus semua  S simpan  L buka  M ganti mode  panah/+- kamera  "
              "R reset  V latar  H tukar  Q keluar", (14, tinggi - 70), 0.45, (200, 200, 200))
        teks_mode, warna_mode = {"bangun": ("MODE: BANGUN", CYAN), "orbit": ("MODE: ORBIT", ORANYE)}.get(
            self.mode, ("MODE: TERKUNCI", (170, 170, 170)))
        tulis(layar, teks_mode, (14, 58), 0.7, warna_mode)
        if time.monotonic() - self.waktu_pesan < 2.0:
            tulis(layar, self.pesan, (lebar // 2 - 120, 125), 0.7, (90, 255, 255))

    def tutup(self):
        self.pekerja.shutdown()
        if self.tangan is not None:
            self.tangan.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--kamera", type=int, default=0, help="nomor kamera (bawaan: 0)")
    parser.add_argument("--tanpa-kamera", action="store_true", help="pakai mouse dan keyboard saja")
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    sumber = None if args.tanpa_kamera else buka_kamera(args.kamera)
    if sumber is None and not args.tanpa_kamera:
        print("Kamera tidak bisa dibuka, lanjut pakai mouse dan keyboard saja.")
    aplikasi = Aplikasi(sumber is not None)

    cv2.namedWindow(JENDELA, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(JENDELA, LEBAR, TINGGI)
    cv2.setMouseCallback(JENDELA, aplikasi.saat_mouse)
    fps, sebelum = 0.0, time.monotonic()
    menunggu = None  # (gambar, deteksi) frame sebelumnya: deteksi jalan selagi kamera dibaca
    try:
        while True:
            baru = (None, None)
            if sumber is not None:
                ada, gambar = sumber.read()
                if not ada:
                    print("Gambar dari kamera terputus.")
                    break
                gambar = cv2.resize(cv2.flip(gambar, 1), (LEBAR, TINGGI))  # seperti cermin
                baru = (gambar, aplikasi.mulai_deteksi(gambar))
            gambar, deteksi = menunggu or baru
            menunggu = baru if sumber is not None else None

            layar = aplikasi.frame(gambar, deteksi.result() if deteksi else None)
            sekarang = time.monotonic()
            fps = fps * 0.9 + 0.1 / max(sekarang - sebelum, 1e-3)
            sebelum = sekarang
            tulis(layar, f"{fps:.0f} FPS", (14, 28))
            cv2.imshow(JENDELA, layar)
            if not aplikasi.tombol(cv2.waitKeyEx(1)):
                break
            if cv2.getWindowProperty(JENDELA, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if sumber is not None:
            sumber.release()
        aplikasi.tutup()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
