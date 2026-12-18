"""Voxel Builder: membangun balok hologram 3D dengan tangan lewat webcam.

Tangan kiri  : cubit jempol + telunjuk untuk menaruh balok. Tahan cubitan lalu seret
               untuk menaruh banyak balok sekaligus.
Tangan kanan : cubit jempol + telunjuk untuk menghapus balok. Tahan lalu seret untuk
               menghapus banyak balok.
Mode coret   : genggam tangan kiri 2,5 detik. Cubit kiri untuk mencoret, cubit kanan
               untuk menangkap dan menggeser coretan (lepas di tepi layar = buang).
Ganti warna  : acungkan 1-4 jari (jempol dilipat) selama 1 detik:
               1 biru, 2 hitam, 3 putih, 4 merah.
"""

import argparse
import json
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
import hud
from coretan import LEPAS_TENGGANG, SOROT_INGAT, TANGKAP_AWAL, TEPI_HILANG, Coretan

JENDELA = "Voxel Builder"
LEBAR, TINGGI = 1280, 720
LEBAR_PROSES = 640  # deteksi tangan memakai gambar kecil supaya lancar
FILE_SIMPAN = "dunia.json"
MERAH = hud.BAHAYA
CYAN = hud.AKSEN_BANGUN
ORANYE = hud.AKSEN_ORBIT
STRANGE = hud.AKSEN_CORET
WARNA_TULANG = (200, 180, 70)  # kerangka tangan, sengaja tidak terlalu terang

# Zoom dua tangan (mode orbit). Makin kecil ZOOM_SENSITIF makin pelan zoom-nya.
ZOOM_SENSITIF = 0.5  # tangan 2x lebih jauh -> zoom ~1.4x
ZOOM_ZONA_MATI = 0.05  # perubahan jarak tangan di bawah 5% diabaikan
ZOOM_HALUS = 0.25  # 0..1, makin kecil makin halus meluncurnya
JEDA_SETELAH_CUBIT = 1.0  # detik; validator diam sebentar setelah cubitan dilepas
PAN_TUNDA = 0.15  # detik cubit kiri ditahan sendirian sebelum mulai menggeser (pan)
# Label kiri/kanan dari MediaPipe kadang tertukar sesaat kalau cuma satu tangan terlihat.
# Selama tangan yang sama terus dilacak, labelnya di-voting: satu-dua label salah tidak
# mengubah perannya.
JEJAK_DETIK = 0.5  # berapa lama posisi tangan terakhir diingat
JEJAK_JARAK = 0.18  # jarak pergelangan (dalam lebar gambar) yang masih dianggap tangan yang sama
VOTING_PUDAR = 0.8  # bobot suara lama tiap frame (makin besar makin lama "ingat")
VOTING_GANTI = 1.5  # skor yang dibutuhkan untuk mengganti peran tangan yang sedang dilacak
PENA_STABIL = 0.15  # detik tangan kiri harus terlihat stabil sebelum pena boleh turun

# Kode tombol panah dari cv2.waitKeyEx di Windows
KIRI, ATAS, KANAN, BAWAH = 2424832, 2490368, 2555904, 2621440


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
        self.coretan = Coretan(LEBAR, TINGGI)
        self.pegang = None  # indeks coretan yang sedang dipegang tangan kanan
        self.kursor_pegang = None  # posisi kursor kanan frame lalu, untuk menggeser coretan
        self.pegang_tepi = False  # coretan yang dipegang sedang berada di tepi layar (siap dibuang)
        self.lepas_sejak = None  # waktu cubitan/tangan kanan hilang saat memegang (masa tenggang)
        self.pegang_hilang = False  # tangan kanan sempat tidak terlihat selama masa tenggang
        self.sorot_lalu = (None, -1e9)  # (coretan yang terakhir disorot, waktunya)
        self.cubit_kanan_sejak = -1e9  # waktu cubitan kanan dimulai (untuk TANGKAP_AWAL)
        self.waktu_lalu = None
        self.jejak = {"kiri": (None, -1e9), "kanan": (None, -1e9)}  # (posisi pergelangan, waktu)
        self.satu = None  # pelacak satu tangan: {"pos", "waktu", "skor" (+ kiri / - kanan), "peran"}
        self.kiri_sejak = None  # waktu tangan kiri mulai terlihat terus-menerus
        self.kamera = Kamera()
        self.kiri, self.kanan = Tangan(), Tangan()
        self.warna = 1
        self.tukar = False  # tombol H: tukar peran tangan kiri/kanan
        self.latar_kamera = True
        self.bantuan = False  # tombol I: panel bantuan lengkap
        self.fps = 0.0
        self.pesan, self.waktu_pesan = "", 0.0
        # Seret taruh: kedalaman bidang tempat balok disusun dan titik seret terakhir.
        self.seret_kedalaman = None
        self.seret_titik = None
        # Mode: None (terkunci), "bangun" (taruh + hapus), "orbit", atau "coret".
        # Tanpa kamera langsung mode bangun supaya mouse bisa dipakai.
        self.mode = None if pakai_kamera else "bangun"
        self.val_buka = Validator()  # tangan terbuka -> mode bangun
        self.val_genggam = Validator()  # tangan kanan digenggam -> mode orbit
        self.val_coret = Validator()  # tangan kiri digenggam -> mode coret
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

    def pilah_tangan(self, hasil, waktu=0.0):
        """Kembalikan (titik kiri, titik kanan), masing-masing (21, 3) atau None."""
        kiri = kanan = None
        if hasil is not None and hasil.multi_hand_landmarks:
            semua = [np.array([(p.x, p.y, getattr(p, "z", 0.0)) for p in t.landmark])
                     for t in hasil.multi_hand_landmarks]
            label = [h.classification[0].label for h in hasil.multi_handedness]
            if len(semua) == 2:
                # Dua tangan: yang di kiri layar (gambar sudah dicermin) adalah tangan kiri.
                kiri, kanan = sorted(semua, key=lambda t: t[0, 0])
            else:
                peran = self.peran_satu_tangan(semua[0][0, :2], label[0], waktu)
                kiri, kanan = (semua[0], None) if peran == "kiri" else (None, semua[0])
        if kiri is not None and kanan is not None:
            self.satu = None  # dua tangan: peran dari posisi, pelacak satu tangan mulai ulang
        for nama, t in (("kiri", kiri), ("kanan", kanan)):
            if t is not None:
                self.jejak[nama] = (t[0, :2].copy(), waktu)
        return (kanan, kiri) if self.tukar else (kiri, kanan)

    def peran_satu_tangan(self, pos, label, waktu):
        """Peran ("kiri"/"kanan") tangan yang terlihat sendirian, dari voting label."""
        suara = 1.0 if label == "Left" else -1.0
        t = self.satu
        if t is not None and waktu - t["waktu"] < JEJAK_DETIK and np.linalg.norm(pos - t["pos"]) < JEJAK_JARAK:
            # Tangan yang sama masih dilacak: tambahkan suaranya, ganti peran hanya kalau jelas.
            skor = VOTING_PUDAR * t["skor"] + suara
            peran = t["peran"]
            if peran == "kiri" and skor < -VOTING_GANTI:
                peran = "kanan"
            elif peran == "kanan" and skor > VOTING_GANTI:
                peran = "kiri"
        else:
            # Tangan baru. Kalau dekat posisi tangan yang barusan terlihat (misal tangan satunya
            # baru keluar frame), ikut perannya. Kalau tidak, label + sedikit petunjuk sisi layar.
            dekat = [(np.linalg.norm(pos - p), nama) for nama, (p, kapan) in self.jejak.items()
                     if p is not None and waktu - kapan < JEJAK_DETIK]
            if dekat and min(dekat)[0] < JEJAK_JARAK:
                skor = (3.0 if min(dekat)[1] == "kiri" else -3.0) + suara
            else:
                skor = suara + (0.5 if pos[0] < 0.5 else -0.5)
            peran = "kiri" if skor > 0 else "kanan"
        self.satu = {"pos": pos.copy(), "waktu": waktu, "skor": skor, "peran": peran}
        return peran

    def tombol(self, kode):
        """Mengembalikan False kalau aplikasi harus ditutup."""
        if kode == -1:
            return True
        huruf = chr(kode & 0xFF).lower() if kode < 256 else ""
        if huruf == "q" or kode == 27:
            return False
        if huruf and "1" <= huruf <= str(len(PALET) - 1):
            self.warna = int(huruf)
            self.info(f"Warna {NAMA_PALET[self.warna]}")
        elif huruf == "u":
            # Di mode coret, undo dan hapus semua berlaku untuk coretan.
            target = self.coretan if self.mode == "coret" else self.dunia
            self.info("Undo" if target.undo() else "Tidak ada yang bisa di-undo")
        elif huruf == "c":
            if self.mode == "coret":
                self.coretan.kosongkan()
                self.info("Semua coretan dihapus (U untuk batal)")
            else:
                self.dunia.kosongkan()
                self.info("Semua balok dihapus (U untuk batal)")
        elif huruf == "s":
            self.dunia.simpan(FILE_SIMPAN, {"coretan": self.coretan.ke_data()})
            self.info(f"Tersimpan ke {FILE_SIMPAN}")
        elif huruf == "l":
            try:
                self.dunia.buka(FILE_SIMPAN)
                with open(FILE_SIMPAN, encoding="utf-8") as f:
                    self.coretan.dari_data(json.load(f).get("coretan", []))
                self.info(f"Dibuka dari {FILE_SIMPAN}")
            except (OSError, ValueError, KeyError, TypeError) as e:
                self.info(f"Gagal membuka: {e}")
        elif huruf == "r":
            self.kamera.reset()
        elif huruf == "v":
            self.latar_kamera = not self.latar_kamera
        elif huruf == "m":
            self.ganti_mode({"bangun": "orbit", "orbit": "coret"}.get(self.mode, "bangun"))
        elif huruf == "i":
            self.bantuan = not self.bantuan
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

    # ---------- coret ----------
    def tangan_coret(self, p, waktu):
        """Tangan kiri di mode coret: tahan cubitan = pena turun."""
        if p.kursor is None or not p.tahan:
            self.coretan.selesai()
            return
        if self.coretan.aktif is None and self.kiri.ada and waktu - self.kiri_sejak < PENA_STABIL:
            return  # tangan kiri baru muncul: bisa jadi tangan kanan yang salah terbaca
        if p.mulai or self.coretan.aktif is None:
            self.coretan.mulai(p.kursor, self.warna)
        else:
            self.coretan.tambah(p.kursor)

    def ikuti_kursor(self, kursor):
        """Geser coretan yang dipegang mengikuti kursor kanan."""
        self.coretan.geser(self.pegang, kursor - self.kursor_pegang)
        self.kursor_pegang = kursor.copy()
        self.pegang_tepi = self.coretan.di_tepi(kursor)

    def tangan_geser_coret(self, p, terlihat, waktu):
        """Tangan kanan di mode coret: cubit coretan lalu seret untuk menggeser.

        terlihat: kursor berasal dari tangan (atau mouse kalau tanpa kamera), bukan sisa
        posisi mouse saat tangannya hilang. Mengembalikan (coretan yang disorot, akan dibuang).
        """
        if self.pegang is not None:
            if p.kursor is not None and p.tahan and terlihat:
                # Cubitan terbaca lagi: lanjut dari titik cubitan terakhir (gerakan selama
                # tersendat tidak hilang). Loncatan besar = tangan terdeteksi di tempat lain.
                if self.lepas_sejak is not None and np.linalg.norm(p.kursor - self.kursor_pegang) > 200:
                    self.kursor_pegang = p.kursor.copy()
                self.lepas_sejak, self.pegang_hilang = None, False
                self.ikuti_kursor(p.kursor)
                return self.pegang, self.pegang_tepi
            # Cubitan terbaca lepas atau tangan hilang. Sering cuma salah baca sesaat saat
            # tangan bergerak cepat, jadi tunggu LEPAS_TENGGANG detik sebelum benar-benar melepas.
            # Selama menunggu coretan dibekukan: saat jari membuka, titik tengah jempol-telunjuk
            # meloncat, dan kalau diikuti coretan bisa terseret menjauh dari tepi.
            if self.lepas_sejak is None:
                self.lepas_sejak = waktu
            if p.kursor is None or not terlihat:
                self.pegang_hilang = True
            if waktu - self.lepas_sejak < LEPAS_TENGGANG:
                return self.pegang, self.pegang_tepi
            # Benar-benar dilepas. Dibuang kalau dilepas di tepi, atau tangan keluar frame
            # sambil memegang coretan di dekat tepi (seperti melempar keluar layar).
            dekat = self.pegang_hilang and self.coretan.di_tepi(self.kursor_pegang, TEPI_HILANG)
            if self.pegang_tepi or dekat:
                self.coretan.hapus(self.pegang)
                self.info("Coretan dibuang (U untuk batal)")
            self.pegang, self.pegang_tepi = None, False
            self.lepas_sejak, self.pegang_hilang = None, False
            self.sorot_lalu = (None, -1e9)
            return None, False

        if p.kursor is None or not terlihat:
            return None, False
        if p.mulai:
            self.cubit_kanan_sejak = waktu
        sorot = self.coretan.cari(p.kursor)
        if sorot is not None:
            self.sorot_lalu = (sorot, waktu)
        # Boleh menangkap di awal cubitan, bukan cuma di frame pertamanya: kursor masih
        # meluncur sebentar dari posisi jari terbuka ke titik cubitan.
        if p.tahan and waktu - self.cubit_kanan_sejak < TANGKAP_AWAL:
            calon, kapan = self.sorot_lalu
            if (sorot is None and calon is not None and waktu - kapan < SOROT_INGAT
                    and calon < self.coretan.jumlah()):
                sorot = calon
            if sorot is not None:
                self.coretan.mulai_geser()
                self.pegang, self.kursor_pegang = sorot, p.kursor.copy()
                self.lepas_sejak, self.pegang_hilang = None, False
        return sorot, False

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
            self.coretan.selesai()
            self.pegang, self.pegang_tepi = None, False
            self.lepas_sejak, self.pegang_hilang = None, False
            self.info(f"Mode {mode} aktif")

    def frame(self, gambar_kamera, hasil, waktu=None):
        waktu = time.monotonic() if waktu is None else waktu
        kiri, kanan = self.pilah_tangan(hasil, waktu)
        self.kiri.perbarui(kiri, LEBAR, TINGGI)
        if not self.kiri.ada:
            self.kiri_sejak = None
        elif self.kiri_sejak is None:
            self.kiri_sejak = waktu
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
        if self.val_coret.perbarui(boleh and self.mode != "coret" and self.kiri.genggam, waktu):
            self.ganti_mode("coret")
        # Ganti warna: jumlah jari dari tangan mana saja (kiri didahulukan).
        tangan = self.tangan_warna()
        jari = tangan.jari if tangan else None
        if self.val_warna.perbarui(jari if boleh else None, waktu):
            self.warna = jari
            self.info(f"Warna {NAMA_PALET[jari]}")

        if gambar_kamera is not None and self.latar_kamera:
            # Sedikit diredupkan supaya hologram lebih nyala.
            layar = cv2.convertScaleAbs(gambar_kamera, alpha=0.85)
        else:
            layar = np.full((TINGGI, LEBAR, 3), (28, 22, 18), np.uint8)

        bayangan = target_hapus = None
        sorot, buang = None, False
        if self.mode == "coret":
            self.tangan_coret(self.penunjuk(self.kiri, "kiri"), waktu)
            terlihat = self.kanan.ada or self.tangan is None  # tanpa kamera: mouse
            sorot, buang = self.tangan_geser_coret(self.penunjuk(self.kanan, "kanan"), terlihat, waktu)
        elif self.mode == "bangun":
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
        self.coretan.perbarui(0.0 if self.waktu_lalu is None else waktu - self.waktu_lalu)
        self.waktu_lalu = waktu
        self.coretan.gambar(layar, GARIS_PALET, sorot, buang)
        if buang:
            hud.panel(layar, 3, 3, LEBAR - 4, TINGGI - 4, r=14, alpha=0.0, tepi=MERAH)
            hud.chip(layar, "Lepas untuk membuang", LEBAR / 2, TINGGI / 2 - 18, 15, MERAH, "semi",
                     "tengah", titik=MERAH)
        if not self.kiri.cubit:
            self.dunia.gambar_kotak(layar, self.kamera, bayangan, GARIS_PALET[self.warna], 2)
        self.dunia.gambar_kotak(layar, self.kamera, target_hapus, MERAH, 2)
        self.gambar_tangan(layar, waktu)
        if self.mode == "orbit" and self.zoom_awal is not None:
            a, b = (tuple(t.kursor.astype(int)) for t in (self.kiri, self.kanan))
            cv2.line(layar, a, b, ORANYE, 1, cv2.LINE_AA)
            hud.chip(layar, f"Zoom {self.zoom_awal[1] / self.kamera.jarak:.2f}×", (a[0] + b[0]) / 2,
                     min(a[1], b[1]) - 50, 15, ORANYE, "semi", "tengah")
        self.gambar_hud(layar)
        return layar

    def gambar_tangan(self, layar, waktu):
        if self.mode == "bangun":
            peran = ((self.kiri, GARIS_PALET[self.warna], "Taruh"), (self.kanan, MERAH, "Hapus"))
        elif self.mode == "coret":
            peran = ((self.kiri, STRANGE, "Coret"), (self.kanan, STRANGE, "Geser"))
        elif self.mode == "orbit" and self.zoom_awal is not None:
            peran = ((self.kiri, ORANYE, ""), (self.kanan, ORANYE, ""))  # label ZOOM saja
        elif self.mode == "orbit":
            peran = ((self.kiri, ORANYE, "Geser"), (self.kanan, ORANYE, "Putar"))
        else:
            peran = ((self.kiri, (150, 150, 150), ""), (self.kanan, (150, 150, 150), ""))
        for tangan, warna, nama in peran:
            if not tangan.ada:
                continue
            titik = tangan.titik.round().astype(int)
            for a, b in TULANG:
                cv2.line(layar, tuple(titik[a]), tuple(titik[b]), WARNA_TULANG, 1, cv2.LINE_AA)
            for x, y in titik:
                cv2.circle(layar, (int(x), int(y)), 2, (235, 235, 235), -1, cv2.LINE_AA)
            # Cincin progres validator di telapak tangan.
            jari = tangan.jari if tangan.jari == self.val_warna.nilai else None
            for validator, syarat, w, teks in (
                (self.val_buka, tangan.terbuka, CYAN, "Mode bangun"),
                (self.val_genggam, tangan is self.kanan and tangan.genggam, ORANYE, "Mode orbit"),
                (self.val_coret, tangan is self.kiri and tangan.genggam, STRANGE, "Mode coret"),
                (self.val_warna, jari is not None and tangan is self.tangan_warna(),
                 GARIS_PALET[jari or 1], f"{jari} jari · {NAMA_PALET[jari or 1].capitalize()}"),
            ):
                p = validator.progres(waktu)
                if syarat and p is not None:
                    pusat = tuple(tangan.telapak.astype(int))
                    cv2.circle(layar, pusat, 38, (70, 50, 38), 3, cv2.LINE_AA)
                    cv2.ellipse(layar, pusat, (38, 38), -90, 0, 360 * p, w, 4, cv2.LINE_AA)
                    hud.chip(layar, f"{teks}  {p * 100:.0f}%", pusat[0], pusat[1] + 50, 13,
                             jangkar="tengah", titik=w)
            x, y = tangan.kursor.astype(int)
            cv2.circle(layar, (x, y), 9 if tangan.cubit else 7, warna, -1 if tangan.cubit else 2, cv2.LINE_AA)
            cv2.circle(layar, (x, y), 11, (235, 235, 235), 1, cv2.LINE_AA)
            if nama:
                hud.chip(layar, nama, x + 18, y - 30, 12, titik=warna, pad=(9, 5))

    def gambar_palet(self, layar):
        """Panel warna di atas tengah: 4 contoh warna, nomor jarinya, dan nama warna aktif."""
        lebar = layar.shape[1]
        sisi, sela, pad = 34, 10, 12
        nama = NAMA_PALET[self.warna].capitalize()
        lebar_nama = max(hud.ukur(nama, 16, "semi")[0], hud.ukur("1–4 jari", 12)[0])
        lebar_panel = pad + 4 * sisi + 3 * sela + pad + 1 + pad + lebar_nama + pad
        x1, y1 = lebar // 2 - lebar_panel // 2, hud.JARAK
        y2 = y1 + 10 + sisi + 22
        hud.panel(layar, x1, y1, x1 + lebar_panel, y2)
        for i in range(1, len(PALET)):
            kx = x1 + pad + (i - 1) * (sisi + sela)
            ky = y1 + 10
            dipilih = i == self.warna
            if dipilih:
                hud.kotak_warna(layar, kx - 4, ky - 4, kx + sisi + 4, ky + sisi + 4, hud.PANEL, 11,
                                tepi=hud.TEKS, tebal=2)
            hud.kotak_warna(layar, kx, ky, kx + sisi, ky + sisi, PALET[i], 8, tepi=(120, 120, 120))
            hud.teks(layar, str(i), kx + sisi / 2, ky + sisi + 3, 12,
                     hud.TEKS if dipilih else hud.REDUP, "semi" if dipilih else "biasa", "tengah")
        xg = x1 + pad + 4 * sisi + 3 * sela + pad
        cv2.line(layar, (xg, y1 + 12), (xg, y2 - 12), hud.TEPI, 1, cv2.LINE_AA)
        hud.teks(layar, nama, xg + pad, y1 + 12, 16, hud.TEKS, "semi")
        hud.teks(layar, "1–4 jari", xg + pad, y1 + 36, 12, hud.REDUP)
        return y2

    def gambar_hud(self, layar):
        tinggi, lebar = layar.shape[:2]
        j = hud.JARAK
        # Kiri atas: mode aktif.
        nama_mode, aksen = {"bangun": ("Mode Bangun", CYAN), "orbit": ("Mode Orbit", ORANYE),
                            "coret": ("Mode Coret", STRANGE)}.get(
            self.mode, ("Terkunci", hud.AKSEN_KUNCI))
        hud.chip(layar, nama_mode, j, j, 15, berat="semi", titik=aksen, pad=(14, 9))
        # Kanan atas: status.
        x1, *_ = hud.chip(layar, f"{self.fps:.0f} FPS", lebar - j, j, 13, hud.REDUP, jangkar="kanan",
                          pad=(12, 9))
        jumlah = (f"{self.coretan.jumlah()} coretan" if self.mode == "coret"
                  else f"{self.dunia.jumlah()} balok")
        hud.chip(layar, jumlah, x1 - 8, j, 13, jangkar="kanan", pad=(12, 9))
        bawah_palet = self.gambar_palet(layar)

        # Bawah tengah: satu baris petunjuk sesuai mode + tombol bantuan.
        petunjuk = {
            "bangun": "Cubit kiri: taruh   ·   Cubit kanan: hapus   ·   Tahan + seret: banyak",
            "orbit": "Cubit kanan: putar   ·   Cubit kiri: geser   ·   Cubit dua tangan: zoom",
            "coret": "Cubit kiri: coret   ·   Cubit kanan: geser coretan   ·   Lepas di tepi: buang",
        }.get(self.mode, "Buka tangan: mode bangun   ·   Genggam kanan: orbit   ·   Genggam kiri: coret")
        w_teks = hud.ukur(petunjuk, 14)[0]
        w_kunci = hud.ukur("I", 12, "semi")[0] + 10
        w_label = hud.ukur("Bantuan", 13)[0]
        lebar_panel = 16 + w_teks + 20 + 1 + 16 + w_kunci + 8 + w_label + 16
        px1, py1 = lebar // 2 - lebar_panel // 2, tinggi - j - 38
        hud.panel(layar, px1, py1, px1 + lebar_panel, py1 + 38)
        hud.teks(layar, petunjuk, px1 + 16, py1 + 9, 14, hud.TEKS)
        xg = px1 + 16 + w_teks + 20
        cv2.line(layar, (xg, py1 + 10), (xg, py1 + 28), hud.TEPI, 1, cv2.LINE_AA)
        w = hud.tombol_kunci(layar, "I", xg + 16, py1 + 10)
        hud.teks(layar, "Bantuan", xg + 16 + w + 8, py1 + 9, 13,
                 hud.TEKS if self.bantuan else hud.REDUP)

        # Notifikasi singkat di bawah palet, memudar di akhir.
        umur = time.monotonic() - self.waktu_pesan
        if umur < 2.0 and self.pesan:
            pudar = min(1.0, (2.0 - umur) / 0.35)
            w, h = hud.ukur(self.pesan, 15, "semi")
            nx1, ny1 = lebar // 2 - (w + 28) // 2, bawah_palet + 10
            hud.panel(layar, nx1, ny1, nx1 + w + 28, ny1 + h + 14, alpha=hud.PANEL_ALPHA * pudar,
                      tepi=None)
            hud.teks(layar, self.pesan, nx1 + 14, ny1 + 6, 15, hud.TEKS, "semi", alpha=pudar)

        if self.bantuan:
            self.gambar_bantuan(layar)

    def gambar_bantuan(self, layar):
        """Panel bantuan lengkap di kanan (tombol I)."""
        lebar = layar.shape[1]
        gestur = [("Buka tangan 2,5 dtk", "Mode bangun"), ("Genggam kanan 2,5 dtk", "Mode orbit"),
                  ("Genggam kiri 2,5 dtk", "Mode coret"),
                  ("1–4 jari, 1 dtk", "Ganti warna"), ("Cubit kiri / kanan", "Taruh / hapus"),
                  ("Tahan cubit + seret", "Banyak balok")]
        tombol = [("1–4", "Warna"), ("U", "Undo"), ("C", "Hapus semua"), ("S", "Simpan"),
                  ("L", "Buka"), ("M", "Ganti mode"), ("H", "Tukar tangan"), ("V", "Latar kamera"),
                  ("← →", "Orbit"), ("+ −", "Zoom"), ("R", "Reset kamera"), ("Q", "Keluar")]
        baris = 24
        lebar_panel = 330
        tinggi_panel = 16 + 22 + 10 + 18 + len(gestur) * baris + 12 + 18 + (len(tombol) + 1) // 2 * baris + 12
        x1, y1 = lebar - hud.JARAK - lebar_panel, hud.JARAK + 48
        hud.panel(layar, x1, y1, x1 + lebar_panel, y1 + tinggi_panel, alpha=0.85)
        x, y = x1 + 18, y1 + 14
        hud.teks(layar, "Bantuan", x, y, 17, hud.TEKS, "semi")
        y += 34
        hud.teks(layar, "GESTUR", x, y, 11, hud.REDUP, "semi")
        y += 18
        for kiri, kanan in gestur:
            hud.teks(layar, kiri, x, y, 13, hud.TEKS)
            hud.teks(layar, kanan, x1 + lebar_panel - 18, y, 13, hud.REDUP, jangkar="kanan")
            y += baris
        y += 12
        hud.teks(layar, "TOMBOL", x, y, 11, hud.REDUP, "semi")
        y += 18
        kolom = (lebar_panel - 36) // 2
        for i, (kunci, arti) in enumerate(tombol):
            kx, ky = x + (i % 2) * kolom, y + (i // 2) * baris
            w = hud.tombol_kunci(layar, kunci, kx, ky + 1)
            hud.teks(layar, arti, kx + w + 8, ky, 13, hud.TEKS)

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
            aplikasi.fps = fps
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
