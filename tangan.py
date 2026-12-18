"""Membaca gestur dari 21 titik MediaPipe Hands: cubit, tangan terbuka, genggam, dan jumlah jari."""

import numpy as np

JEMPOL, TELUNJUK, PERGELANGAN, PANGKAL_TENGAH, PANGKAL_KELINGKING = 4, 8, 0, 9, 17
# (ujung, sendi tengah) untuk telunjuk, tengah, manis, kelingking
JARI = [(8, 6), (12, 10), (16, 14), (20, 18)]

CUBIT_TUTUP = 0.28  # rasio jarak ujung jari / ukuran tangan saat dianggap mencubit
CUBIT_BUKA = 0.42  # harus lebih besar dari CUBIT_TUTUP supaya tidak berkedip
HALUS = 0.65  # 0..1, makin kecil kursor makin halus tapi makin tertinggal dari jari
TAHAN_DETIK = 2.5  # lama gestur validator harus ditahan
TOLERANSI = 0.3  # gestur boleh hilang sebentar (detik) tanpa mengulang hitungan
MULAI_TAMPIL = 0.4  # cincin progres baru muncul setelah gestur ditahan selama ini

# Syarat gestur validator (makin besar = makin ketat, harus lebih disengaja).
LURUS_MIN = 0.96  # kelurusan jari terbuka: jarak pangkal-ujung / panjang ruas jari
# Panjang jari (pangkal-ujung, 3D) / ukuran telapak minimal saat terbuka:
# telunjuk, tengah, manis, kelingking. Jari yang agak ditekuk jadi lebih pendek.
PANJANG_MIN = [0.65, 0.72, 0.66, 0.50]
RENGGANG_MIN = 0.75  # jarak ujung telunjuk-kelingking / ukuran tangan (jari harus direnggangkan)
GENGGAM_MAKS = 0.5  # ujung jari ke pusat telapak / ukuran tangan saat menggenggam
GENGGAM_LURUS_MAKS = 0.6  # kelurusan 3D tiap jari harus di bawah ini (jari benar-benar melengkung)
DIAM_MAKS = 0.035  # gerak telapak per frame / ukuran tangan; tangan harus hampir diam

# Gestur jumlah jari untuk ganti warna: 1-4 jari diacungkan berurutan dari telunjuk,
# jempol dilipat ke telapak (kalau jempol keluar, tidak dihitung).
TAHAN_WARNA = 1.0  # detik gestur jari harus ditahan
ACUNG_LURUS_MIN = 0.9  # kelurusan minimal jari yang diacungkan
ACUNG_PANJANG = 0.85  # jari diacungkan minimal sepanjang ini x PANJANG_MIN
LIPAT_LURUS_MAKS = 0.8  # kelurusan maksimal jari yang dilipat
JEMPOL_LIPAT_MAKS = 0.95  # ujung jempol ke pangkal kelingking / ukuran tangan saat dilipat


def bentuk_jari(p3):
    """Untuk tiap jari (telunjuk..kelingking) di 3D: (kelurusan, panjang relatif).

    kelurusan 1.0 = lurus sempurna. Memakai kedalaman z dari MediaPipe, karena jari
    yang ditekuk ke arah kamera di gambar 2D cuma terlihat memendek, bukan bengkok.
    """
    ukuran = np.linalg.norm(p3[PERGELANGAN] - p3[PANGKAL_TENGAH]) + 1e-6
    hasil = []
    for ujung, _ in JARI:
        ruas = p3[ujung - 3 : ujung + 1]  # pangkal, sendi tengah, sendi ujung, ujung
        panjang_ruas = np.linalg.norm(np.diff(ruas, axis=0), axis=1).sum() + 1e-6
        lurus = np.linalg.norm(ruas[-1] - ruas[0])
        hasil.append((lurus / panjang_ruas, lurus / ukuran))
    return hasil


def hitung_jari(bentuk, tekuk, jempol_lipat):
    """Jumlah jari yang diacungkan (1-4), atau None kalau bukan gestur angka yang jelas.

    Jari yang diacungkan harus berurutan dari telunjuk (1 = telunjuk, 2 = telunjuk +
    tengah, dst), sisanya benar-benar dilipat. Jari setengah tekuk membuatnya None.
    """
    if not jempol_lipat:
        return None
    acung = []
    for (lurus, panjang), batas, ditekuk in zip(bentuk, PANJANG_MIN, tekuk):
        if lurus > ACUNG_LURUS_MIN and panjang > ACUNG_PANJANG * batas and not ditekuk:
            acung.append(True)
        elif ditekuk and lurus < LIPAT_LURUS_MAKS:
            acung.append(False)
        else:
            return None
    jumlah = sum(acung)
    if jumlah == 0 or acung != [True] * jumlah + [False] * (4 - jumlah):
        return None
    return jumlah


def jari_tekuk(px):
    return [np.linalg.norm(px[u] - px[PERGELANGAN]) < np.linalg.norm(px[s] - px[PERGELANGAN])
            for u, s in JARI]


class Tangan:
    """Status satu tangan (kiri atau kanan) dari frame ke frame."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ada = False
        self.kursor = None  # titik cubitan di layar (piksel), sudah dihaluskan
        self.geser = np.zeros(2)  # perpindahan kursor sejak frame lalu
        self.cubit = False  # sedang mencubit
        self.mulai = False  # cubitan baru dimulai di frame ini
        self.terbuka = False  # kelima jari lurus
        self.genggam = False  # keempat jari menekuk (kepalan)
        self.jari = None  # 1-4 jari diacungkan (gestur ganti warna), atau None
        self.titik = None  # 21 titik di layar, untuk digambar
        self.telapak = None  # pusat telapak, tempat cincin progres validator
        self.gerak = 0.0  # kecepatan telapak (dihaluskan), untuk syarat tangan diam

    def perbarui(self, titik_norm, lebar, tinggi):
        """titik_norm: array (21, 3) x, y, z dari MediaPipe (atau (21, 2) tanpa z), atau None."""
        self.mulai = False
        if titik_norm is None:
            self.reset()
            return
        px = titik_norm[:, :2] * (lebar, tinggi)  # jarak dihitung di piksel supaya tidak gepeng
        z = titik_norm[:, 2] * lebar if titik_norm.shape[1] > 2 else np.zeros(len(px))
        p3 = np.column_stack([px, z])  # z MediaPipe berskala sama dengan x
        ukuran = np.linalg.norm(px[PERGELANGAN] - px[PANGKAL_TENGAH]) + 1e-6
        rasio = np.linalg.norm(px[JEMPOL] - px[TELUNJUK]) / ukuran
        tekuk = jari_tekuk(px)
        telapak = px[[0, 5, 9, 13, 17]].mean(axis=0)

        # Tangan harus hampir diam: gestur yang lewat sambil bergerak tidak dihitung.
        gerak = 0.0 if self.telapak is None else np.linalg.norm(telapak - self.telapak) / ukuran
        self.gerak = gerak if self.telapak is None else 0.6 * self.gerak + 0.4 * gerak
        diam = self.gerak < DIAM_MAKS

        # Terbuka penuh: 4 jari lurus, direnggangkan, dan jempol menjauh dari telapak.
        jempol_keluar = np.linalg.norm(px[JEMPOL] - px[PANGKAL_KELINGKING]) > 1.1 * ukuran
        renggang = np.linalg.norm(px[TELUNJUK] - px[20]) / ukuran > RENGGANG_MIN
        bentuk = bentuk_jari(p3)
        jari_lurus = all(lurus > LURUS_MIN and panjang > batas
                         for (lurus, panjang), batas in zip(bentuk, PANJANG_MIN))
        self.terbuka = jari_lurus and renggang and jempol_keluar and rasio > CUBIT_BUKA and diam
        # Genggam penuh: keempat ujung jari menekuk sampai dekat pusat telapak.
        dekat_telapak = all(np.linalg.norm(px[u] - telapak) / ukuran < GENGGAM_MAKS for u, _ in JARI)
        melengkung = all(lurus < GENGGAM_LURUS_MAKS for lurus, _ in bentuk)
        self.genggam = sum(tekuk) >= 4 and dekat_telapak and melengkung and diam
        # Gestur angka: tangan diam dan tidak sedang mencubit.
        jempol_lipat = np.linalg.norm(px[JEMPOL] - px[PANGKAL_KELINGKING]) < JEMPOL_LIPAT_MAKS * ukuran
        jari = hitung_jari(bentuk, tekuk, jempol_lipat)
        self.jari = jari if diam and rasio > CUBIT_BUKA else None

        # Kepalan juga membuat jempol dekat telunjuk: jangan dianggap cubit.
        if not self.cubit and rasio < CUBIT_TUTUP and not tekuk[0]:
            self.cubit = self.mulai = True
        elif self.cubit and (rasio > CUBIT_BUKA or self.genggam):
            self.cubit = False

        # Kursor = titik temu jempol dan telunjuk, persis di tempat jari mencubit.
        tengah = (px[JEMPOL] + px[TELUNJUK]) / 2
        if self.kursor is None:
            self.kursor, self.geser = tengah, np.zeros(2)
        else:
            baru = self.kursor + HALUS * (tengah - self.kursor)
            self.geser, self.kursor = baru - self.kursor, baru
        self.ada = True
        self.titik = px
        self.telapak = telapak


class Validator:
    """Gestur harus ditahan beberapa detik (bawaan TAHAN_DETIK) sebelum dianggap sah."""

    def __init__(self, tahan=TAHAN_DETIK):
        self.tahan = tahan
        self.awal = None
        self.terakhir = None
        self.sudah = False
        self.nilai = None  # gestur yang sedang ditahan (misal jumlah jari)

    def perbarui(self, kondisi, waktu):
        """Mengembalikan True satu kali, tepat saat gestur sudah ditahan cukup lama.

        kondisi boleh bool atau nilai (misal jumlah jari): kalau nilainya berganti,
        hitungan diulang dari awal.
        """
        if kondisi:
            if self.awal is None or waktu - self.terakhir > TOLERANSI or kondisi != self.nilai:
                self.awal, self.sudah, self.nilai = waktu, False, kondisi
            self.terakhir = waktu
            if not self.sudah and waktu - self.awal >= self.tahan:
                self.sudah = True
                return True
        elif self.terakhir is not None and waktu - self.terakhir > TOLERANSI:
            self.awal = None
        return False

    def progres(self, waktu):
        """0..1 selama gestur sedang ditahan, None kalau tidak sedang ditahan."""
        if self.awal is None or self.sudah or waktu - self.terakhir > TOLERANSI:
            return None
        if waktu - self.awal < MULAI_TAMPIL:  # gestur sekilas tidak perlu memunculkan cincin
            return None
        return min(1.0, (waktu - self.awal) / self.tahan)


TULANG = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
          (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
          (17, 18), (18, 19), (19, 20)]
