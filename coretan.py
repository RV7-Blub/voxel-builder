"""Coretan 2D di atas layar: garis neon tipis, aura oren tipis, percikan ala Doctor Strange.

Coretan tidak ikut dunia 3D (tidak berputar saat orbit), tapi bisa ditangkap dan digeser.
Aura dirender di resolusi setengah dan di-cache sampai coretan berubah, jadi tetap ringan.
"""

import cv2
import numpy as np

# ---------- gaya ----------
TEBAL_INTI = 2  # tebal garis inti (piksel)
AURA = 0.55  # kekuatan aura oren (0 = tanpa aura)
AURA_SEBAR = 3.0  # seberapa lebar aura menyebar (sigma blur di resolusi setengah)
WARNA_AURA = (20, 115, 255)  # oren Doctor Strange (BGR)
WARNA_PERCIK = np.array([(30, 150, 255), (70, 200, 255), (140, 230, 255)], np.float32)  # oren-emas
PERCIK_PENA = 4  # percikan per frame di ujung pena saat mencoret
PERCIK_CAHAYA = 1.6  # kekuatan cahaya kecil di sekitar percikan (0 = tanpa cahaya)
BARA_PER_DETIK = 0.8  # bara kecil yang berkelip di sepanjang tiap coretan
MAKS_PARTIKEL = 400

# ---------- pena dan geser ----------
JARAK_MIN = 3.0  # piksel; titik baru dicatat kalau pena sudah bergerak sejauh ini
PANJANG_MIN = 12.0  # piksel; coretan yang lebih pendek dibatalkan (cubitan tak sengaja)
HALUS_PENA = 0.55  # 0..1, makin kecil garis makin halus tapi makin tertinggal
RADIUS_PILIH = 40  # piksel; jarak kursor ke coretan supaya bisa ditangkap
TANGKAP_AWAL = 0.25  # detik pertama cubitan kanan yang masih boleh menangkap coretan
SOROT_INGAT = 0.4  # detik; coretan yang baru disorot masih bisa ditangkap (kursor loncat saat mulai cubit)
TEPI_BUANG = 90  # piksel dari tepi layar: coretan yang dilepas di sini dibuang
TEPI_HILANG = 180  # tangan hilang (keluar frame) sambil memegang di dekat tepi ini = dibuang
LEPAS_TENGGANG = 0.3  # detik; cubitan/tangan boleh hilang sebentar tanpa melepas coretan
MAKS_RIWAYAT = 50


class Coretan:
    def __init__(self, lebar, tinggi):
        self.lebar, self.tinggi = lebar, tinggi
        self.goresan = []  # tiap goresan: {"titik": array (N, 2) float32, "warna": int}
        self.riwayat = []
        self.aktif = None  # indeks goresan yang sedang digambar
        self._catatan_pena = None
        self.pena = None  # posisi ujung pena (dihaluskan)
        self.versi = 0
        self._aura = (-1, None)  # (versi, gambar aura)
        self.partikel = np.zeros((0, 6), np.float32)  # x, y, vx, vy, umur, umur_maks
        self.acak = np.random.default_rng()

    # ---------- data ----------
    def _catat(self):
        self.riwayat.append([(g["titik"].copy(), g["warna"]) for g in self.goresan])
        del self.riwayat[:-MAKS_RIWAYAT]

    def _ubah(self):
        self.versi += 1

    def mulai(self, p, warna):
        self._catat()
        self._catatan_pena = self.riwayat[-1]  # dibuang lagi kalau coretannya dibatalkan
        p = np.asarray(p, np.float32)
        self.goresan.append({"titik": p[None].copy(), "warna": warna})
        self.aktif, self.pena = len(self.goresan) - 1, p.copy()
        self._ubah()

    def tambah(self, p):
        if self.aktif is None:
            return
        p = np.asarray(p, np.float32)
        lama = self.pena.copy()
        self.pena += HALUS_PENA * (p - self.pena)
        g = self.goresan[self.aktif]
        if np.linalg.norm(self.pena - g["titik"][-1]) >= JARAK_MIN:
            g["titik"] = np.vstack([g["titik"], self.pena])
            self._ubah()
        self.percik(self.pena, PERCIK_PENA, self.pena - lama)

    def selesai(self):
        """Angkat pena. Coretan yang terlalu pendek dianggap tidak sengaja dan dibatalkan."""
        if self.aktif is not None and self.aktif < len(self.goresan):
            titik = self.goresan[self.aktif]["titik"]
            if np.linalg.norm(np.diff(titik, axis=0), axis=1).sum() < PANJANG_MIN:
                self.goresan.pop(self.aktif)
                # Catatan undo dari mulai() ikut dibuang (dicari, karena mungkin bukan yang terakhir).
                self.riwayat = [r for r in self.riwayat if r is not self._catatan_pena]
                self._ubah()
        self.aktif = self.pena = None

    def cari(self, p):
        """Indeks goresan terdekat dari titik p (dalam RADIUS_PILIH), atau None."""
        if p is None or not self.goresan:
            return None
        terbaik, jarak_terbaik = None, RADIUS_PILIH
        for i, g in enumerate(self.goresan):
            jarak = np.linalg.norm(g["titik"] - p, axis=1).min()
            if jarak < jarak_terbaik:
                terbaik, jarak_terbaik = i, jarak
        return terbaik

    def mulai_geser(self):
        self._catat()

    def geser(self, i, d):
        self.goresan[i]["titik"] += np.asarray(d, np.float32)
        self._ubah()

    def di_tepi(self, p, jarak=TEPI_BUANG):
        x, y = p
        return x < jarak or y < jarak or x > self.lebar - jarak or y > self.tinggi - jarak

    def hapus(self, i):
        """Buang goresan i (riwayat sudah dicatat saat mulai_geser)."""
        g = self.goresan.pop(i)
        if self.aktif is not None:  # goresan yang sedang digambar ikut bergeser nomornya
            self.aktif = None if self.aktif == i else self.aktif - (self.aktif > i)
        for p in g["titik"][:: max(1, len(g["titik"]) // 12)]:
            self.percik(p, 2, np.zeros(2))
        self._ubah()

    def undo(self):
        if not self.riwayat:
            return False
        self.goresan = [{"titik": t, "warna": w} for t, w in self.riwayat.pop()]
        self.aktif = None
        self._ubah()
        return True

    def kosongkan(self):
        if self.goresan:
            self._catat()
            self.goresan = []
            self.aktif = None
            self._ubah()

    def jumlah(self):
        return len(self.goresan)

    def ke_data(self):
        return [{"warna": int(g["warna"]), "titik": g["titik"].round(1).tolist()} for g in self.goresan]

    def dari_data(self, data):
        self._catat()
        self.goresan = [{"titik": np.array(g["titik"], np.float32).reshape(-1, 2), "warna": int(g["warna"])}
                        for g in data if len(g.get("titik", []))]
        self.aktif = None
        self._ubah()

    # ---------- partikel ----------
    def percik(self, p, n, arah):
        """Tambah n percikan di titik p, sedikit terlempar searah gerak pena."""
        if n <= 0:
            return
        sudut = self.acak.uniform(0, 2 * np.pi, n)
        laju = self.acak.uniform(30, 140, n)
        v = np.column_stack([np.cos(sudut), np.sin(sudut)]) * laju[:, None]
        v += np.asarray(arah, np.float32) * 6
        umur = self.acak.uniform(0.25, 0.7, n)
        baru = np.column_stack([np.repeat([p], n, 0), v, umur, umur]).astype(np.float32)
        self.partikel = np.vstack([self.partikel, baru])[-MAKS_PARTIKEL:]

    def perbarui(self, dt):
        """Gerakkan partikel dan munculkan bara di sepanjang coretan."""
        dt = float(np.clip(dt, 0.0, 0.1))
        if len(self.partikel):
            q = self.partikel
            q[:, 0:2] += q[:, 2:4] * dt
            q[:, 2:4] *= 0.90 ** (dt * 30)
            q[:, 3] += 60 * dt  # sedikit jatuh, seperti percikan api
            q[:, 4] -= dt
            self.partikel = q[q[:, 4] > 0]
        for g in self.goresan:
            if self.acak.random() < BARA_PER_DETIK * dt:
                p = g["titik"][self.acak.integers(len(g["titik"]))]
                self.percik(p, 1, np.zeros(2))

    # ---------- render ----------
    def _gambar_aura(self):
        versi, gambar = self._aura
        if versi == self.versi:
            return gambar
        kecil = np.zeros((self.tinggi // 2, self.lebar // 2, 3), np.uint8)
        for g in self.goresan:
            titik = (g["titik"] * 0.5 * 16).astype(np.int32)  # shift 4 bit = presisi subpiksel
            if len(titik) == 1:
                cv2.circle(kecil, tuple(titik[0]), 2 * 16, WARNA_AURA, -1, cv2.LINE_AA, 4)
            else:
                cv2.polylines(kecil, [titik], False, WARNA_AURA, 3, cv2.LINE_AA, 4)
        kecil = cv2.GaussianBlur(kecil, (0, 0), AURA_SEBAR)
        gambar = cv2.resize(kecil, (self.lebar, self.tinggi), interpolation=cv2.INTER_LINEAR)
        self._aura = (self.versi, gambar)
        return gambar

    def gambar(self, layar, warna_inti, sorot=None, buang=False):
        """warna_inti: daftar warna BGR per nomor palet. sorot: goresan yang ditunjuk/dipegang."""
        if self.goresan and AURA > 0:
            cv2.addWeighted(layar, 1.0, self._gambar_aura(), AURA, 0, layar)
        for i, g in enumerate(self.goresan):
            titik = (g["titik"] * 16).astype(np.int32)
            warna = (68, 68, 239) if (i == sorot and buang) else warna_inti[g["warna"]]
            tebal = TEBAL_INTI + 1 if i == sorot else TEBAL_INTI
            if len(titik) == 1:
                cv2.circle(layar, tuple(titik[0]), tebal * 16, warna, -1, cv2.LINE_AA, 4)
            else:
                cv2.polylines(layar, [titik], False, warna, tebal, cv2.LINE_AA, 4)
        # Percikan: garis pendek searah gerak, ditambahkan (additive) supaya menyala,
        # dengan sedikit cahaya di sekitarnya. Makin redup saat umurnya habis.
        if len(self.partikel):
            lapisan = np.zeros_like(layar)
            for x, y, vx, vy, umur, maks in self.partikel:
                f = umur / maks
                warna = tuple(int(c) for c in WARNA_PERCIK[min(2, int(f * 3))] * f ** 0.6)
                ekor = (int(x - vx * 0.04), int(y - vy * 0.04))
                cv2.line(lapisan, (int(x), int(y)), ekor, warna, 1, cv2.LINE_AA)
            cahaya = cv2.GaussianBlur(cv2.resize(lapisan, (self.lebar // 2, self.tinggi // 2),
                                                 interpolation=cv2.INTER_AREA), (0, 0), 2)
            cahaya = cv2.resize(cahaya, (self.lebar, self.tinggi), interpolation=cv2.INTER_LINEAR)
            cv2.add(layar, lapisan, layar)
            cv2.addWeighted(layar, 1.0, cahaya, PERCIK_CAHAYA, 0, layar)
