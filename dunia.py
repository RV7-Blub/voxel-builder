"""Balok voxel hologram yang melayang di depan kamera.

Tidak ada lantai atau batas dunia yang digambar: balok cuma melayang di udara.
Tidak memakai engine 3D: setiap sisi balok diproyeksikan perspektif dengan NumPy,
lalu digambar dari yang paling jauh ke yang paling dekat (painter's algorithm),
berupa kerangka dengan isi tipis dan glow redup.
"""

import json

import cv2
import numpy as np

UKURAN = 20  # ruang sel di setiap sumbu (tidak terlihat, cuma batas penyimpanan)
DEKAT = 0.2  # bidang potong dekat kamera
TRANSPARAN = 0.10  # kepekatan isi balok (0 = cuma kerangka, 1 = padat)
NYALA = 0.25  # kekuatan efek glow garis tepi (0 = tanpa glow)
TERANG_GARIS = 0.85  # kecerahan garis kerangka depan (1 = warna penuh)
TEBAL_GARIS = 2  # tebal garis kerangka depan (piksel)

# Warna BGR. Indeks 0 berarti kosong, jadi palet mulai dari 1.
# Nomornya sama dengan jumlah jari untuk memilih warna (1 jari = biru, dst).
PALET = [
    None,
    (255, 130, 60),  # biru
    (25, 25, 25),  # hitam
    (245, 245, 245),  # putih
    (60, 60, 255),  # merah
]
NAMA_PALET = [None, "biru", "hitam", "putih", "merah"]
# Warna garis tepi. Hitam diberi tepi abu-abu, karena glow hitam tidak terlihat.
GARIS_PALET = [None, PALET[1], (130, 130, 130), PALET[3], PALET[4]]

# (normal, 4 sudut berurutan, kecerahan). Sudut relatif terhadap pojok balok.
ARAH = [
    ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], 0.80),
    ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], 0.62),
    ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], 1.00),
    ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], 0.45),
    ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], 0.90),
    ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], 0.70),
]
SUDUT_KUBUS = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
RUSUK_KUBUS = [(a, b) for a in range(8) for b in range(a + 1, 8)
               if np.abs(SUDUT_KUBUS[a] - SUDUT_KUBUS[b]).sum() == 1]


class Kamera:
    """Kamera yang mengorbit titik tengah ruang balok."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.target = np.full(3, UKURAN / 2)  # titik orbit; digeser oleh pan
        self.yaw = 0.0  # putaran kiri-kanan (radian)
        self.pitch = 0.0  # 0 = lurus dari depan, seperti melihat ke kamera
        self.jarak = 24.0

    def putar(self, d_yaw, d_pitch):
        self.yaw = (self.yaw + d_yaw) % (2 * np.pi)
        self.pitch = float(np.clip(self.pitch + d_pitch, -1.45, 1.45))

    def zoom(self, faktor):
        self.atur_jarak(self.jarak * faktor)

    def atur_jarak(self, jarak):
        self.jarak = float(np.clip(jarak, 12.0, 70.0))

    def geser(self, dx, dy, lebar):
        """Pan: balok ikut bergeser (dx, dy) piksel di layar, sudut orbit tetap.

        Skala piksel ke satuan dunia diambil di kedalaman titik orbit, jadi balok
        terasa menempel di jari berapa pun zoom-nya.
        """
        _, kanan, atas, _ = self.basis()
        skala = self.jarak / self.fokus(lebar)
        # Kamera bergerak berlawanan arah supaya baloknya yang terlihat ikut jari.
        self.target = self.target - kanan * dx * skala + atas * dy * skala
        self.target = np.clip(self.target, -UKURAN / 2, UKURAN * 1.5)

    def basis(self):
        cp = np.cos(self.pitch)
        arah = np.array([cp * np.sin(self.yaw), np.sin(self.pitch), cp * np.cos(self.yaw)])
        posisi = self.target + self.jarak * arah
        depan = -arah
        kanan = np.cross(depan, (0.0, 1.0, 0.0))
        kanan /= np.linalg.norm(kanan)
        atas = np.cross(kanan, depan)
        return posisi, kanan, atas, depan

    @staticmethod
    def fokus(lebar):
        return lebar * 0.9

    def ke_kamera(self, titik):
        """Titik dunia (...,3) ke ruang kamera (...,3) = (kanan, atas, depan)."""
        posisi, kanan, atas, depan = self.basis()
        v = np.asarray(titik, float) - posisi
        return np.stack([v @ kanan, v @ atas, v @ depan], axis=-1)

    def ke_layar(self, ruang_kamera, lebar, tinggi):
        f = self.fokus(lebar)
        z = np.maximum(ruang_kamera[..., 2], 1e-6)
        x = lebar / 2 + f * ruang_kamera[..., 0] / z
        y = tinggi / 2 - f * ruang_kamera[..., 1] / z
        return np.stack([x, y], axis=-1)

    def kedalaman(self, titik):
        """Jarak titik dari kamera searah pandangan."""
        posisi, _, _, depan = self.basis()
        return float((np.asarray(titik, float) - posisi) @ depan)

    def di_kedalaman(self, sx, sy, lebar, tinggi, kedalaman):
        """Titik 3D di bawah piksel (sx, sy) pada bidang sejarak `kedalaman` dari kamera."""
        posisi, arah = self.sinar(sx, sy, lebar, tinggi)
        return posisi + arah * (kedalaman / (arah @ self.basis()[3]))

    def sinar(self, sx, sy, lebar, tinggi):
        """Sinar dari kamera melewati piksel layar (sx, sy)."""
        posisi, kanan, atas, depan = self.basis()
        f = self.fokus(lebar)
        arah = depan + (sx - lebar / 2) / f * kanan - (sy - tinggi / 2) / f * atas
        return posisi, arah / np.linalg.norm(arah)


def ke_int(xy):
    """Koordinat subpiksel untuk fungsi gambar OpenCV (shift=4)."""
    return np.round(xy * 16).astype(np.int32)


def terang(warna, f):
    return tuple(int(min(255, c * f)) for c in warna)


class Dunia:
    def __init__(self):
        self.blok = np.zeros((UKURAN, UKURAN, UKURAN), np.uint8)
        self.riwayat = []  # untuk undo: daftar [(sel, nilai_lama), ...]
        self._muka = None

    # ---------- isi ----------
    def dalam(self, sel):
        return all(0 <= v < UKURAN for v in sel)

    def ubah(self, perubahan, gabung=False):
        """perubahan: daftar (sel, nilai_baru). Disimpan sebagai satu langkah undo.

        gabung=True menyatukannya dengan langkah sebelumnya, supaya satu kali seret
        (banyak balok) cukup di-undo sekali.
        """
        langkah = []
        for sel, nilai in perubahan:
            lama = int(self.blok[sel])
            if lama != nilai:
                langkah.append((sel, lama))
                self.blok[sel] = nilai
        if langkah:
            if gabung and self.riwayat:
                self.riwayat[-1].extend(langkah)
            else:
                self.riwayat.append(langkah)
                self.riwayat = self.riwayat[-200:]
            self._muka = None
        return bool(langkah)

    def taruh(self, sel, warna, gabung=False):
        return sel is not None and self.dalam(sel) and self.ubah([(sel, warna)], gabung)

    def hapus(self, sel, gabung=False):
        return sel is not None and self.dalam(sel) and self.ubah([(sel, 0)], gabung)

    def kosongkan(self):
        self.ubah([(tuple(int(v) for v in s), 0) for s in np.argwhere(self.blok > 0)])

    def undo(self):
        if not self.riwayat:
            return False
        for sel, lama in reversed(self.riwayat.pop()):
            self.blok[sel] = lama
        self._muka = None
        return True

    def jumlah(self):
        return int((self.blok > 0).sum())

    def simpan(self, nama, ekstra=None):
        """ekstra: data lain yang ikut disimpan di file yang sama (misal coretan)."""
        data = [[int(x), int(y), int(z), int(self.blok[x, y, z])]
                for x, y, z in np.argwhere(self.blok > 0)]
        with open(nama, "w", encoding="utf-8") as f:
            json.dump({"ukuran": list(self.blok.shape), "blok": data, **(ekstra or {})}, f)

    def buka(self, nama):
        with open(nama, encoding="utf-8") as f:
            data = json.load(f)
        # Kosongkan lalu isi dalam satu langkah, supaya sekali undo kembali ke sebelumnya.
        baru = {tuple(int(v) for v in s): 0 for s in np.argwhere(self.blok > 0)}
        baru.update({(x, y, z): c for x, y, z, c in data["blok"]
                     if self.dalam((x, y, z)) and 0 < c < len(PALET)})
        self.ubah(list(baru.items()))

    # ---------- raycast ----------
    def tembak(self, kamera, asal, arah):
        """Cari tempat balok dari sinar kursor.

        Mengembalikan (sel_taruh, sel_hapus). Kalau sinar mengenai balok, balok baru
        menempel di sisi yang kena. Kalau tidak, balok melayang di bidang tengah
        (bidang yang menghadap kamera dan melewati titik orbit).
        """
        jauh = np.linalg.norm(asal - kamera.target) + UKURAN * 2
        t = np.arange(0.0, jauh, 0.02)
        titik = asal + t[:, None] * arah
        sel = np.floor(titik).astype(int)
        di_dalam = ((sel >= 0) & (sel < UKURAN)).all(1)
        terisi = np.zeros(len(t), bool)
        s = sel[di_dalam]
        terisi[di_dalam] = self.blok[s[:, 0], s[:, 1], s[:, 2]] > 0
        if terisi.any():
            i = int(np.argmax(terisi))
            hapus = tuple(int(v) for v in sel[i])
            taruh = tuple(int(v) for v in sel[i - 1]) if i > 0 else None
            if taruh is not None and (not self.dalam(taruh) or self.blok[taruh] > 0):
                taruh = None
            return taruh, hapus

        depan = kamera.basis()[3]
        sejajar = arah @ depan
        if sejajar <= 1e-6:
            return None, None
        titik = asal + arah * ((kamera.target - asal) @ depan / sejajar)
        taruh = tuple(int(v) for v in np.floor(titik))
        return (taruh if self.dalam(taruh) else None), None

    # ---------- render ----------
    def muka(self):
        """Semua sisi balok yang tidak tertutup balok lain (di-cache sampai isi berubah)."""
        if self._muka is not None:
            return self._muka
        terisi = self.blok > 0
        pad = np.pad(terisi, 1)
        sudut, normal, warna, garis = [], [], [], []
        n = UKURAN
        for (nx, ny, nz), pojok, kecerahan in ARAH:
            tetangga = pad[1 + nx : 1 + nx + n, 1 + ny : 1 + ny + n, 1 + nz : 1 + nz + n]
            sel = np.argwhere(terisi & ~tetangga)
            if not len(sel):
                continue
            sudut.append(sel[:, None, :] + np.array(pojok)[None])
            normal.append(np.repeat([[nx, ny, nz]], len(sel), 0))
            isi = self.blok[sel[:, 0], sel[:, 1], sel[:, 2]]
            warna.append(np.array([PALET[c] for c in isi], float) * kecerahan)
            garis.append(np.array([GARIS_PALET[c] for c in isi], float))
        if sudut:
            self._muka = (np.concatenate(sudut).astype(float), np.concatenate(normal).astype(float),
                          np.concatenate(warna), np.concatenate(garis))
        else:
            self._muka = (np.zeros((0, 4, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)))
        return self._muka

    def gambar(self, layar, kamera):
        sudut, normal, warna, garis = self.muka()
        if not len(sudut):
            return
        tinggi, lebar = layar.shape[:2]
        posisi = kamera.basis()[0]
        pusat = sudut.mean(axis=1)
        ruang = kamera.ke_kamera(sudut)
        ok = (ruang[..., 2] > DEKAT).all(1)
        xy = ke_int(kamera.ke_layar(ruang, lebar, tinggi))
        menghadap = ((posisi - pusat) * normal).sum(1) > 0
        depan, belakang = np.flatnonzero(ok & menghadap), np.flatnonzero(ok & ~menghadap)

        # 1. Kerangka sisi belakang tipis dan redup: kesan tembus pandang ala hologram.
        for i in belakang:
            cv2.polylines(layar, [xy[i]], True, terang(garis[i], 0.35), 1, cv2.LINE_AA, 4)

        # 2. Isi sisi depan, dari jauh ke dekat, lalu dicampur ke gambar kamera.
        jarak = ((pusat[depan] - posisi) ** 2).sum(1)
        urut = depan[np.argsort(-jarak)]
        lapisan = layar.copy()
        for i in urut:
            cv2.fillConvexPoly(lapisan, xy[i], terang(warna[i], 1.0), cv2.LINE_AA, 4)
        cv2.addWeighted(lapisan, TRANSPARAN, layar, 1 - TRANSPARAN, 0, layar)

        # 3. Kerangka sisi depan, dengan glow tipis (garis yang diburamkan).
        if NYALA > 0:
            nyala = np.zeros_like(layar)
            for i in urut:
                cv2.polylines(nyala, [xy[i]], True, terang(garis[i], 1.0), 3, cv2.LINE_AA, 4)
            nyala = cv2.GaussianBlur(nyala, (0, 0), 4)
            cv2.addWeighted(layar, 1.0, nyala, NYALA, 0, layar)
        for i in urut:
            cv2.polylines(layar, [xy[i]], True, terang(garis[i], TERANG_GARIS), TEBAL_GARIS,
                          cv2.LINE_AA, 4)

    def gambar_kotak(self, layar, kamera, sel, warna, tebal=2):
        """Kerangka satu sel, dipakai untuk bayangan balok dan penanda hapus."""
        if sel is None:
            return
        tinggi, lebar = layar.shape[:2]
        ruang = kamera.ke_kamera(SUDUT_KUBUS + sel)
        if (ruang[:, 2] <= DEKAT).any():
            return
        xy = ke_int(kamera.ke_layar(ruang, lebar, tinggi))
        for a, b in RUSUK_KUBUS:
            cv2.line(layar, tuple(xy[a]), tuple(xy[b]), warna, tebal, cv2.LINE_AA, 4)
