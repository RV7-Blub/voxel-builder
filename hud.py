"""Komponen HUD: panel membulat semi-transparan, chip, dan teks halus.

Teks dirender dengan Pillow memakai font sistem (Segoe UI di Windows) lalu di-cache,
jadi tiap teks cuma dirender sekali. Kalau Pillow atau font-nya tidak ada, otomatis
kembali ke font bawaan OpenCV.
"""

import os
from collections import OrderedDict

import cv2
import numpy as np

# ---------- token desain (BGR) ----------
PANEL = (42, 23, 15)  # slate-900 #0F172A
PANEL_ALPHA = 0.72
TEPI = (85, 65, 51)  # slate-700 #334155
TEKS = (252, 250, 248)  # slate-50 #F8FAFC
REDUP = (184, 163, 148)  # slate-400 #94A3B8
AKSEN_BANGUN = (238, 211, 34)  # cyan-400 #22D3EE
AKSEN_ORBIT = (250, 139, 167)  # violet-400 #A78BFA
AKSEN_CORET = (20, 140, 255)  # oren Doctor Strange #FF8C14
AKSEN_KUNCI = (184, 163, 148)
BAHAYA = (68, 68, 239)  # red-500 #EF4444
JARAK = 16  # margin layar
RADIUS = 10

_FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
_FONT = {"biasa": "segoeui.ttf", "semi": "seguisb.ttf", "tebal": "segoeuib.ttf"}

try:
    from PIL import Image, ImageDraw, ImageFont

    _font_cache = {}

    def _font(ukuran, berat):
        kunci = (ukuran, berat)
        if kunci not in _font_cache:
            _font_cache[kunci] = ImageFont.truetype(os.path.join(_FONT_DIR, _FONT[berat]), ukuran)
        return _font_cache[kunci]

    _font(14, "biasa")
    ADA_PIL = True
except (ImportError, OSError):
    ADA_PIL = False

_masker = OrderedDict()  # (teks, ukuran, berat) -> (masker alpha 0..1, garis dasar)


def _masker_teks(teks, ukuran, berat):
    kunci = (teks, ukuran, berat)
    if kunci in _masker:
        _masker.move_to_end(kunci)
        return _masker[kunci]
    font = _font(ukuran, berat)
    naik, turun = font.getmetrics()
    lebar = max(1, int(np.ceil(font.getlength(teks))))
    gambar = Image.new("L", (lebar + 2, naik + turun))
    ImageDraw.Draw(gambar).text((1, 0), teks, font=font, fill=255)
    hasil = (np.asarray(gambar, np.float32)[..., None] / 255.0, naik)
    _masker[kunci] = hasil
    if len(_masker) > 600:
        _masker.popitem(last=False)
    return hasil


def ukur(teks, ukuran=15, berat="biasa"):
    """(lebar, tinggi) teks dalam piksel."""
    if ADA_PIL:
        m, _ = _masker_teks(teks, ukuran, berat)
        return m.shape[1], m.shape[0]
    skala = ukuran / 30
    (w, h), b = cv2.getTextSize(_ascii(teks), cv2.FONT_HERSHEY_SIMPLEX, skala, 1)
    return w, h + b


def _ascii(teks):
    return (teks.replace("→", "->").replace("·", "|").replace("–", "-").replace("×", "x")
            .encode("ascii", "replace").decode())


def teks(layar, isi, x, y, ukuran=15, warna=TEKS, berat="biasa", jangkar="kiri", alpha=1.0):
    """Tulis teks dengan pojok kiri atas kotaknya di (x, y). jangkar: kiri/tengah/kanan.

    Mengembalikan lebar teks.
    """
    w, h = ukur(isi, ukuran, berat)
    x = int(x - (w / 2 if jangkar == "tengah" else w if jangkar == "kanan" else 0))
    y = int(y)
    if not ADA_PIL:
        tebal = 2 if berat != "biasa" else 1
        cv2.putText(layar, _ascii(isi), (x, y + h - 4), cv2.FONT_HERSHEY_SIMPLEX, ukuran / 30,
                    warna, tebal, cv2.LINE_AA)
        return w
    m, _ = _masker_teks(isi, ukuran, berat)
    # Potong kalau sebagian keluar layar.
    tinggi, lebar = layar.shape[:2]
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + m.shape[1], lebar), min(y + m.shape[0], tinggi)
    if x1 >= x2 or y1 >= y2:
        return w
    m = m[y1 - y : y2 - y, x1 - x : x2 - x] * alpha
    roi = layar[y1:y2, x1:x2].astype(np.float32)
    layar[y1:y2, x1:x2] = (roi * (1 - m) + np.array(warna, np.float32) * m).astype(np.uint8)
    return w


def _isi_bulat(gambar, x1, y1, x2, y2, r, warna):
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(gambar, (x1 + r, y1), (x2 - r, y2), warna, -1)
    cv2.rectangle(gambar, (x1, y1 + r), (x2, y2 - r), warna, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(gambar, (cx, cy), r, warna, -1, cv2.LINE_AA)


def _tepi_bulat(gambar, x1, y1, x2, y2, r, warna, tebal=1):
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(gambar, (x1 + r, y1), (x2 - r, y1), warna, tebal, cv2.LINE_AA)
    cv2.line(gambar, (x1 + r, y2), (x2 - r, y2), warna, tebal, cv2.LINE_AA)
    cv2.line(gambar, (x1, y1 + r), (x1, y2 - r), warna, tebal, cv2.LINE_AA)
    cv2.line(gambar, (x2, y1 + r), (x2, y2 - r), warna, tebal, cv2.LINE_AA)
    for (cx, cy), sudut in (((x1 + r, y1 + r), 180), ((x2 - r, y1 + r), 270),
                            ((x2 - r, y2 - r), 0), ((x1 + r, y2 - r), 90)):
        cv2.ellipse(gambar, (cx, cy), (r, r), sudut, 0, 90, warna, tebal, cv2.LINE_AA)


def panel(layar, x1, y1, x2, y2, r=RADIUS, warna=PANEL, alpha=PANEL_ALPHA, tepi=TEPI):
    """Panel membulat semi-transparan. Hanya area panel yang dicampur (cepat)."""
    tinggi, lebar = layar.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in (x1, y1, x2, y2))
    a1, b1, a2, b2 = max(x1, 0), max(y1, 0), min(x2 + 1, lebar), min(y2 + 1, tinggi)
    if a1 >= a2 or b1 >= b2:
        return
    roi = layar[b1:b2, a1:a2]
    lapisan = roi.copy()
    _isi_bulat(lapisan, x1 - a1, y1 - b1, x2 - a1, y2 - b1, r, warna)
    cv2.addWeighted(lapisan, alpha, roi, 1 - alpha, 0, roi)
    if tepi is not None:
        _tepi_bulat(roi, x1 - a1, y1 - b1, x2 - a1, y2 - b1, r, tepi)


def kotak_warna(layar, x1, y1, x2, y2, warna, r=8, tepi=None, tebal=1):
    """Kotak membulat padat (misal contoh warna palet)."""
    _isi_bulat(layar, x1, y1, x2, y2, r, warna)
    if tepi is not None:
        _tepi_bulat(layar, x1, y1, x2, y2, r, tepi, tebal)


def chip(layar, isi, x, y, ukuran=14, warna=TEKS, berat="biasa", jangkar="kiri",
         titik=None, alpha=PANEL_ALPHA, pad=(12, 7)):
    """Teks di dalam panel kecil. titik: warna bulatan kecil di depan teks.

    (x, y) pojok kiri atas chip (atau tengah/kanan atasnya sesuai jangkar).
    Mengembalikan (x1, y1, x2, y2).
    """
    w, h = ukur(isi, ukuran, berat)
    ekstra = 14 if titik is not None else 0
    lebar = w + ekstra + 2 * pad[0]
    tinggi = h + 2 * pad[1]
    x1 = int(x - (lebar / 2 if jangkar == "tengah" else lebar if jangkar == "kanan" else 0))
    y1 = int(y)
    x2, y2 = x1 + lebar, y1 + tinggi
    panel(layar, x1, y1, x2, y2, r=min(RADIUS, tinggi // 2), alpha=alpha)
    if titik is not None:
        cv2.circle(layar, (x1 + pad[0] + 4, (y1 + y2) // 2), 4, titik, -1, cv2.LINE_AA)
    teks(layar, isi, x1 + pad[0] + ekstra, y1 + pad[1] - 1, ukuran, warna, berat)
    return x1, y1, x2, y2


def tombol_kunci(layar, huruf, x, y, ukuran=12):
    """Gambar tombol keyboard kecil (key cap). Mengembalikan lebarnya."""
    w, h = ukur(huruf, ukuran, "semi")
    lebar = max(w + 10, h + 4)
    kotak_warna(layar, x, y, x + lebar, y + h + 4, (70, 50, 38), r=4, tepi=TEPI)
    teks(layar, huruf, x + lebar / 2, y + 1, ukuran, TEKS, "semi", "tengah")
    return lebar
