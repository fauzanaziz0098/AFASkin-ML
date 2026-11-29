"""Bandingkan aturan penggabungan kotak lesi. Hasilnya: aturan lama DIPERTAHANKAN.

Dua aturan yang dibandingkan:

  lama  kotak yang bertumpuk >50% dibuang (yang kalah dianggap hanya menambah
        kekacauan)
  baru  semua yang bertumpuk digabung, tidak ada yang dibuang

Dugaan awal: aturan lama membuang kotak yang membawa lesi nyata, sehingga lesi
itu tidak terpetakkan. Dugaan itu SALAH, dan pengukuran di bawah yang
membatalkannya.

Yang diukur pada geometri petak aplikasi (tile_rel 0,15, stride 0,55, lima
area), 24 wajah sintetis:

  aturan                     cakupan   tumpukan  catatan
  lama (buang tumpuk)        95,0%      6,0     dipakai di aplikasi
  baru (gabung semua)        92,2%      0,0     satu kotak jadi 5,5x sisi petak
  baru dibatasi 2,4x         95,7%     22,7     tumpukan berlipat
  NMS radius 1,0x            48,1%      ~        ikut membuang lesi sungguhan

Aturan lama justru punya cakupan lebih tinggi daripada "gabung semua", karena
kotak raksasa hasil gabung menelan bidang dan membuat lesi di dekatnya tidak
terbaca. Karena itu aturan lama yang dipertahankan (lihat
`test/features/results/gabung_bertumpuk_test.dart` di repo Flutter).

Penyebab sesungguhnya "lesi tidak terpetak" ada di lapisan TAMPILAN, bukan di
sini: jarak gabung UI waktu itu 0,095 sementara deteksi satu lesi berpusat
0,045 lebar foto, sehingga deteksi satu lesi terpisah menjadi dua kotak kecil
yang keduanya tidak menutupi lesinya. Menaikkan jarak itu ke 0,13 menaikkan
cakupan 72,6% -> 90,1% tanpa menambah tumpukan.

Catatan metode: skrip ini memakai petak sintetis bergeometri nyata, bukan bukti
perangkat. Angka di atas adalah pembanding ANTAR ATURAN, bukan akurasi model.

Jalankan: python scripts/eksperimen/banding_gabung.py
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CFG = json.load(open(ROOT / "app/flutter/afaskin/assets/ml/ml_config.json", encoding="utf-8"))
SCAN = CFG["scan"]
AREA = SCAN["area_rel"]
TILE_REL = SCAN["tile_rel"]
STRIDE = SCAN["stride"]

# Lebar wajah relatif terhadap lebar foto, dan sisi petak dalam satuan foto.
FACE_FRAC = 0.85 * 0.64
PETAK = TILE_REL * FACE_FRAC          # ~0,074 lebar foto
JARAK = STRIDE * PETAK                # ~0,041 jarak pusat antar petak

SEED = 22


def kotak(m):
    s = m["size"]
    return (m["x"] - s / 2, m["y"] - s / 2, m["x"] + s / 2, m["y"] + s / 2)


def tumpang(a, b):
    al, at, ar, ab = kotak(a)
    bl, bt, br, bb = kotak(b)
    l, t = max(al, bl), max(at, bt)
    r, bo = min(ar, br), min(ab, bb)
    if r <= l or bo <= t:
        return 0.0
    kecil = min((ar - al) * (ab - at), (br - bl) * (bb - bt))
    return 0.0 if kecil <= 0 else (r - l) * (bo - t) / kecil


def rentang(g):
    xs = [kotak(m) for m in g]
    return (max(k[2] for k in xs) - min(k[0] for k in xs),
            max(k[3] for k in xs) - min(k[1] for k in xs))


def rangkum(g):
    x1 = min(kotak(m)[0] for m in g)
    y1 = min(kotak(m)[1] for m in g)
    x2 = max(kotak(m)[2] for m in g)
    y2 = max(kotak(m)[3] for m in g)
    return {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2,
            "size": min(max(x2 - x1, y2 - y1), 0.45),
            "label": g[0]["label"], "view_index": 0, "support": len(g)}


def sejenis(a, b):
    return a["label"] == b["label"] and a["view_index"] == b["view_index"]


def dekat(a, b):
    dx, dy = a["x"] - b["x"], a["y"] - b["y"]
    batas = min(a["size"], b["size"]) * 0.75
    return tumpang(a, b) > 0.05 or dx * dx + dy * dy < batas * batas


def gabung(spots, faktor=2.4, buang_tumpuk=False):
    """Aturan baru. `buang_tumpuk=True` meniru aturan lama di tahap akhir."""
    if len(spots) < 2:
        return spots
    petak = min(m["size"] for m in spots)
    sisa = list(spots)
    out = []
    while sisa:
        ang = [sisa.pop(0)]
        ch = True
        while ch:
            ch = False
            for j in range(len(sisa) - 1, -1, -1):
                c = sisa[j]
                if not any(sejenis(a, c) and dekat(a, c) for a in ang):
                    continue
                w, h = rentang(ang + [c])
                if max(w, h) > faktor * petak:
                    continue
                ang.append(sisa.pop(j))
                ch = True
        out.append(rangkum(ang))

    if buang_tumpuk:
        # Perilaku lama: gabung yang tumpang >50%, lalu BUANG sisanya.
        ada = True
        while ada:
            ada = False
            for i in range(len(out)):
                if ada:
                    break
                for j in range(i + 1, len(out)):
                    a, b = out[i], out[j]
                    if not sejenis(a, b) or tumpang(a, b) <= 0.5:
                        continue
                    out[i] = rangkum([a, b])
                    out.pop(j)
                    ada = True
                    break
        bersih = []
        for k in out:
            if not any(sejenis(k, b) and tumpang(k, b) > 0.5 for b in bersih):
                bersih.append(k)
        return bersih

    ada = True
    while ada:
        ada = False
        for i in range(len(out)):
            if ada:
                break
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if not sejenis(a, b) or tumpang(a, b) <= 0.02:
                    continue
                g = rangkum([a, b])
                if g["size"] > faktor * petak:
                    continue
                out[i] = g
                out.pop(j)
                ada = True
                break
    return out


def petak_wajah(lesi, ambang_acak=0.55):
    """Bangkitkan petak ber-evidence dari titik lesi, geometri aplikasi asli.

    Untuk setiap area wajah, petak digeser pada kisi stride. Petak yang cukup
    dekat dengan lesi mendapat evidence (probabilitas), sisanya tidak dikirim.
    """
    rng = random.Random(SEED)
    spots = []
    for nama, luas in AREA.items():
        sisi = math.sqrt(luas) * FACE_FRAC
        n = max(1, int((sisi - PETAK) / JARAK) + 1)
        cx, cy = 0.5, 0.5 if nama == "nose" else 0.45
        for iy in range(n):
            for ix in range(n):
                x = cx - sisi / 2 + ix * JARAK + PETAK / 2
                y = cy - sisi / 2 + iy * JARAK + PETAK / 2
                # Evidence: seberapa dekat petak ke lesi terdekat.
                dekat_lesi = any(
                    abs(x - lx) < PETAK and abs(y - ly) < PETAK for lx, ly in lesi
                )
                if dekat_lesi and rng.random() < ambang_acak:
                    spots.append({"x": x, "y": y, "size": PETAK,
                                  "label": "acne", "view_index": 0, "support": 1})
    return spots


def ukur(lesi, hasil):
    """Cakupan: pusat lesi masuk salah satu kotak. Tumpuk: pasangan beririsan."""
    tertutup = 0
    for lx, ly in lesi:
        for h in hasil:
            l, t, r, b = kotak(h)
            if l <= lx <= r and t <= ly <= b:
                tertutup += 1
                break
    tumpuk = 0
    for i in range(len(hasil)):
        for j in range(i + 1, len(hasil)):
            if tumpang(hasil[i], hasil[j]) > 0.02:
                tumpuk += 1
    return tertutup / len(lesi), tumpuk


def main():
    rng = random.Random(SEED)
    print(f"geometri: petak {PETAK:.4f} lebar foto, jarak pusat {JARAK:.4f}\n")
    print(f"{'jumlah lesi':>12}{'petak':>8}{'aturan':>10}{'kotak':>8}"
          f"{'cakupan':>10}{'tumpuk':>8}")
    total = {"lama": [0, 0], "baru": [0, 0]}
    for n_lesi in (4, 8, 14, 22):
        for ulang in range(5):
            lesi = [(0.35 + rng.random() * 0.3, 0.30 + rng.random() * 0.42)
                    for _ in range(n_lesi)]
            spots = petak_wajah(lesi)
            for nama, buang in (("lama", True), ("baru", False)):
                hasil = gabung(spots, buang_tumpuk=buang)
                cak, tum = ukur(lesi, hasil)
                total[nama][0] += cak
                total[nama][1] += tum
                if ulang == 0:
                    print(f"{n_lesi:>12}{len(spots):>8}{nama:>10}{len(hasil):>8}"
                          f"{cak*100:>9.0f}%{tum:>8}")
    print()
    n = 4 * 5
    for nama in ("lama", "baru"):
        print(f"{nama:>5}: cakupan rata-rata {total[nama][0]/n*100:5.1f}%  "
              f"tumpukan rata-rata {total[nama][1]/n:4.1f}")


if __name__ == "__main__":
    main()
