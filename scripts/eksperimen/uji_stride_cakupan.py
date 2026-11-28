"""Ukur dampak memperbesar stride petak terhadap cakupan lesi.

Selama ini petak diambil dengan `stride = 0,55` kali sisi petak, artinya petak
bertetangga tumpang-tindih 45 persen. Setiap lesi karena itu dinilai 2-4 kali,
dan waktu analisis membengkak tanpa menambah informasi baru.

Menaikkan stride memotong jumlah petak secara kuadratik. Yang harus dibuktikan
lebih dulu: apakah cakupan lesi anotasi ikut turun. Skrip ini mengukur pada
wajah beranotasi dari dataset latih:
  - jumlah petak rata-rata per wajah
  - berapa persen lesi anotasi yang tercakup setidaknya satu petak
  - berapa foto yang petaknya tinggal di bawah 3 (aplikasi akan menolaknya)

Keputusan diambil dari angka ini: stride dipakai hanya bila cakupan tidak turun
dan tidak ada foto yang jatuh di bawah syarat gerbang.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}

STRIDE_UJI = (0.55, 0.65, 0.75, 0.85)
MAKS_FOTO = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def lesi(path, ukuran):
    """Kotak jerawat anotasi dalam koordinat piksel (x1,y1,x2,y2)."""
    f = LAB / f'{path.stem}.txt'
    if not f.exists():
        return []
    w, h = ukuran
    out = []
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        if NAMA[int(p[0])] not in JERAWAT:
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        out.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def tercakup(kotak_lesi, petak):
    """Lesi dianggap tercakup bila pusatnya ada di dalam salah satu petak."""
    cx = (kotak_lesi[0] + kotak_lesi[2]) / 2
    cy = (kotak_lesi[1] + kotak_lesi[3]) / 2
    for (x, y, s) in petak:
        if x <= cx <= x + s and y <= cy <= y + s:
            return True
    return False


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    foto_daftar = sorted(p for p in IMG.glob('*.jpg'))[:MAKS_FOTO]
    hasil = {s: {'petak': [], 'cakupan': [], 'lesi': 0, 'kena': 0, 'kurus': 0}
             for s in STRIDE_UJI}
    dipakai = 0

    for p in foto_daftar:
        im = Image.open(p).convert('RGB')
        arr = np.asarray(im)
        n, pts = det(arr)
        if n < 1 or pts is None:
            continue
        kotak_lesi = lesi(p, im.size)
        if not kotak_lesi:
            continue
        dipakai += 1
        for s in STRIDE_UJI:
            cfg = json.loads(json.dumps(CFG))
            cfg['scan']['stride'] = s
            try:
                boxes, _fw = SP.app_tiles(arr, pts, cfg)
            except Exception:
                continue
            petak = [(x, y, sz) for (x, y, sz, _r) in boxes]
            kena = sum(1 for k in kotak_lesi if tercakup(k, petak))
            h = hasil[s]
            h['petak'].append(len(petak))
            h['lesi'] += len(kotak_lesi)
            h['kena'] += kena
            h['cakupan'].append(kena / len(kotak_lesi))
            if len(petak) < 3:
                h['kurus'] += 1
        if dipakai % 10 == 0:
            print(f'  ... {dipakai} wajah', flush=True)

    if not dipakai:
        print('tidak ada wajah beranotasi terpakai')
        return

    print(f'\n{dipakai} wajah beranotasi\n')
    print(f'{"stride":>7} {"petak/wajah":>13} {"lesi":>6} {"tercakup":>10} '
          f'{"cakupan":>9} {"foto<3":>7}')
    for s in STRIDE_UJI:
        h = hasil[s]
        if not h['petak']:
            continue
        print(f'{s:>7.2f} {np.mean(h["petak"]):>13.1f} {h["lesi"]:>6} '
              f'{h["kena"]:>10} {h["kena"] / max(h["lesi"], 1):>9.3f} {h["kurus"]:>7}')

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/stride_cakupan.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'wajah': dipakai,
        'hasil': {str(s): {'petak_rata': float(np.mean(h['petak'])),
                           'lesi': h['lesi'], 'kena': h['kena'],
                           'cakupan': h['kena'] / max(h['lesi'], 1),
                           'foto_kurang_3': h['kurus']}
                  for s, h in hasil.items() if h['petak']},
    }, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
