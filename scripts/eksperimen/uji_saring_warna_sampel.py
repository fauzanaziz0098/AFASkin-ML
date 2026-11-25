"""Bandingkan aturan penyaring warna kulit pada sampel dataset beranotasi.

Tujuh foto skenario terlalu sedikit untuk memutuskan, dan pada sampel itu aturan
batas mutlak (R0) sudah memberi 354 petak -- kecuali pada foto bekas jerawat yang
hanya dapat 1 petak, di bawah syarat gerbang 3 petak.

Skrip ini mengukur pada 60 wajah beranotasi dari dataset latih:
  - berapa petak diterima tiap aturan
  - berapa lesi jerawat anotasi yang tercakup petak yang diterima
  - berapa foto yang petaknya di bawah 3 (foto itu akan ditolak aplikasi)

Aturan yang dipilih harus menaikkan jumlah foto yang memenuhi syarat tanpa
kehilangan cakupan lesi.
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
SCAN = CFG['scan']
IMG_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
SKIN_MIN = float(SCAN.get('skin_min', 0.4))
JUMLAH = 60


def anotasi(stem, W, H):
    f = LAB_DIR / f'{stem}.txt'
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) < 5 or NAMA[int(p[0])] not in JERAWAT:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append((cx * W, cy * H, w * W, h * H))
    return out


def kroma(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
            128 + 0.5 * r - 0.418688 * g - 0.081312 * b)


def lolos(tile, aturan):
    a = tile.astype(np.float32)
    if (a.max(-1) < 12).mean() >= 0.1 or (a.min(-1) > SCAN.get('glare_level', 215)).mean() > SCAN.get('glare_max', 1.0):
        return False
    cb, cr = kroma(a)
    if aturan == 'R0':
        return float(((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).mean()) >= SKIN_MIN
    if aturan == 'R2':
        return float(((cr >= 125) & (cr <= 185) & (cb >= 70) & (cb <= 135)).mean()) >= SKIN_MIN
    raise ValueError(aturan)


def kandidat_petak(arr, pts):
    roi, scan = CFG['roi'], CFG['scan']
    H, W = arr.shape[:2]
    a, b = pts[roi['face_width_landmarks'][0]], pts[roi['face_width_landmarks'][1]]
    fw = float(np.linalg.norm(a - b))
    pusat = {k: pts[d['landmarks']].mean(0) for k, d in roi['roi'].items()}
    pipi = sorted(['cheek_left', 'cheek_right'], key=lambda k: pusat[k][0])
    nama = {**SP.API_REGION, pipi[0]: 'left_cheek', pipi[1]: 'right_cheek'}
    mask = SP.FaceMask(pts) if scan.get('feature_mask') else None
    out = []
    for key in roi['roi']:
        cx, cy = pusat[key]
        region = nama[key]
        area, t = scan['area_rel'][region] * fw, scan['tile_rel'] * fw
        n = max(1, int((area - t) / (t * scan['stride'])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy = (iy - (n - 1) / 2) * t * scan['stride']
                dx = (ix - (n - 1) / 2) * t * scan['stride']
                x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                if mask is not None and not mask.box_is_skin(x0, y0, s):
                    continue
                out.append((x0, y0, s))
    return out


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    foto = sorted(IMG_DIR.glob('*.jpg'))[:JUMLAH]
    aturan = ('R0', 'R2')
    stat = {r: {'petak': 0, 'lesi': 0, 'cakup': 0, 'kurang3': 0, 'foto': 0} for r in aturan}

    for i, f in enumerate(foto, 1):
        try:
            im = Image.open(f).convert('RGB')
        except Exception:
            continue
        arr = np.asarray(im)
        H, W = arr.shape[:2]
        try:
            _n, pts = det(arr)
        except Exception:
            continue
        lesi = anotasi(f.stem, W, H)
        if not lesi:
            continue
        kand = kandidat_petak(arr, pts)
        if not kand:
            continue
        for r in aturan:
            diterima = [k for k in kand if lolos(arr[k[1]:k[1] + k[2], k[0]:k[0] + k[2]], r)]
            cakup = sum(1 for (lx, ly, lw, lh) in lesi
                        if any(k[0] <= lx <= k[0] + k[2] and k[1] <= ly <= k[1] + k[2]
                               for k in diterima))
            s = stat[r]
            s['foto'] += 1
            s['petak'] += len(diterima)
            s['lesi'] += len(lesi)
            s['cakup'] += cakup
            if len(diterima) < 3:
                s['kurang3'] += 1
        if i % 15 == 0:
            print(f'  ... {i} foto')

    print(f'\n{"aturan":<8} {"foto":>5} {"petak":>7} {"petak/foto":>11} '
          f'{"lesi":>6} {"tercakup":>9} {"cakupan":>8} {"foto<3 petak":>13}')
    for r in aturan:
        s = stat[r]
        if not s['foto']:
            continue
        print(f'{r:<8} {s["foto"]:>5} {s["petak"]:>7} {s["petak"]/s["foto"]:>11.1f} '
              f'{s["lesi"]:>6} {s["cakup"]:>9} {s["cakup"]/max(s["lesi"],1):>8.3f} '
              f'{s["kurang3"]:>13}')


if __name__ == '__main__':
    main()
