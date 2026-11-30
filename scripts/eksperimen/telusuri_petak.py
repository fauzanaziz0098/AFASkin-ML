"""Mengapa wajah hanya_bekas menghasilkan 1 petak dari ~90 yang seharusnya?

`app_tiles` menyaring tiap kandidat petak dengan dua syarat:
  - `FaceMask.box_is_skin`: mayoritas petak harus di dalam area kulit wajah
  - `skin_stats`: bukan gelap (dk < 0,1), cukup kulit (sk >= 0,6), bukan kilap

Kalau hampir semua kandidat gugur, penyebabnya bisa salah satu dari keduanya.
Skrip ini menghitung berapa kandidat yang gugur di tiap tahap untuk foto
tersebut, lalu membandingkannya dengan foto yang lolos sebagai pembanding.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN, ROI = CFG['scan'], CFG['roi']
FOLDER = ROOT / 'logs/eksperimen/uji_skenario'
API_REGION = SP.API_REGION


def telusuri(f, det):
    im = Image.open(f).convert('RGB')
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    _n, pts = det(arr)

    a, b = pts[ROI['face_width_landmarks'][0]], pts[ROI['face_width_landmarks'][1]]
    fw = float(np.linalg.norm(a - b))
    centers = {k: pts[d['landmarks']].mean(0) for k, d in ROI['roi'].items()}
    cheeks = sorted(['cheek_left', 'cheek_right'], key=lambda k: centers[k][0])
    names = {**API_REGION, cheeks[0]: 'left_cheek', cheeks[1]: 'right_cheek'}
    mask = SP.FaceMask(pts) if SCAN.get('feature_mask') else None

    tahap = Counter()
    per_region = Counter()
    for key in ROI['roi']:
        region = names[key]
        cx, cy = centers[key]
        area = SCAN['area_rel'][region] * fw
        t = SCAN['tile_rel'] * fw
        n = max(1, int((area - t) / (t * SCAN['stride'])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy = (iy - (n - 1) / 2) * t * SCAN['stride']
                dx = (ix - (n - 1) / 2) * t * SCAN['stride']
                x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                tahap['kandidat'] += 1
                per_region[region] += 1
                if mask is not None and not mask.box_is_skin(x0, y0, s):
                    tahap['gugur_mask'] += 1
                    continue
                sk, dk, gl = SP.skin_stats(arr[y0:y0 + s, x0:x0 + s],
                                           SCAN.get('glare_level', 215))
                if dk >= 0.1:
                    tahap['gugur_gelap'] += 1
                elif sk < SCAN.get('skin_min', 0.4):
                    tahap['gugur_bukan_kulit'] += 1
                elif gl > SCAN.get('glare_max', 1.0):
                    tahap['gugur_kilap'] += 1
                else:
                    tahap['lolos'] += 1
    return tahap, per_region, fw


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    for f in sorted(FOLDER.glob('*.jpg')):
        tahap, per_region, fw = telusuri(f, det)
        k = max(tahap['kandidat'], 1)
        print(f'\n{f.name}  (face_width {fw:.0f} px)')
        print(f"  kandidat {tahap['kandidat']:4d} | lolos {tahap['lolos']:4d} "
              f"({tahap['lolos']/k*100:.0f}%)")
        for sebab in ('gugur_mask', 'gugur_gelap', 'gugur_bukan_kulit', 'gugur_kilap'):
            if tahap[sebab]:
                print(f"    {sebab:<20} {tahap[sebab]:4d} ({tahap[sebab]/k*100:.0f}%)")
        print('  kandidat per area:', dict(per_region))


if __name__ == '__main__':
    main()
