"""Berapa lesi di dahi yang tidak pernah masuk petak?

Temuan awal: dahi hanya mendapat 2-12 petak sementara pipi 24-59, karena
area_rel dahi 0,66 sedangkan pipi 0,90. Ketika lesi dahi benar-benar masuk
petak, buktinya kuat (top-2 0,843 pada satu wajah), jadi masalahnya bukan model
melainkan cakupan: lesi di sisi dahi tidak pernah dipotong.

Skrip ini mengukur dua hal, pada wajah yang punya kotak anotasi di bagian atas:

  1. berapa persen kotak dahi yang tercakup petak (overlap >= 0,3)
  2. bagaimana angka itu berubah ketika area_rel dahi dinaikkan

Sekaligus menghitung berapa petak yang ditolak penyaring kulit/kilap, karena
dahi paling sering kena bayangan rambut dan pantulan cahaya.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
LM = ROOT / 'data/processed/acnenew_landmarks.json'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
N_MAX = 40


def load_landmarks():
    d = json.loads(LM.read_text(encoding='utf8'))
    out = {}
    for k, v in d.items():
        try:
            a = np.asarray(v, dtype='float64')
        except (TypeError, ValueError):
            continue
        if a.ndim == 2 and a.shape[1] == 2 and a.shape[0] >= 100:
            out[Path(k).name.split('.rf.')[0]] = a
    return out


def kotak_dahi(lf, W, H):
    """Kotak lesi yang pusatnya di bagian atas gambar (dahi)."""
    out = []
    if not lf.exists():
        return out
    for line in lf.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cls, cx, cy, w, h = int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])
        if cls in (0, 1, 2, 3) and cy < 0.40:
            out.append((cls, cx * W, cy * H, w * W, h * H))
    return out


def cakupan(boxes, tiles):
    """Porsi kotak dahi yang tertutup minimal satu petak."""
    if not boxes:
        return None
    hit = 0
    for (_c, cx, cy, bw, bh) in boxes:
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        for (tx, ty, ts, _r) in tiles:
            ix = max(0.0, min(x2, tx + ts) - max(x1, tx))
            iy = max(0.0, min(y2, ty + ts) - max(y1, ty))
            inter = ix * iy
            if inter / max(bw * bh, 1e-6) >= 0.3:
                hit += 1
                break
    return hit / len(boxes)


def main():
    lm = load_landmarks()
    siap = []
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem not in lm:
            continue
        im = Image.open(f).convert('RGB')
        b = kotak_dahi(LAB / f'{f.stem}.txt', *im.size)
        if b:
            siap.append((f, lm[stem], b, im))
        if len(siap) >= N_MAX:
            break
    print(f'wajah dengan lesi di bagian atas: {len(siap)}\n')

    for area in (0.66, 0.80, 0.90, 1.00):
        cfg = json.loads(json.dumps(CFG))
        cfg['scan']['area_rel']['forehead'] = area
        cov, n_fh, n_all = [], [], []
        per_region = defaultdict(int)
        for f, pts, boxes, im in siap:
            tiles, fw = selfie_patches.app_tiles(np.asarray(im), pts, cfg)
            fh = [t for t in tiles if t[3] == 'forehead']
            per_region['forehead'] += len(fh)
            for t in tiles:
                per_region[t[3]] += 1
            n_fh.append(len(fh))
            n_all.append(len(tiles))
            c = cakupan(boxes, fh)
            if c is not None:
                cov.append(c)
        if not cov:
            continue
        print(f'area_rel dahi {area:.2f}: petak dahi median {int(np.median(n_fh)):2d} '
              f'(min {min(n_fh)}, max {max(n_fh)}) | total petak median {int(np.median(n_all)):3d} | '
              f'cakupan lesi dahi rata-rata {np.mean(cov)*100:5.1f}% | '
              f'lesi tertutup penuh {sum(1 for c in cov if c >= 0.999)}/{len(cov)}')

    # penyaring: berapa petak dahi yang ditolak
    print('\n=== penyaring kulit/kilap pada dahi (area 0,66)')
    tolak_glare = tolak_skin = total_kandidat = 0
    for f, pts, boxes, im in siap[:15]:
        arr = np.asarray(im)
        H, W = arr.shape[:2]
        roi, scan = CFG['roi'], CFG['scan']
        a, b = pts[roi['face_width_landmarks'][0]], pts[roi['face_width_landmarks'][1]]
        fw = float(np.linalg.norm(a - b))
        cx, cy = pts[roi['roi']['forehead']['landmarks']].mean(0)
        t = scan['tile_rel'] * fw
        n = max(1, int((scan['area_rel']['forehead'] * fw - t) / (t * scan['stride'])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy = (iy - (n - 1) / 2) * t * scan['stride']
                dx = (ix - (n - 1) / 2) * t * scan['stride']
                x0, y0, s = selfie_patches.crop_box(W, H, cx + dx, cy + dy, t)
                total_kandidat += 1
                sk, dk, gl = selfie_patches.skin_stats(
                    arr[y0:y0 + s, x0:x0 + s], scan.get('glare_level', 215))
                if dk >= 0.1 or sk < scan.get('skin_min', 0.4):
                    tolak_skin += 1
                elif gl > scan.get('glare_max', 1.0):
                    tolak_glare += 1
    print(f'kandidat {total_kandidat} | ditolak bukan kulit/gelap {tolak_skin} '
          f'| ditolak kilap {tolak_glare} | lolos {total_kandidat - tolak_skin - tolak_glare}')


if __name__ == '__main__':
    main()
