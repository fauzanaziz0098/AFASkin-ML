"""Berapa nilai ketajaman (lapVar) yang dilihat aplikasi untuk foto uji?

Aplikasi menolak foto bila `lapVar < blur_min` (20,0). Satu foto uji yang
tampak tajam bagi mata ditolak sebagai "blurry", jadi nilainya perlu diperiksa,
bukan diperdebatkan.

`lapVar` di aplikasi (lib/ml/vision.dart) bekerja begini:
  1. potong kotak wajah (dari 468 titik landmark, diperbesar 1,15)
  2. perkecil ke 256x256 lebih dulu (sampleSquare)
  3. hitung varians Laplacian pada hasil 256x256 itu

Penskalaan ke 256 membuang detail halus, sehingga foto yang tajam di resolusi
asli bisa bernilai rendah. Skrip ini meniru urutan itu persis.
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
BLUR_MIN = float(CFG['roi']['blur_min'])
BRIGHT = CFG['roi'].get('brightness_range')
LM = ROOT / 'data/processed/acnenew_landmarks.json'


def lapvar(gray256):
    a = gray256.astype('float64')
    lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
           - 4 * a[1:-1, 1:-1])
    return float(lap.var())


def ukur(im, pts):
    arr = np.asarray(im.convert('RGB'))
    H, W = arr.shape[:2]
    x0 = min(p[0] for p in pts)
    x1 = max(p[0] for p in pts)
    y0 = min(p[1] for p in pts)
    y1 = max(p[1] for p in pts)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0, y1 - y0) * 1.15
    bx, by, bs = SP.crop_box(W, H, cx, cy, s)
    crop = im.crop((bx, by, bx + bs, by + bs)).convert('L').resize((256, 256), Image.BILINEAR)
    g = np.asarray(crop)
    fw = float(np.linalg.norm(np.asarray(pts[234]) - np.asarray(pts[454])))
    bright = float(g.mean())
    return lapvar(g), fw, bright


def main():
    lm = json.loads(LM.read_text(encoding='utf8'))
    peta = {}
    for k, v in lm.items():
        try:
            a = np.asarray(v, dtype='float64')
        except (TypeError, ValueError):
            continue
        if a.ndim == 2 and a.shape[1] == 2 and a.shape[0] >= 100:
            peta[Path(k).name.split('.rf.')[0]] = a

    print(f'blur_min aplikasi = {BLUR_MIN}')
    print(f'brightness_range = {BRIGHT}\n')
    print(f'{"foto":<24} {"lapVar":>8} {"face_px":>8} {"terang":>7}  putusan')

    folder = ROOT / 'logs/eksperimen/uji_skenario'
    for f in sorted(folder.glob('*.jpg')):
        # landmark hanya tersedia untuk foto dari acnenew; deteksi ulang bila perlu
        pts = None
        for stem, a in peta.items():
            if stem and stem in f.name:
                pts = a
                break
        if pts is None:
            det = SP.Landmarker(ROOT / 'outputs/models')
            arr = np.asarray(Image.open(f).convert('RGB'))
            _n, pts = det(arr)
        if pts is None:
            print(f'{f.name:<24} tidak ada wajah')
            continue
        v, fw, br = ukur(Image.open(f), pts)
        alasan = []
        if v < BLUR_MIN:
            alasan.append('blurry')
        if fw < float(CFG['roi']['min_face_px']):
            alasan.append('face_too_small')
        if isinstance(BRIGHT, list) and len(BRIGHT) == 2:
            if br < BRIGHT[0]:
                alasan.append('too_dark')
            if br > BRIGHT[1]:
                alasan.append('too_bright')
        putus = ', '.join(alasan) if alasan else 'lolos'
        print(f'{f.name:<24} {v:8.2f} {fw:8.1f} {br:7.1f}  {putus}')


if __name__ == '__main__':
    main()
