"""Gerbang kualitas mana yang menolak foto hanya_bekas?

Aplikasi menampilkan "Foto perlu diambil ulang" tanpa menyebut sebabnya di log,
jadi gerbangnya diperiksa satu per satu memakai fungsi aplikasi sendiri:

  1. deteksi wajah  -> 'no_face' / 'multiple_faces'
  2. ukuran wajah   -> 'face_too_small' (min_face_px 90)
  3. ketajaman      -> 'blurry' (blur_min 20)
  4. kecerahan      -> 'too_dark' / 'too_bright'
  5. cakupan ROI    -> 'face_covered' (min_valid_roi)

Semua ambang dibaca dari ml_config.json supaya sama dengan yang dipakai di HP.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
ROI = CFG['roi']
FOLDER = ROOT / 'logs/eksperimen/uji_skenario'


def lapvar(gray256):
    a = gray256.astype('float64')
    lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
           - 4 * a[1:-1, 1:-1])
    return float(lap.var())


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    print(f"min_face_px {ROI['min_face_px']} | blur_min {ROI['blur_min']} | "
          f"brightness {ROI.get('brightness_range')} | min_valid_roi {ROI.get('min_valid_roi')}\n")

    for f in sorted(FOLDER.glob('*.jpg')):
        im = Image.open(f).convert('RGB')
        arr = np.asarray(im)
        H, W = arr.shape[:2]
        n, pts = det(arr)
        if pts is None:
            print(f'{f.name:<24} no_face')
            continue

        fw = float(np.linalg.norm(pts[ROI['face_width_landmarks'][0]]
                                  - pts[ROI['face_width_landmarks'][1]]))
        x0, x1 = pts[:, 0].min(), pts[:, 0].max()
        y0, y1 = pts[:, 1].min(), pts[:, 1].max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = max(x1 - x0, y1 - y0) * 1.15
        bx, by, bs = SP.crop_box(W, H, cx, cy, s)
        crop = im.crop((bx, by, bx + bs, by + bs)).convert('L').resize((256, 256),
                                                                      Image.BILINEAR)
        sharp = lapvar(np.asarray(crop))
        light = float(np.asarray(crop).mean())

        # cakupan ROI: berapa petak yang lolos penyaring kulit
        boxes, _ = SP.app_tiles(arr, pts, CFG)
        coverage = len(boxes)

        alasan = []
        if n > 1:
            alasan.append(f'multiple_faces({n})')
        if fw < float(ROI['min_face_px']):
            alasan.append('face_too_small')
        if sharp < float(ROI['blur_min']):
            alasan.append('blurry')
        br = ROI.get('brightness_range')
        if isinstance(br, list) and len(br) == 2:
            if light < br[0]:
                alasan.append('too_dark')
            if light > br[1]:
                alasan.append('too_bright')
        if coverage < int(ROI.get('min_valid_roi', 1)):
            alasan.append(f'face_covered(roi={coverage})')

        putus = ', '.join(alasan) if alasan else 'LOLOS semua gerbang'
        print(f'{f.name:<24} wajah={n} fw={fw:5.0f} sharp={sharp:6.1f} '
              f'terang={light:5.1f} petak={coverage:3d} -> {putus}')


if __name__ == '__main__':
    main()
