"""Kenapa hanya sebagian wajah dapat kotak?

Keluhan: ada jerawat di pipi kiri, pipi kanan, dan area lain, tetapi hanya satu
pipi dan dahi yang diberi kotak.

Skrip ini menjalankan pipeline aplikasi (geometri petak, penyaring warna, model)
pada wajah yang berjerawat di banyak area, lalu mencetak:
  - petak kandidat per wilayah (ROI) dan berapa yang lolos penyaring
  - petak yang peluangnya melewati ambang, per wilayah
  - kotak akhir setelah digabung, per wilayah
dan menyimpan gambar beranotasi supaya bisa dilihat langsung.

Kalau ada wilayah yang petaknya nol atau tidak pernah melewati ambang, itu
sebabnya -- bukan penggabungan.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import tensorflow as tf  # noqa: E402
import selfie_patches as SP  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
AI = CLS.index('Acne')
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
CONF = float(SCAN.get('gate_conf', 0.22))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
KELUAR = ROOT / 'logs/eksperimen/gambar'


def hitung_anotasi(stem, W, H):
    f = LAB / f'{stem}.txt'
    warna = {}
    if not f.exists():
        return warna
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        n = NAMA[int(p[0])]
        if n not in JERAWAT:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        warna.setdefault('jerawat', []).append(
            ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return warna


def main():
    if len(sys.argv) < 2:
        print('pakai: uji_sebaran_kotak.py <foto1> [foto2 ...]')
        return
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    di, do = it.get_input_details()[0], it.get_output_details()[0]

    for arg in sys.argv[1:]:
        foto = Path(arg)
        if not foto.exists():
            foto = ROOT / 'logs/eksperimen/uji_skenario' / arg
        im = Image.open(foto).convert('RGB')
        arr = np.asarray(im)
        W, H = im.size
        _n, pts = det(arr)

        roi, scan = CFG['roi'], CFG['scan']
        a, b = pts[roi['face_width_landmarks'][0]], pts[roi['face_width_landmarks'][1]]
        fw = float(np.linalg.norm(a - b))
        pusat = {k: pts[d['landmarks']].mean(0) for k, d in roi['roi'].items()}
        pipi = sorted(['cheek_left', 'cheek_right'], key=lambda k: pusat[k][0])
        nama = {**SP.API_REGION, pipi[0]: 'left_cheek', pipi[1]: 'right_cheek'}
        mask = SP.FaceMask(pts) if scan.get('feature_mask') else None

        print(f'\n=== {foto.name}  ({W}x{H}) ===')
        semua = []
        for key in roi['roi']:
            cx, cy = pusat[key]
            region = nama[key]
            area, t = scan['area_rel'][region] * fw, scan['tile_rel'] * fw
            n = max(1, int((area - t) / (t * scan['stride'])) + 1)
            kand, lolos = 0, []
            for iy in range(n):
                for ix in range(n):
                    dy = (iy - (n - 1) / 2) * t * scan['stride']
                    dx = (ix - (n - 1) / 2) * t * scan['stride']
                    x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                    kand += 1
                    if mask is not None and not mask.box_is_skin(x0, y0, s):
                        continue
                    sk, dk, gl = SP.skin_stats(arr[y0:y0 + s, x0:x0 + s],
                                               scan.get('glare_level', 215))
                    if dk < 0.1 and sk >= scan.get('skin_min', 0.6) and gl <= scan.get('glare_max', 1.0):
                        lolos.append((x0, y0, s, region))
            if not lolos:
                print(f'  {region:<12} kandidat {kand:>3}  lolos saring   0  <-- tidak ada petak!')
                continue
            prob = []
            for st in range(0, len(lolos), 16):
                batch = np.stack([np.asarray(im.crop((x, y, x + z, y + z)).resize((224, 224),
                                 Image.BILINEAR), dtype='float32') for (x, y, z, _r) in lolos[st:st + 16]])
                it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
                it.allocate_tensors()
                it.set_tensor(di['index'], batch)
                it.invoke()
                prob.extend(it.get_tensor(do['index'])[:, AI].tolist())
            prob = np.array(prob)
            nyala = int((prob >= CONF).sum())
            print(f'  {region:<12} kandidat {kand:>3}  lolos saring {len(lolos):>3}  '
                  f'petak>=ambang {nyala:>3}  tertinggi {prob.max():.3f}')
            for (x0, y0, s, r), p in zip(lolos, prob):
                if p >= CONF:
                    semua.append((x0, y0, s, r, float(p)))

        print(f'  TOTAL petak nyala: {len(semua)}')
        per_wilayah = {}
        for (x0, y0, s, r, p) in semua:
            per_wilayah.setdefault(r, []).append(p)
        print('  sebaran: ' + ', '.join(f'{r}={len(v)}' for r, v in per_wilayah.items()))

        # gambar: hijau = anotasi jerawat, merah = petak nyala, biru = wilayah ROI
        kanvas = im.copy()
        d = ImageDraw.Draw(kanvas)
        for key in roi['roi']:
            cx, cy = pusat[key]
            area, t = scan['area_rel'][nama[key]] * fw, scan['tile_rel'] * fw
            d.rectangle([cx - area / 2, cy - area / 2, cx + area / 2, cy + area / 2],
                        outline=(40, 90, 220), width=max(2, W // 300))
        for (x0, y0, s, r, p) in semua:
            d.rectangle([x0, y0, x0 + s, y0 + s], outline=(220, 30, 30),
                        width=max(2, W // 260))
        for (x1, y1, x2, y2) in hitung_anotasi(foto.stem, W, H).get('jerawat', []):
            d.rectangle([x1, y1, x2, y2], outline=(20, 170, 60), width=max(1, W // 400))
        keluaran = KELUAR / f'sebaran_{foto.stem}.png'
        kanvas.save(keluaran)
        print('  gambar:', keluaran)


if __name__ == '__main__':
    main()
