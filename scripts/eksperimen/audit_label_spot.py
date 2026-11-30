"""Apakah label `spot` sebenarnya tahi lalat?

Pemetaan label sekarang:
    acne, pimple  -> Acne
    scar, spot    -> Scars
    mole1, mole2  -> Birthmark

`spot` adalah label terbanyak (7.809 kotak) dan dipetakan ke **Scars**. Kalau
sebagian `spot` sebenarnya tahi lalat kecil, model diajari bahwa tahi lalat
adalah bekas jerawat — persis gejala yang terlihat di perangkat: foto tahi lalat
memunculkan Scars 0,28.

Uji ini memakai model itu sendiri sebagai saksi: ambil citra yang anotasinya
HANYA `spot`, lalu lihat kelas apa yang dipilih model. Kalau model menjawab
Birthmark, berarti `spot` memang mirip tahi lalat dan pemetaannya salah. Banding
dengan citra yang anotasinya hanya `mole1`/`mole2`.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))

import tensorflow as tf  # noqa: E402
import selfie_patches as SP  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
TOP_K = int(SCAN.get('gate_top_k', 4))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
PER_KELOMPOK = 25


def label_set(stem):
    f = LAB / f'{stem}.txt'
    if not f.exists():
        return None
    s = set()
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) >= 5:
            s.add(NAMA[int(p[0])])
    return s


def petak(arr, pts):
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
        area, t = scan['area_rel'][nama[key]] * fw, scan['tile_rel'] * fw
        n = max(1, int((area - t) / (t * scan['stride'])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy = (iy - (n - 1) / 2) * t * scan['stride']
                dx = (ix - (n - 1) / 2) * t * scan['stride']
                x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                if mask is not None and not mask.box_is_skin(x0, y0, s):
                    continue
                sk, dk, gl = SP.skin_stats(arr[y0:y0 + s, x0:x0 + s],
                                           scan.get('glare_level', 215))
                if dk < 0.1 and sk >= scan.get('skin_min', 0.6) and gl <= scan.get('glare_max', 1.0):
                    out.append((x0, y0, s))
    return out


def jalankan(it, im, kotak):
    if not kotak:
        return np.zeros((0, 10))
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    outs = []
    for s in range(0, len(kotak), 16):
        batch = np.stack([
            np.asarray(im.crop((x, y, x + z, y + z)).resize((224, 224), Image.BILINEAR),
                       dtype='float32') for (x, y, z) in kotak[s:s + 16]])
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index']).copy())
    return np.concatenate(outs, 0)


def bukti(P):
    if len(P) < MIN_PATCH:
        return None
    return {c: float(np.sort(P[:, i])[::-1][:TOP_K].mean()) for i, c in enumerate(CLS)}


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    grup = {'hanya spot': [], 'hanya mole': [], 'hanya acne': []}
    for f in sorted(IMG.glob('*.jpg')):
        s = label_set(f.stem)
        if not s:
            continue
        if s == {'spot'}:
            grup['hanya spot'].append(f)
        elif s <= {'mole1', 'mole2'} and s:
            grup['hanya mole'].append(f)
        elif s == {'acne'}:
            grup['hanya acne'].append(f)

    for nama, daftar in grup.items():
        print(f'{nama}: {len(daftar)} citra tersedia, diuji {min(PER_KELOMPOK, len(daftar))}')
    print()

    ringkas = {}
    for nama, daftar in grup.items():
        hitung = collections.Counter()
        n = 0
        for f in daftar[:PER_KELOMPOK]:
            try:
                im = Image.open(f).convert('RGB')
                arr = np.asarray(im)
                _nn, pts = det(arr)
            except Exception:
                continue
            kotak = petak(arr, pts)
            b = bukti(jalankan(it, im, kotak))
            if b is None:
                continue
            # kelas mana yang punya bukti terkuat (di luar Clear)
            tanpa_clear = {k: v for k, v in b.items() if k != 'Clear'}
            puncak = max(tanpa_clear, key=tanpa_clear.get)
            hitung[puncak] += 1
            n += 1
        ringkas[nama] = dict(hitung)
        print(f'{nama} (n={n}) -> kelas terkuat: ' +
              ', '.join(f'{k} {v}' for k, v in hitung.most_common()))

    print('\nkesimpulan:')
    spot = ringkas.get('hanya spot', {})
    mole = ringkas.get('hanya mole', {})
    if spot:
        terbanyak = max(spot, key=spot.get)
        print(f'  citra berlabel HANYA `spot` paling sering dibaca model sebagai: {terbanyak}')
    if mole:
        terbanyak_m = max(mole, key=mole.get)
        print(f'  citra berlabel HANYA `mole` paling sering dibaca model sebagai: {terbanyak_m}')
    if spot and mole and max(spot, key=spot.get) == max(mole, key=mole.get):
        print('  -> `spot` dan `mole` dibaca model sebagai kelas yang SAMA, '
              'padahal dipetakan ke dua kelas berbeda (Scars vs Birthmark)')
    else:
        print('  -> `spot` dan `mole` dibaca sebagai kelas berbeda')

    (ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom/audit_spot.json').write_text(
        json.dumps(ringkas, indent=2, default=str), encoding='utf8')


if __name__ == '__main__':
    main()
