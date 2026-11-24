"""Mengapa jerawat lebih jarang muncul setelah area pemindaian dilebarkan?

Config memakai `aggregation: mean`, bukan top-k. Artinya peluang satu kondisi
adalah rata-rata seluruh petak, bukan rata-rata petak terkuat. Melebarkan pipi
dari 0,76 ke 0,90 menambah petak kulit bersih, sehingga rata-rata jerawat turun,
sementara bukti visual (top-4) justru naik.

Gerbang tampil menuntut dua hal sekaligus:
  1. c.value >= min_condition_p (0,12)  <- rata-rata semua petak
  2. topKMean(tiles, 4) >= 0,38         <- rata-rata petak terkuat

Kalau (1) yang jatuh, jerawat hilang walau bukti visualnya cukup. Skrip ini
mengukur keduanya pada beberapa nilai area_rel untuk membuktikan mana yang
gagal, bukan menduga.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import tensorflow as tf  # noqa: E402
import selfie_patches  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
AI = CLS.index('Acne')
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
LM = ROOT / 'data/processed/acnenew_landmarks.json'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'


def load_landmarks():
    d = json.loads(LM.read_text(encoding='utf8'))
    out = {}
    for k, v in d.items():
        try:
            a = np.asarray(v, dtype='float64')
        except (TypeError, ValueError):
            continue
        if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] < 100:
            continue
        out[Path(k).name.split('.rf.')[0]] = a
    return out


def run(it, patches):
    di = it.get_input_details()[0]
    do = it.get_output_details()[0]
    outs = []
    for start in range(0, len(patches), 16):
        batch = np.stack(patches[start:start + 16]).astype('float32')
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index']).copy())
    return np.concatenate(outs, 0) if outs else np.zeros((0, 10))


def main():
    lm = load_landmarks()
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    siap = []
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem in lm:
            siap.append((f, lm[stem]))
        if len(siap) >= 14:
            break
    print('wajah diuji:', len(siap))

    scan = CFG['scan']
    minp = float(scan.get('min_condition_p', 0.12))
    gate_top = float(scan.get('gate_top_conf', 0.38))
    print(f'ambang: min_condition_p {minp} | gate_top_conf {gate_top}\n')

    hasil = {}
    for area in (0.76, 0.90, 1.00):
        cfg = json.loads(json.dumps(CFG))
        cfg['scan']['area_rel']['left_cheek'] = area
        cfg['scan']['area_rel']['right_cheek'] = area
        means, tops, ntiles = [], [], []
        for f, pts in siap:
            try:
                im = Image.open(f).convert('RGB')
                boxes, fw = selfie_patches.app_tiles(np.asarray(im), pts, cfg)
            except Exception:
                continue
            patches = [
                np.asarray(im.crop((x0, y0, x0 + s, y0 + s)).resize((224, 224), Image.BILINEAR),
                           dtype='float32')
                for (x0, y0, s, _r) in boxes
            ]
            if not patches:
                continue
            p = run(it, patches)
            col = p[:, AI]
            means.append(float(col.mean()))                       # dipakai gate 1
            tops.append(float(np.sort(col)[::-1][:4].mean()))      # dipakai gate 2
            ntiles.append(len(patches))

        if not means:
            continue
        lolos_mean = sum(1 for v in means if v >= minp)
        lolos_top = sum(1 for v in tops if v >= gate_top)
        lolos_dua = sum(1 for a, b in zip(means, tops) if a >= minp and b >= gate_top)
        n = len(means)
        hasil[str(area)] = {
            'n': n, 'petak_median': int(np.median(ntiles)),
            'mean_median': float(np.median(means)), 'top4_median': float(np.median(tops)),
            'lolos_mean': lolos_mean, 'lolos_top4': lolos_top, 'lolos_keduanya': lolos_dua,
        }
        print(f'area_rel {area:.2f} | petak {int(np.median(ntiles)):3d} | '
              f'mean {np.median(means):.3f} (lolos {lolos_mean}/{n}) | '
              f'top-4 {np.median(tops):.3f} (lolos {lolos_top}/{n}) | '
              f'keduanya {lolos_dua}/{n}')

    p = ROOT / 'outputs/condition_v31/hardneg/label_audit/uji_area_acne.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', p)


if __name__ == '__main__':
    main()
