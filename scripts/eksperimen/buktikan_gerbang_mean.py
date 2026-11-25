"""Mengapa lesi di dahi hilang padahal buktinya kuat?

Dari diagnostik per area, satu wajah punya bukti dahi sangat kuat:
Acne top-2 0,843, maksimum 0,961. Tetapi kalau dihitung dengan aturan aplikasi,
lesi itu tetap tidak muncul. Sebabnya aritmetika, bukan model.

Aplikasi memakai dua gerbang:
  1. `min_condition_p` (0,12) pada pCond, yang berasal dari `aggregation: mean`,
     yaitu RATA-RATA SELURUH petak.
  2. gerbang bukti visual top-4 (0,34 untuk Acne).

Satu lesi kuat di dahi dikelilingi ~100 petak kulit bersih. Rata-ratanya jadi
kecil, sehingga gerbang 1 membuangnya sebelum gerbang 2 sempat melihat bukti
yang kuat. Skrip ini menghitungnya pada wajah nyata untuk membuktikan bahwa
gerbang rata-rata itulah yang membunuh lesi terlokalisasi.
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
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
LM = ROOT / 'data/processed/acnenew_landmarks.json'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'

MINP = float(CFG['scan']['min_condition_p'])
TOPK = int(CFG['scan'].get('gate_top_k', 4))
TOPA = float((CFG['scan'].get('gate_top_conf_by_class') or {}).get('Acne',
             CFG['scan']['gate_top_conf']))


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


def run(it, patches):
    di = it.get_input_details()[0]
    do = it.get_output_details()[0]
    outs = []
    for s in range(0, len(patches), 16):
        batch = np.stack(patches[s:s + 16]).astype('float32')
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index']).copy())
    return np.concatenate(outs, 0) if outs else np.zeros((0, 10))


def main():
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    lm = load_landmarks()

    print(f'aturan sekarang: min_condition_p {MINP} AND top{TOPK} >= {TOPA}')
    print(f'{"wajah":<26} {"lesi atas":>9} {"mean":>6} {"top4":>6} {"lolos kini":>10} {"lolos tanpa mean":>16}')

    jumlah = 0
    kini_ok, tanpa_ok, beda = 0, 0, 0
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem not in lm:
            continue
        lf = LAB / f'{f.stem}.txt'
        if not lf.exists():
            continue
        atas = 0
        for line in lf.read_text(encoding='utf8').splitlines():
            p = line.split()
            if len(p) >= 5 and int(p[0]) in (0, 1, 2, 3) and float(p[2]) < 0.40:
                atas += 1
        if atas == 0:
            continue

        im = Image.open(f).convert('RGB')
        boxes, _fw = selfie_patches.app_tiles(np.asarray(im), lm[stem], CFG)
        patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                              dtype='float32') for (x, y, s, _r) in boxes]
        if not patches:
            continue
        p = run(it, patches)
        col = p[:, CLS.index('Acne')]
        mean = float(col.mean())
        top4 = float(np.sort(col)[::-1][:TOPK].mean())

        lolos_kini = mean >= MINP and top4 >= TOPA
        lolos_tanpa = top4 >= TOPA
        print(f'{f.name[:26]:<26} {atas:>9} {mean:>6.3f} {top4:>6.3f} '
              f'{str(lolos_kini):>10} {str(lolos_tanpa):>16}'
              + ('   <-- hilang karena mean' if lolos_tanpa and not lolos_kini else ''))
        jumlah += 1
        kini_ok += int(lolos_kini)
        tanpa_ok += int(lolos_tanpa)
        beda += int(lolos_tanpa and not lolos_kini)
        if jumlah >= 25:
            break

    print(f'\ndari {jumlah} wajah berlesi di bagian atas:')
    print(f'  lolos dengan aturan sekarang : {kini_ok}')
    print(f'  lolos tanpa gerbang rata-rata: {tanpa_ok}')
    print(f'  hilang semata karena gerbang rata-rata: {beda}')


if __name__ == '__main__':
    main()
