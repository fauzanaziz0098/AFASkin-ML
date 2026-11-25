"""Harga menghapus syarat rata-rata, diukur dengan model yang benar-benar dipakai.

Dua sumber angka yang ada tidak cukup:
  - `tiles11` dihitung dengan head f7, bukan model yang terdeploy
  - diagnostik dahi memakai model terdeploy tetapi tidak mengukur wajah bersih

Skrip ini memakai TFLite yang ada di aset aplikasi, pada wajah acnenew yang
punya label kotak: wajah berjerawat (ada kotak acne/pimple) melawan wajah bersih
(hanya spot/mole, tanpa acne). Diproses satu per satu supaya tidak kehabisan
memori seperti percobaan sebelumnya.

Dibandingkan dua aturan:
  1. sekarang : mean >= 0,12 AND top4 >= 0,34
  2. diusulkan: top4 >= ambang saja (gerbang rata-rata dihapus untuk lesi)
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
AI = CLS.index('Acne')
N_PER_KELAS = 45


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


def kelas_label(path):
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding='utf8').splitlines():
        p = line.split()
        if p:
            out.add(int(p[0]))
    return out


def main():
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    lm = load_landmarks()

    acne, bersih = [], []
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem not in lm:
            continue
        cs = kelas_label(LAB / f'{f.stem}.txt')
        if not cs:
            continue
        gol = None
        if 0 in cs or 1 in cs:
            if len(acne) >= N_PER_KELAS:
                continue
            gol = 'acne'
        elif cs.issubset({3, 4, 5}):
            if len(bersih) >= N_PER_KELAS:
                continue
            gol = 'bersih'
        else:
            continue

        im = Image.open(f).convert('RGB')
        boxes, _ = selfie_patches.app_tiles(np.asarray(im), lm[stem], CFG)
        patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                              dtype='float32') for (x, y, s, _r) in boxes]
        if not patches:
            continue
        p = run(it, patches)
        col = p[:, AI]
        rec = {'mean': float(col.mean()),
               'top4': float(np.sort(col)[::-1][:4].mean())}
        (acne if gol == 'acne' else bersih).append(rec)

        if len(acne) >= N_PER_KELAS and len(bersih) >= N_PER_KELAS:
            break

    print(f'wajah: berjerawat {len(acne)}, bersih {len(bersih)}')
    if not acne or not bersih:
        print('data tidak cukup')
        return
    am = np.array([w['mean'] for w in acne]); at = np.array([w['top4'] for w in acne])
    bm = np.array([w['mean'] for w in bersih]); bt = np.array([w['top4'] for w in bersih])
    print(f'  mean Acne: berjerawat median {np.median(am):.3f} | bersih {np.median(bm):.3f}')
    print(f'  top4 Acne: berjerawat median {np.median(at):.3f} | bersih {np.median(bt):.3f}\n')

    print('aturan                          | tangkap | palsu')
    hasil = []
    for minp, top, nama in (
        (0.12, 0.34, 'sekarang: mean>=0,12 AND top4>=0,34'),
        (0.0, 0.30, 'top4>=0,30 saja'),
        (0.0, 0.34, 'top4>=0,34 saja'),
        (0.0, 0.38, 'top4>=0,38 saja'),
        (0.0, 0.44, 'top4>=0,44 saja'),
    ):
        tp = float(((am >= minp) & (at >= top)).mean())
        fp = float(((bm >= minp) & (bt >= top)).mean())
        hasil.append({'aturan': nama, 'tangkap': tp, 'palsu': fp})
        print(f'{nama:<31} | {tp*100:5.1f}% | {fp*100:5.1f}%')

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/harga_mean_terdeploy.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'n_acne': len(acne), 'n_bersih': len(bersih),
                               'baris': hasil}, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
