"""Setel ulang ambang peluang kondisi memakai data, bukan perasaan.

Temuan yang memicu skrip ini: config memakai `aggregation: mean`, jadi peluang
satu kondisi adalah rata-rata seluruh petak. Pada 14 wajah berjerawat, rata-rata
peluang Acne hanya 0,057 sementara `min_condition_p` menuntut 0,12. Artinya
tidak ada wajah yang bisa meloloskan jerawat lewat jalur gambar. Itu sebab
keluhan "jerawat yang dulu terdeteksi sekarang tidak".

Yang diukur di sini: sebaran rata-rata peluang Acne pada wajah berjerawat
(dataset selfie berlabel) dibanding wajah bersih. Dari situ dipilih ambang yang
memisahkan keduanya, dengan harga kesalahan yang kelihatan.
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
AI, CI = CLS.index('Acne'), CLS.index('Clear')
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
LM = ROOT / 'data/processed/acnenew_landmarks.json'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'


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


def classes_in_label(path):
    """Kelas yang hadir di berkas anotasi YOLO. 0=acne, 1=pimple, 2=scar,
    3=spot, 4=mole1, 5=mole2 (urutan acnenew)."""
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding='utf8').splitlines():
        p = line.split()
        if p:
            out.add(int(p[0]))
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


def evidence(im, pts, it):
    boxes, _ = selfie_patches.app_tiles(np.asarray(im), pts, CFG)
    patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                          dtype='float32') for (x, y, s, _r) in boxes]
    if not patches:
        return None
    p = run(it, patches)
    col = p[:, AI]
    return float(col.mean()), float(np.sort(col)[::-1][:4].mean()), float(p[:, CI].mean())


def main():
    lm = load_landmarks()
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    acne, bersih = [], []
    files = sorted(IMG.glob('*.jpg'))
    for f in files:
        stem = f.name.split('.rf.')[0]
        if stem not in lm:
            continue
        lf = LAB / f'{f.stem}.txt'
        cs = classes_in_label(lf)
        if not cs:
            continue
        im = Image.open(f).convert('RGB')
        r = evidence(im, lm[stem], it)
        if r is None:
            continue
        if 0 in cs or 1 in cs:
            acne.append(r)
        elif cs.issubset({3, 4, 5}) and CI >= 0:
            bersih.append(r)
        if len(acne) >= 40 and len(bersih) >= 25:
            break

    print(f'wajah berjerawat {len(acne)} | wajah tanpa jerawat {len(bersih)}')
    if not acne or not bersih:
        print('data tidak cukup')
        return

    a_mean = np.array([x[0] for x in acne])
    b_mean = np.array([x[0] for x in bersih])
    print(f'\nrata-rata peluang Acne:')
    print(f'  berjerawat  median {np.median(a_mean):.3f}  p25 {np.percentile(a_mean,25):.3f}  '
          f'p75 {np.percentile(a_mean,75):.3f}')
    print(f'  tanpa jerawat median {np.median(b_mean):.3f}  p75 {np.percentile(b_mean,75):.3f}')

    print('\nambang   tangkap  palsu')
    baris = []
    for thr in (0.03, 0.05, 0.07, 0.09, 0.12, 0.15):
        tp = float((a_mean >= thr).mean())
        fp = float((b_mean >= thr).mean())
        baris.append({'thr': thr, 'tangkap': tp, 'palsu': fp})
        print(f'  {thr:.2f}    {tp*100:5.1f}%  {fp*100:5.1f}%')

    # pilih: tangkap minimal 50%, palsu terkecil
    layak = [r for r in baris if r['tangkap'] >= 0.5]
    pilih = min(layak, key=lambda r: r['palsu']) if layak else max(baris, key=lambda r: r['tangkap'])
    print(f"\ndipilih ambang {pilih['thr']:.2f}: tangkap {pilih['tangkap']*100:.0f}%, "
          f"palsu {pilih['palsu']*100:.0f}%")

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/ambang_acne.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'n_acne': len(acne), 'n_bersih': len(bersih),
                               'baris': baris, 'dipilih': pilih}, indent=2), encoding='utf8')
    print('tersimpan:', out)


if __name__ == '__main__':
    main()
