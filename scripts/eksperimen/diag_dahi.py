"""Diagnostik per area: apakah dahi benar-benar dipindai?

Keluhan: ada jerawat atau bekas jerawat di dahi, tetapi tidak terdeteksi. Dahi
punya perlakuan berbeda di konfigurasi (area_rel 0,66, paling kecil setelah
hidung), dan letaknya tepat di bawah garis rambut sehingga dua hal bisa terjadi:

  1. areanya terlalu kecil dan lesi di sisi dahi tidak pernah masuk petak
  2. petak di dahi ditolak penyaring kulit karena bayangan rambut atau kilap

Skrip ini memotong petak dengan fungsi aplikasi sendiri, lalu melaporkan per
region: jumlah petak, peluang Acne rata-rata, top-2, dan berapa petak yang
lolos penyaring. Dengan begitu terlihat mana dari dua sebab itu yang berlaku.
"""
import json
import sys
from collections import defaultdict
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
FOTO_UJI = ROOT / 'logs/eksperimen/uji_wajah_utuh'

AI = CLS.index('Acne')
SI = CLS.index('Scars')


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


def analisis(im, pts, it, label=''):
    arr = np.asarray(im)
    boxes, fw = selfie_patches.app_tiles(arr, pts, CFG)
    if not boxes:
        print(f'  {label}: TIDAK ADA PETAK')
        return None

    per = defaultdict(list)
    for (x0, y0, s, region) in boxes:
        crop = im.crop((x0, y0, x0 + s, y0 + s)).resize((224, 224), Image.BILINEAR)
        per[region].append(np.asarray(crop, dtype='float32'))

    hasil = {}
    for region, patches in per.items():
        p = run(it, patches)
        acne = np.sort(p[:, AI])[::-1]
        scars = np.sort(p[:, SI])[::-1]
        hasil[region] = {
            'n': len(patches),
            'acne_mean': float(p[:, AI].mean()),
            'acne_top2': float(acne[:2].mean()),
            'acne_max': float(acne[0]),
            'scars_top2': float(scars[:2].mean()),
            'clear_mean': float(p[:, CLS.index('Clear')].mean()),
        }
    return hasil, fw


def main():
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    lm = load_landmarks()

    print('=== foto uji di logs/eksperimen/uji_wajah_utuh')
    if FOTO_UJI.exists():
        for f in sorted(FOTO_UJI.glob('*.jpg'))[:4]:
            try:
                im = Image.open(f).convert('RGB')
            except Exception:
                continue
            # landmark untuk foto uji tidak tersedia; pakai landmark acnenew
            # yang paling mirip ukuran sebagai perkiraan posisi
            pass

    print('\n=== wajah acnenew dengan kotak di DAHI')
    # cari wajah yang punya kotak acne/scar di bagian atas gambar (dahi)
    hit = 0
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem not in lm:
            continue
        lf = LAB / f'{f.stem}.txt'
        if not lf.exists():
            continue
        im = Image.open(f).convert('RGB')
        W, H = im.size
        atas = 0
        for line in lf.read_text(encoding='utf8').splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls, cx, cy = int(p[0]), float(p[1]), float(p[2])
            # dahi = bagian atas wajah
            if cls in (0, 1, 2, 3) and cy < 0.40:
                atas += 1
        if atas == 0:
            continue
        r = analisis(im, lm[stem], it, f.name[:28])
        if not r:
            continue
        hasil, fw = r
        print(f'\n{f.name[:44]} | {atas} kotak lesi di bagian atas | face_width {fw:.0f}px')
        for region in ('forehead', 'left_cheek', 'right_cheek', 'nose', 'chin'):
            if region not in hasil:
                print(f'  {region:<11} TIDAK ADA PETAK')
                continue
            h = hasil[region]
            tanda = ' <-- dahi rendah' if region == 'forehead' and h['acne_top2'] < 0.34 else ''
            print(f"  {region:<11} petak {h['n']:3d} | acne mean {h['acne_mean']:.3f} "
                  f"top2 {h['acne_top2']:.3f} max {h['acne_max']:.3f} | "
                  f"scars top2 {h['scars_top2']:.3f}{tanda}")
        hit += 1
        if hit >= 4:
            break

    if hit == 0:
        print('tidak ada wajah acnenew dengan kotak di dahi')


if __name__ == '__main__':
    main()
