"""Apakah area_rel 0,76 -> 0,90 menurunkan bukti jerawat di domain aplikasi?

Perubahan itu menambah cakupan, tetapi juga memperbesar wilayah yang diwakili
satu petak 224 px. Lesi kecil di wajah selfie jadi menempati porsi lebih kecil
di dalam petak, sehingga peluang jerawat bisa turun di bawah ambang bukti 0,38
dan jerawat yang dulu tampil sekarang hilang. Keluhan yang perlu dijelaskan.

Petak dipotong memakai fungsi aplikasi sendiri (selfie_patches.app_tiles) dengan
landmark yang tersimpan, lalu dijalankan ke model terdeploy. Yang dibandingkan
rata-rata top-4 peluang Acne per wajah, angka yang diadu dengan ambang 0,38.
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
# Dataset Roboflow ini hanya punya satu split (`train/images`), bukan
# train/valid/test terpisah. Path 'test/images' tidak pernah ada.
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'


def load_landmarks():
    d = json.loads(LM.read_text(encoding='utf8'))
    out = {}
    dilewati = 0
    for k, v in d.items():
        stem = Path(k).name.split('.rf.')[0]
        try:
            a = np.asarray(v, dtype='float64')
        except (TypeError, ValueError):
            dilewati += 1
            continue
        # Sebagian entri bukan daftar titik (metadata), jadi bentuknya diperiksa
        # dulu. Sebelumnya reshape langsung melempar ValueError dan skrip mati.
        if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] < 100:
            dilewati += 1
            continue
        out[stem] = a
    print(f'landmark dipakai: {len(out)} | dilewati: {dilewati}')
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

    hasil = {}
    for area in (0.76, 0.90, 1.00):
        cfg = json.loads(json.dumps(CFG))
        cfg['scan']['area_rel']['left_cheek'] = area
        cfg['scan']['area_rel']['right_cheek'] = area
        top4, ntiles = [], []
        for f, pts in siap:
            try:
                im = Image.open(f).convert('RGB')
                arr = np.asarray(im)
                boxes, fw = selfie_patches.app_tiles(arr, pts, cfg)
            except Exception as e:
                print('  lewati', f.name, type(e).__name__)
                continue
            patches = []
            for (x0, y0, s, region) in boxes:
                crop = im.crop((x0, y0, x0 + s, y0 + s)).resize((224, 224), Image.BILINEAR)
                patches.append(np.asarray(crop, dtype='float32'))
            if not patches:
                continue
            p = run(it, patches)
            acne = np.sort(p[:, AI])[::-1][:4]
            top4.append(float(acne.mean()))
            ntiles.append(len(patches))
        if not top4:
            print(f'area_rel {area}: tidak ada petak')
            continue
        lolos = sum(1 for v in top4 if v >= 0.38)
        hasil[str(area)] = {'top4': top4, 'n_tiles': ntiles,
                            'median_top4': float(np.median(top4)),
                            'lolos_038': lolos, 'n': len(top4)}
        print(f'area_rel {area:.2f}: petak median {int(np.median(ntiles)):3d} | '
              f'top-4 Acne median {np.median(top4):.3f} | lolos 0,38 {lolos}/{len(top4)}')

    p = ROOT / 'outputs/condition_v31/hardneg/label_audit/uji_area_acne.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('tersimpan:', p)


if __name__ == '__main__':
    main()
