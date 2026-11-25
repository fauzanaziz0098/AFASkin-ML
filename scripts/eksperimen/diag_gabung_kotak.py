"""Apakah penggabungan kotak menelan lesi yang sebenarnya terpisah?

Dari 12 kotak jerawat pada foto campuran, 9 masuk petak dan 6 lolos ambang
peluang. Setelah penggabungan, aplikasi menggambar 2 kotak. Dua kemungkinan:

  a. 6 petak itu memang mengelompok jadi 2 area  -> 2 kotak sudah benar
  b. 6 petak itu tersebar, tetapi penggabungan menyatukannya -> kotak hilang

Skrip ini mencetak posisi tiap petak yang lolos ambang, lalu menghitung berapa
kelompok yang terbentuk pada beberapa nilai jarak gabung. Kalau jumlah kelompok
sama dengan jumlah kotak yang digambar aplikasi, penggabungannya wajar.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import tensorflow as tf  # noqa: E402
import selfie_patches as SP  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
AI = CLS.index('Acne')
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
CONF = float(CFG['scan'].get('gate_conf', 0.22))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
FOTO = ROOT / 'logs/eksperimen/uji_skenario/jerawat_dan_bekas.jpg'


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


def kelompok(titik, batas):
    """Gabungkan titik yang lebih dekat dari `batas`, seperti gabungBertumpuk."""
    sisa = list(titik)
    hasil = []
    while sisa:
        awal = sisa.pop(0)
        grup = [awal]
        berubah = True
        while berubah:
            berubah = False
            for j in range(len(sisa) - 1, -1, -1):
                px, py, ps = sisa[j]
                for (gx, gy, _gs) in grup:
                    if (gx - px) ** 2 + (gy - py) ** 2 < batas * batas:
                        grup.append(sisa.pop(j))
                        berubah = True
                        break
        hasil.append(grup)
    return hasil


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    im = Image.open(FOTO).convert('RGB')
    arr = np.asarray(im)
    W, H = im.size
    _n, pts = det(arr)
    boxes, fw = SP.app_tiles(arr, pts, CFG)

    patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                          dtype='float32') for (x, y, s, _r) in boxes]
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    p = run(it, patches)
    acne = p[:, AI]

    titik = []
    print(f'petak dengan Acne >= {CONF}:')
    for i, (x, y, s, region) in enumerate(boxes):
        if acne[i] >= CONF:
            cx, cy = (x + s / 2) / W, (y + s / 2) / H
            sn = s / W
            titik.append((cx, cy, sn))
            print(f'  ({cx:.3f}, {cy:.3f}) sisi {sn:.3f} {region:<11} peluang {acne[i]:.3f}')

    print(f'\njumlah petak lolos: {len(titik)}')
    for faktor in (0.5, 0.75, 1.0, 1.5):
        batas = max((t[2] for t in titik), default=0.15) * faktor
        g = kelompok(titik, batas)
        print(f'  jarak gabung {batas:.3f} ({faktor}x sisi petak) -> {len(g)} kelompok')

    print('\nkesimpulan: bandingkan jumlah kelompok terakhir dengan jumlah kotak '
          'yang digambar aplikasi (2).')


if __name__ == '__main__':
    main()
