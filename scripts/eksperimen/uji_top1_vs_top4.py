"""Uji apakah gerbang top-4 membuang lesi yang hanya muncul di sedikit petak.

Dugaan yang diuji
-----------------
Bukti sebuah kelas dihitung sebagai rata-rata peluang `gate_top_k` = 4 petak
tertinggi. Untuk kelas yang lesinya banyak (Acne), ada belasan petak berpeluang
tinggi sehingga rata-rata top-4 tetap besar. Untuk kelas yang lesinya cuma
beberapa butir (Papular, Purulent), bisa jadi hanya 1 petak yang tinggi,
sedangkan tiga petak berikutnya kosong, sehingga rata-ratanya jatuh di bawah
ambang 0,38 — padahal lesinya benar-benar terdeteksi di petak itu.

Yang diukur di sini, memakai fitur GAP yang sudah tersimpan sehingga tidak perlu
inferensi ulang penuh:

  - bukti top-1 (peluang petak tertinggi) vs top-4 (rata-rata 4 tertinggi)
  - berapa persen wajah yang lolos pada ambang yang sama
  - akibatnya pada kelas yang sudah bekerja (Acne, Scars): kalau positif palsu
    ikut meledak, top-1 bukan perbaikan
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
AMBANG = dict(SCAN.get('gate_top_conf_by_class', {}))
BAWAAN = float(SCAN.get('gate_top_conf', 0.38))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
ENAM = ['Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent', 'Whitehead']


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def bangun(seed=22):
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    m.load_weights(KELUAR / f'kepala_seed{seed}.weights.h5')
    return m


def main():
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    kunci = [k for k in z.keys() if k[0] == 'f' and k[1:].isdigit()]
    tags = z['tags']
    model = bangun()

    top1 = {c: [] for c in CLS}
    top4 = {c: [] for c in CLS}
    tag_wajah = []
    for k, tag in zip(kunci, tags):
        F = z[k]
        if len(F) < MIN_PATCH:
            continue
        P = model.predict(F, batch_size=512, verbose=0)
        tag_wajah.append(tag)
        for i, c in enumerate(CLS):
            urut = np.sort(P[:, i])[::-1]
            top1[c].append(float(urut[0]))
            top4[c].append(float(urut[:4].mean()))

    tag_wajah = np.array(tag_wajah)
    print(f'{len(tag_wajah)} wajah geometri aplikasi\n')
    print(f'{"kelas":<12}{"ambang":>7}{"top4 muncul":>13}{"top1 muncul":>13}'
          f'{"top4 median":>13}{"top1 median":>13}')
    hasil = {}
    for c in CLS:
        a = AMBANG.get(c, BAWAAN)
        t1 = np.array(top1[c])
        t4 = np.array(top4[c])
        m4 = float((t4 >= a).mean())
        m1 = float((t1 >= a).mean())
        hasil[c] = {'ambang': a, 'top4_muncul': m4, 'top1_muncul': m1,
                    'top4_median': float(np.median(t4)), 'top1_median': float(np.median(t1))}
        print(f'{c:<12}{a:>7.2f}{m4*100:>12.1f}%{m1*100:>12.1f}%'
              f'{np.median(t4):>13.3f}{np.median(t1):>13.3f}')

    print('\nDampak pada wajah bersih (tag Clear) bila memakai top-1:')
    bersih = tag_wajah == 'Clear'
    print(f'  {bersih.sum()} wajah bersih')
    print(f'{"kelas":<12}{"top4":>9}{"top1":>9}  catatan')
    for c in ENAM:
        a = AMBANG.get(c, BAWAAN)
        t1 = np.array(top1[c])[bersih]
        t4 = np.array(top4[c])[bersih]
        f4 = float((t4 >= a).mean())
        f1 = float((t1 >= a).mean())
        catatan = 'naik' if f1 > f4 + 0.05 else ('sama' if abs(f1 - f4) <= 0.05 else 'turun')
        print(f'{c:<12}{f4*100:>8.1f}%{f1*100:>8.1f}%  {catatan}')

    out = KELUAR / 'uji_top1_vs_top4.json'
    out.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
