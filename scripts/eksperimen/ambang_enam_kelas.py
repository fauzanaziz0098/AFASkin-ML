"""Cari ambang untuk enam kelas yang belum punya ambang sendiri.

Sekarang hanya Acne (0,22) dan Scars (0,22) punya ambang khusus. Blackhead,
Cysts, Milium, Papular, Purulent, dan Whitehead semuanya memakai ambang bawaan
0,38 — padahal sebaran peluang tiap kelas berbeda. Akibatnya kelas dengan bukti
tipis bisa tidak pernah muncul, dan kelas dengan bukti tebal bisa muncul palsu.

Dipakai himpunan uji close-up (8.777 petak), karena hanya di situ keenam kelas
itu punya label. Acuan: positif = petak berlabel kelas itu, negatif = petak
berlabel Clear. Ambang yang dipilih adalah yang memberi keseimbangan terbaik
antara tertangkap dan positif palsu.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/eksperimen'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
CLEAR = CLS.index('Clear')
FEAT = ROOT / 'outputs/condition_v31/features'
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
BAWAAN = float(SCAN.get('gate_top_conf', 0.38))
TOP_K = int(SCAN.get('gate_top_k', 4))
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
    X = np.load(FEAT / 'gap_test.npy')
    y = np.load(FEAT / 'y_test.npy')
    P = bangun().predict(X, batch_size=512, verbose=0)

    ambang_list = [round(x, 2) for x in np.arange(0.10, 0.66, 0.04)]
    pilihan = {}
    print(f'{"kelas":<12}{"n":>6}{"bukti median":>14}{"ambang":>8}'
          f'{"tertangkap":>12}{"palsu":>8}')
    for nama in ENAM:
        i = CLS.index(nama)
        pos = P[y == i, i]
        neg = P[y == CLEAR, i]
        print(f'\n=== {nama} (median bukti {np.median(pos):.3f}, '
              f'persen-90 {np.percentile(pos, 90):.3f}) ===')
        print(f'{"ambang":>8}{"tertangkap":>14}{"palsu":>10}')
        baris = []
        for a in ambang_list:
            t = float((pos >= a).mean())
            f = float((neg >= a).mean())
            baris.append((a, t, f))
            print(f'{a:>8.2f}{t*100:>13.1f}%{f*100:>9.1f}%')
        # Pilih dengan indeks Youden (tertangkap - palsu), bukan "tertangkap
        # tertinggi dengan palsu <= 10%". Kriteria terakhir selalu memilih ambang
        # TERENDAH, karena menurunkan ambang selalu menaikkan tertangkap — hasil
        # penyaringan pertama memberi 0,10 untuk keenam kelas, yang jelas bukan
        # pilihan yang dipikirkan.
        terbaik = max(baris, key=lambda b: b[1] - b[2])
        pilihan[nama] = terbaik[0]
        print(f'  -> dipilih {terbaik[0]:.2f}: {terbaik[1]*100:.1f}% tertangkap, '
              f'{terbaik[2]*100:.1f}% palsu '
              f'(Youden {terbaik[1]-terbaik[2]:+.3f})')

    print(f'\nringkasan:')
    print(f'  {"kelas":<12}{"lama":>8}{"baru":>8}')
    for nama in ENAM:
        print(f'  {nama:<12}{BAWAAN:>8.2f}{pilihan[nama]:>8.2f}')

    (KELUAR / 'ambang_enam_kelas.json').write_text(json.dumps({
        'bawaan': BAWAAN,
        'dipilih': pilihan,
    }, indent=2), encoding='utf8')
    print('\ntersimpan:', KELUAR / 'ambang_enam_kelas.json')


if __name__ == '__main__':
    main()
