"""Apakah pelatihan ulang kepala merusak enam kelas lain?

Kepala baru dilatih dengan petak geometri aplikasi diberi bobot 3x. Petak itu
hanya berisi Acne, Scars, Birthmark, dan Clear — enam kelas lain (Blackhead,
Cysts, Milium, Papular, Purulent, Whitehead) hanya ada di data close-up. Bobot
3x itu bisa menggeser keputusan untuk kelas-kelas tersebut.

Tes ini membandingkan F1 per kelas antara kepala terpasang dan kepala baru pada
himpunan uji close-up yang sama (8.777 petak), jadi kalau ada kelas yang turun,
terlihat angkanya. Ini juga menjawab keluhan "kelas lain belum sesuai".
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/eksperimen'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
FEAT = ROOT / 'outputs/condition_v31/features'
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def bangun_baru(seed=22):
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    m.load_weights(KELUAR / f'kepala_seed{seed}.weights.h5')
    return m


def bangun_lama():
    co = {'L2Norm': L2, 'afaskin>L2Norm': L2}
    try:
        from train_condition_v3 import CaffePreprocess
        co['CaffePreprocess'] = CaffePreprocess
        co['afaskin>CaffePreprocess'] = CaffePreprocess
    except Exception:
        pass
    src = keras.models.load_model(str(HARD / 'ft_repaired/repaired_best.keras'),
                                  compile=False, custom_objects=co)
    dense = [l for l in src.layers if isinstance(l, keras.layers.Dense)]
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(dense[-3].units, activation='relu', name='d1'),
        keras.layers.Dense(dense[-2].units, activation='relu', name='d2'),
        keras.layers.Dense(dense[-1].units, activation='softmax', name='d3'),
    ])
    m.get_layer('d1').set_weights(dense[-3].get_weights())
    m.get_layer('d2').set_weights(dense[-2].get_weights())
    m.get_layer('d3').set_weights(dense[-1].get_weights())
    return m


def f1_per_kelas(model, X, y):
    pred = model.predict(X, batch_size=512, verbose=0).argmax(1)
    out = {}
    for i, nama in enumerate(CLS):
        benar = pred == i
        aktual = y == i
        tp = float((benar & aktual).sum())
        prec = tp / max(int(benar.sum()), 1)
        rec = tp / max(int(aktual.sum()), 1)
        out[nama] = {
            'f1': 2 * prec * rec / max(prec + rec, 1e-9) if tp else 0.0,
            'precision': prec,
            'recall': rec,
            'n': int(aktual.sum()),
        }
    out['_akurasi'] = float((pred == y).mean())
    out['_macro_f1'] = float(np.mean([out[c]['f1'] for c in CLS]))
    return out


def main():
    X = np.load(FEAT / 'gap_test.npy')
    y = np.load(FEAT / 'y_test.npy')
    print(f'himpunan uji: {X.shape[0]} petak close-up\n')

    lama = f1_per_kelas(bangun_lama(), X, y)
    baru = f1_per_kelas(bangun_baru(), X, y)

    print(f'{"kelas":<12}{"n":>6}{"lama":>8}{"baru":>8}{"selisih":>9}  status')
    rusak = []
    for c in CLS:
        a, b = lama[c]['f1'], baru[c]['f1']
        d = b - a
        if d < -0.05:
            status = 'TURUN'
            rusak.append((c, a, b, d))
        elif d > 0.05:
            status = 'naik'
        else:
            status = 'tetap'
        print(f'{c:<12}{lama[c]["n"]:>6}{a:>8.3f}{b:>8.3f}{d:>+9.3f}  {status}')

    print(f'\nakurasi   lama {lama["_akurasi"]:.4f}  baru {baru["_akurasi"]:.4f} '
          f'({baru["_akurasi"] - lama["_akurasi"]:+.4f})')
    print(f'macro-F1  lama {lama["_macro_f1"]:.4f}  baru {baru["_macro_f1"]:.4f} '
          f'({baru["_macro_f1"] - lama["_macro_f1"]:+.4f})')

    if rusak:
        print('\nkelas yang turun lebih dari 0,05:')
        for c, a, b, d in rusak:
            print(f'  {c}: {a:.3f} -> {b:.3f} ({d:+.3f})')
    else:
        print('\ntidak ada kelas yang turun lebih dari 0,05')

    (KELUAR / 'per_kelas.json').write_text(json.dumps({
        'terpasang': {k: v for k, v in lama.items()},
        'baru': {k: v for k, v in baru.items()},
    }, indent=2), encoding='utf8')
    print('tersimpan:', KELUAR / 'per_kelas.json')


if __name__ == '__main__':
    main()
