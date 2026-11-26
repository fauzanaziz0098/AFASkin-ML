"""Latih kepala dengan tambahan enam kelas dari akne6.

Masukan: fitur GAP petak selfie dari ekstrak_akne6.py (akne6/gap.npy) plus data
lama yang sudah ada (close-up 54.960 petak + petak aplikasi 34.609 petak).

Kenapa data lama tetap dipakai: enam kelas baru datang dari akne6, tetapi Acne,
Scars, Birthmark, dan Clear hanya ada di data lama. Melatih hanya dengan akne6
akan membuat empat kelas itu hilang.

Kelas `nodule` sudah dipetakan ke Cysts saat ekstraksi, jadi tidak perlu diurus
di sini.

Keluaran: bobot kepala baru + metrik per kelas. Kepala TIDAK dipasang otomatis.
"""
import collections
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
AKNE = HARD / 'retrain_appgeom/akne6'
KELUAR = HARD / 'retrain_appgeom'
ENAM = ['Blackhead', 'Cysts', 'Papular', 'Purulent', 'Whitehead']
BOBOT_AKNE6 = 3.0
SEED = (11, 22, 33)


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def bangun():
    return keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(CLS), activation='softmax', name='d3'),
    ], name='kepala_kondisi')


def muat():
    Xtr = np.load(FEAT / 'gap_train.npy')
    ytr = np.load(FEAT / 'y_train.npy')
    Xva = np.load(FEAT / 'gap_valid.npy')
    yva = np.load(FEAT / 'y_valid.npy')
    Xte = np.load(FEAT / 'gap_test.npy')
    yte = np.load(FEAT / 'y_test.npy')
    Xa = np.load(HARD / 'app_tiles_gap.npy')
    ya = np.load(HARD / 'app_tiles_y.npy')
    X6 = np.load(AKNE / 'gap.npy')
    y6 = np.load(AKNE / 'y.npy')
    return (Xtr, ytr), (Xva, yva), (Xte, yte), (Xa, ya), (X6, y6)


def gabung(Xtr, ytr, Xa, ya, X6, y6, bobot):
    """Semua sumber, akne6 dan petak aplikasi diberi bobot lebih."""
    ulang_a = int(round(3))
    ulang_6 = int(round(bobot))
    X = np.concatenate([Xtr] + [Xa] * ulang_a + [X6] * ulang_6, 0)
    y = np.concatenate([ytr] + [ya] * ulang_a + [y6] * ulang_6, 0)
    return X, y


def f1_per_kelas(model, X, y):
    pred = model.predict(X, batch_size=512, verbose=0).argmax(1)
    out = {}
    for i, nama in enumerate(CLS):
        benar = pred == i
        aktual = y == i
        tp = float((benar & aktual).sum())
        prec = tp / max(int(benar.sum()), 1)
        rec = tp / max(int(aktual.sum()), 1)
        out[nama] = 2 * prec * rec / max(prec + rec, 1e-9) if tp else 0.0
    out['_akurasi'] = float((pred == y).mean())
    out['_macro_f1'] = float(np.mean([out[c] for c in CLS]))
    return out


def evaluasi_selfie(model, seed_tag):
    """Enam kelas pada 241 wajah selfie: apakah mulai muncul."""
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    kunci = [k for k in z.keys() if k[0] == 'f' and k[1:].isdigit()]
    TOP_K = 4
    hasil = {c: [] for c in ENAM}
    for k in kunci:
        F = z[k]
        if len(F) < 3:
            continue
        P = model.predict(F, batch_size=512, verbose=0)
        for c in ENAM:
            i = CLS.index(c)
            hasil[c].append(float(np.sort(P[:, i])[::-1][:TOP_K].mean()))
    return {c: {'median': float(np.median(v)), 'p90': float(np.percentile(v, 90)),
                'persen_ge_038': float(np.mean(np.array(v) >= 0.38))}
            for c, v in hasil.items() if v}


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte), (Xa, ya), (X6, y6) = muat()
    print(f'close-up {Xtr.shape[0]} | petak aplikasi {Xa.shape[0]} | akne6 {X6.shape[0]}')
    c = collections.Counter(y6.tolist())
    print('sebaran akne6: ' + ', '.join(
        f'{CLS[i]}={c.get(i, 0)}' for i in range(len(CLS)) if c.get(i, 0)))

    Xg, yg = gabung(Xtr, ytr, Xa, ya, X6, y6, BOBOT_AKNE6)
    print(f'gabungan latih {Xg.shape[0]} petak (akne6 x{int(BOBOT_AKNE6)})')

    metrik = {}
    for seed in SEED:
        keras.utils.set_random_seed(seed)
        m = bangun()
        m.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        m.fit(Xg, yg, validation_data=(Xva, yva), epochs=10, batch_size=256,
              verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor='val_accuracy', patience=2, restore_best_weights=True)])
        f1 = f1_per_kelas(m, Xte, yte)
        print(f'\nseed {seed}: akurasi {f1["_akurasi"]:.4f} '
              f'macro-F1 {f1["_macro_f1"]:.4f}')
        for nama in CLS:
            print(f'   {nama:<12}{f1[nama]:.3f}')
        m.save_weights(KELUAR / f'kepala_akne6_seed{seed}.weights.h5')
        metrik[seed] = f1

    akur = [v['_akurasi'] for v in metrik.values()]
    makro = [v['_macro_f1'] for v in metrik.values()]
    print(f'\nrata-rata: akurasi {np.mean(akur):.4f} (+/- {np.std(akur):.4f}) '
          f'| macro-F1 {np.mean(makro):.4f}')

    terbaik = max(metrik, key=lambda s: metrik[s]['_macro_f1'])
    m = bangun()
    m.load_weights(KELUAR / f'kepala_akne6_seed{terbaik}.weights.h5')
    selfie = evaluasi_selfie(m, terbaik)
    print(f'\nenam kelas di 241 wajah selfie (seed {terbaik}):')
    print(f'{"kelas":<12}{"median":>9}{"p90":>8}{"muncul>=0.38":>14}')
    for nama in ENAM:
        r = selfie.get(nama)
        if r:
            print(f'{nama:<12}{r["median"]:>9.4f}{r["p90"]:>8.4f}'
                  f'{r["persen_ge_038"]*100:>13.1f}%')

    (KELUAR / 'hasil_akne6.json').write_text(json.dumps({
        'metrik_petak': {str(k): v for k, v in metrik.items()},
        'rata2': {'akurasi': float(np.mean(akur)), 'macro_f1': float(np.mean(makro))},
        'seed_terbaik': terbaik,
        'selfie_enam_kelas': selfie,
    }, indent=2), encoding='utf8')
    print('\ntersimpan:', KELUAR / 'hasil_akne6.json')


if __name__ == '__main__':
    main()
