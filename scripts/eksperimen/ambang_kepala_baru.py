"""Cari ambang per kelas untuk kepala baru, memakai bukti per wajah.

Hasil pelatihan ulang:
  kepala terpasang : Acne 28/80, Scars 9/80,  positif palsu 30/81 wajah bersih
  kepala baru      : Acne 18/80, Scars 60/80, positif palsu 17/81

Kepala baru jauh lebih baik untuk Scars dan jauh lebih bersih pada wajah tanpa
lesi, tetapi lebih konservatif pada Acne. Ambang Acne 0,34 diwarisi dari kepala
lama; kepala baru punya sebaran peluang berbeda, jadi ambang itu belum tentu
cocok.

Skrip ini menyimpan bukti (rata-rata top-4) tiap wajah untuk kedua kepala, lalu
menyapu ambang dan menampilkan kurva tukar-tambah: berapa wajah berjerawat
tertangkap versus berapa wajah bersih ikut menyala. Ambang dipilih dari kurva
itu, bukan dikira-kira.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/eksperimen'))
sys.path.insert(0, str(ROOT / 'scripts'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
AI, SI, BI, CI = CLS.index('Acne'), CLS.index('Scars'), CLS.index('Birthmark'), CLS.index('Clear')
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
TOP_K = int(SCAN.get('gate_top_k', 4))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def bangun(seed=None):
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    if seed is not None:
        m.load_weights(KELUAR / f'kepala_seed{seed}.weights.h5')
    return m


def kepala_terpasang():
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


def bukti(P):
    if len(P) < MIN_PATCH:
        return None
    return {c: float(np.sort(P[:, i])[::-1][:TOP_K].mean())
            for c, i in (('Acne', AI), ('Scars', SI), ('Birthmark', BI))}


def kumpulkan():
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    kunci = [k for k in z.keys() if k[0] == 'f' and k[1:].isdigit()]
    tags, sids = z['tags'], z['sids']

    model = {'terpasang': kepala_terpasang()}
    for seed in (11, 22, 33):
        model[f'baru{seed}'] = bangun(seed)

    simpan = {}
    for nama, m in model.items():
        baris = []
        for k, tag, sid in zip(kunci, tags, sids):
            F = z[k]
            b = bukti(m.predict(F, batch_size=512, verbose=0))
            if b is None:
                continue
            baris.append({'sid': str(sid), 'tag': str(tag), **b})
        simpan[nama] = baris
        print(f'{nama}: {len(baris)} wajah')
    np.save(KELUAR / 'bukti_wajah.npy', np.array(simpan, dtype=object), allow_pickle=True)
    return simpan


def sapu(simpan, kepala, kelas, ambang_list):
    """Kurva: tertangkap pada wajah berkelas vs menyala pada wajah bersih."""
    baris = simpan[kepala]
    positif = [r for r in baris if r['tag'] == kelas]
    bersih = [r for r in baris if r['tag'] == 'Clear']
    hasil = []
    for a in ambang_list:
        tangkap = sum(1 for r in positif if r[kelas] >= a)
        palsu = sum(1 for r in bersih if r[kelas] >= a)
        hasil.append((a, tangkap, len(positif), palsu, len(bersih)))
    return hasil


def main():
    f = KELUAR / 'bukti_wajah.npy'
    if f.exists():
        simpan = np.load(f, allow_pickle=True).item()
        print('memakai bukti tersimpan')
    else:
        simpan = kumpulkan()

    ambang_list = [round(x, 2) for x in np.arange(0.10, 0.62, 0.04)]

    for kelas in ('Acne', 'Scars'):
        print(f'\n=== {kelas} ===')
        print(f'{"ambang":>7} ' + ' '.join(f'{k:>18}' for k in simpan))
        for i, a in enumerate(ambang_list):
            kol = []
            for kepala in simpan:
                r = sapu(simpan, kepala, kelas, [a])[0]
                kol.append(f'{r[1]:>2}/{r[2]} nyala {r[3]:>2}/{r[4]}')
            print(f'{a:>7.2f} ' + ' '.join(f'{k:>18}' for k in kol))

    # Pilih ambang: tertangkap maksimal dengan positif palsu minimal.
    print('\n=== pilihan ambang (tertangkap terbanyak, palsu < 20% wajah bersih) ===')
    for kelas in ('Acne', 'Scars'):
        for kepala in simpan:
            kandidat = [r for r in sapu(simpan, kepala, kelas, ambang_list)
                        if r[3] / max(r[4], 1) < 0.20]
            if not kandidat:
                print(f'  {kelas:<6} {kepala:<10} tidak ada ambang yang memenuhi')
                continue
            terbaik = max(kandidat, key=lambda r: r[1])
            print(f'  {kelas:<6} {kepala:<10} ambang {terbaik[0]:.2f} -> '
                  f'{terbaik[1]}/{terbaik[2]} tertangkap, palsu {terbaik[3]}/{terbaik[4]}')


if __name__ == '__main__':
    main()
