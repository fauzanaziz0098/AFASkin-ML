"""Uji opsi menggabungkan enam kelas menjadi dua kelompok.

Latar belakang pengukuran
-------------------------
- Di petak close-up, keenam kelas dikenali baik (F1 0,556-0,881).
- Di 241 wajah selfie, keenamnya muncul 0% pada ambang 0,38. Bukan karena
  gerbang: mengganti top-4 menjadi top-1 juga memberi 0%.
- Hitungan ukuran fisik: Blackhead dan Whitehead hanya 6-16 px di dalam petak
  224 (tidak terbaca), Milium 16-31 px (marginal), sedangkan Papular, Purulent,
  dan Cysts 31-156 px (seharusnya terbaca).

Dugaan: masalahnya bukan hanya ukuran, tetapi peluang yang terpecah ke enam
kelas yang mirip. Kalau peluang itu dijumlahkan ke kelompok yang lebih kasar,
skornya bisa melewati ambang.

Yang diukur: berapa persen wajah memunculkan kelompok pada beberapa ambang, dan
berapa persen wajah bersih ikut memunculkannya. Yang kedua sama pentingnya —
kelompok yang muncul di hampir semua wajah tidak berguna.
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
MIN_PATCH = 3

# Dua kelompok yang secara visual bisa dibedakan pada layar ponsel:
#   komedo  - butir/komedo, tidak meradang
#   radang  - benjolan meradang berisi nanah atau padat
KELOMPOK = {
    'Komedo (Blackhead+Whitehead+Milium)': ['Blackhead', 'Whitehead', 'Milium'],
    'Radang (Papular+Purulent+Cysts)': ['Papular', 'Purulent', 'Cysts'],
}


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def bangun():
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    m.load_weights(KELUAR / 'kepala_seed22.weights.h5')
    return m


def main():
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    kunci = [k for k in z.keys() if k[0] == 'f' and k[1:].isdigit()]
    tags = np.array(z['tags'])
    model = bangun()

    # Simpan peluang per wajah, lalu jumlahkan per kelompok.
    per_wajah = {nama: [] for nama in KELOMPOK}
    for k in kunci:
        F = z[k]
        if len(F) < MIN_PATCH:
            continue
        P = model.predict(F, batch_size=512, verbose=0)
        for nama, anggota in KELOMPOK.items():
            idx = [CLS.index(c) for c in anggota]
            # Peluang kelompok per petak = jumlah peluang anggotanya,
            # lalu ambil rata-rata 4 petak tertinggi (cara gerbang sekarang).
            gab = P[:, idx].sum(axis=1)
            urut = np.sort(gab)[::-1]
            per_wajah[nama].append(float(urut[:4].mean()))

    print(f'{len(per_wajah[list(KELOMPOK)[0]])} wajah geometri aplikasi')
    print(f'wajah bersih (tag Clear): {(tags == "Clear").sum()}\n')

    hasil = {}
    for nama in KELOMPOK:
        v = np.array(per_wajah[nama])
        print(f'--- {nama}')
        print(f'    median {np.median(v):.3f} | p90 {np.percentile(v, 90):.3f} '
              f'| maks {v.max():.3f}')
        baris = {}
        for amb in (0.10, 0.20, 0.30, 0.38):
            muncul = float((v >= amb).mean())
            baris[amb] = muncul
            print(f'    ambang {amb:.2f} -> muncul di {muncul * 100:.1f}% wajah')
        hasil[nama] = {'median': float(np.median(v)),
                       'p90': float(np.percentile(v, 90)),
                       'muncul_per_ambang': baris}
        print()

    print('Catatan: angka di atas belum memisahkan wajah bersih, karena cache ini')
    print('hanya menyimpan tag Acne/Scars/Clear dan bukan tag kelompok. Penilaian')
    print('akhirnya harus memakai ambang yang sama pada wajah bersih.')

    out = KELUAR / 'uji_kelompok_gabung.json'
    out.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
