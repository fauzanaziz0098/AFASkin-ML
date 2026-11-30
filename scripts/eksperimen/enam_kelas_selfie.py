"""Enam kelas lain di wajah selfie: apakah muncul, sering, dan salah?

Uji sebelumnya memakai petak close-up, dan di sana model sangat yakin untuk
keenam kelas ini (median bukti 0,41-0,96). Tapi petak close-up bukan domain
aplikasi: di selfie lesi hanya beberapa piksel, dan dataset selfie kita tidak
punya anotasi untuk keenam kelas ini sama sekali.

Skrip ini mengukur pada 241 wajah geometri aplikasi:
  - berapa persen wajah memunculkan tiap kelas pada ambang yang sekarang (0,38)
  - bagaimana sebaran buktinya dibandingkan Acne dan Scars yang sudah disetel

Yang dicari: kelas yang muncul di hampir semua wajah (berarti positif palsu
massal) atau yang tidak pernah muncul (berarti tidak berfungsi). Keduanya
"belum sesuai", tetapi obatnya berbeda.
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
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
TOP_K = int(SCAN.get('gate_top_k', 4))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
BAWAAN = float(SCAN.get('gate_top_conf', 0.38))
PER_KELAS = SCAN.get('gate_top_conf_by_class', {})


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
    m = bangun()

    # bukti[wajah][kelas] = rata-rata top-4 peluang kelas itu
    bukti = {c: [] for c in CLS}
    per_tag = {c: {t: [] for t in ('Acne', 'Scars', 'Clear')} for c in CLS}
    for k, tag in zip(kunci, tags):
        F = z[k]
        if len(F) < MIN_PATCH:
            continue
        P = m.predict(F, batch_size=512, verbose=0)
        for i, c in enumerate(CLS):
            v = float(np.sort(P[:, i])[::-1][:TOP_K].mean())
            bukti[c].append(v)
            if tag in per_tag[c]:
                per_tag[c][tag].append(v)

    print(f'{len(bukti["Acne"])} wajah geometri aplikasi\n')
    print(f'{"kelas":<12}{"ambang":>8}{"muncul":>9}{"median":>8}{"p90":>7}'
          f'{"Acne":>8}{"Scars":>8}{"Clear":>8}')
    ringkas = {}
    for c in CLS:
        v = np.array(bukti[c])
        if not len(v):
            continue
        a = PER_KELAS.get(c, BAWAAN)
        muncul = float((v >= a).mean())
        med = {t: (float(np.median(per_tag[c][t])) if per_tag[c][t] else float('nan'))
               for t in ('Acne', 'Scars', 'Clear')}
        print(f'{c:<12}{a:>8.2f}{muncul*100:>8.1f}%{np.median(v):>8.3f}'
              f'{np.percentile(v, 90):>7.3f}'
              f'{med["Acne"]:>8.3f}{med["Scars"]:>8.3f}{med["Clear"]:>8.3f}')
        ringkas[c] = {'ambang': a, 'muncul': muncul, 'median': float(np.median(v)),
                      'p90': float(np.percentile(v, 90)),
                      'median_per_tag': med}

    print('\npenilaian:')
    for c in CLS:
        r = ringkas.get(c)
        if not r:
            continue
        if c in ('Acne', 'Scars', 'Birthmark', 'Clear'):
            continue
        if r['muncul'] > 0.80:
            print(f'  {c:<12} muncul di {r["muncul"]*100:.0f}% wajah -> positif palsu massal')
        elif r['muncul'] < 0.02:
            print(f'  {c:<12} muncul di {r["muncul"]*100:.0f}% wajah -> praktis tidak berfungsi')
        else:
            print(f'  {c:<12} muncul di {r["muncul"]*100:.0f}% wajah')

    (KELUAR / 'enam_kelas_selfie.json').write_text(
        json.dumps(ringkas, indent=2), encoding='utf8')
    print('\ntersimpan:', KELUAR / 'enam_kelas_selfie.json')


if __name__ == '__main__':
    main()
