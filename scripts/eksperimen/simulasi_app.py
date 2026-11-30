"""Simulasi perilaku aplikasi per wajah: model lama vs model baru.

Yang dibandingkan bukan akurasi petak, melainkan keluaran yang dilihat pengguna:
untuk tiap wajah, kondisi apa yang tampil setelah gate diterapkan. Itu yang
menentukan apakah jerawat muncul di layar dan apakah wajah bersih tetap kosong.

Aturan gate disalin dari assets/ml/ml_config.json:
  - peluang kelas minimum min_condition_p
  - peluang tertinggi gate_top_conf (khusus Scars lebih rendah)
  - kondisi hanya tampil kalau jumlah petaknya cukup (gate_min_share)

Wajah dikelompokkan lewat source_id. Wajah dianggap "wajah jerawat" kalau
punya petak berlabel Acne, "wajah bersih" kalau seluruh petaknya Clear.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'
FT = ROOT / 'outputs/condition_v31/hardneg/ft_domain'
CFG = ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json'

CLS10 = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
         'Scars', 'Whitehead', 'Clear']
MAP10 = {'Acne': 'Acne', 'Bekas': 'Scars', 'Birthmark': 'Birthmark',
         'Scars': 'Scars', 'Clear': 'Clear'}

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

sys_path = str(ROOT / 'src')
import sys  # noqa: E402
sys.path.insert(0, sys_path)
from train_condition_v3 import CaffePreprocess  # noqa: E402


class L2Norm(keras.layers.Layer):
    def call(self, inputs):
        return inputs / (tf.norm(inputs, axis=-1, keepdims=True) + 1e-6)


def gates(cfg):
    sc = cfg['scan']
    return {
        'min_p': float(sc.get('min_condition_p', 0.12)),
        'top': float(sc.get('gate_top_conf', 0.38)),
        'top_by_class': sc.get('gate_top_conf_by_class', {}) or {},
        'min_share': float(sc.get('gate_min_share', 0.10)),
    }


def faces(tl, y10, probs, g):
    """Kumpulkan hasil per wajah memakai aturan gate yang sama dengan aplikasi."""
    out = defaultdict(list)
    for i, sid in enumerate(tl['source_id'].to_numpy()):
        out[sid].append(i)

    hasil = {}
    for sid, idxs in out.items():
        idxs = np.asarray(idxs)
        P = probs[idxs]
        best = P.argmax(1)
        tampil = []
        for ci, cname in enumerate(CLS10):
            if cname == 'Clear':
                continue
            top_thr = g['top_by_class'].get(cname, g['top'])
            hit = (best == ci) & (P[:, ci] >= g['min_p']) & (P[:, ci] >= top_thr)
            share = hit.sum() / len(idxs)
            if hit.sum() >= 1 and share >= g['min_share']:
                tampil.append((cname, int(hit.sum()), float(P[hit, ci].max())))
        hasil[sid] = {'tampil': tampil, 'n_tile': len(idxs),
                      'labels': set(CLS10[k] for k in np.unique(y10[idxs]))}
    return hasil


def ringkas(nama, hasil):
    wajah_acne = [s for s, v in hasil.items() if 'Acne' in v['labels']]
    wajah_bersih = [s for s, v in hasil.items() if v['labels'] == {'Clear'}]
    wajah_scar = [s for s, v in hasil.items() if 'Scars' in v['labels']]

    def persen(ids, c):
        if not ids:
            return float('nan'), 0
        n = sum(1 for s in ids if any(t[0] == c for t in hasil[s]['tampil']))
        return n / len(ids), n

    print(f'\n=== {nama}')
    print(f'  wajah jerawat {len(wajah_acne)}, wajah bersih {len(wajah_bersih)}, '
          f'wajah bopeng/bekas {len(wajah_scar)}')
    r = {}
    for c in ('Acne', 'Scars', 'Birthmark'):
        p_a, n_a = persen(wajah_acne, c)
        p_s, n_s = persen(wajah_scar, c)
        p_c, n_c = persen(wajah_bersih, c)
        print(f'  {c:<10} muncul di {p_a*100:5.1f}% wajah jerawat ({n_a}/{len(wajah_acne)}) | '
              f'{p_s*100:5.1f}% wajah bekas ({n_s}/{len(wajah_scar)}) | '
              f'{p_c*100:5.1f}% wajah bersih ({n_c}/{len(wajah_bersih)})')
        r[c] = {'pada_jerawat': p_a, 'pada_bekas': p_s, 'pada_bersih': p_c,
                'n_jerawat': len(wajah_acne), 'n_bekas': len(wajah_scar),
                'n_bersih': len(wajah_bersih)}
    kosong = sum(1 for s in wajah_acne if not hasil[s]['tampil'])
    print(f'  wajah jerawat tanpa kondisi tampil: {kosong}/{len(wajah_acne)}')
    r['jerawat_tanpa_tampil'] = kosong
    return r


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    F = np.load(AUD / 'gap_tiles.npz')['F']
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    y10 = np.array([CLS10.index(MAP10[v]) for v in tl['label11']])
    cfg = json.loads(CFG.read_text(encoding='utf8'))
    g = gates(cfg)
    print('gate dipakai:', g)

    # diuji hanya pada split test agar tidak menilai data latih
    sp = tl['split'].to_numpy()
    te = sp == 'test'

    P_old = np.load(AUD / 'head_f7' / 'probs.npy')

    # model baru: head pada fitur cache
    model = keras.models.load_model(str(FT / 'condition_resnet50_domain.keras'),
                                    compile=False,
                                    custom_objects={'CaffePreprocess': CaffePreprocess,
                                                    'L2Norm': L2Norm,
                                                    'afaskin>L2Norm': L2Norm})
    inp = keras.Input((2048,))
    h = model.get_layer('domain_dense')(inp)
    o = model.get_layer('domain_out')(h)
    head = keras.Model(inp, o)
    P_new_full = np.zeros((len(tl), 10), dtype='float32')
    P_new_full[te] = head.predict(F[te], batch_size=512, verbose=0)

    tl_te = tl.loc[te].reset_index(drop=True)
    r_old = ringkas('model terdeploy', faces(tl_te, y10[te], P_old[te], g))
    r_new = ringkas('model head domain', faces(tl_te, y10[te], P_new_full[te], g))

    out = AUD / 'simulasi_aplikasi.json'
    out.write_text(json.dumps({'gate': g, 'terdeploy': r_old, 'head_domain': r_new},
                              indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
