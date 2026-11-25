"""Ulangi pengukuran ambigu jerawat vs bekas dengan urutan kelas yang BENAR.

Pengukuran sebelumnya memakai asumsi urutan kelas acnenew yang keliru:
`['acne','pimple','scar','spot','mole1','mole2']`. Urutan sebenarnya menurut
data.yaml adalah `['acne','mole1','mole2','pimple','scar','spot']`.

Akibatnya:
  indeks 3 (pimple) dibaca sebagai spot
  indeks 4 (scar)   dibaca sebagai mole1
  indeks 5 (spot)   dibaca sebagai mole2

Kelompok "wajah bersih" pada pengukuran itu didefinisikan sebagai "hanya punya
kotak spot/mole". Dengan urutan salah, kelompok itu sebenarnya berisi wajah
dengan **spot + pimple**, yaitu wajah berjerawat. Itu sebabnya hasilnya terlihat
seolah model tidak bisa membedakan jerawat dari bekas hitam.

Skrip ini mengulang pengukuran dengan urutan yang benar, supaya kesimpulan yang
dipakai benar-benar berdasar.
"""
import gc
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
SI = CLS.index('Scars')

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
LM = ROOT / 'data/processed/acnenew_landmarks.json'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'

# URUTAN SEBENARNYA dari data.yaml
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
N_PER = 22


def load_landmarks():
    d = json.loads(LM.read_text(encoding='utf8'))
    out = {}
    for k, v in d.items():
        try:
            a = np.asarray(v, dtype='float64')
        except (TypeError, ValueError):
            continue
        if a.ndim == 2 and a.shape[1] == 2 and a.shape[0] >= 100:
            out[Path(k).name.split('.rf.')[0]] = a
    return out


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


def kelas(path):
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding='utf8').splitlines():
        p = line.split()
        if p:
            out.add(NAMA[int(p[0])])
    return out


def main():
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    lm = load_landmarks()

    # tiga kelompok yang sekarang benar-benar berbeda
    kel = {'jerawat': [], 'bekas': [], 'bersih': []}
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem not in lm:
            continue
        cs = kelas(LAB / f'{f.stem}.txt')
        if not cs:
            continue
        # jerawat aktif: acne atau pimple
        if {'acne', 'pimple'} & cs:
            gol = 'jerawat'
        # bekas: spot atau scar TANPA jerawat aktif
        elif {'spot', 'scar'} & cs:
            gol = 'bekas'
        # bersih: hanya tahi lalat, tanpa lesi apa pun
        elif cs <= {'mole1', 'mole2'}:
            gol = 'bersih'
        else:
            continue
        if len(kel[gol]) >= N_PER:
            continue

        im = Image.open(f).convert('RGB')
        boxes, _ = selfie_patches.app_tiles(np.asarray(im), lm[stem], CFG)
        patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                              dtype='float32') for (x, y, s, _r) in boxes]
        im.close()
        if not patches:
            continue
        p = run(it, patches)
        del patches
        # Gambar dan tumpukan petak dilepas tiap iterasi; sebelumnya proses mati
        # tanpa keluaran karena kehabisan memori setelah puluhan gambar.
        gc.collect()
        print(f'  {gol} {len(kel[gol])}/{N_PER} {f.name[:20]}', flush=True)
        ca, cs_ = p[:, AI], p[:, SI]
        kel[gol].append({
            'acne_top4': float(np.sort(ca)[::-1][:4].mean()),
            'acne_mean': float(ca.mean()),
            'scars_top4': float(np.sort(cs_)[::-1][:4].mean()),
        })

    print('kelompok (urutan kelas sudah benar):')
    for k, v in kel.items():
        print(f'  {k:<8} {len(v)} wajah')
    if not all(kel.values()):
        print('data tidak cukup')
        return

    print()
    for k, v in kel.items():
        a = np.array([x['acne_top4'] for x in v])
        s = np.array([x['scars_top4'] for x in v])
        am = np.array([x['acne_mean'] for x in v])
        print(f'{k:<8} Acne top4 median {np.median(a):.3f} mean {np.median(am):.3f} | '
              f'Scars top4 median {np.median(s):.3f}')

    print('\naturan top4>=0,34 saja (yang dipakai aplikasi):')
    for k, v in kel.items():
        a = np.array([x['acne_top4'] for x in v])
        print(f'  {k:<8} tampil jerawat {float((a >= 0.34).mean())*100:5.1f}%')

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/ambigu_urutan_benar.json'
    out.write_text(json.dumps({k: v for k, v in kel.items()}, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
