"""Laju wajah per sumber di "Acne Dataset 6 Classes".

Dua pengukuran bertentangan: deteksi landmark memberi 90% wajah, sedangkan
pemeriksaan mata menunjukkan sebagian besar close-up. Kemungkinan besar dataset
ini gabungan beberapa sumber, sebagian wajah utuh dan sebagian close-up, dan
sampel 40 berkas pertama kebetulan didominasi satu sumber.

Nama berkas memuat asalnya (`cubeil__train__...`, `skin_problems__train__...`),
jadi laju wajah diukur per sumber. Yang penting: apakah ada cukup foto wajah
utuh untuk melatih petak selfie, dan berapa banyak kotak berlabel di dalamnya.
"""
import collections
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import selfie_patches as SP  # noqa: E402

D = ROOT / 'Dataset/lesi_langka/akne6'
NAMES = ['blackhead', 'cyst', 'nodule', 'papule', 'pustule', 'whitehead']
PER_SUMBER = 40


def sumber(nama: str) -> str:
    """Ambil awalan sumber dari nama berkas Roboflow."""
    return nama.split('__')[0]


def main():
    imgs = sorted((D / 'train/images').glob('*.jpg'))
    print(f'{len(imgs)} gambar latih')

    per = collections.defaultdict(list)
    for f in imgs:
        per[sumber(f.name)].append(f)

    # kotak per sumber, dari berkas label
    kotak = collections.defaultdict(collections.Counter)
    lab_dir = D / 'train/labels'
    for f in imgs:
        lf = lab_dir / (f.stem + '.txt')
        if not lf.exists():
            continue
        try:
            t = lf.read_text(encoding='utf8', errors='replace')
        except Exception:
            continue
        for line in t.splitlines():
            p = line.split()
            if len(p) >= 5:
                kotak[sumber(f.name)][NAMES[int(p[0])]] += 1

    det = SP.Landmarker(ROOT / 'outputs/models')
    random.seed(7)
    hasil = {}
    print(f'\n{"sumber":<22}{"gambar":>8}{"diuji":>7}{"wajah":>8}{"laju":>7}'
          f'{"kotak":>9}  kelas')
    for s, daftar in sorted(per.items(), key=lambda kv: -len(kv[1])):
        sampel = random.sample(daftar, min(PER_SUMBER, len(daftar)))
        wajah = 0
        for f in sampel:
            try:
                im = Image.open(f).convert('RGB')
                n, _ = det(np.asarray(im))
                if n > 0:
                    wajah += 1
            except Exception:
                pass
        laju = wajah / max(len(sampel), 1)
        tot = sum(kotak[s].values())
        kls = ','.join(k[:4] for k, v in kotak[s].most_common() if v > 0)
        print(f'{s:<22}{len(daftar):>8}{len(sampel):>7}{wajah:>8}'
              f'{laju*100:>6.0f}%{tot:>9}  {kls[:46]}')
        hasil[s] = {'gambar': len(daftar), 'laju_wajah': laju,
                    'kotak': tot, 'kelas': dict(kotak[s])}

    # kesimpulan: sumber mana yang layak
    layak = {s: v for s, v in hasil.items() if v['laju_wajah'] >= 0.6}
    print('\nsumber dengan laju wajah >= 60% (layak untuk petak selfie):')
    if not layak:
        print('  tidak ada')
    else:
        for s, v in sorted(layak.items(), key=lambda kv: -kv[1]['kotak']):
            print(f'  {s:<22}{v["gambar"]:>7} gambar, {v["kotak"]:>7} kotak, '
                  f'laju {v["laju_wajah"]*100:.0f}%')

    semua_kelas = collections.Counter()
    for s in layak:
        semua_kelas.update(hasil[s]['kelas'])
    print('\nkelas yang tercakup dari sumber layak:')
    for k in NAMES:
        print(f'  {k:<12}{semua_kelas.get(k, 0):>8} kotak')

    (ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom/akne6_per_sumber.json'
     ).write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan: outputs/condition_v31/hardneg/retrain_appgeom/akne6_per_sumber.json')


if __name__ == '__main__':
    main()
