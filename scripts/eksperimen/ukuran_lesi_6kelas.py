"""Ukur berapa piksel lesi 6 kelas di dalam petak aplikasi.

Pertanyaan yang dijawab: bisakah Blackhead, Cysts, Milium, Papular, Purulent,
dan Whitehead terlihat oleh model pada petak yang dipakai aplikasi?

Aplikasi memotong petak selebar 15% lebar wajah (`scan.tile_rel`), lalu
memperbesarnya ke 224x224. Jadi sebuah lesi yang menempati X% lebar wajah akan
menempati X/0,15 x 224 piksel di dalam petak itu.

Lesi selebar 1-2 piksel tidak mungkin dikenali model mana pun, sekalipun
latihannya sempurna. Angka itulah yang menentukan apakah menambah dataset masih
berguna, atau masalahnya sudah bukan data.

Ukuran wajah didapat dari landmarker yang sama dengan aplikasi, bukan asumsi.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
TILE_REL = CFG['scan']['tile_rel']
BASE = ROOT / 'Dataset/lesi_langka/akne6'
NAMA = ['blackhead', 'cyst', 'nodule', 'papule', 'pustule', 'whitehead']
MAKS_FOTO = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def lebar_wajah(det, arr):
    """Lebar wajah dalam piksel, dari landmark yang sama dengan aplikasi."""
    try:
        n, pts = det(arr)
    except Exception:
        return None
    if n < 1 or pts is None:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if not xs:
        return None
    # Landmark wajah mencakup tepi pipi; lebarnya cukup untuk acuan tile_rel.
    return max(xs) - min(xs), max(ys) - min(ys)


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    lab, img = BASE / 'train' / 'labels', BASE / 'train' / 'images'
    berkas = sorted(lab.glob('*.txt'))

    kumpulan = {n: [] for n in NAMA}
    dipakai = 0
    for f in berkas:
        if dipakai >= MAKS_FOTO:
            break
        p_img = None
        for ext in ('.jpg', '.png', '.jpeg'):
            c = img / (f.stem + ext)
            if c.exists():
                p_img = c
                break
        if p_img is None:
            continue
        try:
            im = Image.open(p_img).convert('RGB')
            arr = np.asarray(im)
        except Exception:
            continue
        ukuran = lebar_wajah(det, arr)
        if ukuran is None:
            continue
        lebar = ukuran[0]
        if lebar < 40:
            continue
        dipakai += 1
        h, w = arr.shape[:2]
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            i = int(p[0])
            if i >= len(NAMA):
                continue
            sisi = max(float(p[3]) * w, float(p[4]) * h)
            kumpulan[NAMA[i]].append(sisi / lebar)

    if not dipakai:
        print('tidak ada foto berwajah terpakai')
        return

    print(f'{dipakai} foto berwajah dari akne6')
    print(f'petak aplikasi = {TILE_REL:.0%} lebar wajah, diperbesar ke 224x224\n')
    print(f'{"kelas":<12}{"box":>6}{"lesi/wajah":>12}{"lesi di petak 224":>19}  {"terbaca?":>10}')
    hasil = {}
    for n in NAMA:
        v = np.array(kumpulan[n])
        if v.size == 0:
            continue
        med = float(np.median(v))
        piksel = med / TILE_REL * 224
        # Ambang kasar: di bawah ~8 px, bentuk dan warna lesi tidak lagi utuh.
        terbaca = 'ya' if piksel >= 16 else ('tipis' if piksel >= 8 else 'TIDAK')
        hasil[n] = {'n': int(v.size), 'lesi_per_wajah': med, 'piksel_di_petak': piksel}
        print(f'{n:<12}{v.size:>6}{med:>12.4f}{piksel:>19.1f}  {terbaca:>10}')

    out = ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom/ukuran_lesi_6kelas.json'
    out.write_text(json.dumps({'foto': dipakai, 'tile_rel': TILE_REL, 'hasil': hasil},
                              indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
