"""Cari foto wajah berbekas yang lolos gerbang kualitas aplikasi.

Satu foto uji berbekas ditolak bukan karena wajahnya buruk, melainkan karena
penyaring kulit aplikasi membuang 40% petaknya: foto itu bercahaya hangat dan
pipinya memerah, sehingga `skin_stats` menilainya bukan kulit dan hanya 1 petak
tersisa (gerbang menuntut minimal 3).

Agar pertanyaan "apakah wajah berbekas saja dikenali" bisa dijawab, perlu foto
berbekas lain yang lolos gerbang. Skrip ini menyaring kandidat lebih dulu dengan
aturan yang sama seperti di HP, lalu menyimpan yang paling layak.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
ROI, SCAN = CFG['roi'], CFG['scan']
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
LM = ROOT / 'data/processed/acnenew_landmarks.json'
OUT = ROOT / 'logs/eksperimen/uji_skenario'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
BEKAS = {'spot', 'scar'}
JERAWAT = {'acne', 'pimple'}


def baca(path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) >= 5:
            out.append((NAMA[int(p[0])], float(p[3]), float(p[4])))
    return out


def main():
    lm = json.loads(LM.read_text(encoding='utf8'))
    peta = {}
    for k, v in lm.items():
        try:
            a = np.asarray(v, dtype='float64')
        except (TypeError, ValueError):
            continue
        a = a.reshape(-1, 2) if a.ndim == 1 else a
        if a.ndim == 2 and a.shape[1] == 2 and a.shape[0] >= 100:
            peta[Path(k).name.split('.rf.')[0]] = a

    kandidat = []
    for f in sorted(IMG.glob('*.jpg')):
        stem = f.name.split('.rf.')[0]
        if stem not in peta:
            continue
        boxes = baca(LAB / f'{f.stem}.txt')
        if not boxes:
            continue
        ada = {b[0] for b in boxes}
        n_bekas = sum(1 for b in boxes if b[0] in BEKAS)
        if n_bekas < 3 or ({'acne', 'pimple'} & ada) or (ada - BEKAS - {'mole1', 'mole2'}):
            continue
        kandidat.append((n_bekas, f, peta[stem]))
        if len(kandidat) >= 40:
            break

    print('kandidat berbekas:', len(kandidat))
    pilihan = []
    for n_bekas, f, pts in kandidat:
        arr = np.asarray(Image.open(f).convert('RGB'))
        try:
            boxes, _ = SP.app_tiles(arr, pts, CFG)
        except Exception:
            continue
        if len(boxes) >= int(ROI.get('min_valid_roi', 3)) + 20:
            pilihan.append((len(boxes), n_bekas, f))
            print(f'  lolos: {len(boxes):3d} petak, {n_bekas} kotak bekas | {f.name[:40]}')
        if len(pilihan) >= 4:
            break

    if not pilihan:
        print('tidak ada yang lolos')
        return
    pilihan.sort(reverse=True)
    for i, (n_petak, n_bekas, f) in enumerate(pilihan[:2]):
        dst = OUT / f'hanya_bekas_{i + 1}.jpg'
        shutil.copy(f, dst)
        print(f'disimpan: {dst.name} ({n_petak} petak, {n_bekas} kotak bekas)')


if __name__ == '__main__':
    main()
