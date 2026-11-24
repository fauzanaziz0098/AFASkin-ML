"""Cut a benchmark face so it touches the frame edge, the case that regressed.

The user reports faces cropped at the cheek are no longer detected. Build such a
fixture from a real benchmark face: crop hard on both cheeks so the face box must
touch the edge, and keep enough of it to stay recognisable.
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = Path('logs/eksperimen/uji_potong')
OUT.mkdir(exist_ok=True)

bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
cells = pd.read_csv(AUD / 'tile_labels.csv')
img_root = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'

picks = []
for tag in ('acne_kuat', 'scar_kuat', 'bersih'):
    sub = bench[(bench.tag == tag) & (bench.split == 'valid')].head(1)
    for sid in sub.source_id:
        g = cells[cells.source_id == sid]
        if g.empty:
            continue
        picks.append((tag, g.name.iloc[0]))

print('dipilih:', len(picks))
for tag, name in picks:
    src = Path(name)
    if not src.is_file():
        src = img_root / Path(name).name
    if not src.is_file():
        print('  lewat (tidak ada):', Path(name).name)
        continue
    im = Image.open(src).convert('RGB')
    w, h = im.size
    # Potong ketat: sisakan 62% lebar di tengah, penuh tingginya. Wajah akan
    # menyentuh tepi kiri dan kanan, persis keluhan pengguna.
    cw = int(w * 0.62)
    x0 = (w - cw) // 2
    crop = im.crop((x0, 0, x0 + cw, h))
    out = OUT / f'potong_{tag}.jpg'
    crop.save(out, quality=92)
    print(f'  {out.name}: {crop.size} dari {im.size}')
