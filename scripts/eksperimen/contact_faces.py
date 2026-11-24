"""Contact sheet of FULL faces for scar candidates.

The per-box crops are too small to tell bopeng from pore or JPEG noise, and the
audit's texture statistic proved unreliable (only 3 of 12 candidates showed
plausible pitting). Judge the whole face instead: bopeng and dark marks are
visible at face scale, crops are not decisive.
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = Path('logs/eksperimen/kontak')

boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')
cells = pd.read_csv(AUD / 'tile_labels.csv')
src_of = {sid: g.name.iloc[0] for sid, g in cells.groupby('source_id')}

scar = boxes[boxes.cls == 'scar'].copy()
scar['kind'] = ['hitam' if ok else ('bopeng' if t >= 1.5 else 'abu')
                for ok, t in zip(scar.ok_6, scar.texture)]

for kind in ('bopeng', 'hitam'):
    sids = [s for s in scar[scar.kind == kind].source_id.unique() if s in src_of][:16]
    tiles = []
    for sid in sids:
        src = Path(src_of[sid])
        if not src.is_absolute():
            src = ROOT / src
        if not src.is_file():
            continue
        try:
            im = Image.open(src).convert('RGB')
        except Exception:
            continue
        # kotak wajah kasar: seluruh foto, dipotong tengah supaya wajah besar
        W, H = im.size
        side = min(W, H)
        l = (W - side) // 2
        t2 = max(0, (H - side) // 2)
        crop = im.crop((l, t2, l + side, t2 + side)).resize((220, 220), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, 219, 14], fill=(0, 0, 0))
        d.text((3, 2), f'{len(tiles)+1}. {sid.split("/")[-1][:24]}', fill=(255, 255, 255))
        tiles.append(crop)
    if not tiles:
        continue
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 220, rows * 220), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 220, (i // cols) * 220))
    p = OUT / f'wajah_{kind}.png'
    sheet.save(p)
    print(f'{kind}: {len(tiles)} wajah -> {p}')
