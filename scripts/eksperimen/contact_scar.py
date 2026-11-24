"""Contact sheet of scar-box crops, so the fixtures can be judged visually.

Texture-only scar boxes are a weak proxy: the audit measured relief, not the
dermatological distinction between bopeng (atrophic) and flat dark marks. Rather
than trust the box statistics, crop each candidate around its box and look.
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = Path('logs/eksperimen/kontak')
OUT.mkdir(exist_ok=True)

boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')
cells = pd.read_csv(AUD / 'tile_labels.csv')
src_of = {sid: g.name.iloc[0] for sid, g in cells.groupby('source_id')}

scar = boxes[boxes.cls == 'scar'].copy()
scar['kind'] = ['hitam' if ok else ('bopeng' if t >= 1.5 else 'abu')
                for ok, t in zip(scar.ok_6, scar.texture)]

for kind in ('bopeng', 'hitam'):
    sub = scar[scar.kind == kind]
    sids = [s for s in sub.source_id.unique() if s in src_of][:12]
    tiles = []
    for sid in sids:
        src = Path(src_of[sid])
        if not src.is_absolute():
            src = ROOT / src
        if not src.is_file():
            continue
        b = sub[sub.source_id == sid].iloc[0]
        try:
            im = Image.open(src).convert('RGB')
        except Exception:
            continue
        W, H = im.size
        cx, cy = b.x * W, b.y * H
        half = max(b.w * W, b.h * H) * 3.0
        l = int(max(0, cx - half)); t2 = int(max(0, cy - half))
        r = int(min(W, cx + half)); bb = int(min(H, cy + half))
        if r - l < 20 or bb - t2 < 20:
            continue
        crop = im.crop((l, t2, r, bb)).resize((160, 160), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, 159, 12], fill=(0, 0, 0))
        d.text((3, 1), sid.split('/')[-1][:22], fill=(255, 255, 255))
        tiles.append(crop)
    if not tiles:
        print(f'{kind}: tidak ada kandidat')
        continue
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 160, rows * 160), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 160, (i // cols) * 160))
    p = OUT / f'{kind}.png'
    sheet.save(p)
    print(f'{kind}: {len(tiles)} kandidat -> {p}')
