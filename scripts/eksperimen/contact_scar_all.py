"""Contact sheet of every scar_kuat benchmark face (valid + test).

The audit tag is the only face-level scar evidence that was not derived from the
box statistics, so build the sheet from it instead of from texture counts.
"""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = Path('logs/eksperimen/kontak')

bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
cells = pd.read_csv(AUD / 'tile_labels.csv')
src_of = {sid: g.name.iloc[0] for sid, g in cells.groupby('source_id')}

scar = bench[bench.tag == 'scar_kuat']
print('scar_kuat total:', len(scar), scar.split.value_counts().to_dict())

tiles, meta = [], []
for sid in scar.source_id:
    if sid not in src_of:
        continue
    src = Path(src_of[sid])
    if not src.is_absolute():
        src = ROOT / src
    if not src.is_file():
        continue
    try:
        im = Image.open(src).convert('RGB')
    except Exception:
        continue
    W, H = im.size
    side = min(W, H)
    l = (W - side) // 2
    t2 = max(0, (H - side) // 2)
    crop = im.crop((l, t2, l + side, t2 + side)).resize((240, 240), Image.LANCZOS)
    d = ImageDraw.Draw(crop)
    d.rectangle([0, 0, 239, 16], fill=(0, 0, 0))
    d.text((3, 2), f'{len(tiles)+1}', fill=(255, 255, 255))
    tiles.append(crop)
    meta.append(sid)

cols = 5
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new('RGB', (cols * 240, rows * 240), (255, 255, 255))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * 240, (i // cols) * 240))
p = OUT / 'wajah_scar_semua.png'
sheet.save(p)
print(f'{len(tiles)} wajah -> {p}')
for i, sid in enumerate(meta, 1):
    print(f'  {i:2d}. {sid}')
