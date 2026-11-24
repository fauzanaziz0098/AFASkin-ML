"""Find genuine bopeng faces: scar boxes that are texture-only (no colour contrast).

The scar_kuat tag has only 12 valid faces and none of them are texture-only, so
search the whole benchmark (valid + test) for photos carrying scar boxes that
FAILED colour contrast but PASSED texture — relief without pigment, which is what
bopeng looks like.
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
DST = Path('logs/eksperimen/uji_wajah_utuh')

cells = pd.read_csv(AUD / 'tile_labels.csv')
boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag = dict(zip(bench.source_id, bench.tag))

src_of = {sid: g.name.iloc[0] for sid, g in cells.groupby('source_id')}

scar = boxes[boxes.cls == 'scar']
print('kotak scar total:', len(scar))
print('  lolos kontras (hitam):', int(scar.ok_6.sum()))
print('  gagal kontras tapi tekstur>=1.5 (bopeng):',
      int(((~scar.ok_6) & (scar.texture >= 1.5)).sum()))

bopeng_ids = scar[(~scar.ok_6) & (scar.texture >= 1.5)].source_id.unique()
print('\nfoto dengan kotak bopeng:', len(bopeng_ids))
for sid in bopeng_ids[:12]:
    print(f'  {sid} | tag={tag.get(sid)} | punya petak={sid in src_of}')

# pilih 5 yang punya petak pada dataset petak (supaya pipeline bisa jalan)
picked = [s for s in bopeng_ids if s in src_of][:5]
print('\ndipilih untuk fixture:', len(picked))
for i, sid in enumerate(picked, 1):
    src = Path(src_of[sid])
    if not src.is_absolute():
        src = ROOT / src
    if not src.is_file():
        print(f'  LEWAT: {src.name} tidak ada')
        continue
    dst = DST / f'scar_bopeng_{i}.jpg'
    shutil.copyfile(src, dst)
    print(f'  {dst.name} <- {src.name} ({dst.stat().st_size // 1024} KB) tag={tag.get(sid)}')
