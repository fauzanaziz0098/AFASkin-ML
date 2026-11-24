"""Assemble the 10 test fixtures: 5 acne faces and 5 scar faces.

Acne: acne_kuat faces that are usable frontal photos.
Scar: scar_kuat faces that are usable frontal photos, mixing what the full-size
inspection called pitted and what it called flat dark marks.

Note recorded honestly: at this dataset's resolution the bopeng vs dark-mark
distinction cannot be verified per face, so the scar group is reported as
"annotated as scarred" with the visual impression noted, not as a clean label.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
DST = Path('logs/eksperimen/uji_wajah_utuh')

cells = pd.read_csv(AUD / 'tile_labels.csv')
src_of = {sid: g.name.iloc[0] for sid, g in cells.groupby('source_id')}

# 5 jerawat: wajah acne_kuat yang frontal dan jelas
ACNE = [
    'acnenew/00578_png_jpg',
    'acnenew/00763_png_jpg',
    'acnenew/01156_png_jpg',
    'acnenew/05778_png_jpg',
    'acnenew/07174_png_jpg',
]

# 5 berbekas: campuran yang terlihat bopeng dan yang terlihat bekas hitam
# (diperiksa pada ukuran penuh; anotasi dataset tidak memisahkan keduanya dengan andal)
SCAR = [
    ('acnenew/20800_png_jpg', 'bekas'),
    ('acnenew/47398_png_jpg', 'bekas'),
    ('acnenew/29949_png_jpg', 'bekas'),
    ('acnenew/15935_png_jpg', 'bekas'),
    ('acnenew/0103e07d-88b5-4b78-bc50-4ec7b7e40207_png', 'bekas'),
]

plan = [(f'jerawat_{i}', sid) for i, sid in enumerate(ACNE, 1)]
plan += [(f'bekas_{i}', sid) for i, (sid, _) in enumerate(SCAR, 1)]

missing, done = [], []
for name, sid in plan:
    src = Path(src_of.get(sid, ''))
    if not src.is_absolute():
        src = ROOT / src
    if not src.is_file():
        missing.append((name, sid))
        continue
    dst = DST / f'{name}.jpg'
    shutil.copyfile(src, dst)
    done.append((name, dst.name, dst.stat().st_size // 1024))

print(f'siap {len(done)} fixture:')
for name, fn, kb in done:
    print(f'  {name:12} -> {fn} ({kb} KB)')
if missing:
    print('hilang:')
    for name, sid in missing:
        print(f'  {name}: {sid}')
    sys.exit(1)
