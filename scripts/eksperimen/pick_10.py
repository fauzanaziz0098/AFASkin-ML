"""Pick 5 acne and 5 scar fixtures from the audited benchmark.

Only faces that actually carry the condition are chosen, so a "not detected"
result means the detector failed, not that the fixture was bad.

Scar faces are split by what the annotation boxes say:
  - bopeng (atretik/cekung): scar boxes that FAILED colour contrast but PASSED
    texture — relief without pigment.
  - bekas hitam (pigmen): scar boxes that PASSED colour contrast.
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
DST = Path('logs/eksperimen/uji_wajah_utuh')
DST.mkdir(exist_ok=True)

bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
cells = pd.read_csv(AUD / 'tile_labels.csv')
boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')

# sumber foto -> path asli
src_of = {}
for sid, g in cells.groupby('source_id'):
    src_of[sid] = g.name.iloc[0]

acne = bench[(bench.tag == 'acne_kuat') & (bench.split == 'valid')]
scar = bench[(bench.tag == 'scar_kuat') & (bench.split == 'valid')]
print(f'acne_kuat valid {len(acne)} | scar_kuat valid {len(scar)}')

# klasifikasi scar: bopeng (tekstur saja) vs hitam (kontras warna lolos)
def scar_kind(sid):
    sub = boxes[(boxes.source_id == sid) & (boxes.cls == 'scar')]
    if sub.empty:
        return None
    if sub.ok_6.any():
        return 'hitam'
    if (sub.texture >= 1.5).any():
        return 'bopeng'
    return None


picked = []
for i, sid in enumerate(acne.source_id[:5], 1):
    picked.append((f'acne_{i}', sid))
    print(f'  acne_{i}: {sid}')

seen = {'bopeng': 0, 'hitam': 0}
for sid in scar.source_id:
    k = scar_kind(sid)
    if k is None or seen[k] >= 3:
        continue
    seen[k] += 1
    picked.append((f'scar_{k}_{seen[k]}', sid))
    print(f'  scar_{k}_{seen[k]}: {sid}')
    if sum(seen.values()) >= 5:
        break

print('\nrencana fixture:', len(picked))
ok = 0
for name, sid in picked:
    src = Path(src_of.get(sid, ''))
    if not src.is_absolute():
        src = ROOT / src
    if not src.is_file():
        print(f'  LEWAT {name}: berkas tidak ada ({src.name})')
        continue
    dst = DST / f'{name}.jpg'
    shutil.copyfile(src, dst)
    ok += 1
    print(f'  {dst.name} <- {src.name} ({dst.stat().st_size // 1024} KB)')
print(f'\nsiap {ok} fixture di {DST}')
