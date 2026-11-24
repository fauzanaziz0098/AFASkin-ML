"""Apply corrected scar labels by recomputing the tile hash.

Tile filenames are sha1(path|x|y|s)[:16].jpg, so the mapping from the relabelled
geometry table to the index does not need any join — compute the same hash.
"""
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]


def tile_name(path, x, y, s):
    return hashlib.sha1(f'{path}|{x}|{y}|{s}'.encode()).hexdigest()[:16] + '.jpg'


tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
tl['name_hash'] = [tile_name(p, x, y, s)
                   for p, x, y, s in zip(tl.name, tl.x, tl.y, tl.s)]

i2 = pd.read_csv(HN / 'ft_tiles2_index.csv')
# verifikasi fungsi hash benar terhadap berkas yang memang ada
known = set(i2.name)
hit = tl.name_hash.isin(known).sum()
print(f'hash cocok dengan indeks: {hit} dari {len(tl)}')
assert hit > len(tl) * 0.95, 'fungsi hash tidak cocok'

fix = dict(zip(tl.name_hash, tl.label))
idx = pd.read_csv(HN / 'ft_repaired_index.csv')
idx['label2'] = [fix.get(n, l) for n, l in zip(idx.name, idx.label)]

changed = int((idx.label2 != idx.label).sum())
print(f'\nbaris {len(idx)} | label diubah {changed} ({changed/len(idx)*100:.1f}%)')
print(pd.crosstab(idx.label, idx.label2).to_string())

tab = pd.crosstab(idx.label2, idx.split).reindex(CLS).fillna(0).astype(int)
print('\nsebaran baru:')
print(tab.to_string())
missing = [c for c in CLS if int(tab.loc[c, 'train']) == 0]
print('\nkelas tanpa train:', missing or 'tidak ada')

out = idx[['name', 'label2', 'split', 'source', 'source_id', 'is_face']].rename(
    columns={'label2': 'label'})
out.to_csv(HN / 'ft_f7_index.csv', index=False)
print('\ntersimpan ft_f7_index.csv', len(out))
