"""Apply corrected scar labels to the full 10-class index, joining on geometry.

The index hashes tile filenames; the manifest keeps (path, x, y, s). Both it and
tiles_relabel_f7 are built from the same manifest in the same order, so position
i in each refers to the same tile. Verify that assumption before trusting it.
"""
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

man = pd.read_csv(HN / 'finetune_manifest.csv', low_memory=False)
tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
tiles = man[man.source == 'tiles'].reset_index(drop=True)

# Verifikasi: baris i di tl harus petak yang sama dengan baris i di tiles
same = ((tiles.path == tl.name) & (tiles.x == tl.x) &
        (tiles.y == tl.y) & (tiles.s == tl.s))
print('baris sejajar:', int(same.sum()), 'dari', len(tl))
assert same.all(), 'urutan tidak sejajar, jangan lanjut'

# nama hash dari indeks: cocokkan lewat ft_tiles2_index yang juga sejajar
i2 = pd.read_csv(HN / 'ft_tiles2_index.csv')
i2t = i2[i2.source == 'tiles'].reset_index(drop=True)
print('ft_tiles2 tiles:', len(i2t), '| manifest tiles:', len(tiles))
assert len(i2t) == len(tiles)
hash_of = dict(zip(range(len(tiles)), i2t.name))

idx = pd.read_csv(HN / 'ft_repaired_index.csv')
fix = {hash_of[i]: tl.label.iloc[i] for i in range(len(tl))}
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
