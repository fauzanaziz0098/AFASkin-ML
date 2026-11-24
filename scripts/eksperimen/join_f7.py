"""Apply the corrected scar labels to the FULL 10-class training index.

The index names tiles by hash while tiles_relabel_f7 names them by source photo,
so join on (source_id, x, y, s) — the fields both carry. Then report how many
rows change and verify no class loses its training examples.
"""
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

idx = pd.read_csv(HN / 'ft_repaired_index.csv')
man = pd.read_csv(HN / 'finetune_manifest.csv', low_memory=False)
tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')

# manifest memberi posisi untuk tiap nama ber-hash
pos = man[man.source == 'tiles'][['path', 'x', 'y', 's', 'source_id', 'split']].copy()
pos['name'] = pos['path']
key = pos.set_index(['source_id', 'x', 'y', 's']).index
f7 = tl.set_index(['source_id', 'x', 'y', 's'])['label'].to_dict()

idx['key'] = list(zip(pos.set_index('name').loc[idx.name, 'source_id'],
                      pos.set_index('name').loc[idx.name, 'x'],
                      pos.set_index('name').loc[idx.name, 'y'],
                      pos.set_index('name').loc[idx.name, 's']))
idx['label2'] = [f7.get(k, l) for k, l in zip(idx.key, idx.label)]

changed = int((idx.label2 != idx.label).sum())
print(f'baris {len(idx)} | label diubah {changed} ({changed/len(idx)*100:.1f}%)')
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
