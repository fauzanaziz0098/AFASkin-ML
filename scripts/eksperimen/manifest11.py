"""Build the 11-class manifest: same rows as the deployed run, but tiles that the
annotators marked `spot` become their own Bekas class instead of Clear/Scars.

Crops keep their native labels (acne9/pimples/kaggle have no spot class at all, so
nothing is silently moved there). Only tiles from acnenew are relabelled, joined
on (path, x, y, s) which is exact.
"""
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
OUT = AUD / 'probe11'

CLS11 = ["Acne", "Bekas", "Birthmark", "Blackhead", "Cysts", "Milium",
         "Papular", "Purulent", "Scars", "Whitehead", "Clear"]

man = pd.read_csv(HN / 'finetune_manifest.csv', low_memory=False)
print('manifest:', man.shape)
print('label lama:', man.label.value_counts().to_dict())

tl = pd.read_csv(OUT / 'tiles11.csv')
tl['key'] = (tl.name.astype(str) + '|' + tl.x.astype(str) + '|' +
             tl.y.astype(str) + '|' + tl.s.astype(str))
man['key'] = (man.path.astype(str) + '|' + man.x.astype(str) + '|' +
              man.y.astype(str) + '|' + man.s.astype(str))

tiles_mask = man.source == 'tiles'
tile_map = dict(zip(tl.key, tl.label11))
man['label11'] = man.label
man.loc[tiles_mask, 'label11'] = man.loc[tiles_mask, 'key'].map(tile_map)

miss = int(man.loc[tiles_mask, 'label11'].isna().sum())
print(f'petak tanpa label baru: {miss}')
man = man[man.label11.notna()].copy()

print('\n=== sebaran per label (11 kelas)')
print(man.groupby(['split', 'label11']).size().unstack(fill_value=0)
      .reindex(columns=CLS11).fillna(0).astype(int).to_string())

print('\n=== berubah dari label lama (petak saja)')
ch = man[tiles_mask & (man.label11 != man.label)]
print(pd.crosstab(ch.label, ch.label11).to_string())
print(f'\ntotal petak berubah: {len(ch)}')

missing_cls = [c for c in CLS11
               if int((man[(man.split == 'train')].label11 == c).sum()) == 0]
print('kelas tanpa contoh latih:', missing_cls or 'tidak ada')

out = man[['path', 'x', 'y', 's', 'label11', 'region', 'source', 'split', 'source_id']]
out = out.rename(columns={'label11': 'label'})
out.to_csv(HN / 'finetune_manifest11.csv', index=False)
print('\ntersimpan finetune_manifest11.csv', len(out))
