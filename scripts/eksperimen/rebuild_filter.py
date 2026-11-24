"""Rebuild the tile index keeping pitted/atrophic scars, and retrain the head.

Root cause found: the audit filter `ok_6` (colour contrast >= 6) discards 697 of
1.004 scar boxes — 69%. Pitted scars (bopeng) and dark marks are a *texture*
difference, not a colour one, so a colour-contrast filter erases them. Measured:
of the rejected scar boxes, 485 still clear texture >= 1.0. Meanwhile the filter
kept only 30.6% of scar boxes but 50.9% of pimple boxes, so Acne ended up with
far more, cleaner training signal — which is exactly why scar faces come out as
acne.

Fix: for scar boxes accept EITHER strong colour OR strong texture; keep the
colour-only rule for the other classes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
HN = ROOT / 'outputs/condition_v31/hardneg'

b = pd.read_csv(AUD / 'kotak_terfilter.csv')
print('kotak total:', len(b))

# Aturan lolos baru: scar boleh lolos lewat tekstur, kelas lain tetap warna.
TEX_MIN = 1.5
b['keep'] = b.ok_6 | ((b.cls == 'scar') & (b.texture >= TEX_MIN))
for cls in ('scar', 'spot', 'acne', 'pimple', 'mole1', 'mole2'):
    s = b[b.cls == cls]
    if not len(s):
        continue
    print(f'  {cls:8} {int(s.keep.sum()):5} / {len(s):5} lolos '
          f'({s.keep.mean()*100:5.1f}%)  [sebelum {int(s.ok_6.sum())}]')

b.to_csv(AUD / 'kotak_terfilter2.csv', index=False)
print('\ntersimpan kotak_terfilter2.csv')
