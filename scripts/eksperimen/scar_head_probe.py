"""Can a head trained on cached GAP features separate Scars from Acne?

Evidence that it matters: the deployed head gives Scars median 0.000 on scar_kuat
faces while Acne is 0.249. Whatever rule cuts scar faces cuts real acne equally,
so the fix has to be a better head, not a gate.

Train a small head on cached 2048-d features with class weights that do not
drown Scars (1995 train tiles vs 16.680 Acne), then score it at face level with
the same top-4 statistic the app uses.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)

print('fitur', F.shape, '| label kolom', [c for c in tl.columns if c in CLS or c == 'old'])
# tile_labels punya kolom label? cek
print(tl.head(2).to_string())
print(tl.columns.tolist())
