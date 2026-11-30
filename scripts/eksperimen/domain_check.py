"""Honesty check on the pooled 3-class result.

The pooled head jumped to Scars F1 0.773, but the added bopeng comes from acne9
and pimples, which are tight close-up crops, while the app sees selfie tiles. If
the gain only exists on close-ups it will not transfer.

So: break the test score down by domain (acnenew selfie tiles vs acne9/pimples
close-ups) and report each separately.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
OUT = AUD / 'probe11'
LES = ['Acne', 'Bekas', 'Scars']

# rekonstruksi pool persis seperti pool_bopeng.py
idx = pd.read_csv(HN / 'ft_repaired_index.csv')
loc = idx[idx.label.isin(['Acne', 'Scars'])].copy()
other = loc[['name', 'split', 'source', 'source_id']].copy()
other['lesi'] = loc.label.values
tl11 = pd.read_csv(OUT / 'tiles11.csv')
tl11 = tl11[tl11.label11.isin(LES)][['name', 'split', 'label11', 'source_id']].rename(
    columns={'label11': 'lesi'})
tl11['source'] = 'tiles'
pool = pd.concat([other[['name', 'split', 'lesi', 'source', 'source_id']],
                  tl11[['name', 'split', 'lesi', 'source', 'source_id']]], ignore_index=True)
pool = pool.drop_duplicates(subset='name', keep='last')
pool['domain'] = np.where(pool.source_id.str.startswith('acnenew'), 'selfie', 'closeup')

F = np.load(OUT / 'gap_lesi_pool.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
assert len(F) == len(pool), (len(F), len(pool))

m = keras.models.load_model(OUT / 'head_lesi3_pool.keras', compile=False)
P = m.predict(F, batch_size=512, verbose=0)
pred = P.argmax(1)
y = np.array([LES.index(v) for v in pool.lesi])
te = (pool.split == 'test').to_numpy()

print('=== TEST dipecah per domain')
for dom in ['selfie', 'closeup']:
    s = te & (pool.domain == dom).to_numpy()
    if s.sum() == 0:
        continue
    print(f'\n--- {dom}: {s.sum()} petak')
    print('  sebaran:', {LES[i]: int((y[s] == i).sum()) for i in range(3)})
    print(f'  akurasi {100*(pred[s]==y[s]).mean():.1f}% | F1 makro '
          f'{f1_score(y[s], pred[s], average="macro"):.3f}')
    for i, c in enumerate(LES):
        n = int((y[s] == i).sum())
        if n < 10:
            print(f'  {c:6} n={n} (terlalu sedikit)')
            continue
        print(f'  {c:6} n={n:5} | benar {100*(pred[s][y[s]==i]==i).mean():5.1f}% | '
              f'F1 {f1_score(y[s]==i, pred[s]==i):.3f} | '
              f'AUC {roc_auc_score(y[s]==i, P[s][:, i]):.3f}')

print('\n=== khusus bopeng, per domain (ini pertanyaan sebenarnya)')
s = y == LES.index('Scars')
for dom in ['selfie', 'closeup']:
    q = s & te & (pool.domain == dom).to_numpy()
    if q.sum() < 5:
        print(f'  {dom}: n={q.sum()} terlalu sedikit')
        continue
    print(f'  {dom}: n={q.sum():4} | benar {100*(pred[q]==2).mean():5.1f}% | '
          f'jadi Acne {100*(pred[q]==0).mean():5.1f}%')
