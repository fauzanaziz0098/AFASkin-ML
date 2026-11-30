"""Tile-level separation test: on tiles that actually contain a lesion, can the
model name the right one?

Face-level top-4 is dominated by Clear because most of a face is normal skin,
so it is the wrong yardstick for this question. Here we look only at tiles whose
label is a lesion, and ask: bopeng vs bekas hitam vs jerawat, right or wrong?
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'

CLS10 = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
         "Purulent", "Scars", "Whitehead", "Clear"]
CLS5 = ["Acne", "Bekas", "Birthmark", "Scars", "Clear"]

tl7 = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
tl11 = pd.read_csv(OUT / 'tiles11.csv')
pr = np.load(AUD / 'pred_cache.npz')
p11 = np.load(OUT / 'probs11.npy')

# petak valid = split valid atau test (bukan latih)
mask = (tl11.split != 'train').to_numpy()
print(f'petak non-latih: {mask.sum()}')

tl11['label_asli'] = tl7['label'].to_numpy()   # f7: spot->Clear, scar->Scars, acne->Acne
# label asli acnenew per petak (sebelum dipetakan)
tl11['acnenew'] = tl11['label11']

print('\nsebaran label petak (5 kelas):', tl11.loc[mask, 'acnenew'].value_counts().to_dict())


def tile_report(P, classes, name, labels, subset=None):
    """Confusion on lesion tiles only, for a mapping label->class index."""
    ys = np.array([classes.index(l) if l in classes else -1 for l in labels])
    ok = ys >= 0
    if subset is not None:
        ok = ok & subset
    pred = P.argmax(1)
    print(f'\n===== {name} (petak lesi: {ok.sum()})')
    for c in classes:
        if c == 'Clear':
            continue
        i = classes.index(c)
        sel = ok & (ys == i)
        if sel.sum() < 10:
            continue
        p = pred[sel]
        acc = (p == i).mean()
        dist = pd.Series([classes[j] for j in p]).value_counts()
        print(f'  asli {c:9} n={sel.sum():5} | benar {100*acc:5.1f}% | '
              f'top: {dist.head(3).to_dict()}')
    # akurasi 3 kelas pada petak lesi (Acne/Scars/Bekas)
    les = [c for c in ('Acne', 'Scars', 'Bekas') if c in classes]
    sub = ok & np.isin(ys, [classes.index(c) for c in les])
    if sub.sum():
        a = (pred[sub] == ys[sub]).mean()
        print(f'  akurasi pada petak {"/".join(les)}: {100*a:.1f}% ({sub.sum()} petak)')


# 1) model terdeploy: hanya bisa membedakan Acne vs Scars (Bekas dipetakan Clear)
tile_report(pr['old'], CLS10, 'TERDEPLOY 10 kelas', tl11['label_asli'], mask)

# 2) probe 5 kelas
tile_report(p11, CLS5, 'PROBE 5 kelas (Acne/Bekas/Scars)', tl11['acnenew'], mask)
