"""The crux: on tiles whose annotation is *truly* scar (bopeng) or truly spot
(bekas hitam), what does each model say?

This is the user-visible complaint, so it is the only comparison that decides
whether the 5-class route is worth the retrain.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'
CLS10 = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
         "Purulent", "Scars", "Whitehead", "Clear"]
CLS5 = ["Acne", "Bekas", "Birthmark", "Scars", "Clear"]

tl11 = pd.read_csv(OUT / 'tiles11.csv')
mask = (tl11.split != 'train').to_numpy()
pr = np.load(AUD / 'pred_cache.npz')['old']
p11 = np.load(OUT / 'probs11.npy')

true = tl11['label11']          # label asli acnenew yang dipetakan
print('label asli petak non-latih:', tl11.loc[mask, 'label11'].value_counts().to_dict())


def show(P, classes, name, truths):
    pred = P.argmax(1)
    print(f'\n===== {name}')
    for t in ['Scars', 'Bekas']:
        if t not in classes:
            # kelas tidak ada: lihat ke mana ia jatuh
            sel = mask & (truths == t)
            if sel.sum() == 0:
                continue
            d = pd.Series([classes[j] for j in pred[sel]]).value_counts()
            print(f'  asli {t:7} n={sel.sum():5} | distribusi: {d.head(4).to_dict()}')
            continue
        i = classes.index(t)
        sel = mask & (truths == t)
        d = pd.Series([classes[j] for j in pred[sel]]).value_counts()
        acc = (pred[sel] == i).mean() if sel.sum() else 0
        print(f'  asli {t:7} n={sel.sum():5} | benar {100*acc:5.1f}% | {d.head(4).to_dict()}')


# terdeploy: label f7 (scar->Scars, spot->Clear); saat uji, petak spot berlabel Clear
tl7 = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
show(pr, CLS10, 'TERDEPLOY 10 kelas (label f7)', tl7['label'].to_numpy())
show(p11, CLS5, 'PROBE 5 kelas (label asli)', true)

# ringkas: berapa yang salah jadi jerawat
print('\n===== RINGKASAN keluhan "bopeng/bekas terbaca jerawat"')
for t in ['Scars', 'Bekas']:
    sel = mask & (true.to_numpy() == t)
    if sel.sum() == 0:
        continue
    old_acne = (pr[sel].argmax(1) == CLS10.index('Acne')).mean()
    new_acne = (p11[sel].argmax(1) == CLS5.index('Acne')).mean()
    print(f'  {t:7} n={sel.sum():5} | jadi Acne: terdeploy {100*old_acne:5.1f}%'
          f' -> probe {100*new_acne:5.1f}%')
