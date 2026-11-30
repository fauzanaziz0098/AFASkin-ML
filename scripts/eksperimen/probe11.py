"""Feasibility probe: can the frozen backbone separate bopeng / bekas hitam / jerawat?

The three-way split exists in the acnenew annotations already:
  acne + pimple -> Acne      (jerawat aktif)
  scar          -> Scars     (bopeng / atrofi)
  spot          -> Bekas     (bekas hitam / hiperpigmentasi)   <- kelas baru
  mole1+mole2   -> Birthmark
  tanpa kotak   -> Clear

We keep every box (no contrast filter) so the only thing being tested is whether
the GAP features of the deployed ResNet carry enough signal to separate the three.
Minutes, not hours: features are already cached, only the head is trained.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
DS = ROOT / 'Dataset/acnenew_acne-new_v36'
OUT = AUD / 'probe11'
OUT.mkdir(exist_ok=True)

CLS = ["Acne", "Bekas", "Birthmark", "Scars", "Clear"]
MAP = {"acne": "Acne", "pimple": "Acne", "scar": "Scars",
       "spot": "Bekas", "mole1": "Birthmark", "mole2": "Birthmark"}

names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']

# --- kotak asli, tanpa filter, dalam piksel ---
rows = []
size = {}
for f in (DS / 'train' / 'labels').glob('*.txt'):
    stem = f.stem
    img = DS / 'train' / 'images' / (stem + '.jpg')
    if not img.is_file():
        for ext in ('.png', '.jpeg', '.webp'):
            c = DS / 'train' / 'images' / (stem + ext)
            if c.is_file():
                img = c
                break
    if not img.is_file():
        continue
    W, H = Image.open(img).size
    size[img] = (W, H)
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
        rows.append(dict(image=str(img), cls=names[c], cx=cx * W, cy=cy * H,
                         bx=w * W, by=h * H))
bx = pd.DataFrame(rows)
bx['source_id'] = 'acnenew/' + bx.image.map(lambda p: Path(p).stem.split('.rf.')[0])
by_photo = {sid: g for sid, g in bx.groupby('source_id')}
print('kotak:', len(bx), '| foto:', len(by_photo), '| kelas:', bx.cls.value_counts().to_dict())

# --- petak: koordinat dari tiles_relabel_f7, label dihitung ulang ---
tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')


def label_tile(sid, x0, y0, s):
    g = by_photo.get(sid)
    if g is None:
        return 'Clear'
    best, best_frac = None, 0.0
    for r in g.itertuples():
        ix = max(0.0, min(x0 + s, r.cx + r.bx / 2) - max(x0, r.cx - r.bx / 2))
        iy = max(0.0, min(y0 + s, r.cy + r.by / 2) - max(y0, r.cy - r.by / 2))
        f = (ix * iy) / max(r.bx * r.by, 1e-6)
        if f > best_frac:
            best, best_frac = r.cls, f
    if best is None or best_frac < 0.95:
        return 'Clear'
    return MAP.get(best, 'Clear')


tl['label11'] = [label_tile(r.source_id, r.x, r.y, r.s) for r in tl.itertuples()]
print('label petak (baru):', tl['label11'].value_counts().to_dict())
tl.to_csv(OUT / 'tiles11.csv', index=False)

# --- head pada fitur GAP yang sudah ter-cache ---
import keras  # noqa: E402
from keras import layers  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
assert len(F) == len(tl), (len(F), len(tl))

y = np.array([CLS.index(l) for l in tl['label11']])
tr = (tl.split == 'train').to_numpy()
va = (tl.split == 'valid').to_numpy()

present = np.unique(y[tr])
cw = compute_class_weight('balanced', classes=present, y=y[tr])
cw_map = {int(i): float(w) for i, w in zip(present, cw)}
print('class weight:', {CLS[i]: round(w, 2) for i, w in cw_map.items()})

inp = keras.Input((2048,), name='gap')
h = layers.Dense(512, activation='relu')(inp)
h = layers.Dropout(0.3)(h)
h = layers.Dense(256, activation='relu')(h)
h = layers.Dropout(0.2)(h)
out = layers.Dense(len(CLS), activation='softmax')(h)
m = keras.Model(inp, out)
m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy', metrics=['accuracy'])
h_ = m.fit(F[tr], y[tr], validation_data=(F[va], y[va]), epochs=20, batch_size=256,
           class_weight=cw_map, verbose=2,
           callbacks=[keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])

P = m.predict(F, batch_size=1024, verbose=0)
np.save(OUT / 'probs11.npy', P)
m.save(OUT / 'head11.keras')

# --- evaluasi tingkat wajah ---
comp = {stem: dict(g['name'].value_counts())
        for stem, g in pd.DataFrame(
            [(Path(str(p)).stem.split('.rf.')[0], c) for p, c in zip(bx.image, bx.cls)],
            columns=['stem', 'c']).groupby('stem')}
dom = pd.Series({k: max(v, key=v.get) for k, v in comp.items()})
face = pd.DataFrame({'source_id': ['acnenew/' + s for s in dom.index],
                     'dominant': dom.to_numpy()})
by = {sid: g.index.to_numpy() for sid, g in tl.groupby('source_id')}


def probe(Pm, tag):
    rec = []
    for r in face.itertuples():
        idx = by.get(r.source_id)
        if idx is None or len(idx) < 4:
            continue
        T = np.array([np.sort(Pm[idx, c])[::-1][:4].mean() for c in range(len(CLS))])
        rec.append(dict(dominant=r.dominant, top=CLS[T.argmax()],
                        p_scars=T[CLS.index('Scars')], p_bekas=T[CLS.index('Bekas')],
                        p_acne=T[CLS.index('Acne')]))
    d = pd.DataFrame(rec)
    print(f'\n===== {tag}')
    for grp in ['scar', 'spot', 'acne', 'pimple']:
        s = d[d.dominant == grp]
        if not len(s):
            continue
        t = s.top.value_counts()
        print(f'  dominan={grp:7} n={len(s):4} | Scars {100*(s.top=="Scars").mean():5.1f}%'
              f' | Bekas {100*(s.top=="Bekas").mean():5.1f}%'
              f' | Acne {100*(s.top=="Acne").mean():5.1f}%'
              f' | Clear {100*(s.top=="Clear").mean():5.1f}%')
        print(f'          top: {t.head(4).to_dict()}')
    # pertanyaan kunci: apakah kelas yang benar menang?
    key = {'scar': 'Scars', 'spot': 'Bekas', 'acne': 'Acne', 'pimple': 'Acne'}
    ok = sum(int((d[d.dominant == k].top == v).sum()) for k, v in key.items())
    tot = sum(len(d[d.dominant == k]) for k in key)
    print(f'  AKURASI 3-KELAS pada wajah berlesi: {100*ok/max(tot,1):.1f}% ({ok}/{tot})')
    return d


d11 = probe(P, 'HEAD 11-KELAS (Acne / Bekas / Scars / Birthmark / Clear)')
d11.to_csv(OUT / 'diag11.csv', index=False)
print('\ntersimpan', OUT)
