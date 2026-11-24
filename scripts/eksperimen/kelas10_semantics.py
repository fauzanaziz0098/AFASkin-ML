"""What is actually inside each of the 10 classes?

The worry: Bekas (dark marks) may already be one of the existing classes under a
different name, which would make adding it duplicate work and split the training
signal for nothing. So look at real tiles per class, and separately at tiles the
annotators labelled 'spot' inside the Scars class.
"""
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
IMG = HN / 'ft_tiles2' / 'img'
AUD = HN / 'label_audit'
OUT = AUD / 'kelas10_samples'
OUT.mkdir(parents=True, exist_ok=True)

idx = pd.read_csv(HN / 'ft_repaired_index.csv')
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

random.seed(0)


def sheet(name, rows, cell=200, cols=5):
    rows = list(rows)
    if not rows:
        print(f'  {name}: tidak ada contoh')
        return
    rws = (len(rows) + cols - 1) // cols
    im = Image.new('RGB', (cols * cell, rws * cell), (18, 18, 18))
    got = 0
    for k, r in enumerate(rows):
        p = IMG / r
        if not p.is_file():
            continue
        try:
            t = Image.open(p).convert('RGB').resize((cell, cell), Image.LANCZOS)
        except Exception:
            continue
        im.paste(t, ((k % cols) * cell, (k // cols) * cell))
        got += 1
    im.save(OUT / f'{name}.jpg', quality=90)
    print(f'  {name}.jpg  ({got} petak)')


# 1) satu lembar per kelas, dari data non-latih supaya tidak bias
for c in CLS:
    sub = idx[(idx.label == c) & (idx.split != 'train')]
    n = min(15, len(sub))
    sheet(f'kelas_{c}', list(sub.name.sample(n, random_state=1)) if n else [])

# 2) Scars dibedah menurut sumber: apakah isinya bopeng, bekas hitam, atau campur
sc = idx[(idx.label == 'Scars') & (idx.split != 'train')].copy()
sc['src'] = sc.source_id.str.split('/').str[0]
for s, g in sc.groupby('src'):
    n = min(10, len(g))
    sheet(f'scars_dari_{s}', list(g.name.sample(n, random_state=1)) if n else [])

# 3) Clear: apakah ada bekas hitam yang terbuang ke sini
cl = idx[(idx.label == 'Clear') & (idx.split != 'train')]
sheet('clear_contoh', list(cl.name.sample(min(15, len(cl)), random_state=2)))

print('tersimpan di', OUT)
