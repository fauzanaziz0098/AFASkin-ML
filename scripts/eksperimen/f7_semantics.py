"""Sample crops for the three labels we want to separate, to check semantics.

We need to see whether acnenew 'spot' really means dark marks (bekas hitam),
'scar' means pitted/atrophic scars (bopeng), and 'acne' means active acne.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
OUT = Path('logs/eksperimen/f7_samples')
OUT.mkdir(parents=True, exist_ok=True)

DS = ROOT / 'Dataset/acnenew_acne-new_v36'
names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']
print('kelas:', names)

# kumpulkan semua kotak per kelas
rows = []
for split in ['train', 'valid', 'test']:
    for f in sorted((DS / split / 'labels').glob('*.txt')):
        img = DS / split / 'images' / (f.stem + '.jpg')
        if not img.is_file():
            for ext in ('.png', '.jpeg', '.webp'):
                c = DS / split / 'images' / (f.stem + ext)
                if c.is_file():
                    img = c
                    break
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) >= 5:
                rows.append(dict(img=str(img), cls=int(p[0]), cx=float(p[1]),
                                 cy=float(p[2]), w=float(p[3]), h=float(p[4])))
d = pd.DataFrame(rows)
d['name'] = d.cls.map(lambda i: names[i])
print(d.name.value_counts().to_dict())

random.seed(0)


def crop_grid(label_name, n=12, cell=200):
    sub = d[d.name == label_name].sample(min(n, (d.name == label_name).sum()),
                                         random_state=1)
    cols = 4
    rws = (len(sub) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cell, rws * cell), (20, 20, 20))
    for k, r in enumerate(sub.itertuples()):
        try:
            im = Image.open(r.img).convert('RGB')
        except Exception:
            continue
        W, H = im.size
        # potong kotak dengan margin 2.2x seperti pipeline
        bw, bh = r.w * W, r.h * H
        cx, cy = r.cx * W, r.cy * H
        side = max(bw, bh) * 2.2
        side = max(side, 40)
        x0 = max(0, int(cx - side / 2)); y0 = max(0, int(cy - side / 2))
        x1 = min(W, int(cx + side / 2)); y1 = min(H, int(cy + side / 2))
        if x1 <= x0 or y1 <= y0:
            continue
        c = im.crop((x0, y0, x1, y1)).resize((cell, cell), Image.LANCZOS)
        sheet.paste(c, ((k % cols) * cell, (k // cols) * cell))
    p = OUT / f'{label_name}.jpg'
    sheet.save(p, quality=88)
    print('tersimpan', p, f'({len(sub)} kotak)')


for nm in ['spot', 'scar', 'acne', 'pimple']:
    crop_grid(nm)
