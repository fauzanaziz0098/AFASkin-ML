"""Why do acne9 tiles come out as Acne and Clear only?

Two candidate causes, both measurable:
  1. almost no acne9 tile contains a whole lesion box (COVER=0.5 too strict), so
     everything falls through to Clear;
  2. the app's ROI geometry only samples areas where the rare classes never sit.

Print the coverage-percentile distribution of every box against the generated
tiles, and the label mix, so the threshold is chosen from data instead of guessed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

DS = ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1'
NEW = ROOT / 'outputs/condition_v31/hardneg/tiles_acne9'
cfg = SP.load_app_config(ROOT)
lm = SP.Landmarker(ROOT / 'outputs/models')

names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']
idx_path = NEW / 'index.csv'
if idx_path.is_file():
    idx = pd.read_csv(idx_path)
    print('petak yang sudah dibuat:', len(idx), '|', idx.label.value_counts().to_dict())
else:
    print('index.csv belum ada (proses dihentikan sebelum selesai)')
    idx = None

import random

files = sorted((DS / 'train' / 'images').glob('*.jpg'))
random.seed(11)
files = random.sample(files, min(250, len(files)))
rows = []
faces = 0
for f in files:
    arr = np.asarray(Image.open(f).convert('RGB'))
    H, W = arr.shape[:2]
    _n, pts = lm(arr)
    if pts is None:
        h, w = arr.shape[:2]
        py, px = int(h * 0.3), int(w * 0.3)
        p = np.pad(arr, ((py, py), (px, px), (0, 0)), mode='edge')
        q = lm(p)[1]
        if q is None:
            continue
        pts = q - np.array([px, py])
    faces += 1
    tiles, fw = SP.app_tiles(arr, pts, cfg)
    lp = DS / 'train' / 'labels' / (f.stem + '.txt')
    if not lp.is_file():
        continue
    for line in lp.read_text().splitlines():
        q = line.split()
        if len(q) < 5:
            continue
        c = names[int(q[0])]
        cx, cy, bw, bh = float(q[1]) * W, float(q[2]) * H, float(q[3]) * W, float(q[4]) * H
        best = 0.0
        for (x0, y0, s, _r) in tiles:
            ix = max(0.0, min(x0 + s, cx + bw / 2) - max(x0, cx - bw / 2))
            iy = max(0.0, min(y0 + s, cy + bh / 2) - max(y0, cy - bh / 2))
            best = max(best, (ix * iy) / max(bw * bh, 1e-6))
        rows.append(dict(cls=c, cov=best, fw=fw, bw=bw))

d = pd.DataFrame(rows)
print(f'\nwajah terdeteksi: {faces}/{len(files)} | kotak dianalisis: {len(d)}')
d = d.rename(columns={'cov': 'cakupan'})
print('\n=== sebaran cakupan terbaik tiap kotak terhadap petak aplikasi')
print(d['cakupan'].describe(percentiles=[.5, .75, .9, .95, .99]).round(3).to_string())
print('\n=== berapa kotak yang tercakup >= ambang tertentu, per kelas')
tab = pd.DataFrame({
    'n': d.groupby('cls').size(),
    '>=0.9': d[d['cakupan'] >= 0.9].groupby('cls').size(),
    '>=0.5': d[d['cakupan'] >= 0.5].groupby('cls').size(),
    '>=0.3': d[d['cakupan'] >= 0.3].groupby('cls').size(),
    '>=0.1': d[d['cakupan'] >= 0.1].groupby('cls').size(),
}).fillna(0).astype(int)
print(tab.to_string())
print('\n=== ukuran kotak relatif lebar wajah (kecil = lesi mungil)')
print(d.groupby('cls').apply(lambda g: pd.Series({
    'median_bw_rel': round(float((g.bw / g.fw).median()), 4),
    'median_cakupan': round(float(g['cakupan'].median()), 3),
})).to_string())
