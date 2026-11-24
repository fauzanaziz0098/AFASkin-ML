"""Is acne9 rejection a resolution problem? Sweep scales and paddings.

acnenew works at ~876x665, acne9 fails at 640x640. Test whether upscaling
recovers the mesh, which would mean the fix is a resize, not a new detector.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

DS = ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1'
lm = SP.Landmarker(ROOT / 'outputs/models')
files = sorted((DS / 'train' / 'images').glob('*.jpg'))[:40]

scales = [1.0, 1.5, 2.0, 2.5, 3.0]
hit = {s: 0 for s in scales}
pads = [0.0, 0.2, 0.4]
hit_pad = {(s, p): 0 for s in (1.0, 2.0) for p in pads}

for f in files:
    arr = np.asarray(Image.open(f).convert('RGB'))
    h, w = arr.shape[:2]
    for s in scales:
        if s == 1.0:
            a = arr
        else:
            a = np.asarray(Image.fromarray(arr).resize((int(w * s), int(h * s)), Image.LANCZOS))
        if lm(a)[1] is not None:
            hit[s] += 1
    for s in (1.0, 2.0):
        base = arr if s == 1.0 else np.asarray(
            Image.fromarray(arr).resize((int(w * s), int(h * s)), Image.LANCZOS))
        for p in pads:
            if p == 0.0:
                a = base
            else:
                bh, bw = base.shape[:2]
                py, px = int(bh * p), int(bw * p)
                a = np.pad(base, ((py, py), (px, px), (0, 0)), mode='edge')
            if lm(a)[1] is not None:
                hit_pad[(s, p)] += 1

print(f'acne9, {len(files)} gambar\n')
print('skala saja:')
for s in scales:
    print(f'  x{s:<4} {hit[s]:3} ({100*hit[s]/len(files):.0f}%)')
print('\nskala + padding:')
for (s, p), v in hit_pad.items():
    print(f'  x{s} pad {p:<4} {v:3} ({100*v/len(files):.0f}%)')
