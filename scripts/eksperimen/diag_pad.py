"""Why acne9 faces are rejected, and the cheapest fix.

Face Mesh returns zero meshes when a face fills the frame or touches an edge.
acne9 is 640x640 with the face filling most of it. Instead of adding a face
detector dependency, test whether padding the image (so the face no longer
touches an edge) recovers the mesh, and how much padding is needed.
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


def pad(arr, frac, mode='edge'):
    h, w = arr.shape[:2]
    py, px = int(h * frac), int(w * frac)
    if mode == 'edge':
        return np.pad(arr, ((py, py), (px, px), (0, 0)), mode='edge'), px, py
    return np.pad(arr, ((py, py), (px, px), (0, 0)), mode='constant'), px, py


files = sorted((DS / 'train' / 'images').glob('*.jpg'))[:60]
tests = {'asli': 0, 'pad 0.15': 0, 'pad 0.30': 0, 'pad 0.50': 0, 'pad+downscale': 0}

for f in files:
    arr = np.asarray(Image.open(f).convert('RGB'))
    H, W = arr.shape[:2]

    if lm(arr)[1] is not None:
        tests['asli'] += 1
        continue

    done = False
    for frac, key in ((0.15, 'pad 0.15'), (0.30, 'pad 0.30'), (0.50, 'pad 0.50')):
        p, px, py = pad(arr, frac)
        if lm(p)[1] is not None:
            tests[key] += 1
            done = True
            break
    if done:
        continue

    # pad lalu perkecil ke 640 sisi panjang
    p, px, py = pad(arr, 0.35)
    h, w = p.shape[:2]
    s = 640 / max(h, w)
    small = np.asarray(Image.fromarray(p).resize((int(w * s), int(h * s)), Image.LANCZOS))
    if lm(small)[1] is not None:
        tests['pad+downscale'] += 1

print(f'sampel {len(files)} gambar acne9')
for k, v in tests.items():
    print(f'  {k:14}: {v:3}  ({100*v/len(files):.0f}%)')
total = sum(tests.values())
print(f'  total berhasil : {total} ({100*total/len(files):.0f}%)')
