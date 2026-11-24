"""Diagnose why acne9 faces are rejected, and test the two-stage fix.

Face Mesh returns zero meshes for a face that fills the frame or touches an edge.
acne9 is exactly that (640x640, face filling most of it). Options to test:
  A: landmarks on the original
  B: cv2 Haar face box -> crop with margin -> landmarks -> map back
  C: B plus a downscaled fallback

Report the success rate of each on a sample, so the choice is measured.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

DS = ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1'
lm = SP.Landmarker(ROOT / 'outputs/models')

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
print('cascade kosong?', cascade.empty())

files = sorted((DS / 'train' / 'images').glob('*.jpg'))[:60]

a = b = c = 0
for f in files:
    arr = np.asarray(Image.open(f).convert('RGB'))
    H, W = arr.shape[:2]

    n, pts = lm(arr)
    if pts is not None:
        a += 1
        continue

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        # coba turunkan resolusi
        small = cv2.resize(arr, (320, 320), interpolation=cv2.INTER_AREA)
        g2 = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        faces = cascade.detectMultiScale(g2, 1.1, 4, minSize=(40, 40))
        if len(faces) == 0:
            continue
        faces = (faces * (W / 320)).astype(int)
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    m = 0.55
    x0 = int(max(0, x - m * w)); y0 = int(max(0, y - m * h))
    x1 = int(min(W, x + w + m * w)); y1 = int(min(H, y + h + m * h))
    crop = arr[y0:y1, x0:x1]
    if crop.size == 0:
        continue
    ch, cw = crop.shape[:2]
    scale = 480 / max(ch, cw)
    if scale < 1:
        crop2 = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
    else:
        crop2 = crop
        scale = 1.0
    n2, pts2 = lm(crop2)
    if pts2 is None:
        continue
    b += 1
    # peta balik
    _ = pts2 / scale + np.array([x0, y0])

print(f'\nsampel {len(files)} gambar acne9')
print(f'  A langsung        : {a}')
print(f'  B box+crop+mesh   : {b}')
print(f'  total berhasil    : {a+b} ({100*(a+b)/len(files):.0f}%)')
