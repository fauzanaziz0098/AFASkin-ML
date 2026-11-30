"""How much of acne9 is actually usable as app-domain tile material?

The first files in the split are close-ups, which is why an early-prefix test read
0% face. Measure on a random sample instead, and report the face rate so the plan
rests on the real number.
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

lm = SP.Landmarker(ROOT / 'outputs/models')
random.seed(7)

for name, sub in (('acne9', 'acne9_acne-detection-nv9i6_v1'),
                  ('pimples', 'pimples-detection-14'),
                  ('acnenew', 'acnenew_acne-new_v36')):
    files = sorted((ROOT / 'Dataset' / sub / 'train' / 'images').glob('*.jpg'))
    pick = random.sample(files, min(150, len(files)))
    ok = 0
    for f in pick:
        arr = np.asarray(Image.open(f).convert('RGB'))
        if lm(arr)[1] is not None:
            ok += 1
            continue
        # coba pad, kasus wajah menyentuh tepi
        h, w = arr.shape[:2]
        py, px = int(h * 0.3), int(w * 0.3)
        p = np.pad(arr, ((py, py), (px, px), (0, 0)), mode='edge')
        if lm(p)[1] is not None:
            ok += 1
    print(f'{name:9} total {len(files):5} | sampel {len(pick):3} | berwajah {ok:3} '
          f'({100*ok/len(pick):.0f}%)')
