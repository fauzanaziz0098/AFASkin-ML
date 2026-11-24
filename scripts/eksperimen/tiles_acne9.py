"""Cut app-geometry tiles from acne9 and label them by the annotation boxes.

Why: six of the ten classes (Blackhead, Cysts, Milium, Papular, Purulent,
Whitehead) have zero training tiles in the app's regime — they only exist as
lesion-centred close-ups where the lesion fills a third of the patch. The app
scans fixed-size tiles at 15% of face width, so it has never seen those classes
the way it meets them.

acne9 is the one source that annotates all nine lesion classes AND is mostly
whole-face photos, so the same geometry the app uses can be applied to it
directly: landmarks -> ROI boxes -> tiles -> label by box coverage.

Output: JPEGs under tiles11-style folder layout plus an index CSV.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import config as C          # noqa: E402
import data_utils as U      # noqa: E402
import selfie_patches as SP  # noqa: E402

DS = ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1'
OUT = ROOT / 'outputs/condition_v31/hardneg/tiles_acne9'
IMG_OUT = OUT / 'img'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

ap = argparse.ArgumentParser()
ap.add_argument('--limit', type=int, default=0, help='batasi jumlah gambar per split')
ap.add_argument('--cap', type=int, default=3000, help='batas petak per kelas per split')
args = ap.parse_args()

cfg = SP.load_app_config(ROOT)
COVER = 0.5   # sebagian minimal kotak harus di dalam petak agar petak diberi label itu


def main():
    names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']
    lm = SP.Landmarker(ROOT / 'outputs/models')
    IMG_OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ('train', 'valid', 'test'):
        files = sorted((DS / split / 'images').glob('*.jpg'))
        if args.limit:
            files = files[:args.limit]
        # kotak per gambar
        boxes = {}
        for f in files:
            lp = DS / split / 'labels' / (f.stem + '.txt')
            bs = []
            if lp.is_file():
                for line in lp.read_text().splitlines():
                    p = line.split()
                    if len(p) >= 5:
                        bs.append((int(p[0]), *map(float, p[1:5])))
            boxes[f] = bs

        counts = {c: 0 for c in CLS}
        got_face = 0
        for k, f in enumerate(files):
            arr = np.asarray(Image.open(f).convert('RGB'))
            H, W = arr.shape[:2]
            nface, pts = lm(arr)
            if pts is None:
                # wajah yang menyentuh tepi ditolak Face Mesh; beri margin lalu petakan balik
                h, w = arr.shape[:2]
                py, px = int(h * 0.3), int(w * 0.3)
                padded = np.pad(arr, ((py, py), (px, px), (0, 0)), mode='edge')
                if lm(padded)[1] is not None:
                    pts = lm(padded)[1] - np.array([px, py])
                else:
                    continue
            got_face += 1
            tiles, fw = SP.app_tiles(arr, pts, cfg)
            if not tiles:
                continue
            # kotak dalam piksel
            bx = [(names[c], cx * W, cy * H, w * W, h * H) for c, cx, cy, w, h in boxes[f]]
            for (x0, y0, s, region) in tiles:
                best, best_cov = None, 0.0
                for cls, cx, cy, bw, bh in bx:
                    ix = max(0.0, min(x0 + s, cx + bw / 2) - max(x0, cx - bw / 2))
                    iy = max(0.0, min(y0 + s, cy + bh / 2) - max(y0, cy - bh / 2))
                    cov = (ix * iy) / max(bw * bh, 1e-6)
                    if cov > best_cov:
                        best, best_cov = cls, cov
                label = best if (best is not None and best_cov >= COVER
                                 and best in CLS) else 'Clear'
                if counts[label] >= args.cap:
                    continue
                tile = Image.fromarray(arr[y0:y0 + s, x0:x0 + s]).resize((224, 224), Image.BICUBIC)
                name = f'{f.stem.split(".rf.")[0]}_{x0}_{y0}_{s}.jpg'
                tile.save(IMG_OUT / name, quality=92)
                rows.append(dict(name=name, label=label, split=split,
                                 source_id=f'acne9/{f.stem.split(".rf.")[0]}',
                                 region=region, face_w=round(float(fw), 1)))
                counts[label] += 1
            if (k + 1) % 200 == 0:
                print(f'  {split} {k+1}/{len(files)} | berwajah {got_face} | petak {len(rows)}', flush=True)
        print(f'{split}: {len(files)} gambar, berwajah {got_face} | {counts}', flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(OUT / 'index.csv', index=False)
    print('\ntotal petak:', len(d))
    print(d.groupby(['split', 'label']).size().unstack(fill_value=0)
          .reindex(columns=CLS).fillna(0).astype(int).to_string())
    print('tersimpan', OUT)


if __name__ == '__main__':
    main()
