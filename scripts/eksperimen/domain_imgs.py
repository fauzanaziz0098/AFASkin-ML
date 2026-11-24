"""Is acne9 a face-domain source, or close-ups like pimples/kaggle?

The six classes with no selfie tiles all come from acne9/pimples/kaggle. If acne9
images are whole faces, the fix for those classes is to cut app-size tiles from
acne9 itself — no new dataset, no new labels, just the correct geometry. If they
are close-ups, tiling them repeats the domain mistake that already failed.
"""
import random
from pathlib import Path

from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
OUT = Path('logs/eksperimen/domain_imgs')
OUT.mkdir(parents=True, exist_ok=True)

SRC = {
    'acne9': ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1/train/images',
    'pimples': ROOT / 'Dataset/pimples-detection-14/train/images',
    'acnenew': ROOT / 'Dataset/acnenew_acne-new_v36/train/images',
}

random.seed(0)
for name, d in SRC.items():
    files = sorted(d.glob('*.jpg'))
    if not files:
        print(name, 'kosong')
        continue
    pick = random.sample(files, min(8, len(files)))
    cell = 220
    cols = 4
    rws = (len(pick) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * cell, rws * cell), (15, 15, 15))
    for k, p in enumerate(pick):
        im = Image.open(p).convert('RGB')
        im.thumbnail((cell, cell), Image.LANCZOS)
        x = (k % cols) * cell + (cell - im.width) // 2
        y = (k // cols) * cell + (cell - im.height) // 2
        sheet.paste(im, (x, y))
    out = OUT / f'{name}_full.jpg'
    sheet.save(out, quality=88)
    sizes = [Image.open(p).size for p in pick[:4]]
    print(f'{name}: {len(files)} gambar | ukuran sampel {sizes} | {out.name}')
