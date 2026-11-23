"""Kemas semua sumber dataset tipe kulit (resolusi asli) menjadi outputs/packages/afaskin_skintype_raw.zip
untuk notebook 03 (Google Colab).

Sumber yang dipakai (yang tidak ada dilewati otomatis):
  kaggle     Dataset/archive.zip                                   (Oily-Dry-Skin-Types, folder per kelas)
  skintype4  Dataset/skintype4_skin-types2_v*/            (Roboflow, folder per kelas)
  skinmoni   Dataset/skinmoni_klasifikasi-jenis-kulit-*/  (Roboflow, YOLO: label = kelas box wajah)

Isi zip:
  images/<sumber>/<nama_pendek>.jpg    file gambar asli (tidak di-resize)
  index.csv                            file, source, label, source_id, orig_split, n_faces_box, box (x,y,w,h ternormalisasi)

Jalankan dari root proyek:  python src/make_skintype_package.py
"""
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "skintype_raw"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALID = {"dry", "normal", "oily", "combination"}
RF = re.compile(r"\.rf\.[0-9a-f]+.*$")


def short(source: str, name: str) -> str:
    return hashlib.md5(f"{source}/{name}".encode()).hexdigest()[:14]


def src_id(name: str) -> str:
    return RF.sub("", Path(name).name)


def add(rows, source, name, data: bytes, label, split, box=None, n_box=0):
    label = str(label).strip().lower()
    if label not in VALID:
        return
    fn = f"images/{source}/{short(source, name)}{Path(name).suffix.lower() or '.jpg'}"
    (OUT / fn).parent.mkdir(parents=True, exist_ok=True)
    (OUT / fn).write_bytes(data)
    rows.append({"file": fn, "source": source, "label": label, "source_id": src_id(name),
                 "orig_split": split, "n_faces_box": n_box,
                 "box": ",".join(f"{v:.4f}" for v in box) if box else ""})


def from_kaggle(rows):
    z = ROOT / "Dataset" / "archive.zip"
    if not z.exists():
        return print("  - kaggle: archive.zip tidak ada, dilewati")
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            p = Path(n)
            if p.suffix.lower() in IMG_EXT and len(p.parts) >= 4:
                add(rows, "kaggle", n, zf.read(n), p.parts[-2], p.parts[-3])


def from_folder(rows, source, pattern):
    dirs = sorted((ROOT / "Dataset").glob(pattern))
    if not dirs:
        return print(f"  - {source}: folder {pattern} tidak ada, dilewati")
    for f in dirs[-1].rglob("*"):
        if f.suffix.lower() in IMG_EXT and f.parent.name.lower() in VALID:
            add(rows, source, f.name, f.read_bytes(), f.parent.name, f.parent.parent.name)


def from_yolo(rows, source, pattern):
    dirs = sorted((ROOT / "Dataset").glob(pattern))
    if not dirs:
        return print(f"  - {source}: folder {pattern} tidak ada, dilewati")
    root = dirs[-1]
    yaml = (root / "data.yaml").read_text()
    names = [s.strip(" '\"") for s in re.search(r"names:\s*\[(.*?)\]", yaml, re.S).group(1).split(",")]
    for split in ["train", "valid", "test"]:
        for img in (root / split / "images").glob("*"):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = root / split / "labels" / (img.stem + ".txt")
            boxes = [l.split() for l in (lbl.read_text().splitlines() if lbl.exists() else []) if len(l.split()) == 5]
            if not boxes:
                continue
            classes = {names[int(b[0])] for b in boxes}
            if len(classes) != 1:          # label wajah tidak konsisten dalam satu gambar -> dibuang
                continue
            big = max(boxes, key=lambda b: float(b[3]) * float(b[4]))
            add(rows, source, img.name, img.read_bytes(), classes.pop(), split,
                box=[float(v) for v in big[1:]], n_box=len(boxes))


if __name__ == "__main__":
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    rows = []
    from_kaggle(rows)
    from_folder(rows, "skintype4", "skintype4_skin-types2_v*")
    from_yolo(rows, "skinmoni", "skinmoni_klasifikasi-jenis-kulit-*")
    idx = pd.DataFrame(rows)
    idx.to_csv(OUT / "index.csv", index=False)
    print(pd.crosstab(idx.source, idx.label, margins=True))
    packs = ROOT / "outputs" / "packages"
    packs.mkdir(parents=True, exist_ok=True)
    z = shutil.make_archive(str(packs / "afaskin_skintype_raw"), "zip", OUT)
    print(f"{Path(z).name}: {Path(z).stat().st_size / 1e6:.0f} MB")
