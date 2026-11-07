"""Fungsi bantu untuk memuat, mengindeks, dan memeriksa dataset AFASkin."""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "valid", "test"]


# ---------------------------------------------------------------- ekstrak zip
def extract_zip(zip_path: Path, dest: Path) -> Path:
    """Ekstrak zip ke `dest`. Dilewati kalau folder tujuan sudah berisi file."""
    dest = Path(dest)
    if dest.exists() and any(p for p in dest.iterdir() if p.name != ".gitkeep"):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return dest


# ---------------------------------------------------------- id foto asli
_RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+.*$")


def source_id(filename: str | Path) -> str:
    """Nama foto asli sebelum diekspor Roboflow.

    Roboflow menambahkan `.rf.<hash>.jpg` di setiap ekspor/augmentasi, jadi
    `dry_123_jpg.rf.aaa.jpg` dan `dry_123_jpg.rf.bbb.jpg` berasal dari foto yang sama.
    Split train/val/test harus dilakukan per source_id supaya tidak terjadi data leakage.
    """
    return _RF_SUFFIX.sub("", Path(filename).name)


def short_name(path: str | Path) -> str:
    """Nama file pendek & unik (12 karakter hash path asli). Nama Roboflow bisa >150 karakter
    dan memicu error batas panjang path di Windows. Nama asli tetap dicatat di manifest."""
    return hashlib.md5(Path(path).name.encode()).hexdigest()[:12]


def file_md5(path: Path) -> str:
    """Hash isi file, untuk mendeteksi duplikat yang persis sama."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------- indeks dataset
def index_classification(root: Path) -> pd.DataFrame:
    """Indeks dataset berstruktur root/<split>/<kelas>/<gambar>."""
    rows = []
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            rows.append({"path": str(p), "split": p.parent.parent.name,
                         "label": p.parent.name, "source_id": source_id(p)})
    return pd.DataFrame(rows)


def index_yolo(root: Path, class_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Indeks dataset YOLO (root/<split>/images & labels).

    Mengembalikan (images, boxes):
      images: satu baris per gambar (path, split, source_id, n_boxes)
      boxes : satu baris per bounding box (koordinat ternormalisasi 0-1)
    """
    img_rows, box_rows = [], []
    for split in SPLITS:
        img_dir = Path(root) / split / "images"
        if not img_dir.exists():
            continue
        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            lbl = Path(root) / split / "labels" / (img.stem + ".txt")
            lines = lbl.read_text().split("\n") if lbl.exists() else []
            n = 0
            for line in lines:
                parts = line.split()
                if len(parts) != 5:  # baris kosong / format poligon dilewati
                    continue
                c, x, y, w, h = int(parts[0]), *map(float, parts[1:])
                box_rows.append({"image": str(img), "split": split, "class": class_names[c],
                                 "x": x, "y": y, "w": w, "h": h, "area": w * h})
                n += 1
            img_rows.append({"path": str(img), "split": split,
                             "source_id": source_id(img), "n_boxes": n})
    return pd.DataFrame(img_rows), pd.DataFrame(box_rows)


# ----------------------------------------------------------- statistik citra
def image_stats(path: Path, size: int = 256) -> dict:
    """Ukuran asli, kecerahan rata-rata (0-255), dan ketajaman (variance of Laplacian).

    Brightness dan ketajaman sama dengan fitur quality gate di proposal.
    """
    with Image.open(path) as im:
        w, h = im.size
        g = np.asarray(im.convert("L").resize((size, size)), dtype=np.float32)
    # Laplacian 3x3 dengan numpy (tanpa OpenCV)
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1])
    return {"width": w, "height": h, "brightness": float(g.mean()),
            "sharpness": float(lap.var())}


# --------------------------------------------------------- leakage & split
def leakage_report(df: pd.DataFrame, group_col: str = "source_id",
                   split_col: str = "split") -> pd.DataFrame:
    """Hitung foto asli yang muncul di lebih dari satu split (tanda data leakage)."""
    groups = df.groupby(group_col)[split_col].agg(lambda s: set(s))
    out = []
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        n = int(groups.apply(lambda s: a in s and b in s).sum())
        out.append({"pasangan_split": f"{a} & {b}", "foto_asli_sama": n})
    return pd.DataFrame(out)


def split_by_group(df: pd.DataFrame, group_col: str = "source_id", label_col: str | None = "label",
                   val_size: float = 0.15, test_size: float = 0.15, seed: int = 42) -> pd.Series:
    """Buat split baru train/valid/test di mana satu foto asli hanya ada di satu split.

    Kalau `label_col` diberikan, proporsi kelas dijaga (StratifiedGroupKFold).
    """
    from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

    def _take(sub: pd.DataFrame, frac: float) -> np.ndarray:
        """Indeks baris untuk bagian berukuran `frac` dari `sub`."""
        if label_col:
            k = max(2, int(round(1 / frac)))
            skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
            _, idx = next(skf.split(sub, sub[label_col], sub[group_col]))
        else:
            gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
            _, idx = next(gss.split(sub, groups=sub[group_col]))
        return sub.index[idx]

    new = pd.Series("train", index=df.index, name="new_split")
    test_idx = _take(df, test_size)
    new[test_idx] = "test"
    rest = df.drop(index=test_idx)
    val_idx = _take(rest, val_size / (1 - test_size))
    new[val_idx] = "valid"
    return new


# ------------------------------------------------------------ crop & patch
def crop_square(im: Image.Image, cx: float, cy: float, side: float) -> Image.Image:
    """Crop persegi berpusat (cx, cy) dalam piksel. Kotak digeser agar tetap di dalam gambar
    (tidak ada padding hitam); kalau sisi lebih besar dari gambar, dipotong ke ukuran gambar."""
    W, H = im.size
    side = int(min(max(side, 1), W, H))
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    return im.crop((x0, y0, x0 + side, y0 + side))


def dark_fraction(arr: np.ndarray, thr: int = 12) -> float:
    """Proporsi piksel hampir hitam. Dipakai untuk membuang patch yang berisi area kosong
    hasil rotasi/mosaik di dataset sumber."""
    return float((arr.max(axis=-1) < thr).mean())


def skin_fraction(arr: np.ndarray) -> float:
    """Perkiraan proporsi piksel kulit dengan aturan warna YCrCb (Chai & Ngan, 1999).
    Dipakai untuk memastikan patch kelas Clear benar-benar berisi kulit."""
    ycc = np.asarray(Image.fromarray(arr).convert("YCbCr"), dtype=np.int16)
    cb, cr = ycc[..., 1], ycc[..., 2]
    return float(((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).mean())


def sample_clear_boxes(W: int, H: int, boxes_px: np.ndarray, sides: np.ndarray,
                       n: int, rng: np.random.Generator, tries: int = 60) -> list[tuple]:
    """Ambil sampai `n` kotak persegi acak (cx, cy, side) yang tidak bersinggungan dengan
    lesi mana pun. `boxes_px`: array (k, 4) berisi x0, y0, x1, y1 lesi dalam piksel."""
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        s = float(rng.choice(sides))
        if s >= min(W, H):
            continue
        x0, y0 = rng.uniform(0, W - s), rng.uniform(0, H - s)
        if len(boxes_px):
            overlap = ((boxes_px[:, 0] < x0 + s) & (boxes_px[:, 2] > x0) &
                       (boxes_px[:, 1] < y0 + s) & (boxes_px[:, 3] > y0))
            if overlap.any():
                continue
        out.append((x0 + s / 2, y0 + s / 2, s))
    return out


# ------------------------------------------------------------- ingredients
def split_ingredients(text) -> list[str]:
    """Pecah teks komposisi menjadi daftar bahan huruf kecil."""
    if not isinstance(text, str):
        return []
    text = re.sub(r"\(.*?\)", " ", text.lower())  # hapus keterangan dalam kurung
    return [t.strip(" .*") for t in re.split(r"[,;]", text) if t.strip(" .*")]


def detect_actives(text, synonyms: dict[str, list[str]]) -> dict[str, int]:
    """Vektor multi-hot: 1 jika salah satu sinonim bahan aktif muncul di komposisi."""
    low = text.lower() if isinstance(text, str) else ""
    return {name: int(any(re.search(rf"\b{re.escape(s)}\b", low) for s in syns))
            for name, syns in synonyms.items()}
