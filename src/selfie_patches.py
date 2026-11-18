"""Patch latih domain selfie untuk model kondisi kulit (dipakai notebook 02, bagian B).

Masalah yang diperbaiki: dataset utama (acne9) berisi foto close-up, lesi mengisi ±2/3 patch.
Di aplikasi, patch diambil dari selfie dengan sisi 15% lebar wajah, sehingga lesi (terutama tahi
lalat dan bekas jerawat) hanya beberapa piksel. Model tidak pernah melihat skala itu.

Modul ini memotong foto wajah penuh (dataset acne-new) **dengan cara yang sama persis seperti
aplikasi** (`lib/ml/vision.dart` + `lib/ml/landmarks.dart`):
  * titik wajah MediaPipe Face Landmarker (468 titik),
  * ROI & sliding window dari `assets/ml/ml_config.json` (tile_rel, stride, area_rel),
  * masker kulit: di dalam kontur wajah, tidak mengenai mata/alis/bibir/hidung bawah,
  * filter kulit (YCbCr), area hitam, dan kilap.
Patch lesi = patch berukuran sama yang berpusat di dekat lesi (digeser acak supaya posisi lesi di
dalam patch bervariasi seperti di aplikasi). Patch Clear = patch aplikasi yang tidak mengenai lesi.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

# Label acne-new -> kelas AFASkin. "spot" (noda gelap bekas jerawat) & "scar" -> Scars;
# mole1/mole2 (tahi lalat) -> Birthmark; acne & pimple (jerawat umum) -> Acne.
CLASS_MAP = {"acne": "Acne", "pimple": "Acne", "scar": "Scars", "spot": "Scars",
             "mole1": "Birthmark", "mole2": "Birthmark"}

LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EXCLUDED = [  # (titik, pembesaran dari pusat) — sama dengan landmarks.dart
    ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
      46, 53, 52, 65, 55, 70, 63, 105, 66, 107], 0.25),
    ([263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
      276, 283, 282, 295, 285, 300, 293, 334, 296, 336], 0.25),
    ([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185], 0.25),
    ([48, 64, 98, 97, 2, 326, 327, 294, 278, 219, 439, 240, 460, 75, 305], 0.15),
]
API_REGION = {"forehead": "forehead", "nose": "nose", "chin": "chin"}


class Landmarker:
    """MediaPipe Face Landmarker (mode gambar). File .task diunduh sekali ke `cache_dir`."""

    def __init__(self, cache_dir: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        task = Path(cache_dir) / "face_landmarker.task"
        if not task.exists():
            task.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(LANDMARKER_URL, task)
        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task)), num_faces=2))

    def __call__(self, arr: np.ndarray):
        """arr RGB uint8 -> (jumlah wajah, titik (468, 2) piksel atau None)."""
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                             data=np.ascontiguousarray(arr)))
        if not res.face_landmarks:
            return 0, None
        H, W = arr.shape[:2]
        pts = np.array([[p.x * W, p.y * H] for p in res.face_landmarks[0][:468]])
        return len(res.face_landmarks), pts


# ------------------------------------------------------------------ geometri (port landmarks.dart)
def _inside(poly: np.ndarray, x: float, y: float) -> bool:
    c, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]; xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            c = not c
        j = i
    return c


def _grown_hull(p: np.ndarray, grow: float) -> np.ndarray:
    import cv2
    h = cv2.convexHull(p.astype(np.float32))[:, 0].astype(np.float64)
    m = p.mean(0)
    return m + (h - m) * (1 + grow)


class FaceMask:
    def __init__(self, pts: np.ndarray):
        self.oval = pts[FACE_OVAL]
        self.holes = [_grown_hull(pts[ids], g) for ids, g in EXCLUDED]

    def is_skin(self, x, y) -> bool:
        return _inside(self.oval, x, y) and not any(_inside(h, x, y) for h in self.holes)

    def box_is_skin(self, x0, y0, s) -> bool:
        """Pusat kulit + mayoritas sudut kulit (harus sama dengan landmarks.dart).

        Menuntut kelima titik kulit membuat patch di tepi pipi — tempat lesi
        sering berada — dibuang sebelum dinilai model. Diukur pada 454 wajah
        selfie uji: aturan mayoritas tidak menambah positif palsu.
        """
        if not self.is_skin(x0 + .5 * s, y0 + .5 * s):
            return False
        return sum(self.is_skin(x0 + fx * s, y0 + fy * s)
                   for fx, fy in [(.2, .2), (.8, .2), (.2, .8), (.8, .8)]) >= 3


def crop_box(W, H, cx, cy, side):
    s = int(min(max(side, 8), W, H))
    return int(min(max(cx - s / 2, 0), W - s)), int(min(max(cy - s / 2, 0), H - s)), s


def skin_stats(arr: np.ndarray, glare_level: int = 215):
    """(proporsi kulit YCbCr, proporsi hampir hitam, proporsi kilap), sama dengan vision.dart."""
    a = arr.astype(np.float32); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).mean()
    return float(skin), float((a.max(-1) < 12).mean()), float((a.min(-1) > glare_level).mean())


def app_tiles(arr: np.ndarray, pts: np.ndarray, cfg: dict, side: bool = False):
    """Daftar patch (x0, y0, s, region) yang akan diambil aplikasi dari foto ini."""
    roi, scan = cfg["roi"], cfg["scan"]
    H, W = arr.shape[:2]
    a, b = pts[roi["face_width_landmarks"][0]], pts[roi["face_width_landmarks"][1]]
    fw = float(np.linalg.norm(a - b))
    centers = {k: pts[d["landmarks"]].mean(0) for k, d in roi["roi"].items()}
    cheeks = sorted(["cheek_left", "cheek_right"], key=lambda k: centers[k][0])
    names = {**API_REGION, cheeks[0]: "left_cheek", cheeks[1]: "right_cheek"}
    skip = None
    if side:
        nose = pts[1]; near_edge = a if abs(nose[0] - a[0]) > abs(nose[0] - b[0]) else b
        near = min(["cheek_left", "cheek_right"], key=lambda k: abs(centers[k][0] - near_edge[0]))
        skip = "cheek_right" if near == "cheek_left" else "cheek_left"
    mask = FaceMask(pts) if scan.get("feature_mask") else None
    out = []
    for key in roi["roi"]:
        if key == skip:
            continue
        region = names[key]; cx, cy = centers[key]
        area, t = scan["area_rel"][region] * fw, scan["tile_rel"] * fw
        n = max(1, int((area - t) / (t * scan["stride"])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy, dx = (iy - (n - 1) / 2) * t * scan["stride"], (ix - (n - 1) / 2) * t * scan["stride"]
                x0, y0, s = crop_box(W, H, cx + dx, cy + dy, t)
                if mask is not None and not mask.box_is_skin(x0, y0, s):
                    continue
                sk, dk, gl = skin_stats(arr[y0:y0 + s, x0:x0 + s], scan.get("glare_level", 215))
                if dk < 0.1 and sk >= scan.get("skin_min", 0.4) and gl <= scan.get("glare_max", 1.0):
                    out.append((x0, y0, s, region))
    return out, fw


# ------------------------------------------------------------------ patch latih
def make_patches(im: Image.Image, boxes: list[tuple], pts: np.ndarray, cfg: dict, rng: np.random.Generator,
                 size: int = 224, jitter: float = 0.25, scales=(0.8, 1.0, 1.25), n_clear: int = 4,
                 min_box_rel: float = 0.006):
    """boxes: [(cx, cy, w, h, kelas)] dalam piksel. Hasil: [(patch PIL, kelas, info)]."""
    arr = np.asarray(im.convert("RGB")); H, W = arr.shape[:2]
    tiles, fw = app_tiles(arr, pts, cfg)
    t = cfg["scan"]["tile_rel"] * fw
    mask = FaceMask(pts)
    out = []
    scan = cfg["scan"]

    def app_accepts(x0, y0, s):
        """Filter yang sama dengan aplikasi: patch yang gagal tidak pernah dilihat model di HP."""
        if not mask.box_is_skin(x0, y0, s):
            return False
        sk, dk, gl = skin_stats(arr[y0:y0 + s, x0:x0 + s], scan.get("glare_level", 215))
        return dk < 0.1 and sk >= scan.get("skin_min", 0.4) and gl <= scan.get("glare_max", 1.0)

    for cx, cy, w, h, cls in boxes:
        d = max(w, h)
        if d < min_box_rel * fw or not mask.is_skin(cx, cy):
            continue  # terlalu kecil untuk terlihat, atau di luar area yang dipindai aplikasi
        for _ in range(4):                           # coba beberapa posisi sampai lolos filter aplikasi
            s = max(t * rng.choice(scales), d * 1.5)  # lesi besar tetap utuh di dalam patch
            jx, jy = rng.uniform(-jitter, jitter, 2) * max(0.0, s - d)
            x0, y0, s = crop_box(W, H, cx + jx, cy + jy, s)
            if app_accepts(x0, y0, s):
                patch = Image.fromarray(arr[y0:y0 + s, x0:x0 + s]).resize((size, size), Image.BICUBIC)
                out.append((patch, cls, {"kind": "lesion", "box_rel": round(d / fw, 4), "tile_px": s}))
                break
    # Clear: patch aplikasi yang tidak bersinggungan dengan lesi mana pun (margin 3 px)
    bx = np.array([[cx - w / 2 - 3, cy - h / 2 - 3, cx + w / 2 + 3, cy + h / 2 + 3] for cx, cy, w, h, _ in boxes]
                  ).reshape(-1, 4)
    free = [tl for tl in tiles if not ((bx[:, 0] < tl[0] + tl[2]) & (bx[:, 2] > tl[0]) &
                                       (bx[:, 1] < tl[1] + tl[2]) & (bx[:, 3] > tl[1])).any()]
    for i in rng.permutation(len(free))[:n_clear]:
        x0, y0, s, region = free[i]
        patch = Image.fromarray(arr[y0:y0 + s, x0:x0 + s]).resize((size, size), Image.BICUBIC)
        out.append((patch, "Clear", {"kind": "clear", "region": region, "tile_px": s}))
    return out


def load_app_config(root: Path) -> dict:
    """ROI & parameter pemindaian yang dipakai aplikasi (satu sumber kebenaran)."""
    return json.loads((Path(root) / "app" / "flutter" / "afaskin" / "assets" / "ml" / "ml_config.json")
                      .read_text(encoding="utf-8"))
