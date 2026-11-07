"""Deteksi wajah (MediaPipe), quality gate, ROI, dan patch kulit untuk model kondisi.

Aturan dan ukuran ROI dibaca dari roi_config.json (hasil notebook 03), supaya sama dengan saat training.
"""
from dataclasses import dataclass, field
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

# Nama ROI di notebook -> nama region di kontrak API (left/right ditentukan dari posisi x di foto)
API_REGION = {"forehead": "forehead", "nose": "nose", "chin": "chin"}

# Model kondisi kulit dilatih dengan patch berisi SATU lesi + margin konteks, sedangkan foto pengguna berisi
# seluruh wajah. Karena itu tiap area wajah dipindai dengan jendela kecil (sliding window):
SCAN_REL = {"forehead": 0.45, "left_cheek": 0.36, "right_cheek": 0.36, "nose": 0.22, "chin": 0.30}  # lebar area pindai / lebar wajah
TILE_REL = 0.15        # sisi satu patch / lebar wajah (setara ukuran lesi + margin di data training)
TILE_STRIDE = 0.5      # pergeseran jendela = 50% sisi patch


class QualityRejected(Exception):
    MESSAGES = {"no_face": "Wajah tidak terdeteksi", "multiple_faces": "Terdeteksi lebih dari satu wajah",
                "face_too_small": "Wajah terlalu jauh dari kamera", "blurry": "Foto kurang tajam",
                "too_dark": "Foto terlalu gelap", "too_bright": "Foto terlalu terang",
                "face_covered": "Area kulit wajah tertutup (rambut, tangan, atau masker)"}

    def __init__(self, reasons):
        self.reasons = reasons
        super().__init__(", ".join(reasons))

    @property
    def message(self):
        return ". ".join(self.MESSAGES.get(r, r) for r in self.reasons) + "."


@dataclass
class FaceResult:
    face: Image.Image                       # crop wajah 224x224 untuk model tipe kulit
    rois: list                              # [{"name", "bbox": [x, y, w, h] ternormalisasi}]
    tiles: list = field(default_factory=list)        # patch 224x224 untuk model kondisi
    tile_regions: list = field(default_factory=list)  # region asal tiap patch
    sharpness: float = 0.0
    brightness: float = 0.0


def crop_box(W, H, cx, cy, side):
    """Kotak persegi berpusat (cx, cy), digeser agar tetap di dalam gambar (sama dengan notebook)."""
    side = int(min(max(side, 8), W, H))
    x0 = int(min(max(cx - side / 2, 0), W - side)); y0 = int(min(max(cy - side / 2, 0), H - side))
    return x0, y0, side


def lap_var(im):
    g = np.asarray(im.convert("L").resize((256, 256)), dtype=np.float32)
    return float((g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]).var())


def skin_fraction(arr):
    ycc = np.asarray(Image.fromarray(arr).convert("YCbCr"), dtype=np.int16); cb, cr = ycc[..., 1], ycc[..., 2]
    return float(((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).mean())


def usable_skin(patch):
    a = np.asarray(patch)
    return (a.max(-1) < 12).mean() < 0.1 and skin_fraction(a) >= 0.4


class FaceAnalyzer:
    def __init__(self, task_path: Path, roi_cfg: dict, input_size: int = 224):
        self.cfg, self.size = roi_cfg, input_size
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(task_path)),
            num_faces=2, min_face_detection_confidence=0.5))

    def process(self, image: Image.Image, side: bool = False) -> FaceResult:
        """side=True untuk foto samping (kepala menoleh ±30–45°): hanya pipi yang menghadap kamera yang dipindai,
        karena pipi yang menjauh terlihat sangat miring/terdistorsi."""
        im = image.convert("RGB"); im.thumbnail((1280, 1280)); W, H = im.size
        arr = np.ascontiguousarray(np.asarray(im))
        res = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        dark, bright = self.cfg["brightness_range"]
        if not res.face_landmarks:
            g = arr.mean()
            raise QualityRejected(["no_face"] + (["too_dark"] if g < dark else ["too_bright"] if g > bright else []))
        if len(res.face_landmarks) > 1:
            raise QualityRejected(["multiple_faces"])

        pts = np.array([[p.x * W, p.y * H] for p in res.face_landmarks[0]])
        a, b = self.cfg["face_width_landmarks"]
        fw = float(np.linalg.norm(pts[a] - pts[b]))
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        fx, fy, fs = crop_box(W, H, (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.15)
        face = im.crop((fx, fy, fx + fs, fy + fs))
        sharp, light = lap_var(face), float(np.asarray(face.convert("L")).mean())

        reasons = []
        if fw < self.cfg["min_face_px"]: reasons.append("face_too_small")
        if sharp < self.cfg["blur_min"]: reasons.append("blurry")
        if light < dark: reasons.append("too_dark")
        if light > bright: reasons.append("too_bright")
        if reasons:
            raise QualityRejected(reasons)

        # ROI kulit (sama dengan notebook 03); kiri/kanan sesuai posisi di foto, seperti peta wajah di aplikasi
        centers = {k: pts[v["landmarks"]].mean(0) for k, v in self.cfg["roi"].items()}
        left, right = sorted(["cheek_left", "cheek_right"], key=lambda k: centers[k][0])
        names = {**API_REGION, left: "left_cheek", right: "right_cheek"}
        skip = None
        if side:
            # Sisi wajah yang menghadap kamera = sisi dengan jarak hidung ke tepi wajah yang lebih panjang di foto
            nose, e1, e2 = pts[1], pts[a], pts[b]
            near_edge = e1 if abs(nose[0] - e1[0]) > abs(nose[0] - e2[0]) else e2
            near = min(["cheek_left", "cheek_right"], key=lambda k: abs(centers[k][0] - near_edge[0]))
            skip = "cheek_right" if near == "cheek_left" else "cheek_left"
        rois, valid, tiles, tile_regions = [], 0, [], []
        for key, v in self.cfg["roi"].items():
            if key == skip:
                continue
            region = names[key]; cx, cy = centers[key]
            bx, by, bs = crop_box(W, H, cx, cy, v["size_rel_face_width"] * fw)
            rois.append({"name": region, "bbox": [round(bx / W, 4), round(by / H, 4), round(bs / W, 4), round(bs / H, 4)]})
            valid += usable_skin(im.crop((bx, by, bx + bs, by + bs)))
            # Sliding window di area ini untuk model kondisi kulit
            area, t = SCAN_REL[region] * fw, TILE_REL * fw
            n = max(1, int((area - t) / (t * TILE_STRIDE)) + 1)
            offs = (np.arange(n) - (n - 1) / 2) * t * TILE_STRIDE
            for dy in offs:
                for dx in offs:
                    tx, ty, ts = crop_box(W, H, cx + dx, cy + dy, t)
                    patch = im.crop((tx, ty, tx + ts, ty + ts))
                    if usable_skin(patch):
                        tiles.append(patch.resize((self.size, self.size), Image.BICUBIC)); tile_regions.append(region)
        if valid < self.cfg["min_valid_roi"] - (1 if side else 0) or not tiles:
            raise QualityRejected(["face_covered"])

        return FaceResult(face=face.resize((self.size, self.size), Image.BICUBIC), rois=rois, tiles=tiles,
                          tile_regions=tile_regions, sharpness=round(sharp, 1), brightness=round(light, 1))
