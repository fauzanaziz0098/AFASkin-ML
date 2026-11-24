"""Probe ML Kit behaviour on the fixtures with MediaPipe, which shares its model.

ML Kit Face Mesh is not runnable from Python, but MediaPipe Face Mesh is the same
topology and a close approximation of when a face is "detectable". This separates
two hypotheses for the device failure:
  H1 the image really has no detectable face at the framing the app sends;
  H2 the image is fine and something in the app's pipeline drops it.

Also reports, per fixture, whether padding the frame with margin (portrait 3:4)
makes detection succeed — that is what the app-side fallback does by cropping and
rescaling.
"""
from pathlib import Path

import numpy as np
from PIL import Image

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = Path(__file__).parent
DIRS = [HERE / 'uji_wajah_utuh']

MODEL = HERE / 'face_landmarker.task'
opts = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.3,
)
detector = vision.FaceLandmarker.create_from_options(opts)


def check(arr):
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr))
    res = detector.detect(img)
    if not res.face_landmarks:
        return 0, None
    lm = res.face_landmarks[0]
    xs = [p.x for p in lm]
    ys = [p.y for p in lm]
    return len(lm), (max(xs) - min(xs), max(ys) - min(ys))


def pad_square(arr, margin=0.35):
    """Put the image on a larger square canvas — mimics crop-with-margin."""
    h, w = arr.shape[:2]
    side = int(max(w, h) * (1 + margin))
    canvas = np.full((side, side, 3), 128, np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = arr
    return canvas


def resize(arr, side):
    return np.asarray(Image.fromarray(arr).resize((side, side), Image.BICUBIC))


files = []
for d in DIRS:
    if d.is_dir():
        files += sorted(d.glob('*.jpg'))

print(f"{'file':22} {'asli':>16} {'pad 35%':>16} {'resize 512':>16}")
for f in files:
    if f.name.startswith('jerawat') or f.name.startswith('bersih') or 'scar' in f.name or 'acne' in f.name:
        arr = np.asarray(Image.open(f).convert('RGB'))
        n0, b0 = check(arr)
        n1, _ = check(pad_square(arr))
        n2, _ = check(resize(arr, 512))
        fmt = lambda n, b: f'{n} {"" if b is None else f"({b[0]:.2f},{b[1]:.2f})"}'
        print(f'{f.name:22} {fmt(n0, b0):>16} {fmt(n1, None):>16} {fmt(n2, None):>16}')
