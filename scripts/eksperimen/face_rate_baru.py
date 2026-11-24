"""Apakah dataset baru berisi wajah penuh atau crop close-up?

Ini penentu kegunaan, bukan jumlah gambar. Enam kelas yang kosong butuh contoh
di domain aplikasi, yaitu lesi kecil di dalam foto wajah penuh. Crop close-up
sudah terbukti berakurasi tinggi saat diuji tapi tidak menular ke selfie.

Memakai `selfie_patches.Landmarker` yang sudah dipakai skrip face_rate.py, bukan
FaceDetector MediaPipe, karena detektor itu menolak ukuran gambar dataset ini
(RET_CHECK num_boxes).
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

N = 60
DIRS = {
    'acnetypes6': ROOT / 'Dataset/lesi_langka/acnetypes6_acne_types_detection_v1',
    'sp6': ROOT / 'Dataset/lesi_langka/sp6',
    'acnenew (pembanding)': ROOT / 'Dataset/acnenew_acne-new_v36',
}


def main():
    lm = SP.Landmarker(ROOT / 'outputs/models')
    for nama, d in DIRS.items():
        fs = sorted(list(d.rglob('*.jpg')) + list(d.rglob('*.png')))
        if not fs:
            print(f'{nama}: tidak ada gambar')
            continue
        sample = random.Random(7).sample(fs, min(N, len(fs)))
        ada, besar = 0, 0
        for f in sample:
            try:
                arr = np.asarray(Image.open(f).convert('RGB'))
            except Exception:
                continue
            # Landmarker dipanggil sebagai fungsi: (jumlah wajah, titik 468x2).
            faces, pts = lm(arr)
            if pts is None:
                # wajah menyentuh tepi: coba dengan padding, seperti face_rate.py
                h, w = arr.shape[:2]
                p = np.pad(arr, ((h // 3, h // 3), (w // 3, w // 3), (0, 0)), mode='edge')
                faces, pts = lm(p)
                if pts is None:
                    continue
            ada += 1
            w = float(np.ptp(pts[:, 0])) / arr.shape[1]
            if w >= 0.25:
                besar += 1
        n = len(sample)
        print(f'{nama}: {n} sampel | ada wajah {ada}/{n} ({ada/n*100:.1f}%) | '
              f'wajah lebar > 25% {besar}/{n} ({besar/n*100:.1f}%)')


if __name__ == '__main__':
    main()
