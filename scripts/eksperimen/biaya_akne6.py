"""Berapa lama menyiapkan petak selfie berlabel enam kelas dari akne6?

Temuan: "Acne Dataset 6 Classes" berisi lima dari enam kelas yang mati, pada foto
yang sebagian besar wajah utuh:
  cubeil             9.334 gambar, laju wajah 68%, 46.576 kotak, 6 kelas
  acne_detection_v1  1.304 gambar, laju wajah 78%, 24.264 kotak, 3 kelas

Sebelum menjanjikan perbaikan, biayanya diukur: berapa detik untuk mengekstrak
fitur GAP satu gambar, lalu berapa lama untuk seluruh rencana. Tanpa GPU, ini
penentu apakah rencananya masuk akal atau tidak.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SRC = ROOT / 'outputs/condition_v31/hardneg/ft_repaired/repaired_best.keras'
AKNE6 = ROOT / 'Dataset/lesi_langka/akne6/train'
CONTOH = 10


class L2Norm(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def main():
    co = {'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}
    try:
        from train_condition_v3 import CaffePreprocess
        co['CaffePreprocess'] = CaffePreprocess
        co['afaskin>CaffePreprocess'] = CaffePreprocess
    except Exception:
        pass
    penuh = keras.models.load_model(str(SRC), compile=False, custom_objects=co)
    gap = keras.Model(penuh.input, penuh.get_layer('l2norm').output)
    print('model GAP siap, keluaran:', gap.output_shape)

    det = SP.Landmarker(ROOT / 'outputs/models')
    # cubeil hanya 68% wajah, jadi 10 berkas pertama bisa kebetulan tanpa wajah
    # (itu yang terjadi pada percobaan pertama). Pindai sampai cukup.
    imgs = sorted((AKNE6 / 'images').glob('cubeil__*.jpg'))[:200]

    total_petak = 0
    total_wajah = 0
    t_mulai = time.time()
    for f in imgs:
        if total_wajah >= CONTOH:
            break
        im = Image.open(f).convert('RGB')
        arr = np.asarray(im)
        n, pts = det(arr)
        if n == 0:
            continue
        petak, _fw = SP.app_tiles(arr, pts, CFG)
        if not petak:
            continue
        batch = np.stack([
            np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                       dtype='float32') for (x, y, s, _r) in petak])
        gap.predict(batch, batch_size=16, verbose=0)
        total_petak += len(petak)
        total_wajah += 1
    lama = time.time() - t_mulai

    if total_wajah == 0:
        print('tidak ada wajah terdeteksi pada contoh')
        return

    per_gambar = lama / total_wajah
    per_petak = lama / max(total_petak, 1)
    print(f'\n{total_wajah} wajah, {total_petak} petak, {lama:.1f} detik')
    print(f'  {per_gambar:.2f} detik per gambar')
    print(f'  {per_petak*1000:.1f} ms per petak')

    # perkiraan untuk seluruh rencana
    rencana = {
        'cubeil 9.334 gambar': 9334,
        'cubeil 3.000 gambar (subsampling)': 3000,
        'acne_detection_v1 1.304 gambar': 1304,
        'total 5.000 gambar': 5000,
    }
    print(f'\n{"rencana":<38}{"jam":>8}')
    for nama, jml in rencana.items():
        jam = jml * per_gambar / 3600
        print(f'{nama:<38}{jam:>8.1f}')

    print('\ncatatan: gambar tanpa wajah (32% pada cubeil) tetap harus dibuka')
    print('dan dideteksi, jadi biaya sebenarnya lebih tinggi sedikit.')
    (ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom/biaya_akne6.json'
     ).write_text(json.dumps({
        'detik_per_gambar': per_gambar,
        'detik_per_petak': per_petak,
        'petak_rata2': total_petak / total_wajah,
     }, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
