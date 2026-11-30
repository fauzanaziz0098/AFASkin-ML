"""Ukur biaya satu kali lewat backbone pada petak 224 di CPU.

Keputusan latih di CPU atau Colab harus dari angka, bukan perkiraan: batas yang
disepakati dua jam. Skrip ini menjalankan ResNet50 pada sejumlah petak acak,
lalu mengekstrapolasi ke seluruh manifest.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))

from train_condition_v3 import CaffePreprocess  # noqa: E402

import keras  # noqa: E402

df = pd.read_csv(ROOT / 'outputs/condition_v31/hardneg/finetune_manifest.csv')
print('baris manifest:', len(df))

keras_path = ROOT / 'outputs/condition_v3/models/ResNet50.keras'
model = keras.models.load_model(
    str(keras_path), compile=False, custom_objects={'CaffePreprocess': CaffePreprocess}
)
print('output:', model.output_shape)

N = 64
batch = (np.random.rand(N, 224, 224, 3) * 255).astype('float32')
model(batch[:8], training=False)  # pemanasan

t0 = time.time()
model(batch, training=False)
dt = time.time() - t0

per = dt / N
total = len(df)
print(f'\n{N} petak dalam {dt:.1f} s -> {per*1000:.1f} ms/petak')
print(f'ekstrapolasi {total:,} petak: {per*total/60:.1f} menit per lewat')
print(f'jika butuh 1 lewat saja: kira-kira {per*total/3600:.2f} jam')
