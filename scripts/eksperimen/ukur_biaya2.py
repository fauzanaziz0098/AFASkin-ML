"""Ukur biaya satu kali lewat backbone pada petak 224 di CPU.

Keputusan latih di CPU atau Colab harus dari angka, bukan perkiraan: batas yang
disepakati dua jam. Skrip ini menjalankan ResNet50 yang ada pada sejumlah petak,
lalu mengekstrapolasi ke seluruh manifest.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
MANIFEST = ROOT / 'outputs/condition_v31/hardneg/finetune_manifest.csv'

df = pd.read_csv(MANIFEST)
print('baris manifest:', len(df))

import tensorflow as tf

cands = [
    ROOT / 'outputs/condition_v3/models/ResNet50.keras',
]
keras_path = next((c for c in cands if c.exists()), None)
print('model dipakai:', keras_path)

model = tf.keras.models.load_model(str(keras_path), compile=False)
print('output:', model.output_shape)

N = 64
batch = np.random.rand(N, 224, 224, 3).astype('float32') * 255

model(batch[:8], training=False)  # pemanasan

t0 = time.time()
model(batch, training=False)
dt = time.time() - t0

per = dt / N
total = len(df)
print(f'\n{N} petak dalam {dt:.1f} s -> {per*1000:.1f} ms/petak')
print(f'ekstrapolasi {total:,} petak: {per*total/60:.1f} menit per lewat')
print(f'head-only (1 lewat + latih head): kira-kira {per*total/3600:.1f} jam')
