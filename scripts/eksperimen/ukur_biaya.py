"""Ukur biaya satu kali lewat backbone pada petak 224 di CPU.

Keputusan latih di CPU atau Colab harus dari angka, bukan perkiraan: batas yang
disepakati dua jam. Skrip ini menjalankan model yang sekarang dipakai pada
sebagian petak nyata, lalu mengekstrapolasi ke seluruh manifest.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
MANIFEST = ROOT / 'outputs/condition_v31/hardneg/finetune_manifest.csv'

df = pd.read_csv(MANIFEST)
print('baris manifest:', len(df))
print('kolom:', list(df.columns))

path_col = next((c for c in ('path', 'file', 'tile', 'image_path') if c in df.columns), None)
if path_col is None:
    raise SystemExit('kolom path tidak ditemukan')
print('contoh path:', df[path_col].iloc[0])

import tensorflow as tf

keras_path = ROOT / 'outputs/condition_v31/hardneg/ft_repaired/condition_resnet50_repaired.keras'
print('keras ada:', keras_path.exists())

model = tf.keras.models.load_model(str(keras_path), compile=False)
print('model dimuat, output:', model.output_shape)

N = 96
batch = np.zeros((N, 224, 224, 3), dtype=np.float32)

model(batch[:8], training=False)  # pemanasan

t0 = time.time()
model(batch, training=False)
dt = time.time() - t0

per = dt / N
total = len(df)
print(f'\n{N} petak dalam {dt:.1f} s -> {per*1000:.1f} ms/petak')
print(f'ekstrapolasi {total:,} petak: {per*total/60:.1f} menit untuk satu kali lewat')
print(f'dengan 3 epoch + augmentasi: kira-kira {per*total*3/3600:.1f} jam')
