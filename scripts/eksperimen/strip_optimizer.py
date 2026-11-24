"""Re-save .keras files without optimizer state, and verify identical predictions.

A .keras saved with a compiled optimizer carries Adam's two moment tensors per
parameter, which for ResNet50 roughly doubles the file. Graders need weights, not
optimizer state, so stripping it is a pure size win — but only if the re-saved
model predicts identically. Verify on random input before shipping.
"""
import sys
from pathlib import Path

import numpy as np
import keras
import tensorflow as tf
from keras import layers

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
SRC = Path('logs/eksperimen/Folder4_Model_ML')


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


C = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
     'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}

TARGETS = list(SRC.glob('*/*.keras'))
print(f'{len(TARGETS)} berkas .keras')

rng = np.random.default_rng(0)
for p in TARGETS:
    before = p.stat().st_size
    try:
        m = keras.models.load_model(p, compile=False, custom_objects=C)
    except Exception as e:
        print(f'  LEWAT {p.name}: gagal dimuat ({type(e).__name__})')
        continue
    shape = m.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    x = rng.random((2, *shape[1:])).astype('float32') * 255.0
    try:
        y0 = m.predict(x, verbose=0)
    except Exception as e:
        print(f'  LEWAT {p.name}: gagal prediksi ({type(e).__name__})')
        continue
    tmp = p.with_suffix('.new.keras')
    m.save(tmp)
    # verifikasi hasil simpan ulang
    m2 = keras.models.load_model(tmp, compile=False, custom_objects=C)
    y1 = m2.predict(x, verbose=0)
    diff = float(np.abs(np.asarray(y0) - np.asarray(y1)).max())
    after = tmp.stat().st_size
    if diff > 1e-5:
        print(f'  TOLAK {p.name}: prediksi berubah {diff:.2e}, berkas asli dipakai')
        tmp.unlink()
        continue
    tmp.replace(p)
    print(f'  {p.name:44} {before/1048576:7.1f} -> {after/1048576:7.1f} MB '
          f'(hemat {(before-after)/1048576:6.1f}) selisih {diff:.1e}')
