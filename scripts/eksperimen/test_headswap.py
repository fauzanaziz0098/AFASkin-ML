"""Run the notebook's head-swap cell locally, on the real base model.

This is the riskiest edit: if weight inheritance is wrong the notebook fails on
Colab after GPU time is already spent. Verify the shapes, that old classes keep
their weights, and that the new class starts from zero without breaking output.
"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from keras import Model

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
BASE_MODEL = ROOT / 'outputs/condition_v31/condition_resnet50_v31.keras'
CLS = ["Acne", "Bekas", "Birthmark", "Blackhead", "Cysts", "Milium",
       "Papular", "Purulent", "Scars", "Whitehead", "Clear"]


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {"CaffePreprocess": CaffePreprocess, "L2Norm": L2Norm,
          "afaskin>CaffePreprocess": CaffePreprocess, "afaskin>L2Norm": L2Norm}

base = keras.models.load_model(BASE_MODEL, compile=False, custom_objects=CUSTOM)
print("model dasar", f"{base.count_params():,}", "| keluaran", base.output_shape)

CLS_BASE = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
            "Purulent", "Scars", "Whitehead", "Clear"]

if base.output_shape[-1] == len(CLS):
    model = base
    print("model dasar sudah 11 kelas")
else:
    body = Model(base.input, base.get_layer("l2norm").output)
    h = body.output
    for name in ("dense", "dropout", "dense_1", "dropout_1"):
        h = base.get_layer(name)(h)
    out = layers.Dense(len(CLS), activation="softmax", name="dense_2")(h)
    model = Model(body.input, out)

    for name in ("dense", "dense_1"):
        model.get_layer(name).set_weights(base.get_layer(name).get_weights())
    old_w, old_b = base.get_layer("dense_2").get_weights()
    new_w = np.zeros((old_w.shape[0], len(CLS)), np.float32)
    new_b = np.zeros(len(CLS), np.float32)
    for j, c in enumerate(CLS):
        if c in CLS_BASE:
            k = CLS_BASE.index(c)
            new_w[:, j] = old_w[:, k]
            new_b[j] = old_b[k]
    model.get_layer("dense_2").set_weights([new_w, new_b])
    print("kelas baru tanpa bobot warisan:", [c for c in CLS if c not in CLS_BASE])

print("parameter", f"{model.count_params():,}", "| keluaran", model.output_shape)

assert model.output_shape[-1] == 11, model.output_shape

# --- 1. bobot kelas lama harus identik dengan model dasar ---
bw = base.get_layer("dense_2").get_weights()
nw = model.get_layer("dense_2").get_weights()
for j, c in enumerate(CLS):
    if c in CLS_BASE:
        k = CLS_BASE.index(c)
        assert np.array_equal(nw[0][:, j], bw[0][:, k]), c
        assert np.array_equal(nw[1][j], bw[1][k]), c
print("OK  bobot 10 kelas lama terwarisi persis")

# --- 2. kelas Bekas harus nol, dan tidak mengganggu prediksi lama ---
j_bekas = CLS.index("Bekas")
assert np.all(nw[0][:, j_bekas] == 0) and nw[1][j_bekas] == 0
print("OK  kolom Bekas mulai dari nol")

# --- 3. uji bobot kepala langsung, tanpa jaringan gambar ---
bw0, bw1 = base.get_layer("dense").get_weights()
nw0, nw1 = model.get_layer("dense").get_weights()
assert np.array_equal(bw0, nw0) and np.array_equal(bw1, nw1)
bw0, bw1 = base.get_layer("dense_1").get_weights()
nw0, nw1 = model.get_layer("dense_1").get_weights()
assert np.array_equal(bw0, nw0) and np.array_equal(bw1, nw1)
print("OK  Dense dan Dense_1 terwarisi persis")

# kelas lama pada lapisan keluaran: nilai identik
bw2, nw2 = bw, nw
for j, c in enumerate(CLS):
    if c in CLS_BASE:
        k = CLS_BASE.index(c)
        assert np.array_equal(nw2[0][:, j], bw2[0][:, k]), c
print("OK  kolom 10 kelas lama identik")

# simulasi numerik: vektor aktivasi acak melewati kepala lama vs baru
rng = np.random.default_rng(0)
h = rng.normal(size=(16, 2048)).astype(np.float32)

def run(head_layers, final):
    z = h
    for layer in head_layers:
        z = layer(z)
    return final(z).numpy()

old_hidden = [base.get_layer("dense"), base.get_layer("dense_1")]
new_hidden = [model.get_layer("dense"), model.get_layer("dense_1")]
p_old = run(old_hidden, base.get_layer("dense_2"))
p_new = run(new_hidden, model.get_layer("dense_2"))

print("bentuk probs:", p_old.shape, p_new.shape)
mapping = [CLS.index(c) for c in CLS_BASE]
diff = float(np.abs(p_old - p_new[:, mapping]).max())
print(f"selisih maksimum kelas lama: {diff:.8f}")
assert diff < 1e-5, diff
print("OK  prediksi 10 kelas lama tidak berubah")

print("Bekas maksimum:", float(p_new[:, j_bekas].max()))
assert p_new[:, j_bekas].max() < 1e-6

# --- 4. bisa dikompilasi dan dilatih pada fitur GAP lewat kepala saja ---
inp = keras.Input((2048,))
z = model.get_layer("dense")(inp)
z = model.get_layer("dense_1")(z)
z = model.get_layer("dense_2")(z)
head = keras.Model(inp, z)
head.compile(optimizer=keras.optimizers.Adam(1e-4),
             loss=keras.losses.SparseCategoricalCrossentropy(), metrics=["accuracy"])
y = np.array([1] * 32 + [0] * 32)
head.fit(h[:64] if len(h) >= 64 else np.repeat(h, 4, axis=0)[:64], y, epochs=1,
         batch_size=32, verbose=0)
print("OK  satu epoch latih pada kepala berjalan")

print("\nSEMUA UJI LULUS — sel penggantian kepala aman dijalankan di Colab")
