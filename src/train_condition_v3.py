"""Latih model kondisi kulit versi 3 (condition_v3) dan laporkan metriknya.

Mengikuti notebook 04: tiga arsitektur (MobileNetV2, ResNet50, CustomCNN),
transfer learning dua tahap, augmentasi + penurunan kualitas kamera HP.
Perbedaannya: dataset condition_v3 (patch skala aplikasi + sumber baru) dan
metrik dievaluasi per kelas termasuk F1 macro & AUC.

Hasil: outputs/condition_v3/models/<nama>.keras + metrics.json
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C

RUN = "condition_v3"
DATA_DIR = C.PROCESSED_DIR / RUN
OUT_DIR = C.ROOT / "outputs" / RUN
ZIP_NAME = "afaskin_condition_v3.zip"

SEED = 42
LOAD, BATCH = 224, 256
HEAD_EPOCHS, FINE_EPOCHS, CUSTOM_EPOCHS, FINE_LAYERS = 4, 8, 24, 40
ONLY = sys.argv[1].split(",") if len(sys.argv) > 1 else None


def ensure_data() -> None:
    if DATA_DIR.exists():
        return
    with zipfile.ZipFile(C.PROCESSED_DIR / ZIP_NAME) as z:
        z.extractall(DATA_DIR)


def load_split(split: str, shuffle: bool):
    return keras.utils.image_dataset_from_directory(
        DATA_DIR / split, labels="inferred", label_mode="int",
        class_names=CLASSES, image_size=(LOAD, LOAD), batch_size=BATCH,
        shuffle=shuffle, seed=SEED)


def camera_degrade(x, p=0.4, min_side=24, max_side=160, noise=4.0):
    """Meniru patch selfie: resolusi rendah yang di-upscale + noise sensor."""
    size = tf.shape(x)[1]
    side = tf.random.uniform([], min_side, max_side, dtype=tf.int32)
    low = tf.image.resize(x, [side, side], method="area")
    up = tf.image.resize(low, [size, size], method="bicubic")
    up = up + tf.random.normal(tf.shape(up), stddev=noise)
    m = tf.cast(tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < p, x.dtype)
    return tf.clip_by_value(m * up + (1 - m) * x, 0, 255)


def prep(ds, train: bool):
    if train:
        ds = ds.map(lambda x, y: (camera_degrade(tf.clip_by_value(augment(x, training=True), 0, 255)), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


@keras.utils.register_keras_serializable(package="afaskin")
class CaffePreprocess(layers.Layer):
    def call(self, x):
        mean = tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)
        return x[..., ::-1] - mean


def head(x, n, dropout=0.3):
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(n, activation="softmax", dtype="float32", name="pred")(x)


def build_mobilenetv2(n):
    inp = keras.Input((LOAD, LOAD, 3), name="image")
    x = layers.Rescaling(1 / 127.5, offset=-1, name="preprocess")(inp)
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x)
    base.trainable = False
    return keras.Model(inp, head(base.output, n), name="mobilenetv2"), base


def build_resnet50(n):
    inp = keras.Input((LOAD, LOAD, 3), name="image")
    x = CaffePreprocess()(inp)
    base = keras.applications.ResNet50(include_top=False, weights="imagenet", input_tensor=x)
    base.trainable = False
    return keras.Model(inp, head(base.output, n), name="resnet50"), base


def build_custom(n):
    def block(x, f, name):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"{name}_c")(x)
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
        return layers.Activation("relu", name=f"{name}_a")(x)

    inp = keras.Input((LOAD, LOAD, 3), name="image")
    x = layers.Rescaling(1 / 255.0)(inp)
    for i, f in enumerate((32, 64, 128, 256)):
        x = block(x, f, f"block{i}")
        x = layers.MaxPooling2D(name=f"block{i}_p")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n, activation="softmax", dtype="float32", name="pred")(x)
    return keras.Model(inp, out, name="custom_cnn"), None


BUILDERS = {"MobileNetV2": build_mobilenetv2, "ResNet50": build_resnet50, "CustomCNN": build_custom}


def callbacks(name, patience):
    (OUT_DIR / "models").mkdir(parents=True, exist_ok=True)
    return [keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3,
                                              patience=max(2, patience // 2), min_lr=1e-7),
            keras.callbacks.ModelCheckpoint(str(OUT_DIR / "models" / f"{name}.keras"),
                                            monitor="val_loss", save_best_only=True)]


def compile_(m, lr):
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])


def evaluate(model, ds) -> dict:
    ys, ps = [], []
    for x, y in ds:
        ys.append(y.numpy())
        ps.append(model.predict(x, verbose=0))
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    yt = np.eye(len(CLASSES))[y]
    m = p.sum(axis=1, keepdims=True)
    p = np.divide(p, m, out=np.zeros_like(p), where=m > 0)
    pred = p.argmax(axis=1)
    acc = float((pred == y).mean())
    per = {}
    for i, c in enumerate(CLASSES):
        tp = int(((pred == i) & (y == i)).sum())
        fp = int(((pred == i) & (y != i)).sum())
        fn = int(((pred != i) & (y == i)).sum())
        tn = int(((pred != i) & (y != i)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"support": int((y == i).sum()), "precision": round(prec, 4),
                  "recall": round(rec, 4), "f1": round(f1, 4),
                  "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    f1m = float(np.mean([per[c]["f1"] for c in CLASSES]))
    # AUC one-vs-rest (macro) pada kelas yang ada labelnya
    aucs = {}
    try:
        from sklearn.metrics import roc_auc_score
        for i, c in enumerate(CLASSES):
            if yt[:, i].sum() == 0 or yt[:, i].sum() == len(y):
                continue
            aucs[c] = round(float(roc_auc_score(yt[:, i], p[:, i])), 4)
    except Exception:
        pass
    macro_auc = float(np.mean(list(aucs.values()))) if aucs else 0.0
    return {"accuracy": round(acc, 4), "f1_macro": round(f1m, 4),
            "auc_macro_ovr": round(macro_auc, 4), "auc_per_class": aucs,
            "per_class": per}


def train(name, class_weight):
    path = OUT_DIR / "models" / f"{name}.keras"
    model, base = BUILDERS[name](len(CLASSES))
    t0, hist = time.time(), {}
    if base is None:
        compile_(model, 1e-3)
        h = model.fit(train_ds, validation_data=val_ds, epochs=CUSTOM_EPOCHS,
                      class_weight=class_weight, callbacks=callbacks(name, 8))
        hist = {k: list(map(float, v)) for k, v in h.history.items()}
        hist["fine_start"] = None
    else:
        compile_(model, 1e-3)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
                       class_weight=class_weight, callbacks=callbacks(name, 4))
        base.trainable = True
        for l in base.layers[:-FINE_LAYERS]:
            l.trainable = False
        for l in base.layers:
            if isinstance(l, layers.BatchNormalization):
                l.trainable = False
        compile_(model, 1e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=FINE_EPOCHS,
                       class_weight=class_weight, callbacks=callbacks(name, 5))
        hist = {k: list(map(float, h1.history[k]) + h2.history[k]) for k in h1.history}
        hist["fine_start"] = len(h1.history["loss"])
    hist["seconds"] = round(time.time() - t0, 1)
    (OUT_DIR / f"history_{name}.json").write_text(json.dumps(hist, indent=2))
    metrics = evaluate(model, test_ds)
    metrics["history"] = {"best_val_loss": round(min(hist.get("val_loss", [9])), 4),
                          "seconds": hist["seconds"], "fine_start": hist.get("fine_start")}
    return model, metrics


def main() -> None:
    global CLASSES, augment, train_ds, val_ds, test_ds
    ensure_data()
    meta = json.loads((DATA_DIR / "preprocess_params.json").read_text())
    CLASSES = meta["condition_classes"]
    print("Kelas:", CLASSES)

    counts = pd.Series({s: sum(1 for _ in (DATA_DIR / s).glob("*/*")) for s in
                        ["train", "valid", "test"]})
    total = counts.sum()
    class_counts = {}
    for s in ["train", "valid", "test"]:
        for c in CLASSES:
            n = len(list((DATA_DIR / s / c).glob("*")))
            class_counts[c] = class_counts.get(c, 0) + n
    class_weight = {i: round(total / (len(CLASSES) * max(1, class_counts.get(c, 1))), 2)
                    for i, c in enumerate(CLASSES)}
    print("Jumlah:", counts.to_dict(), "| class weight:", class_weight)

    augment = keras.Sequential([
        layers.RandomFlip("horizontal", dtype="float32"),
        layers.RandomRotation(0.08, dtype="float32"),
        layers.RandomZoom(0.1, dtype="float32"),
        layers.RandomBrightness(0.15, value_range=(0, 255), dtype="float32"),
        layers.RandomContrast(0.15, dtype="float32"),
    ], name="augment")

    raw = {s: load_split(s, s == "train") for s in ["train", "valid", "test"]}
    train_ds, val_ds, test_ds = prep(raw["train"], True), prep(raw["valid"], False), prep(raw["test"], False)

    results = {}
    names = ONLY or ["ResNet50", "MobileNetV2", "CustomCNN"]
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        model, metrics = train(name, class_weight)
        results[name] = metrics
        print(f"{name}: acc={metrics['accuracy']} f1m={metrics['f1_macro']} "
              f"auc={metrics['auc_macro_ovr']}")

    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    print("\nRingkasan:")
    for name, m in results.items():
        print(f"  {name:12s} acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f} "
              f"auc={m['auc_macro_ovr']:.4f}")


if __name__ == "__main__":
    main()
