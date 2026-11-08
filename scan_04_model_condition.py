TASK = "condition"
RUN = "condition_v2"                            # folder hasil (versi 1 tetap di outputs/condition)
DRIVE_DIR = "/content/drive/MyDrive/AFASkin"   # ubah kalau folder di Drive berbeda
ZIP_NAME = "afaskin_condition_v2.zip"

import os, json, time, zipfile, random
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")

DATA_DIR = Path("/content/data") / RUN
OUT_DIR = Path(DRIVE_DIR) / "outputs" / RUN
(OUT_DIR / "models").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

if not DATA_DIR.exists():
    with zipfile.ZipFile(Path(DRIVE_DIR) / ZIP_NAME) as z:
        z.extractall(DATA_DIR)
print("Isi dataset:", sorted(p.name for p in DATA_DIR.iterdir()))
!nvidia-smi --query-gpu=name,memory.total --format=csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
sns.set_theme(style="whitegrid")

GPU = bool(tf.config.list_physical_devices("GPU"))
if GPU:
    keras.mixed_precision.set_global_policy("mixed_float16")   # ±2x lebih cepat di T4
print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| GPU:", GPU)

def savefig(name):
    plt.tight_layout(); plt.savefig(OUT_DIR / "figures" / f"{name}.png", dpi=150, bbox_inches="tight"); plt.show()
META = json.loads((DATA_DIR / "preprocess_params.json").read_text())
CLASSES = META["condition_classes"]
CLASS_WEIGHT = {i: META["class_weight"][TASK][c] for i, c in enumerate(CLASSES)}
LOAD, CROP, BATCH = 224, None, 64
IMG = CROP or LOAD
print("Kelas:", CLASSES); print("Class weight:", CLASS_WEIGHT)

def load_split(split, shuffle):
    return keras.utils.image_dataset_from_directory(
        DATA_DIR / split, labels="inferred", label_mode="int", class_names=CLASSES,
        image_size=(LOAD, LOAD), batch_size=BATCH, shuffle=shuffle, seed=SEED)

raw = {s: load_split(s, shuffle=(s == "train")) for s in ["train", "valid", "test"]}
counts = pd.DataFrame({s: pd.Series(np.concatenate([y.numpy() for _, y in raw[s]])).value_counts().sort_index()
                       for s in raw}).set_axis(CLASSES)
display(counts.assign(total=counts.sum(axis=1)))
augment = keras.Sequential([
    layers.RandomFlip("horizontal", dtype="float32"),
    layers.RandomRotation(0.08, dtype="float32"),
    layers.RandomZoom(0.1, dtype="float32"),
    layers.RandomBrightness(0.15, value_range=(0, 255), dtype="float32"),
    layers.RandomContrast(0.15, dtype="float32"),
], name="augment")

def camera_degrade(x, p=0.4, min_side=24, max_side=160, noise=4.0):
    """Meniru patch selfie: resolusi rendah yang di-upscale + noise sensor (per batch, sebagian gambar)."""
    size = tf.shape(x)[1]
    side = tf.random.uniform([], min_side, max_side, dtype=tf.int32)
    low = tf.image.resize(x, [side, side], method="area")
    up = tf.image.resize(low, [size, size], method="bicubic")
    up = up + tf.random.normal(tf.shape(up), stddev=noise)
    m = tf.cast(tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < p, x.dtype)
    return tf.clip_by_value(m * up + (1 - m) * x, 0, 255)

def prep(ds, train):
    if CROP:  # random crop untuk train, center crop untuk valid/test
        if train:
            ds = ds.map(lambda x, y: (tf.image.random_crop(x, [tf.shape(x)[0], CROP, CROP, 3]), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(lambda x, y: (tf.image.resize_with_crop_or_pad(x, CROP, CROP), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
    if train:
        ds = ds.map(lambda x, y: (camera_degrade(tf.clip_by_value(augment(x, training=True), 0, 255)), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = prep(raw["train"], True), prep(raw["valid"], False), prep(raw["test"], False)

x, y = next(iter(train_ds))
plt.figure(figsize=(14, 4))
for i in range(min(12, len(x))):
    ax = plt.subplot(2, 6, i + 1); ax.imshow(x[i].numpy().astype("uint8")); ax.set_title(CLASSES[y[i]], fontsize=9); ax.axis("off")
plt.suptitle("Contoh batch train setelah augmentasi"); savefig("augmented_batch")
@keras.saving.register_keras_serializable(package="afaskin")
class CaffePreprocess(layers.Layer):
    """Preprocessing ResNet50 (mode caffe): RGB→BGR lalu dikurangi rata-rata ImageNet."""
    def call(self, x):
        mean = tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)
        return x[..., ::-1] - mean

def head(x, n, dropout=0.3):
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(n, activation="softmax", dtype="float32", name="pred")(x)  # float32 untuk stabilitas

def build_mobilenetv2(n):
    inp = keras.Input((IMG, IMG, 3), name="image")
    x = layers.Rescaling(1 / 127.5, offset=-1, name="preprocess")(inp)          # ke rentang [-1, 1]
    base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_tensor=x)
    base.trainable = False
    return keras.Model(inp, head(base.output, n), name="MobileNetV2"), base, "out_relu"

def build_resnet50(n):
    inp = keras.Input((IMG, IMG, 3), name="image")
    x = CaffePreprocess(name="preprocess")(inp)
    base = keras.applications.ResNet50(include_top=False, weights="imagenet", input_tensor=x)
    base.trainable = False
    return keras.Model(inp, head(base.output, n), name="ResNet50"), base, "conv5_block3_out"

def build_custom_cnn(n):
    inp = keras.Input((IMG, IMG, 3), name="image")
    x = layers.Rescaling(1 / 255, name="preprocess")(inp)
    for i, f in enumerate([32, 64, 128, 256]):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU(name=f"block{i+1}_out")(x)
        x = layers.MaxPooling2D()(x)
    return keras.Model(inp, head(x, n, dropout=0.4), name="CustomCNN"), None, "block4_out"

BUILDERS = {"MobileNetV2": build_mobilenetv2, "ResNet50": build_resnet50, "CustomCNN": build_custom_cnn}
for name, fn in BUILDERS.items():
    m, _, _ = fn(len(CLASSES)); print(f"{name:12s} parameter: {m.count_params():>12,}"); del m
keras.backend.clear_session()
HEAD_EPOCHS, FINE_EPOCHS, CUSTOM_EPOCHS, FINE_LAYERS = 8, 12, 30, 40

def callbacks(name, patience):
    return [keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=max(2, patience // 2), min_lr=1e-7),
            keras.callbacks.ModelCheckpoint(str(OUT_DIR / "models" / f"{name}.keras"), monitor="val_loss",
                                            save_best_only=True)]

def compile_(m, lr):
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

def train(name):
    path = OUT_DIR / "models" / f"{name}.keras"
    hist_path = OUT_DIR / f"history_{name}.json"
    if path.exists() and hist_path.exists():
        print(f"{name}: sudah ada di Drive, dimuat tanpa training ulang")
        return keras.models.load_model(path), json.loads(hist_path.read_text())
    model, base, _ = BUILDERS[name](len(CLASSES))
    t0, hist = time.time(), {}
    if base is None:   # Custom CNN: satu tahap
        compile_(model, 1e-3)
        h = model.fit(train_ds, validation_data=val_ds, epochs=CUSTOM_EPOCHS, class_weight=CLASS_WEIGHT,
                      callbacks=callbacks(name, 8))
        hist = {k: list(map(float, v)) for k, v in h.history.items()}; hist["fine_start"] = None
    else:              # transfer learning: head dulu, lalu fine-tuning
        compile_(model, 1e-3)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS, class_weight=CLASS_WEIGHT,
                       callbacks=callbacks(name, 4))
        base.trainable = True
        for l in base.layers[:-FINE_LAYERS]:
            l.trainable = False
        for l in base.layers:          # BatchNorm tetap beku agar statistik ImageNet tidak rusak
            if isinstance(l, layers.BatchNormalization):
                l.trainable = False
        compile_(model, 1e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=FINE_EPOCHS, class_weight=CLASS_WEIGHT,
                       callbacks=callbacks(name, 5))
        hist = {k: list(map(float, h1.history[k] + h2.history[k])) for k in h1.history}
        hist["fine_start"] = len(h1.history["loss"])
    hist["train_seconds"] = time.time() - t0
    model.save(path); hist_path.write_text(json.dumps(hist))
    return model, hist
MODELS, HISTS = globals().get("MODELS", {}), globals().get("HISTS", {})
MODELS["MobileNetV2"], HISTS["MobileNetV2"] = train("MobileNetV2")
MODELS, HISTS = globals().get("MODELS", {}), globals().get("HISTS", {})
MODELS["ResNet50"], HISTS["ResNet50"] = train("ResNet50")
MODELS, HISTS = globals().get("MODELS", {}), globals().get("HISTS", {})
MODELS["CustomCNN"], HISTS["CustomCNN"] = train("CustomCNN")
fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), sharex="col")
for j, (name, h) in enumerate(HISTS.items()):
    for i, (m, lbl) in enumerate([("loss", "Loss"), ("accuracy", "Accuracy")]):
        ax = axes[i, j]; ax.plot(h[m], label="train"); ax.plot(h["val_" + m], label="valid")
        if h.get("fine_start"):
            ax.axvline(h["fine_start"] - 0.5, color="gray", ls="--", label="mulai fine-tune")
        ax.set_title(f"{name} — {lbl}"); ax.legend(); ax.set_xlabel("epoch")
savefig("training_curves")
gap = pd.DataFrame({n: {"train_acc_akhir": h["accuracy"][-1], "val_acc_akhir": h["val_accuracy"][-1],
                        "selisih": h["accuracy"][-1] - h["val_accuracy"][-1], "epoch": len(h["loss"]),
                        "waktu_training_menit": h["train_seconds"] / 60} for n, h in HISTS.items()}).T.round(3)
gap
y_test = np.concatenate([y.numpy() for _, y in test_ds])
y_val = np.concatenate([y.numpy() for _, y in val_ds])

def latency_ms(model, n=50):
    x = tf.random.uniform((1, IMG, IMG, 3), 0, 255)
    model(x, training=False)
    t0 = time.perf_counter()
    for _ in range(n): model(x, training=False)
    return (time.perf_counter() - t0) / n * 1000

TEST_FILES = np.array(raw["test"].file_paths)
IS_SELFIE = np.array([Path(f).name.startswith("s_") for f in TEST_FILES])   # patch selfie (acne-new)
print("Test:", len(TEST_FILES), "patch | selfie:", IS_SELFIE.sum(), "| acne9:", (~IS_SELFIE).sum())

def f1_on(mask, pred):
    return precision_recall_fscore_support(y_test[mask], pred[mask], average="macro", zero_division=0,
                                           labels=np.unique(y_test[mask]))[2] if mask.any() else np.nan

rows, PROBS = [], {}
for name, model in MODELS.items():
    p_test = model.predict(test_ds, verbose=0); p_val = model.predict(val_ds, verbose=0)
    PROBS[name] = {"test": p_test, "val": p_val}
    np.save(OUT_DIR / f"probs_test_{name}.npy", p_test); np.save(OUT_DIR / f"probs_val_{name}.npy", p_val)
    pred = p_test.argmax(1)
    pm, rm, fm, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred), "Precision (macro)": pm,
                 "Recall (macro)": rm, "F1 (macro)": fm, "F1 (weighted)": fw,
                 "F1 selfie (macro)": f1_on(IS_SELFIE, pred), "F1 acne9 (macro)": f1_on(~IS_SELFIE, pred),
                 "ROC-AUC (macro OvR)": roc_auc_score(y_test, p_test, multi_class="ovr", average="macro"),
                 "Parameter (juta)": model.count_params() / 1e6,
                 "Ukuran .keras (MB)": (OUT_DIR / "models" / f"{name}.keras").stat().st_size / 1e6,
                 "Latensi 1 gambar (ms)": latency_ms(model)})
np.save(OUT_DIR / "y_test.npy", y_test); np.save(OUT_DIR / "y_val.npy", y_val)
results = pd.DataFrame(rows).set_index("Model").round(4)
results.to_csv(OUT_DIR / "comparison_test.csv")
results
ax = results[["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]].plot.bar(figsize=(9, 4), rot=0)
ax.set_ylim(0, 1); ax.set_title("Perbandingan performa model pada data test"); ax.legend(loc="lower right")
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7)
savefig("comparison_metrics")
for name in MODELS:
    pred = PROBS[name]["test"].argmax(1)
    print(f"===== {name} =====")
    print(classification_report(y_test, pred, target_names=CLASSES, digits=3, zero_division=0))
    rep = pd.DataFrame(classification_report(y_test, pred, target_names=CLASSES, output_dict=True, zero_division=0)).T
    rep.to_csv(OUT_DIR / f"classification_report_{name}.csv")

n = len(CLASSES); fig, axes = plt.subplots(1, 3, figsize=(6 * 3, 5 + n * 0.12))
for ax, name in zip(axes, MODELS):
    cm = confusion_matrix(y_test, PROBS[name]["test"].argmax(1), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES,
                ax=ax, cbar=False, annot_kws={"size": 8 if n > 5 else 11})
    ax.set_title(f"{name} (dinormalisasi per kelas asli)"); ax.set_xlabel("prediksi"); ax.set_ylabel("label asli")
savefig("confusion_matrices")
best_f1 = results["F1 (macro)"].idxmax()
p = PROBS[best_f1]["test"]
plt.figure(figsize=(6.5, 5.5))
for i, c in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_test == i, p[:, i])
    plt.plot(fpr, tpr, label=f"{c} (AUC {roc_auc_score(y_test == i, p[:, i]):.2f})")
plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title(f"ROC per kelas — {best_f1}"); plt.legend(fontsize=8)
savefig("roc_best")
test_files = TEST_FILES
pred = PROBS[best_f1]["test"].argmax(1); conf = PROBS[best_f1]["test"].max(1)
wrong = np.where(pred != y_test)[0]
wrong = wrong[np.argsort(-conf[wrong])][:16]   # kesalahan dengan keyakinan tertinggi
plt.figure(figsize=(16, 9))
for k, i in enumerate(wrong):
    ax = plt.subplot(3, 6, k + 1)
    ax.imshow(keras.utils.load_img(test_files[i], target_size=(IMG, IMG)))
    ax.set_title(f"asli: {CLASSES[y_test[i]]}\nprediksi: {CLASSES[pred[i]]} ({conf[i]:.2f})", fontsize=8); ax.axis("off")
plt.suptitle(f"Kesalahan prediksi paling yakin — {best_f1}"); savefig("misclassified")
LAST_CONV = {"MobileNetV2": "out_relu", "ResNet50": "conv5_block3_out", "CustomCNN": "block4_out"}

def gradcam(model, img, conv_name):
    grad_model = keras.Model(model.inputs, [model.get_layer(conv_name).output, model.output])
    with tf.GradientTape() as tape:
        conv, preds = grad_model(img[None], training=False)
        top = tf.argmax(preds[0]); score = preds[:, top]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * w, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], (IMG, IMG)).numpy()[..., 0], int(top)

try:
    idx = np.random.default_rng(0).choice(len(test_files), 6, replace=False)
    fig, axes = plt.subplots(2, 6, figsize=(16, 5.6))
    for k, i in enumerate(idx):
        img = keras.utils.img_to_array(keras.utils.load_img(test_files[i], target_size=(IMG, IMG)))
        cam, top = gradcam(MODELS[best_f1], tf.constant(img), LAST_CONV[best_f1])
        axes[0, k].imshow(img.astype("uint8")); axes[0, k].set_title(f"asli: {CLASSES[y_test[i]]}", fontsize=8)
        axes[1, k].imshow(img.astype("uint8")); axes[1, k].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, k].set_title(f"prediksi: {CLASSES[top]}", fontsize=8)
        for a in axes[:, k]: a.axis("off")
    savefig("gradcam_best")
except Exception as e:
    print("Grad-CAM dilewati:", e)
KEY = "F1 selfie (macro)"
cmp = results[["Accuracy", "F1 (macro)", KEY, "F1 acne9 (macro)", "ROC-AUC (macro OvR)", "Parameter (juta)", "Ukuran .keras (MB)", "Latensi 1 gambar (ms)"]]
display(cmp.sort_values(KEY, ascending=False))
# Aturan: kalau F1 selfie MobileNetV2 hanya selisih <= 0.02 dari yang terbaik, pilih MobileNetV2 (lebih ringan)
best = results[KEY].idxmax()
CHOSEN = "MobileNetV2" if results.loc[best, KEY] - results.loc["MobileNetV2", KEY] <= 0.02 else best
print(f"{KEY} terbaik:", best, "| model yang dipilih untuk aplikasi:", CHOSEN)
chosen = MODELS[CHOSEN]
chosen.save(OUT_DIR / "models" / f"best_{TASK}.keras")
try:
    conv = tf.lite.TFLiteConverter.from_keras_model(chosen)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    (OUT_DIR / "models" / f"best_{TASK}.tflite").write_bytes(tfl)
    print(f"TFLite: {len(tfl) / 1e6:.1f} MB")
except Exception as e:
    print("Konversi TFLite gagal (model .keras tetap tersimpan):", e)

(OUT_DIR / "model_info.json").write_text(json.dumps({
    "task": TASK, "run": RUN, "chosen_model": CHOSEN, "selection_metric": KEY, "classes": CLASSES, "input_size": IMG,
    "input_note": "RGB 0-255, preprocessing ada di dalam model" + (f"; resize ke {LOAD} lalu center crop {CROP}" if CROP else ""),
    "test_metrics": results.loc[CHOSEN].to_dict()}, indent=2))
print("Tersimpan di", OUT_DIR)