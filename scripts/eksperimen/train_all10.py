"""Train a 10-class head on app-geometry tiles that cover all classes, and compare
against the deployed head on the SAME features.

Why this shape: six classes have no selfie-regime training data, so their scores
come from a domain they will never meet at inference. acne9 supplies app-geometry
tiles for all nine lesion classes, so the head can finally learn each class at the
scale the app uses.

Fair comparison: extract features once from the deployed backbone, then score both
the deployed head and the new head on the identical held-out features. Any
difference is the head, not the feature extractor or the split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
NEW = HN / 'tiles_acne9'
OUT = HN / 'head10_all'
OUT.mkdir(exist_ok=True)

CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
          'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}


def gap_features(model, paths, batch=96):
    feat = keras.Model(model.input, model.layers[
        max(i for i, l in enumerate(model.layers) if l.name in ('l2norm', 'gap'))].output)
    out = []
    for i in range(0, len(paths), batch):
        arr = []
        for p in paths[i:i + batch]:
            try:
                arr.append(np.asarray(Image.open(p).convert('RGB').resize((224, 224)), np.float32))
            except Exception:
                arr.append(np.zeros((224, 224, 3), np.float32))
        out.append(feat.predict(np.stack(arr), batch_size=batch, verbose=0))
        if (i // batch) % 20 == 0:
            print(f'  fitur {i}/{len(paths)}', flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=25)
    args = ap.parse_args()

    deployed = keras.models.load_model(ROOT / 'outputs/condition_v31/hardneg/ft_repaired/repaired_ep1.keras',
                                       compile=False, custom_objects=CUSTOM)
    print('model terdeploy:', deployed.output_shape)

    # --- 1. petak acne9 (semua kelas, geometri aplikasi) ---
    idx = pd.read_csv(NEW / 'index.csv')
    print('petak acne9:', len(idx), '|', idx.label.value_counts().to_dict())
    paths = [NEW / 'img' / n for n in idx.name]
    cache = OUT / 'gap_acne9.npz'
    if cache.is_file():
        F9 = np.load(cache)['F']
    else:
        F9 = gap_features(deployed, paths)
        np.savez_compressed(cache, F=F9)
        print('fitur acne9 tersimpan', F9.shape)

    # --- 2. petak acnenew (fitur sudah ter-cache) ---
    F7 = np.load(AUD / 'gap_tiles.npz')['F']
    tl7 = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
    print('petak acnenew:', len(tl7))

    X = np.vstack([F7, F9])
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
    y = np.array([CLS.index(l) for l in list(tl7.label) + list(idx.label)])
    sp = np.array(['acnenew_' + s for s in tl7.split] + ['acne9_' + s for s in idx.split])
    grp = np.array(['acnenew'] * len(tl7) + ['acne9'] * len(idx))

    tr = (sp == 'acnenew_train') | (sp == 'acne9_train')
    va = (sp == 'acnenew_valid') | (sp == 'acne9_valid')
    te9 = sp == 'acne9_test'
    te7 = sp == 'acnenew_test'
    print(f'train {tr.sum()} valid {va.sum()} | uji acne9 {te9.sum()} uji acnenew {te7.sum()}')

    # --- 3. kepala terdeploy sebagai pembanding (pada fitur yang sama) ---
    hd = keras.Model(deployed.input, deployed.layers[
        max(i for i, l in enumerate(deployed.layers) if l.name in ('l2norm', 'gap'))].output)
    head_old = keras.Model(hd.input, deployed.layers[-1].output)
    P_old = head_old.predict(X, batch_size=1024, verbose=0)

    # --- 4. kepala baru ---
    cw = compute_class_weight('balanced', classes=np.unique(y[tr]), y=y[tr])
    cw_map = {int(i): float(w) for i, w in zip(np.unique(y[tr]), cw)}
    print('class weight:', {CLS[i]: round(w, 2) for i, w in cw_map.items()})

    inp = keras.Input((X.shape[1],))
    h = layers.Dense(512, activation='relu')(inp)
    h = layers.Dropout(0.3)(h)
    h = layers.Dense(256, activation='relu')(h)
    h = layers.Dropout(0.2)(h)
    o = layers.Dense(len(CLS), activation='softmax')(h)
    m = keras.Model(inp, o)
    m.compile(keras.optimizers.Adam(5e-4), 'sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=args.epochs, batch_size=512,
          class_weight=cw_map, verbose=2,
          callbacks=[keras.callbacks.EarlyStopping('val_accuracy', patience=5,
                                                  restore_best_weights=True)])
    P_new = m.predict(X, batch_size=1024, verbose=0)
    m.save(OUT / 'head10_all.keras')

    # --- 5. laporan per kelas, dua domain ---
    def report(P, tag, sel, name):
        yy, pp = y[sel], P[sel].argmax(1)
        print(f'\n=== {name} | {tag}: akurasi {(yy==pp).mean():.3f} '
              f'F1 makro {f1_score(yy, pp, average="macro"):.3f}')
        for i, c in enumerate(CLS):
            n = int((yy == i).sum())
            if n < 5:
                continue
            f1 = f1_score(yy == i, pp == i)
            rec = (pp[yy == i] == i).mean()
            print(f'  {c:10} n={n:5} F1 {f1:.3f} benar {100*rec:5.1f}%')

    report(P_old, 'terdeploy', te9, 'ACNE9 (semua kelas, domain aplikasi)')
    report(P_new, 'kepala baru', te9, 'ACNE9 (semua kelas, domain aplikasi)')
    report(P_old, 'terdeploy', te7, 'ACNENEW (domain selfie)')
    report(P_new, 'kepala baru', te7, 'ACNENEW (domain selfie)')

    json.dump({'f1_makro_acne9_lama': float(f1_score(y[te9], P_old[te9].argmax(1), average='macro')),
               'f1_makro_acne9_baru': float(f1_score(y[te9], P_new[te9].argmax(1), average='macro')),
               'f1_makro_acnenew_lama': float(f1_score(y[te7], P_old[te7].argmax(1), average='macro')),
               'f1_makro_acnenew_baru': float(f1_score(y[te7], P_new[te7].argmax(1), average='macro'))},
              open(OUT / 'ringkasan.json', 'w'), indent=1)
    print('\ntersimpan', OUT)


if __name__ == '__main__':
    main()
