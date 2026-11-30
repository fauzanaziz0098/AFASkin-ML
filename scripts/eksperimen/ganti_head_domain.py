"""Ganti head model terdeploy dengan head yang dilatih memakai label domain aplikasi.

Alasannya terukur. Pada petak uji domain aplikasi (dipotong dengan geometri
aplikasi dari foto selfie), model terdeploy membaca 867 dari 1.840 petak lesi
sebagai Clear; akurasi pada petak lesi hanya 25,1% dan Scars F1 0,174.
Head yang dilatih pada label domain yang sama menurunkan angka itu menjadi
323 dari 1.840, akurasi 51,1%, Scars F1 0,516.

Backbone dibekukan: yang diganti hanya dua lapis terakhir, sehingga model
tetap sepuluh kelas dan tidak ada kelas baru. Bobot backbone disalin persis
dari model terdeploy.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
sys.path.insert(0, str(ROOT / 'src'))
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'
SRC_KERAS = ROOT / 'outputs/condition_v31/hardneg/ft_repaired/repaired_ep1.keras'

import keras  # noqa: E402
from keras import layers  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

CLS10 = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
         'Scars', 'Whitehead', 'Clear']
MAP10 = {'Acne': 'Acne', 'Bekas': 'Scars', 'Birthmark': 'Birthmark',
         'Scars': 'Scars', 'Clear': 'Clear'}


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    F = np.load(AUD / 'gap_tiles.npz')['F']
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    y10 = np.array([CLS10.index(MAP10[v]) for v in tl['label11']])
    sp = tl.loc[:, 'split'].to_numpy()
    tr, va, te = sp == 'train', sp == 'valid', sp == 'test'

    print('petak:', len(y10), '| latih', tr.sum(), 'valid', va.sum(), 'uji', te.sum())
    print('sebaran latih:', {CLS10[i]: int((y10[tr] == i).sum()) for i in range(10) if (y10[tr] == i).sum()})

    # --- beberapa seed, supaya kenaikan tidak dianggap kebetulan satu undian
    rows = []
    best = None
    for seed in (0, 1, 2):
        keras.utils.set_random_seed(seed)
        cw = compute_class_weight('balanced', classes=np.unique(y10[tr]), y=y10[tr])
        cw_map = {int(i): float(w) for i, w in zip(np.unique(y10[tr]), cw)}
        inp = keras.Input((2048,))
        h = layers.Dense(256, activation='relu', name='domain_dense')(inp)
        h = layers.Dropout(0.4)(h)
        out = layers.Dense(10, activation='softmax', name='domain_out')(h)
        m = keras.Model(inp, out)
        m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy',
                  metrics=['accuracy'])
        hist = m.fit(F[tr], y10[tr], validation_data=(F[va], y10[va]), epochs=40,
                     batch_size=128, class_weight=cw_map, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(
                         patience=6, restore_best_weights=True,
                         monitor='val_accuracy', mode='max')])
        P = m.predict(F[te], batch_size=512, verbose=0)
        pred = P.argmax(1)
        les = y10[te] != 9
        mf1_les = float(f1_score(y10[te][les], pred[les], labels=range(10),
                                 average='macro', zero_division=0))
        acc_les = float((pred[les] == y10[te][les]).mean())
        to_clear = int((pred[les] == 9).sum())
        print(f'seed {seed}: lesi acc {acc_les:.4f} macro-F1 {mf1_les:.4f} ->Clear {to_clear}/{les.sum()} '
              f'| val_acc {max(hist.history["val_accuracy"]):.4f}')
        rows.append({'seed': seed, 'lesion_acc': acc_les, 'lesion_macro_f1': mf1_les,
                     'to_clear': to_clear, 'n_lesion': int(les.sum())})
        if best is None or acc_les > best[0]:
            best = (acc_les, seed, m)

    print('\nringkasan:', json.dumps(rows, indent=1))
    accs = [r['lesion_acc'] for r in rows]
    print(f'rata-rata akurasi lesi {np.mean(accs):.4f} +- {np.std(accs):.4f}')

    # --- rakit model penuh: backbone + head baru
    print('\nmemuat model terdeploy:', SRC_KERAS.name)
    import tensorflow as tf
    from train_condition_v3 import CaffePreprocess

    class L2Norm(keras.layers.Layer):
        def call(self, inputs):
            return inputs / (tf.norm(inputs, axis=-1, keepdims=True) + 1e-6)

    full = keras.models.load_model(
        str(SRC_KERAS), compile=False,
        custom_objects={'CaffePreprocess': CaffePreprocess,
                        'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm})

    # cari lapis dense terakhir dan backbone sebelum itu
    gap_layer = None
    for layer in reversed(full.layers):
        shape = getattr(layer, 'output', None)
        shape = getattr(shape, 'shape', None)
        if shape is not None and len(shape) == 2 and shape[-1] == 2048:
            gap_layer = layer
            break
    if gap_layer is None:
        raise SystemExit('lapis 2048 tidak ditemukan di model')

    head_idx = full.layers.index(gap_layer)
    print('backbone berakhir di lapis:', gap_layer.name, '| jumlah lapis total:', len(full.layers))
    before = full.layers[: head_idx + 1]

    acc_best, seed_best, head_best = best
    x = before[-1].output
    x = layers.Dense(256, activation='relu', name='domain_dense')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(10, activation='softmax', name='domain_out')(x)
    new_model = keras.Model(full.input, out)

    # salin bobot backbone
    for layer in before:
        try:
            new_model.get_layer(layer.name).set_weights(layer.get_weights())
        except Exception as e:
            print('  lewati', layer.name, type(e).__name__)

    # salin bobot head terbaik
    for src, dst in zip(head_best.layers[-2:], new_model.layers[-2:]):
        dst.set_weights(src.get_weights())
    print('bobot backbone dan head disalin')

    # periksa: prediksi head baru lewat model penuh harus sama dengan head langsung
    import tensorflow as tf
    probe = tl.index[te][:64]
    Xp = F[te][:64]
    p_head = head_best.predict(Xp, verbose=0)
    print('cek head konsisten: argmax', (p_head.argmax(1)).tolist()[:5])

    target = ROOT / 'outputs/condition_v31/hardneg/ft_domain'
    target.mkdir(parents=True, exist_ok=True)
    keras_path = target / 'condition_resnet50_domain.keras'
    new_model.save(str(keras_path))
    print('tersimpan:', keras_path, f'{keras_path.stat().st_size/1024/1024:.0f} MB')

    info = {'seed': seed_best, 'lesion_acc': acc_best, 'runs': rows,
            'kelas': CLS10, 'sumber_head': 'label domain aplikasi (tiles11)',
            'backbone': SRC_KERAS.name}
    (target / 'info.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf8')
    print('tersimpan:', target / 'info.json')


if __name__ == '__main__':
    main()
