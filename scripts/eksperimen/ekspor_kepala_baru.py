"""Pasang kepala baru ke model penuh dan ekspor TFLite.

Kepala dilatih pada fitur GAP hasil cache, jadi kepala itu harus ditempelkan ke
backbone yang sama supaya fiturnya cocok. Model sumber yang dipakai adalah
`repaired_best.keras`, yaitu model yang sekarang diekspor menjadi
`condition_resnet50_repaired.tflite`.

Langkah:
  1. muat model penuh (backbone + kepala terpasang)
  2. ganti bobot tiga lapis Dense terakhir dengan bobot kepala baru
  3. ekspor TFLite float16
  4. bandingkan keluaran Keras vs TFLite pada masukan yang sama (paritas)
  5. tulis ke berkas BARU, tidak menimpa aset aplikasi

Aset aplikasi hanya diganti setelah paritas lolos dan uji perangkat membaik.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/eksperimen'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
HARD = ROOT / 'outputs/condition_v31/hardneg'
SUMBER = HARD / 'ft_repaired/repaired_best.keras'
KELUAR = HARD / 'retrain_appgeom'
SEED = 22          # seed dengan hasil terbaik: Acne 36/80, Scars 63/80
NAMA_BARU = 'condition_resnet50_retrain.keras'


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


class L2Norm(keras.layers.Layer):
    """Nama lapis di model sumber; perlu didaftarkan apa adanya saat memuat."""

    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def custom():
    co = {'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm, 'L2': L2}
    try:
        from train_condition_v3 import CaffePreprocess
        co['CaffePreprocess'] = CaffePreprocess
        co['afaskin>CaffePreprocess'] = CaffePreprocess
    except Exception as e:
        print('CaffePreprocess tidak tersedia:', type(e).__name__)
    return co


def kepala_baru():
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    m.load_weights(KELUAR / f'kepala_seed{SEED}.weights.h5')
    return m


def main():
    penuh = keras.models.load_model(str(SUMBER), compile=False, custom_objects=custom())
    dense = [l for l in penuh.layers if isinstance(l, keras.layers.Dense)]
    print('lapis Dense di model penuh:', [(d.name, d.units) for d in dense])

    baru = kepala_baru()
    b1 = baru.get_layer('d1').get_weights()
    b2 = baru.get_layer('d2').get_weights()
    b3 = baru.get_layer('d3').get_weights()
    print('bobot baru:', b1[0].shape, b2[0].shape, b3[0].shape)
    print('bobot lama:', dense[-3].get_weights()[0].shape,
          dense[-2].get_weights()[0].shape, dense[-1].get_weights()[0].shape)

    if (b1[0].shape != dense[-3].get_weights()[0].shape or
            b2[0].shape != dense[-2].get_weights()[0].shape or
            b3[0].shape != dense[-1].get_weights()[0].shape):
        raise SystemExit('bentuk bobot tidak cocok; ekspor dibatalkan')

    dense[-3].set_weights(b1)
    dense[-2].set_weights(b2)
    dense[-1].set_weights(b3)
    print('bobot kepala diganti')

    penuh.save(KELUAR / NAMA_BARU)
    print('model keras:', KELUAR / NAMA_BARU)

    # Uji paritas: masukan acak, bandingkan Keras vs TFLite.
    conv = tf.lite.TFLiteConverter.from_keras_model(penuh)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    jalur = KELUAR / 'condition_resnet50_retrain_f16.tflite'
    jalur.write_bytes(tfl)
    print(f'tflite: {jalur} ({len(tfl)/1e6:.1f} MB)')

    it = tf.lite.Interpreter(model_content=tfl)
    it.allocate_tensors()
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    # Model diekspor dengan batch 1, jadi uji paritas per gambar.
    rng = np.random.default_rng(0)
    xs = rng.random((4, 224, 224, 3), dtype='float32') * 255
    p_tfl, p_ker = [], []
    for x in xs:
        it.set_tensor(di['index'], x[None].astype(di['dtype']))
        it.invoke()
        p_tfl.append(it.get_tensor(do['index']).reshape(-1))
        p_ker.append(penuh.predict(x[None], verbose=0).reshape(-1))
    selisih = float(np.abs(np.array(p_tfl) - np.array(p_ker)).max())
    print(f'paritas: selisih maks {selisih:.2e} (batch 1, 4 masukan)')

    (KELUAR / 'export_info.json').write_text(json.dumps({
        'seed': SEED,
        'sumber': str(SUMBER.relative_to(ROOT)),
        'keras': str((KELUAR / NAMA_BARU).relative_to(ROOT)),
        'tflite': str(jalur.relative_to(ROOT)),
        'ukuran_mb': round(len(tfl) / 1e6, 1),
        'paritas_selisih_maks': selisih,
    }, indent=2), encoding='utf8')
    print('info:', KELUAR / 'export_info.json')

    if selisih > 1e-2:
        print('\nPARITAS BURUK: jangan dipasang sebelum diperiksa')
    else:
        print('\nparitas baik; siap diuji di perangkat')


if __name__ == '__main__':
    main()
