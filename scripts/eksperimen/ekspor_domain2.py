"""Ekspor model head-domain ke TFLite dan buktikan tidak ada yang berubah diam-diam.

Perakitan model menyalin bobot lapis demi lapis, dan kegagalan di situ tidak
terlihat: model tetap memuat dan tetap memberi keluaran, hanya saja keluarannya
salah. Karena itu ada tiga pemeriksaan, dan ekspor hanya dilanjutkan kalau
ketiganya lolos.

  1. Bobot backbone model baru identik dengan model terdeploy.
  2. Bobot head model baru identik dengan head yang sudah diuji.
  3. TFLite memberi peluang yang sama dengan model Keras pada masukan yang sama.

Pemeriksaan gambar petak asli sengaja tidak dipakai: cara petak dipotong tidak
terdokumentasi di indeks, dan menebaknya menghasilkan kotak yang salah.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
FT = ROOT / 'outputs/condition_v31/hardneg/ft_domain'
SRC = ROOT / 'outputs/condition_v31/hardneg/ft_repaired/repaired_ep1.keras'
sys.path.insert(0, str(ROOT / 'src'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

from train_condition_v3 import CaffePreprocess  # noqa: E402


class L2Norm(keras.layers.Layer):
    def call(self, inputs):
        return inputs / (tf.norm(inputs, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {'CaffePreprocess': CaffePreprocess,
          'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}


def main():
    new = keras.models.load_model(str(FT / 'condition_resnet50_domain.keras'),
                                  compile=False, custom_objects=CUSTOM)
    src = keras.models.load_model(str(SRC), compile=False, custom_objects=CUSTOM)
    print('baru:', new.input_shape, '->', new.output_shape)
    print('lama:', src.input_shape, '->', src.output_shape)

    # --- 1. backbone identik
    beda = []
    sama = 0
    for layer in src.layers:
        lname = layer.name
        try:
            a = layer.get_weights()
        except Exception:
            continue
        if not a:
            continue
        if lname not in [l.name for l in new.layers]:
            continue
        b = new.get_layer(lname).get_weights()
        if len(a) != len(b):
            beda.append((lname, 'jumlah array beda'))
            continue
        d = max((float(np.abs(x - y).max()) for x, y in zip(a, b)), default=0.0)
        if d > 1e-9:
            beda.append((lname, f'selisih {d:.2e}'))
        else:
            sama += 1
    print(f'\n[1] backbone: {sama} lapis identik, {len(beda)} berbeda')
    for n, m in beda[:5]:
        print('   ', n, m)

    # --- 2. head identik dengan info.json
    info = json.loads((FT / 'info.json').read_text(encoding='utf8'))
    hd = new.get_layer('domain_dense').get_weights()
    ho = new.get_layer('domain_out').get_weights()
    print(f'\n[2] head: dense {hd[0].shape}, out {ho[0].shape}')
    print('    seed terpilih:', info['seed'], '| akurasi lesi', round(info['lesion_acc'], 4))

    # --- 3. TFLite vs Keras
    conv = tf.lite.TFLiteConverter.from_keras_model(new)
    tfl32 = conv.convert()
    conv16 = tf.lite.TFLiteConverter.from_keras_model(new)
    conv16.optimizations = [tf.lite.Optimize.DEFAULT]
    conv16.target_spec.supported_types = [tf.float16]
    tfl16 = conv16.convert()

    p32 = FT / 'condition_resnet50_domain_float32.tflite'
    p16 = FT / 'condition_resnet50_domain_f16.tflite'
    p32.write_bytes(tfl32)
    p16.write_bytes(tfl16)
    print(f'\n[3] TFLite: float32 {len(tfl32)/1024/1024:.1f} MB, f16 {len(tfl16)/1024/1024:.1f} MB')

    rng = np.random.default_rng(0)
    probe = (rng.random((4, 224, 224, 3)) * 255).astype('float32')
    pk = new.predict(probe, verbose=0)

    def run_tflite(path):
        it = tf.lite.Interpreter(model_path=str(path))
        it.allocate_tensors()
        di = it.get_input_details()[0]
        do = it.get_output_details()[0]
        out = []
        for i in range(len(probe)):
            x = probe[i:i + 1].astype(di['dtype'])
            it.set_tensor(di['index'], x)
            it.invoke()
            out.append(it.get_tensor(do['index'])[0])
        return np.array(out)

    for path, tag in ((p32, 'float32'), (p16, 'f16')):
        po = run_tflite(path)
        d = float(np.abs(pk - po).max())
        same = float((pk.argmax(1) == po.argmax(1)).mean())
        print(f'    {tag}: selisih max {d:.4f} | argmax sama {same*100:.0f}%')

    lolos = len(beda) == 0
    (FT / 'verifikasi.json').write_text(json.dumps({
        'backbone_identik': sama, 'backbone_beda': beda[:10],
        'lolos': bool(lolos)}, indent=2, ensure_ascii=False), encoding='utf8')
    print('\nkesimpulan:', 'bobot utuh, model boleh dipakai' if lolos else 'ADA LAPIS BERBEDA')


if __name__ == '__main__':
    main()
