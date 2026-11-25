"""Latih ulang kepala klasifikasi dengan petak geometri APLIKASI ikut dilatih.

Kenapa ini yang dikerjakan lebih dulu: satu lintasan backbone di mesin ini makan
6,9 jam karena tidak ada GPU, jadi pelatihan penuh tidak mungkin. Tetapi bagian
yang paling salah bukan backbone-nya, melainkan kepala klasifikasi: kepala yang
terpasang dilatih dari foto close-up, di mana lesi mengisi sebagian besar petak.
Di selfie lesi hanya beberapa piksel, sehingga kepala itu menilai petak selfie
sebagai "Clear".

Buktinya sudah ada: mengganti kepala dengan yang dilatih pada fitur domain selfie
menaikkan akurasi tingkat petak dari 0,251 ke 0,486. Yang gagal waktu itu adalah
kalibrasi di tingkat wajah. Karena itu skrip ini:

  1. melatih kepala pada gabungan close-up + 34.609 petak geometri aplikasi
     (petak aplikasi diberi bobot lebih supaya tidak tenggelam oleh close-up),
  2. menguji di tingkat WAJAH memakai geometri dan gerbang yang sama dengan
     aplikasi, karena itulah yang dilihat pengguna,
  3. membandingkan dengan kepala yang terpasang, bukan dengan tebakan.

Keluaran: kepala baru (.keras), metrik per kelas, dan perbandingan tingkat wajah.
Kepala TIDAK dipasang otomatis; itu keputusan terpisah setelah angkanya dibaca.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
CLEAR = CLS.index('Clear')
ACNE = CLS.index('Acne')
SCARS = CLS.index('Scars')
BIRTH = CLS.index('Birthmark')

FEAT = ROOT / 'outputs/condition_v31/features'
HARD = ROOT / 'outputs/condition_v31/hardneg'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
TOP_K = int(SCAN.get('gate_top_k', 4))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
AMBANG = SCAN.get('gate_top_conf_by_class', {})
KELUAR = HARD / 'retrain_appgeom'
KELUAR.mkdir(parents=True, exist_ok=True)

BOBOT_APP = 3.0      # petak aplikasi diulang 3x: domain yang dipakai di HP
SEED = (11, 22, 33)


def bangun_kepala():
    """Kepala dengan susunan SAMA PERSIS seperti yang terpasang.

    Model sumber ternyata: GAP -> L2Norm -> Dense 512 -> Dropout -> Dense 256 ->
    Dropout -> Dense 10. Bentuknya harus sama supaya kepala baru bisa ditukar
    tanpa mengubah grafik TFLite, dan supaya perbandingan lama-vs-baru hanya
    berbeda pada isi bobotnya, bukan pada kapasitasnya.
    """
    return keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        keras.layers.Lambda(lambda t: t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6),
                            name='l2norm_baru'),
        keras.layers.Dense(512, activation='relu', name='dense_baru'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(256, activation='relu', name='dense_1_baru'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(len(CLS), activation='softmax', name='dense_2_baru'),
    ], name='kepala_kondisi')


def muat_kepala_terpasang():
    """Ambil dua lapis Dense terakhir dari model sumber, siap dibandingkan.

    Model Keras-nya memakai lapis khusus (CaffePreprocess, L2Norm), jadi perlu
    didaftarkan sebagai custom object atau deserialisasinya gagal.
    """
    sys.path.insert(0, str(ROOT / 'src'))
    sys.path.insert(0, str(ROOT / 'scripts/eksperimen'))
    import keras as k3
    import tensorflow as tf3

    class _L2(k3.layers.Layer):
        def call(self, inputs):
            return inputs / (tf3.norm(inputs, axis=-1, keepdims=True) + 1e-6)

    co = {'L2Norm': _L2, 'afaskin>L2Norm': _L2}
    try:
        from train_condition_v3 import CaffePreprocess
        co['CaffePreprocess'] = CaffePreprocess
        co['afaskin>CaffePreprocess'] = CaffePreprocess
    except Exception as e:
        print('  (CaffePreprocess tidak tersedia:', type(e).__name__, ')')

    sumber = HARD / 'ft_repaired/repaired_best.keras'
    try:
        m = k3.models.load_model(str(sumber), compile=False, custom_objects=co)
    except Exception as e:
        print('  kepala terpasang gagal dimuat:', type(e).__name__, str(e)[:120])
        return bangun_kepala(), False

    dense = [l for l in m.layers if isinstance(l, k3.layers.Dense)]
    if len(dense) < 3:
        print(f'  hanya {len(dense)} lapis Dense, tidak sesuai dugaan')
        return bangun_kepala(), False
    # Susunan terpasang: L2Norm -> Dense 512 -> Dense 256 -> Dense 10.
    akhir = k3.Sequential([
        k3.layers.Input(shape=(2048,)),
        k3.layers.Lambda(lambda t: t / (tf3.norm(t, axis=-1, keepdims=True) + 1e-6),
                         name='l2_terpasang'),
        k3.layers.Dense(dense[-3].units, activation='relu', name='d1_terpasang'),
        k3.layers.Dense(dense[-2].units, activation='relu', name='d2_terpasang'),
        k3.layers.Dense(dense[-1].units, activation='softmax', name='d3_terpasang'),
    ])
    akhir.get_layer('d1_terpasang').set_weights(dense[-3].get_weights())
    akhir.get_layer('d2_terpasang').set_weights(dense[-2].get_weights())
    akhir.get_layer('d3_terpasang').set_weights(dense[-1].get_weights())
    print(f'  kepala terpasang: L2Norm -> {dense[-3].units} -> '
          f'{dense[-2].units} -> {dense[-1].units}')
    return akhir, True


def muat():
    Xtr = np.load(FEAT / 'gap_train.npy')
    ytr = np.load(FEAT / 'y_train.npy')
    Xva = np.load(FEAT / 'gap_valid.npy')
    yva = np.load(FEAT / 'y_valid.npy')
    Xte = np.load(FEAT / 'gap_test.npy')
    yte = np.load(FEAT / 'y_test.npy')
    Xa = np.load(HARD / 'app_tiles_gap.npy')
    ya = np.load(HARD / 'app_tiles_y.npy')
    return (Xtr, ytr), (Xva, yva), (Xte, yte), (Xa, ya)


def gabung(Xtr, ytr, Xa, ya, bobot_app):
    """Close-up + petak aplikasi. Petak aplikasi diulang supaya dominan."""
    ulang = int(round(bobot_app))
    X = np.concatenate([Xtr] + [Xa] * ulang, 0)
    y = np.concatenate([ytr] + [ya] * ulang, 0)
    return X, y


def evaluasi_petak(model, X, y):
    p = model.predict(X, batch_size=512, verbose=0)
    pred = p.argmax(1)
    acc = float((pred == y).mean())
    f1 = {}
    for i, nama in enumerate(CLS):
        benar = pred == i
        aktual = y == i
        tp = float((benar & aktual).sum())
        prec = tp / max(int(benar.sum()), 1)
        rec = tp / max(int(aktual.sum()), 1)
        f1[nama] = 2 * prec * rec / max(prec + rec, 1e-9) if tp else 0.0
    return acc, float(np.mean(list(f1.values()))), f1


def bukti_wajah(P):
    """layakTampil: rata-rata top-K peluang per kelas untuk satu wajah."""
    if len(P) < MIN_PATCH:
        return {k: 0.0 for k in ('Acne', 'Scars', 'Birthmark', 'Clear')}
    out = {}
    for nama, i in (('Acne', ACNE), ('Scars', SCARS), ('Birthmark', BIRTH),
                    ('Clear', CLEAR)):
        v = np.sort(P[:, i])[::-1][:TOP_K]
        out[nama] = float(v.mean())
    return out


def ambang(nama):
    return float(AMBANG.get(nama, SCAN.get('gate_top_conf', 0.38)))


def uji_wajah(model, lama):
    """Bandingkan kepala baru vs kepala terpasang pada 241 wajah geometri aplikasi."""
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    kunci = [k for k in z.keys() if k[0] == 'f' and k[1:].isdigit()]
    tags, sids = z['tags'], z['sids']

    hasil = {}
    for nama_model, m in (('terpasang', lama), ('baru', model)):
        benar = {'Acne': 0, 'Scars': 0, 'Birthmark': 0}
        n = {'Acne': 0, 'Scars': 0, 'Birthmark': 0}
        palsu = 0
        n_bersih = 0
        salah = []
        for k, tag, sid in zip(kunci, tags, sids):
            F = z[k]
            if len(F) < MIN_PATCH:
                continue
            P = m.predict(F, batch_size=512, verbose=0)
            b = bukti_wajah(P)
            muncul = [c for c in ('Acne', 'Scars', 'Birthmark')
                      if b[c] >= ambang(c)]
            if tag in n:
                n[tag] += 1
                if tag in muncul:
                    benar[tag] += 1
                else:
                    salah.append((sid, tag, muncul,
                                  {c: round(b[c], 3) for c in ('Acne', 'Scars', 'Birthmark')}))
            if tag == 'Clear':
                n_bersih += 1
                if muncul:
                    palsu += 1
        hasil[nama_model] = {'benar': benar, 'n': n, 'salah': salah,
                             'palsu': palsu, 'bersih': n_bersih}
    return hasil


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte), (Xa, ya) = muat()
    print(f'close-up latih {Xtr.shape[0]}, petak aplikasi {Xa.shape[0]}, '
          f'uji close-up {Xte.shape[0]}')

    Xg, yg = gabung(Xtr, ytr, Xa, ya, BOBOT_APP)
    print(f'gabungan latih: {Xg.shape[0]} petak (petak aplikasi x{int(BOBOT_APP)})')

    # Kepala terpasang: diambil dari model sumber TFLite. Itu pembanding yang
    # sah, karena kepala baru akan menggantikan kepala di model yang sama.
    lama, ada_lama = muat_kepala_terpasang()
    print('kepala terpasang dimuat:', ada_lama)

    metrik = {}
    for seed in SEED:
        keras.utils.set_random_seed(seed)
        m = bangun_kepala()
        m.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        m.fit(Xg, yg,
              validation_data=(Xva, yva),
              epochs=8, batch_size=256, verbose=2,
              class_weight=None,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor='val_accuracy', patience=2, restore_best_weights=True)])
        acc, mf1, f1 = evaluasi_petak(m, Xte, yte)
        print(f'\nseed {seed}: akurasi petak close-up {acc:.4f} | macro-F1 {mf1:.4f}')
        for c in ('Acne', 'Scars', 'Birthmark', 'Clear'):
            print(f'   {c:<10} F1 {f1[c]:.3f}')
        metrik[seed] = {'acc': acc, 'macro_f1': mf1, 'f1': f1}
        # Simpan bobot saja: kepala memuat lapis Lambda (normalisasi L2) yang
        # tidak boleh dideserialisasi Keras secara default. Bobot cukup, karena
        # bentuk kepalanya dibangun ulang oleh bangun_kepala().
        m.save_weights(KELUAR / f'kepala_seed{seed}.weights.h5')

    akurasi = [v['acc'] for v in metrik.values()]
    makro = [v['macro_f1'] for v in metrik.values()]
    print(f'\nrata-rata {len(SEED)} seed: akurasi {np.mean(akurasi):.4f} '
          f'(+/- {np.std(akurasi):.4f}) | macro-F1 {np.mean(makro):.4f}')

    # Perbandingan tingkat wajah memakai kepala seed pertama vs terpasang.
    baris = None
    for seed in SEED:
        m = bangun_kepala()
        m.load_weights(KELUAR / f'kepala_seed{seed}.weights.h5')
        if baris is None:
            baris = uji_wajah(m, lama if ada_lama else m)
            baris['baru_kepala'] = f'kepala_seed{seed}.weights.h5'
            break

    print('\n=== tingkat WAJAH (241 wajah geometri aplikasi) ===')
    for nama_model in ('terpasang', 'baru'):
        h = baris[nama_model]
        print(f'{nama_model:<12} ' + '  '.join(
            f'{c} {h["benar"][c]}/{h["n"][c]}' for c in ('Acne', 'Scars', 'Birthmark'))
            + f'  | palsu di wajah bersih {h["palsu"]}/{h["bersih"]}')

    out = {'metrik_petak': {str(k): v for k, v in metrik.items()},
           'ratarata': {'acc': float(np.mean(akurasi)), 'macro_f1': float(np.mean(makro))},
           'tingkat_wajah': {k: {kk: vv for kk, vv in v.items() if kk != 'salah'}
                             for k, v in baris.items() if k in ('terpasang', 'baru')}}
    (KELUAR / 'hasil.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                       encoding='utf8')
    print('\ntersimpan:', KELUAR / 'hasil.json')


if __name__ == '__main__':
    main()
