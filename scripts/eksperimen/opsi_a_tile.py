"""Opsi A: apakah memperkecil petak mengaktifkan enam kelas di selfie?

Kenapa ini diuji
----------------
Enam kelas (Blackhead, Cysts, Milium, Papular, Purulent, Whitehead) dikenali
baik di petak close-up (F1 0,556-0,881) tetapi muncul 0% pada 241 wajah selfie
uji. Sudah dibuktikan bukan soal ambang, bukan soal gerbang top-4, dan bukan
soal pembagian label. Ukuran fisik lesi adalah tersangka utamanya.

Aplikasi memotong petak selebar `tile_rel` x lebar wajah lalu memperbesar ke 224.
Pada foto 665 px seperti acnenew, blackhead hanya menempati beberapa piksel di
dalam petak itu. Mengecilkan tile_rel adalah satu-satunya cara menambah detail
tanpa mengganti model.

Dua jebakan yang dikendalikan di sini
------------------------------------
1. Kepala yang benar. Cache `valid_faces_gap.npz` dibangun dengan
   `kepala_seed22.weights.h5`. Bobot Dense di `ft_repaired/repaired_best.keras`
   berbeda (selisih maks 5,0e-01), jadi memakai model itu = mengukur kepala lain.
   Di sini backbone ResNet50 diambil dari `repaired_best` (untuk fitur GAP),
   tetapi kepalanya `kepala_seed22`.

2. Bias jumlah petak. Gerbang aplikasi memakai rata-rata K=4 peluang tertinggi.
   Semakin banyak petak, semakin mudah 4 petak kebetulan tinggi. Jadi
   mengecilkan tile_rel menaikkan bukti SEMUA kelas, termasuk pada wajah bersih.
   Karena itu diukur dua cara:
     a) topk    : rata-rata 4 peluang tertinggi (cara aplikasi sekarang)
     b) liputan : proporsi petak yang peluangnya >= ambang kelas itu
   `liputan` tidak terpengaruh jumlah petak, jadi bisa membandingkan tile_rel
   secara adil.

Penilaian wajib dipisah per tag: laju pada wajah Acne versus wajah Clear. Kelas
yang muncul di kedua-duanya bukan kelas yang berfungsi.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import selfie_patches as SP  # noqa: E402

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
ENAM = ['Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent', 'Whitehead']
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
TOP_K = int(SCAN.get('gate_top_k', 4))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
BAWAAN = float(SCAN.get('gate_top_conf', 0.38))
PER_KELAS = SCAN.get('gate_top_conf_by_class', {})

TR_LIST = [0.15, 0.10, 0.07]
PER_TAG = 8
IMG_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
SNAP = KELUAR / 'opsi_a_tile_rel.json'
MODEL = HARD / 'ft_repaired/repaired_best.keras'


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
          'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}


def ambang(c):
    return float(PER_KELAS.get(c, BAWAAN))


def cari_gambar(sid):
    """sid 'acnenew/18851_png_jpg' -> berkas .rf.<hash>.jpg di train/images."""
    dasar = sid.split('/', 1)[1]
    pola = list(IMG_DIR.glob(dasar + '.rf.*.jpg'))
    return pola[0] if pola else None


def kepala(seed=22):
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    m.load_weights(KELUAR / f'kepala_seed{seed}.weights.h5')
    return m


def main():
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    sids, tags = list(z['sids']), list(z['tags'])

    pilih = []
    for t in ('Acne', 'Scars', 'Clear'):
        pilih += [i for i, x in enumerate(tags) if x == t][:PER_TAG]
    print(f'{len(pilih)} wajah ({PER_TAG} per tag Acne/Scars/Clear)')
    print(f'tile_rel diuji: {TR_LIST}\n', flush=True)

    det = SP.Landmarker(ROOT / 'outputs/models')
    penuh = keras.models.load_model(str(MODEL), compile=False, custom_objects=CUSTOM)
    gap = keras.Model(penuh.input, penuh.get_layer('gap').output)
    h = kepala()

    # hasil[tag][tr] = list dict {'topk': vec10, 'liputan': vec10}
    hasil = {t: {tr: [] for tr in TR_LIST} for t in ('Acne', 'Scars', 'Clear')}
    jumlah_petak = {tr: [] for tr in TR_LIST}
    dilewati = 0
    mulai = time.time()

    for n, i in enumerate(pilih, 1):
        p = cari_gambar(sids[i])
        if p is None:
            dilewati += 1
            continue
        im = Image.open(p).convert('RGB')
        arr = np.asarray(im)
        try:
            nw, pts = det(arr)
        except Exception:
            dilewati += 1
            continue
        if nw < 1 or pts is None:
            dilewati += 1
            continue

        for tr in TR_LIST:
            cfg = json.loads(json.dumps(CFG))
            cfg['scan']['tile_rel'] = tr
            tiles, _fw = SP.app_tiles(arr, pts, cfg)
            if len(tiles) < MIN_PATCH:
                continue
            # uint8: 3076 petak float32 akan memakan 1,8 GB.
            kumpulan = np.empty((len(tiles), 224, 224, 3), dtype=np.uint8)
            for j, (x0, y0, s, _region) in enumerate(tiles):
                kumpulan[j] = np.asarray(
                    im.crop((x0, y0, x0 + s, y0 + s)).resize((224, 224), Image.BILINEAR))
            F = gap.predict(kumpulan.astype(np.float32), batch_size=32, verbose=0)
            P = h.predict(F, batch_size=512, verbose=0)

            topk = np.array([float(np.sort(P[:, c])[::-1][:TOP_K].mean()) for c in range(len(CLS))])
            liputan = np.array([float((P[:, c] >= ambang(CLS[c])).mean()) for c in range(len(CLS))])
            hasil[tags[i]][tr].append({'topk': topk, 'liputan': liputan})
            jumlah_petak[tr].append(len(tiles))
            del kumpulan, F, P

        if n % 3 == 0:
            lewat = time.time() - mulai
            print(f'  {n}/{len(pilih)} wajah | {lewat / 60:.1f} menit '
                  f'| sisa ~{lewat / n * (len(pilih) - n) / 60:.0f} menit', flush=True)
            SNAP.write_text(json.dumps({
                'selesai': n, 'total': len(pilih),
                'petak': {str(t): jumlah_petak[t] for t in TR_LIST},
            }), encoding='utf8')

    print(f'\nselesai dalam {(time.time() - mulai) / 60:.1f} menit, dilewati {dilewati}\n')

    # ------------------------------------------------------------ laporan
    ringkas = {}
    print(f'{"tile_rel":<10}{"petak/wajah":>12}{"perkiraan di HP":>17}')
    for tr in TR_LIST:
        npetak = float(np.median(jumlah_petak[tr])) if jumlah_petak[tr] else 0
        print(f'{tr:<10.2f}{npetak:>12.0f}{npetak * 0.179:>15.0f} s')
        ringkas[str(tr)] = {'petak_median': npetak, 'perkiraan_detik_hp': npetak * 0.179}

    for metrik in ('topk', 'liputan'):
        judul = ('bukti top-4 (cara aplikasi)' if metrik == 'topk'
                 else 'liputan (proporsi petak >= ambang)')
        print(f'\n{"=" * 72}\n{judul}')
        for tr in TR_LIST:
            print(f'\n--- tile_rel {tr:.2f}')
            print(f'{"kelas":<12}{"Acne":>8}{"Scars":>8}{"Clear":>8}   catatan')
            for ci, c in enumerate(CLS):
                baris = {}
                for t in ('Acne', 'Scars', 'Clear'):
                    v = [x[metrik][ci] for x in hasil[t][tr]]
                    baris[t] = float(np.mean(v)) if v else float('nan')
                cat = ''
                if c in ENAM:
                    if baris['Acne'] >= 0.25 and baris['Clear'] <= baris['Acne'] * 0.4:
                        cat = 'BERFUNGSI'
                    elif baris['Acne'] < 0.05:
                        cat = 'masih mati'
                    elif baris['Clear'] > baris['Acne'] * 0.8:
                        cat = 'positif palsu'
                    else:
                        cat = 'sebagian'
                print(f'{c:<12}{baris["Acne"] * 100:>7.1f}%{baris["Scars"] * 100:>7.1f}%'
                      f'{baris["Clear"] * 100:>7.1f}%   {cat}')
                ringkas[str(tr)].setdefault(metrik, {})[c] = baris

    SNAP.write_text(json.dumps({'selesai': len(pilih), 'total': len(pilih),
                                'ringkas': ringkas}, indent=2), encoding='utf8')
    print('\ntersimpan:', SNAP)


if __name__ == '__main__':
    main()
