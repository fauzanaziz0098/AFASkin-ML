"""Ekstrak fitur GAP petak selfie berlabel enam kelas dari akne6 (Opsi A).

Rencana: bekukan backbone, ambil fitur GAP sekali untuk setiap petak, lalu latih
kepala baru di atas fitur itu. Skrip ini bagian mahalnya (5,2 detik/gambar).

Pemilihan gambar memprioritaskan kelas langka, karena sebarannya sangat timpang:
    papule 31.822 kotak | pustule 18.652 | nodule 15.296
    blackhead 2.452 | whitehead 2.156 | cyst 462
Dan cyst/whitehead hanya ada di 370 dari 9.334 gambar cubeil. Subsample acak
akan membuang sebagian besar kelas paling langka, jadi urutannya:
    1. SEMUA gambar cubeil yang punya cyst atau whitehead (370)
    2. SEMUA gambar acne_detection_v1 (1.304) - nodule, pustule, papule
    3. sisa kuota diisi acak dari cubeil lainnya

Aturan label petak sama dengan `make_patches` di src/selfie_patches.py: hanya
petak geometri aplikasi yang lolos penyaring, dan sebuah petak diberi kelas bila
pusat lesinya masuk ke petak itu. Petak tanpa lesi apa pun = Clear.

Pemetaan kelas:
    papule -> Papular, pustule -> Purulent, blackhead -> Blackhead,
    whitehead -> Whitehead, cyst -> Cysts, nodule -> Cysts
`nodule` tidak ada di sepuluh kelas aplikasi. Dipetakan ke Cysts karena keduanya
lesi inflamasi dalam, dan itu mempertahankan 15.296 kotak alih-alih membuangnya.
Keputusan ini dicatat di index.csv supaya bisa dibalik.

Kemajuan disimpan tiap 200 gambar, jadi kalau terputus tidak mengulang dari nol.
"""
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
import selfie_patches as SP  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
AKNE6 = ROOT / 'Dataset/lesi_langka/akne6/train'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SRC = ROOT / 'outputs/condition_v31/hardneg/ft_repaired/repaired_best.keras'
OUT = ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom/akne6'
OUT.mkdir(parents=True, exist_ok=True)

# nama kelas akne6 -> kelas aplikasi
PETA = {
    'blackhead': 'Blackhead',
    'cyst': 'Cysts',
    'nodule': 'Cysts',        # lihat catatan di atas
    'papule': 'Papular',
    'pustule': 'Purulent',
    'whitehead': 'Whitehead',
}
AKNE_NAMES = ['blackhead', 'cyst', 'nodule', 'papule', 'pustule', 'whitehead']
TARGET = 3000          # kuota cubeil
SIMPAN_TIAP = 200
# Argumen pertama = batas jumlah gambar yang diolah. Dipakai untuk uji cepat
# sebelum menjalankan pekerjaan enam jam; tanpa argumen, seluruh rencana.
BATAS = int(sys.argv[1]) if len(sys.argv) > 1 else 5000


class L2Norm(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def kotak_lesi(stem, W, H):
    """[(cx, cy, w, h, kelas_aplikasi)] dari label YOLO akne6."""
    lf = AKNE6 / 'labels' / f'{stem}.txt'
    if not lf.exists():
        return []
    out = []
    try:
        teks = lf.read_text(encoding='utf8', errors='replace')
    except Exception:
        return []
    for line in teks.splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        i = int(p[0])
        if i < 0 or i >= len(AKNE_NAMES):
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append((cx * W, cy * H, w * W, h * H, PETA[AKNE_NAMES[i]]))
    return out


def pilih_gambar():
    """Prioritas: kelas langka dulu, baru sisa kuota acak."""
    imgs = sorted((AKNE6 / 'images').glob('cubeil__*.jpg'))
    ada_langka = []
    lain = []
    for f in imgs:
        lf = AKNE6 / 'labels' / f'{f.stem}.txt'
        try:
            t = lf.read_text(encoding='utf8', errors='replace')
        except Exception:
            lain.append(f)
            continue
        punya = set()
        for line in t.splitlines():
            p = line.split()
            if len(p) >= 5:
                punya.add(AKNE_NAMES[int(p[0])])
        if punya & {'cyst', 'whitehead'}:
            ada_langka.append(f)
        else:
            lain.append(f)

    terpilih = list(ada_langka)
    sisa = max(0, TARGET - len(terpilih))
    rng = random.Random(7)
    terpilih += rng.sample(lain, min(sisa, len(lain)))
    print(f'cubeil: {len(ada_langka)} gambar dengan cyst/whitehead diambil semua, '
          f'{len(lain)} lainnya, kuota {TARGET} -> terpilih {len(terpilih)}')

    kedua = sorted((AKNE6 / 'images').glob('acne_detection_v1__*.jpg'))
    print(f'acne_detection_v1: {len(kedua)} gambar diambil semua')
    return terpilih + kedua


def main():
    co = {'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}
    try:
        from train_condition_v3 import CaffePreprocess
        co['CaffePreprocess'] = CaffePreprocess
        co['afaskin>CaffePreprocess'] = CaffePreprocess
    except Exception:
        print('CaffePreprocess tidak tersedia; lanjut tanpa itu')
    penuh = keras.models.load_model(str(SRC), compile=False, custom_objects=co)
    gap = keras.Model(penuh.input, penuh.get_layer('l2norm').output)
    det = SP.Landmarker(ROOT / 'outputs/models')

    daftar = pilih_gambar()
    print(f'total gambar: {len(daftar)}')

    # lanjutkan dari kemajuan sebelumnya
    idx_csv = OUT / 'index.csv'
    mulai = 0
    if idx_csv.exists():
        with open(idx_csv, encoding='utf8') as f:
            mulai = sum(1 for _ in f) - 1
        print(f'melanjutkan dari gambar ke-{mulai}')

    feat_path = OUT / 'gap.npy'
    buf_f, buf_y, buf_meta = [], [], []
    if mulai and feat_path.exists():
        lama = np.load(feat_path)
        buf_f.append(lama)
        y_lama = np.load(OUT / 'y.npy')
        buf_y.append(y_lama)
        print(f'  fitur tersimpan: {lama.shape}')

    rombak = open(idx_csv, 'a', newline='', encoding='utf8')
    w = csv.writer(rombak)
    if mulai == 0:
        w.writerow(['image', 'sumber', 'petak', 'kelas_petak', 'views'])

    t0 = time.time()
    n_gambar = 0
    for i, f in enumerate(daftar):
        if i < mulai:
            continue
        try:
            im = Image.open(f).convert('RGB')
            arr = np.asarray(im)
            H, W = arr.shape[:2]
            n_w, pts = det(arr)
        except Exception:
            continue
        if n_w == 0:
            continue
        petak, _fw = SP.app_tiles(arr, pts, CFG)
        if len(petak) < 3:
            continue
        lesi = kotak_lesi(f.stem, W, H)

        # Satu wajah menghasilkan ~100 petak tetapi hanya beberapa yang berisi
        # lesi. Uji 40 gambar memberi 4.102 petak dengan hanya 184 berlesi dan
        # 3.918 Clear: rasio itu akan mengajari model bahwa hampir semuanya Clear,
        # dan 4.304 gambar akan menjadi ~400 ribu petak (3,3 GB).
        #
        # Jadi Clear dibatasi per gambar, sama seperti `make_patches`
        # (n_clear=4), sedangkan petak berlesi diambil semua (dibatasi 15 supaya
        # satu wajah penuh jerawat tidak mendominasi).
        MAKS_LESI = 15
        MAKS_CLEAR = 4

        # Kelas petak = kelas PALING LANGKA di antara lesi yang pusatnya masuk
        # petak itu, bukan yang pertama di daftar. Versi pertama memakai "yang
        # pertama" dan memotong 15 petak menurut urutan wilayah; hasilnya
        # Blackhead dan Whitehead NOL dari 28.705 petak, karena kelas itu selalu
        # tertimpa papule/pustule yang lebih dulu dan lebih banyak.
        URUT_LANGKA = {'Whitehead': 0, 'Blackhead': 1, 'Cysts': 2,
                       'Purulent': 3, 'Papular': 4}
        pilihan = []
        for (x0, y0, s, _r) in petak:
            di_dalam = [c for (cx, cy, bw, bh, c) in lesi
                        if x0 <= cx <= x0 + s and y0 <= cy <= y0 + s]
            if di_dalam:
                kls = min(di_dalam, key=lambda c: URUT_LANGKA.get(c, 9))
            else:
                kls = None
            pilihan.append((x0, y0, s, kls))

        # Petak berlesi diurutkan: yang mengandung kelas langka lebih dulu, baru
        # dipotong. Tanpa ini pemotongan membuang kelas yang justru paling
        # dibutuhkan.
        berlesi = sorted(
            [q for q in pilihan if q[3] is not None],
            key=lambda q: URUT_LANGKA.get(q[3], 9),
        )[:MAKS_LESI]
        kosong = [q for q in pilihan if q[3] is None]
        rng = random.Random(hash(f.stem) & 0xFFFF)
        kosong = rng.sample(kosong, min(MAKS_CLEAR, len(kosong)))

        batch, kelas = [], []
        for (x0, y0, s, kls) in berlesi + kosong:
            patch = np.asarray(
                im.crop((x0, y0, x0 + s, y0 + s)).resize((224, 224), Image.BILINEAR),
                dtype='float32')
            batch.append(patch)
            kelas.append(kls if kls is not None else 'Clear')

        if not batch:
            continue
        F = gap.predict(np.stack(batch), batch_size=16, verbose=0)
        buf_f.append(F)
        buf_y.append(np.array([CLS.index(k) for k in kelas], dtype='int64'))
        buf_meta.append((f.name, f.name.split('__')[0], len(batch)))

        n_gambar += 1

        if n_gambar % min(SIMPAN_TIAP, max(20, BATAS)) == 0:
            np.save(feat_path, np.concatenate(buf_f, 0))
            np.save(OUT / 'y.npy', np.concatenate(buf_y, 0))
            buf_f, buf_y = [np.load(feat_path)], [np.load(OUT / 'y.npy')]
            for m in buf_meta:
                w.writerow([m[0], m[1], m[2], '', ''])
            buf_meta = []
            rombak.flush()
            lewat = time.time() - t0
            per = lewat / n_gambar
            sisa = (len(daftar) - i - 1) * per / 60
            print(f'  {n_gambar} gambar diolah | {per:.1f} s/gambar | '
                  f'sisa ~{sisa:.0f} menit', flush=True)

        if n_gambar >= BATAS:
            print(f'  berhenti di batas {BATAS} gambar (uji/kuota)')
            break

    if buf_meta:
        for m in buf_meta:
            w.writerow([m[0], m[1], m[2], '', ''])
    rombak.close()

    if buf_f:
        np.save(feat_path, np.concatenate(buf_f, 0))
        np.save(OUT / 'y.npy', np.concatenate(buf_y, 0))

    X = np.load(feat_path)
    y = np.load(OUT / 'y.npy')
    print(f'\nselesai: {X.shape[0]} petak, {X.shape[1]} dimensi')
    import collections
    c = collections.Counter(y.tolist())
    print('sebaran label petak:')
    for i, nama in enumerate(CLS):
        if c.get(i, 0):
            print(f'  {nama:<12}{c[i]:>7}')
    (OUT / 'info.json').write_text(json.dumps({
        'petak': int(X.shape[0]),
        'gambar': len(daftar),
        'peta_kelas': PETA,
        'catatan_nodule': 'nodule dipetakan ke Cysts',
    }, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
