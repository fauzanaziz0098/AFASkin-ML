"""Setel jarak gabung kotak lesi memakai jumlah lesi sebenarnya sebagai acuan.

Keluhan: banyak lesi jerawat, tetapi aplikasi hanya menggambar 2 kotak. Setelah
ditelusuri, 10 petak lolos ambang dan membentuk 2 kelompok spasial (pipi dan
dagu). Penggabungannya "benar" secara aturan, tetapi hasilnya tidak menunjukkan
jumlah lesi yang sebenarnya.

Aturan gabung sekarang: dua petak menyatu bila jarak pusatnya lebih dekat dari
`0,75 x sisi petak`. Karena jarak antar petak hanya `stride x sisi` = 0,55 sisi,
setiap petak bertetangga SELALU menyatu. Akibatnya satu bidang jerawat yang
berdekatan menjadi satu kotak besar.

Diuji: berapa kotak yang dihasilkan untuk beberapa faktor jarak, dibandingkan
dengan jumlah kotak anotasi jerawat pada foto yang sama. Faktor terbaik adalah
yang paling dekat ke jumlah sebenarnya, bukan yang menghasilkan kotak terbanyak.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import tensorflow as tf  # noqa: E402
import selfie_patches as SP  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
AI = CLS.index('Acne')
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
CONF = float(SCAN.get('gate_conf', 0.22))
MAXSPOT = int(SCAN.get('max_spots_per_condition', 8))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
FOLDER = ROOT / 'logs/eksperimen/uji_skenario'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
PILIHAN = json.loads((FOLDER / 'pilihan.json').read_text(encoding='utf8'))


def jumlah_anotasi(sumber):
    f = LAB / f'{Path(sumber).stem}.txt'
    if not f.exists():
        return 0
    n = 0
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) >= 5 and NAMA[int(p[0])] in JERAWAT:
            n += 1
    return n


def run(it, patches):
    di = it.get_input_details()[0]
    do = it.get_output_details()[0]
    outs = []
    for s in range(0, len(patches), 16):
        batch = np.stack(patches[s:s + 16]).astype('float32')
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index']).copy())
    return np.concatenate(outs, 0) if outs else np.zeros((0, 10))


def kelompok(titik, batas):
    """Sama seperti gabungBertumpuk: sambung berantai, lalu bentuk kotak."""
    sisa = list(titik)
    hasil = []
    while sisa:
        awal = sisa.pop(0)
        grup = [awal]
        berubah = True
        while berubah:
            berubah = False
            for j in range(len(sisa) - 1, -1, -1):
                px, py, ps = sisa[j]
                for (gx, gy, _gs) in grup:
                    if (gx - px) ** 2 + (gy - py) ** 2 < batas * batas:
                        grup.append(sisa.pop(j))
                        berubah = True
                        break
        # kotak pembatas, seperti di aplikasi
        xs = [g[0] for g in grup]
        ys = [g[1] for g in grup]
        ss = max(g[2] for g in grup)
        lebar = max(max(xs) - min(xs) + ss, max(ys) - min(ys) + ss)
        hasil.append((float(np.mean(xs)), float(np.mean(ys)), min(lebar, 0.45)))
    return hasil


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    faktor = (0.50, 0.55, 0.60, 0.65, 0.75)
    baris = []
    for kunci in ('jerawat_dan_bekas', 'hanya_jerawat', 'dahi_satu'):
        if kunci not in PILIHAN:
            continue
        foto = FOLDER / f'{kunci}.jpg'
        sumber = PILIHAN[kunci]['sumber']
        sebenarnya = jumlah_anotasi(sumber)
        if sebenarnya == 0:
            continue

        im = Image.open(foto).convert('RGB')
        arr = np.asarray(im)
        W, H = im.size
        _n, pts = det(arr)
        boxes, fw = SP.app_tiles(arr, pts, CFG)
        patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224),
                                                                  Image.BILINEAR),
                              dtype='float32') for (x, y, s, _r) in boxes]
        p = run(it, patches)
        acne = p[:, AI]

        titik = []
        for i, (x, y, s, _r) in enumerate(boxes):
            if acne[i] >= CONF:
                titik.append(((x + s / 2) / W, (y + s / 2) / H, s / W))

        ukuran = max((t[2] for t in titik), default=0.074)
        hasil = {}
        for f in faktor:
            g = kelompok(titik, ukuran * f)
            hasil[f] = min(len(g), MAXSPOT)
        baris.append((kunci, sebenarnya, len(titik), hasil))
        print(f'{kunci:<20} anotasi {sebenarnya:2d} | petak lolos {len(titik):2d} | '
              + '  '.join(f'{f:.2f}x={n}' for f, n in hasil.items()))

    if not baris:
        print('tidak ada data')
        return

    print('\nselisih terhadap jumlah anotasi (kecil lebih baik):')
    for f in faktor:
        err = [abs(r[3][f] - r[1]) for r in baris]
        print(f'  {f:.2f}x sisi petak: rata-rata selisih {np.mean(err):.2f} | '
              f'maks {max(err)}')

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/setel_gabung.json'
    out.write_text(json.dumps([{'foto': r[0], 'anotasi': r[1], 'petak_lolos': r[2],
                                'kotak': {str(k): v for k, v in r[3].items()}}
                               for r in baris], indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
