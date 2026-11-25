"""Berapa kotak yang digambar peta untuk beberapa jarak area?

Chip kondisi menulis "Jerawat 4" sementara peta menggambar 2 kotak.
Sebabnya penggabungan terjadi dua kali:
  1. `gabungBertumpuk` di repositori (batas luas 0,14)  -> menghasilkan 4 spot
  2. `buildLesionAreas` di UI (jarak 0,09, batas luas 0,30) -> menggabung lagi

Skrip ini meniru keduanya berturut-turut supaya terlihat jarak area mana yang
membuat peta menggambar kotak sebanyak chip, tanpa memecah satu lesi.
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
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
FOLDER = ROOT / 'logs/eksperimen/uji_skenario'
PILIHAN = json.loads((FOLDER / 'pilihan.json').read_text(encoding='utf8'))
BATAS_LUAS_REPO = 0.14
BATAS_AREA_UI = 0.30
LESI_REL = 0.5
JARAK_UI = (0.05, 0.07, 0.09, 0.12)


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


def gabung_repo(titik, batas_luas):
    """Tiru gabungBertumpuk: jarak 0,75 sisi petak + batas luas."""
    sisa = list(titik)
    hasil = []
    while sisa:
        awal = sisa.pop(0)
        grup = [awal]
        berubah = True
        while berubah:
            berubah = False
            sisi = max(g[2] for g in grup)
            jarak = sisi * 0.75
            for j in range(len(sisa) - 1, -1, -1):
                px, py, ps = sisa[j]
                if not any((gx - px) ** 2 + (gy - py) ** 2 < jarak * jarak
                           for (gx, gy, _s) in grup):
                    continue
                xs = [g[0] for g in grup] + [px]
                ys = [g[1] for g in grup] + [py]
                if max(max(xs) - min(xs), max(ys) - min(ys)) + max(sisi, ps) > batas_luas:
                    continue
                grup.append(sisa.pop(j))
                berubah = True
        xs = [g[0] for g in grup]
        ys = [g[1] for g in grup]
        ss = max(g[2] for g in grup)
        hasil.append((float(np.mean(xs)), float(np.mean(ys)), min(
            max(max(xs) - min(xs), max(ys) - min(ys)) + ss, 0.45)))
    return hasil


def gabung_ui(spot, jarak, batas_area):
    """Tiru buildLesionAreas: gabung by jarak, pecah bila melebihi batas area."""
    sisa = list(spot)
    hasil = []
    while sisa:
        awal = sisa.pop(0)
        grup = [awal]
        berubah = True
        while berubah:
            berubah = False
            for j in range(len(sisa) - 1, -1, -1):
                px, py, ps = sisa[j]
                if any((gx - px) ** 2 + (gy - py) ** 2 < jarak * jarak
                       for (gx, gy, _s) in grup):
                    grup.append(sisa.pop(j))
                    berubah = True
        xs = [g[0] for g in grup]
        ys = [g[1] for g in grup]
        ss = max(g[2] for g in grup) * LESI_REL
        lebar = max(max(xs) - min(xs), max(ys) - min(ys)) + ss
        if lebar > batas_area and len(grup) > 1:
            for g in grup:
                hasil.append(g)
        else:
            hasil.append((float(np.mean(xs)), float(np.mean(ys)), ss))
    return hasil


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    print(f'{"foto":<20} {"petak":>6} {"repo":>5}  ' +
          '  '.join(f'ui{j:.2f}' for j in JARAK_UI))
    for kunci in ('jerawat_dan_bekas', 'hanya_jerawat', 'dahi_satu'):
        if kunci not in PILIHAN:
            continue
        foto = FOLDER / f'{kunci}.jpg'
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
        titik = [((x + s / 2) / W, (y + s / 2) / H, s / W)
                 for i, (x, y, s, _r) in enumerate(boxes) if acne[i] >= CONF]

        repo = gabung_repo(titik, BATAS_LUAS_REPO)
        baris = []
        for j in JARAK_UI:
            baris.append(len(gabung_ui(repo, j, BATAS_AREA_UI)))
        print(f'{kunci:<20} {len(titik):>6} {len(repo):>5}  ' +
              '  '.join(f'{n:>4}' for n in baris))

    print('\nkesimpulan: pilih jarak UI yang hasilnya sama dengan jumlah spot repo '
          '(kolom "repo"), supaya chip dan peta tidak berbeda.')


if __name__ == '__main__':
    main()
