"""Gabungkan petak lesi dengan batas luas, bukan hanya jarak.

Masalah: pada foto yang penuh jerawat, aplikasi hanya menggambar 2 kotak. Setelah
ditelusuri, 10 petak lolos ambang tetapi semuanya bersambung menjadi dua kelompok
besar, karena aturan gabung sekarang (jarak < 0,75 sisi petak) selalu menyatukan
petak bertetangga: jarak antar petak memang hanya 0,55 sisi.

Mengecilkan jarak gabung sampai 0,50 memang menambah kotak (2 -> 6), tetapi
merusak kasus sebaliknya: satu lesi di dahi pecah menjadi 3 kotak, karena tiap
petak jadi kotaknya sendiri.

Jalan tengah: tetap menyambung petak bertetangga, tetapi hentikan penggabungan
begitu sebaran kelompok melewati batas luas. Ini sama dengan cara `batasArea`
(0,30) di `lesion_areas.dart` membatasi penggabungan di sisi tampilan.

Skrip ini menguji beberapa batas luas dan memilih yang paling dekat ke jumlah
lesi anotasi pada ketiga foto, dengan penalti bila satu lesi pecah.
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
BATAS = (0.0, 0.10, 0.14, 0.18, 0.22, 0.30)   # 0.0 = tanpa batas (perilaku sekarang)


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


def kelompok(titik, faktor, batas_luas):
    """Sambung petak bertetangga, berhenti bila sebaran kelompok melebihi batas."""
    sisa = list(titik)
    hasil = []
    while sisa:
        awal = sisa.pop(0)
        grup = [awal]
        berubah = True
        while berubah:
            berubah = False
            xs = [g[0] for g in grup]
            ys = [g[1] for g in grup]
            ukuran = max(g[2] for g in grup)
            jarak = ukuran * faktor
            for j in range(len(sisa) - 1, -1, -1):
                px, py, ps = sisa[j]
                dekat = any((gx - px) ** 2 + (gy - py) ** 2 < jarak * jarak
                            for (gx, gy, _gs) in grup)
                if not dekat:
                    continue
                if batas_luas > 0:
                    nx = max(max(xs), px) - min(min(xs), px)
                    ny = max(max(ys), py) - min(min(ys), py)
                    if max(nx, ny) + max(ukuran, ps) > batas_luas:
                        continue      # terlalu melebar, biarkan jadi kelompok sendiri
                grup.append(sisa.pop(j))
                berubah = True
        xs = [g[0] for g in grup]
        ys = [g[1] for g in grup]
        ss = max(g[2] for g in grup)
        lebar = max(max(xs) - min(xs), max(ys) - min(ys)) + ss
        hasil.append((float(np.mean(xs)), float(np.mean(ys)), min(lebar, 0.45)))
    return hasil


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    data = []
    for kunci in ('jerawat_dan_bekas', 'hanya_jerawat', 'dahi_satu'):
        if kunci not in PILIHAN:
            continue
        foto = FOLDER / f'{kunci}.jpg'
        sebenarnya = jumlah_anotasi(PILIHAN[kunci]['sumber'])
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
        titik = [((x + s / 2) / W, (y + s / 2) / H, s / W)
                 for i, (x, y, s, _r) in enumerate(boxes) if acne[i] >= CONF]
        data.append((kunci, sebenarnya, titik))

    print(f'{"foto":<20} {"anotasi":>8} {"petak":>6}  ' +
          '  '.join(f'{b:.2f}' for b in BATAS))
    skor = {b: [] for b in BATAS}
    for kunci, sebenarnya, titik in data:
        baris = []
        for b in BATAS:
            n = min(len(kelompok(titik, 0.75, b)), MAXSPOT)
            baris.append(n)
            skor[b].append(abs(n - sebenarnya))
        print(f'{kunci:<20} {sebenarnya:>8} {len(titik):>6}  ' +
              '  '.join(f'{n:>4}' for n in baris))

    print('\nrata-rata selisih terhadap jumlah anotasi:')
    for b in BATAS:
        label = 'tanpa batas (sekarang)' if b == 0 else f'batas luas {b:.2f}'
        print(f'  {label:<24} {np.mean(skor[b]):.2f}')

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/setel_batas_luas.json'
    out.write_text(json.dumps({'batas': list(BATAS),
                               'selisih': {str(b): float(np.mean(skor[b]))
                                           for b in BATAS}}, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
