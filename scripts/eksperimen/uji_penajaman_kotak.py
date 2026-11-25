"""Kotak seukuran lesi: petak kasar dulu, lalu diperhalus hanya di petak yang menyala.

Masalah: petak aplikasi berukuran 0,15 lebar wajah (sekitar 40-50 piksel pada
selfie), sedangkan jerawat hanya 3-10 piksel. Model karena itu hanya bisa bilang
"area ini berjerawat", dan kotak yang digambar sebesar petak -- jauh lebih besar
dari lesinya. Pengguna melihat kotak raksasa yang menelan kulit bersih, dan lesi
kecil di pipi tidak pernah menang melawan bayangan alis di dahi.

Rencana: setelah tahap petak biasa, petak yang menyala dipecah 3x3 dan dinilai
ulang. Hanya petak yang menyala yang dipecah, jadi biayanya kecil: sekitar 10
petak x 9 = 90 inferensi tambahan, bukan seluruh wajah.

Skrip ini mengukur apakah penajaman itu benar-benar membantu, memakai anotasi
kotak jerawat sebagai acuan:
  - cakupan  : berapa persen lesi anotasi yang punya kotak
  - ukuran   : rata-rata (sisi kotak / sisi lesi). 1,0 = sekecil lesinya
  - jumlah   : berapa kotak yang harus digambar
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
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
PECAH = 3
JUMLAH_FOTO = 12


def anotasi(stem, W, H):
    f = LAB / f'{stem}.txt'
    out = []
    if not f.exists():
        return out
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) < 5 or NAMA[int(p[0])] not in JERAWAT:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append(((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
    return out


def jalankan(it, im, petak):
    if not petak:
        return np.zeros(0)
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    outs = []
    for s in range(0, len(petak), 16):
        batch = np.stack([np.asarray(im.crop((x, y, x + z, y + z)).resize((224, 224),
                                                                         Image.BILINEAR),
                                dtype='float32') for (x, y, z) in petak[s:s + 16]])
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index'])[:, AI].copy())
    return np.concatenate(outs)


def kandidat(arr, pts):
    roi, scan = CFG['roi'], CFG['scan']
    H, W = arr.shape[:2]
    a, b = pts[roi['face_width_landmarks'][0]], pts[roi['face_width_landmarks'][1]]
    fw = float(np.linalg.norm(a - b))
    pusat = {k: pts[d['landmarks']].mean(0) for k, d in roi['roi'].items()}
    pipi = sorted(['cheek_left', 'cheek_right'], key=lambda k: pusat[k][0])
    nama = {**SP.API_REGION, pipi[0]: 'left_cheek', pipi[1]: 'right_cheek'}
    mask = SP.FaceMask(pts) if scan.get('feature_mask') else None
    out = []
    for key in roi['roi']:
        cx, cy = pusat[key]
        area, t = scan['area_rel'][nama[key]] * fw, scan['tile_rel'] * fw
        n = max(1, int((area - t) / (t * scan['stride'])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy = (iy - (n - 1) / 2) * t * scan['stride']
                dx = (ix - (n - 1) / 2) * t * scan['stride']
                x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                if mask is not None and not mask.box_is_skin(x0, y0, s):
                    continue
                sk, dk, gl = SP.skin_stats(arr[y0:y0 + s, x0:x0 + s], scan.get('glare_level', 215))
                if dk < 0.1 and sk >= scan.get('skin_min', 0.6) and gl <= scan.get('glare_max', 1.0):
                    out.append((x0, y0, s))
    return out


def pecah(petak):
    """Bagi satu petak jadi PECAH x PECAH anak petak."""
    out = []
    for (x0, y0, s) in petak:
        sub = s / PECAH
        for iy in range(PECAH):
            for ix in range(PECAH):
                out.append((x0 + ix * sub, y0 + iy * sub, sub))
    return out


def cakupan(kotak, lesi):
    """Lesi dianggap tercakup bila pusatnya masuk salah satu kotak."""
    n = 0
    for (lx, ly, lw, lh) in lesi:
        cx, cy = lx + lw / 2, ly + lh / 2
        if any(x <= cx <= x + s and y <= cy <= y + s for (x, y, s) in kotak):
            n += 1
    return n


def rasio(kotak, lesi):
    """Rata-rata sisi kotak dibagi sisi lesi yang tercakup."""
    v = []
    for (lx, ly, lw, lh) in lesi:
        cx, cy = lx + lw / 2, ly + lh / 2
        for (x, y, s) in kotak:
            if x <= cx <= x + s and y <= cy <= y + s:
                d = max(lw, lh)
                if d > 0:
                    v.append(s / d)
                break
    return float(np.mean(v)) if v else float('nan')


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    img_dir = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'

    total = {k: {'lesi': 0, 'cakup': 0, 'kotak': 0, 'rasio': []} for k in ('kasar', 'halus')}
    dipakai = 0
    for f in sorted(img_dir.glob('*.jpg')):
        if dipakai >= JUMLAH_FOTO:
            break
        try:
            im = Image.open(f).convert('RGB')
            arr = np.asarray(im)
            _n, pts = det(arr)
        except Exception:
            continue
        W, H = im.size
        lesi = anotasi(f.stem, W, H)
        if len(lesi) < 4:
            continue
        kand = kandidat(arr, pts)
        if not kand:
            continue
        p = jalankan(it, im, kand)
        kasar = [k for k, v in zip(kand, p) if v >= CONF]
        if not kasar:
            continue
        anak = pecah(kasar)
        p2 = jalankan(it, im, anak)
        halus = [k for k, v in zip(anak, p2) if v >= CONF]

        for nama, kotak in (('kasar', kasar), ('halus', halus)):
            t = total[nama]
            t['lesi'] += len(lesi)
            t['cakup'] += cakupan(kotak, lesi)
            t['kotak'] += len(kotak)
            r = rasio(kotak, lesi)
            if not np.isnan(r):
                t['rasio'].append(r)
        dipakai += 1
        print(f'  {dipakai:>2}. {f.stem[:22]:<24} lesi {len(lesi):>2} | '
              f'kasar {len(kasar):>3} kotak cakup {cakupan(kasar, lesi):>2} | '
              f'halus {len(halus):>3} kotak cakup {cakupan(halus, lesi):>2}')

    print(f'\n{JUMLAH_FOTO} foto, {total["kasar"]["lesi"]} lesi anotasi')
    print(f'{"tahap":<8} {"cakupan":>9} {"kotak":>7} {"kotak/lesi":>11} {"sisi kotak/sisi lesi":>21}')
    for nama in ('kasar', 'halus'):
        t = total[nama]
        if not t['lesi']:
            continue
        print(f'{nama:<8} {t["cakup"]/t["lesi"]:>9.3f} {t["kotak"]:>7} '
              f'{t["kotak"]/t["lesi"]:>11.1f} {np.mean(t["rasio"]) if t["rasio"] else float("nan"):>21.1f}')


if __name__ == '__main__':
    main()
