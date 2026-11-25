"""Keputusan akhir penyaring warna: diukur di tingkat WAJAH, bukan petak.

Uji petak sudah selesai:
  - R2 menaikkan cakupan lesi 0,768 -> 0,797 (52 wajah beranotasi)
  - R2 menaikkan petak positif palsu 7,00 -> 7,72 per wajah bersih (+10%)
  - foto bekas jerawat bercahaya hangat: 1 petak -> 5 petak (gerbang butuh 3)

Tetapi pengguna melihat hasil per wajah: apakah "Jerawat" muncul atau tidak.
Aplikasi memutuskan dengan `layakTampil`: rata-rata top-4 petak kelas itu harus
>= ambang kelasnya (Acne 0,34). Petak bertambah hanya berguna bila itu membuat
wajah berjerawat yang tadinya luput sekarang terdeteksi, tanpa membuat wajah
bersih ikut menyala.

Skrip ini mengukur tepat itu pada dua kelompok, memakai model terpasang:
  - wajah berjerawat : berapa persen yang lolos ambang Acne
  - wajah bersih     : berapa persen yang ikut menyala (positif palsu)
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
SKIN_MIN = float(SCAN.get('skin_min', 0.6))
TOP_K = int(SCAN.get('gate_top_k', 4))
AMBANG = float(SCAN.get('gate_top_conf_by_class', {}).get('Acne', 0.38))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
IMG_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
BERSIH = {'acne', 'pimple', 'scar'}
PER_KELOMPOK = 30


def label(stem):
    f = LAB_DIR / f'{stem}.txt'
    if not f.exists():
        return 'bersih'
    ada = set()
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) >= 5:
            ada.add(NAMA[int(p[0])])
    if ada & JERAWAT:
        return 'jerawat'
    if ada & BERSIH:
        return 'bersih'
    return 'bersih'


def kroma(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
            128 + 0.5 * r - 0.418688 * g - 0.081312 * b)


def lolos(tile, aturan):
    a = tile.astype(np.float32)
    if (a.max(-1) < 12).mean() >= 0.1:
        return False
    if (a.min(-1) > SCAN.get('glare_level', 215)).mean() > SCAN.get('glare_max', 0.06):
        return False
    cb, cr = kroma(a)
    if aturan == 'R0':
        return float(((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).mean()) >= SKIN_MIN
    return float(((cr >= 125) & (cr <= 185) & (cb >= 70) & (cb <= 135)).mean()) >= SKIN_MIN


def petak_kandidat(arr, pts):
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
                out.append((x0, y0, s))
    return out


def infer(it, im, petak):
    if not petak:
        return np.zeros((0, 10))
    di, do = it.get_input_details()[0], it.get_output_details()[0]
    outs = []
    for s in range(0, len(petak), 16):
        batch = np.stack([
            np.asarray(im.crop((x, y, x + z, y + z)).resize((224, 224), Image.BILINEAR),
                       dtype='float32') for (x, y, z) in petak[s:s + 16]])
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index']).copy())
    return np.concatenate(outs, 0)


def bukti(prob):
    """layakTampil: rata-rata top-K peluang kelas Acne di seluruh petak."""
    if len(prob) < MIN_PATCH:
        return 0.0
    v = np.sort(prob)[::-1][:TOP_K]
    return float(v.mean())


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    semua = sorted(IMG_DIR.glob('*.jpg'))
    jerawat = [f for f in semua if label(f.stem) == 'jerawat'][:PER_KELOMPOK]
    bersih = [f for f in semua if label(f.stem) == 'bersih'][:PER_KELOMPOK]
    print(f'{len(jerawat)} wajah berjerawat, {len(bersih)} wajah bersih')
    print(f'ambang Acne {AMBANG} (top-{TOP_K} rata-rata), skin_min {SKIN_MIN}\n')

    hasil = {r: {'jerawat_ok': 0, 'jerawat_n': 0, 'bersih_salah': 0, 'bersih_n': 0,
                 'petak': 0} for r in ('R0', 'R2')}
    for nama_kel, daftar in (('jerawat', jerawat), ('bersih', bersih)):
        for i, f in enumerate(daftar, 1):
            try:
                im = Image.open(f).convert('RGB')
                arr = np.asarray(im)
                _n, pts = det(arr)
            except Exception:
                continue
            kand = petak_kandidat(arr, pts)
            if not kand:
                continue
            for r in ('R0', 'R2'):
                dipakai = [k for k in kand if lolos(arr[k[1]:k[1] + k[2], k[0]:k[0] + k[2]], r)]
                prob = infer(it, im, dipakai)
                b = bukti(prob[:, AI]) if len(prob) else 0.0
                s = hasil[r]
                s['petak'] += len(dipakai)
                if nama_kel == 'jerawat':
                    s['jerawat_n'] += 1
                    if b >= AMBANG:
                        s['jerawat_ok'] += 1
                else:
                    s['bersih_n'] += 1
                    if b >= AMBANG:
                        s['bersih_salah'] += 1
            if i % 10 == 0:
                print(f'  ... {nama_kel} {i}')

    print(f'\n{"aturan":<6} {"petak":>7} {"jerawat tertangkap":>20} {"bersih salah nyala":>20}')
    for r in ('R0', 'R2'):
        s = hasil[r]
        if not s['jerawat_n'] or not s['bersih_n']:
            continue
        print(f'{r:<6} {s["petak"]:>7} '
              f'{s["jerawat_ok"]:>10}/{s["jerawat_n"]} ({s["jerawat_ok"]/s["jerawat_n"]*100:>4.0f}%) '
              f'{s["bersih_salah"]:>13}/{s["bersih_n"]} ({s["bersih_salah"]/s["bersih_n"]*100:>4.0f}%)')

    print('\nR2 dipakai hanya bila "jerawat tertangkap" naik dan "bersih salah nyala" '
          'tidak naik lebih dari ~5 poin.')


if __name__ == '__main__':
    main()
