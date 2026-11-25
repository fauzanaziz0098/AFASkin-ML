"""Apakah melonggarkan batas warna kulit memunculkan jerawat palsu di wajah bersih?

`uji_saring_warna_sampel.py` menunjukkan batas diperlebar (R2) menaikkan cakupan
lesi dari 0,768 ke 0,797 tanpa satu pun foto jatuh di bawah 3 petak. Tetapi petak
yang lebih banyak berarti lebih banyak kesempatan model melihat tekstur kulit
normal dan menyebutnya jerawat.

Skrip ini menguji justru sisi bahayanya: pada wajah BERSIH (tanpa anotasi
jerawat), berapa petak yang melewati `gate_conf` untuk kelas Acne di bawah R0 dan
R2, memakai model yang benar-benar dipasang di aplikasi.

Aturan dipakai hanya bila tidak menambah wajah bersih yang salah menyala.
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
SKIN_MIN = float(SCAN.get('skin_min', 0.4))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
IMG_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB_DIR = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JUMLAH = 25


def bersih(stem):
    """True bila tidak ada kotak jerawat maupun bekas."""
    f = LAB_DIR / f'{stem}.txt'
    if not f.exists():
        return True
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) >= 5 and NAMA[int(p[0])] in {'acne', 'pimple', 'scar'}:
            return False
    return True


def kroma(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
            128 + 0.5 * r - 0.418688 * g - 0.081312 * b)


def lolos(tile, aturan):
    a = tile.astype(np.float32)
    if (a.max(-1) < 12).mean() >= 0.1 or (a.min(-1) > SCAN.get('glare_level', 215)).mean() > SCAN.get('glare_max', 1.0):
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


def jalankan(it, im, petak):
    if not petak:
        return np.zeros(0)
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
        outs.append(it.get_tensor(do['index'])[:, AI].copy())
    return np.concatenate(outs)


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()

    bersih_foto = [f for f in sorted(IMG_DIR.glob('*.jpg')) if bersih(f.stem)][:JUMLAH]
    print(f'{len(bersih_foto)} wajah bersih diuji\n')

    stat = {'R0': {'nyala': 0, 'petak': 0, 'foto': 0, 'maks': 0.0},
            'R2': {'nyala': 0, 'petak': 0, 'foto': 0, 'maks': 0.0}}
    for i, f in enumerate(bersih_foto, 1):
        try:
            im = Image.open(f).convert('RGB')
        except Exception:
            continue
        arr = np.asarray(im)
        try:
            _n, pts = det(arr)
        except Exception:
            continue
        kand = petak_kandidat(arr, pts)
        if not kand:
            continue
        for r in ('R0', 'R2'):
            dipakai = [k for k in kand if lolos(arr[k[1]:k[1] + k[2], k[0]:k[0] + k[2]], r)]
            p = jalankan(it, im, dipakai)
            s = stat[r]
            s['foto'] += 1
            s['petak'] += len(dipakai)
            nyala = int((p >= CONF).sum())
            s['nyala'] += nyala
            if nyala >= 3:
                s['maks'] = max(s['maks'], float(p.max()) if len(p) else 0.0)
        if i % 10 == 0:
            print(f'  ... {i} foto')

    print(f'\n{"aturan":<6} {"foto":>5} {"petak":>7} {"petak>=conf":>12} '
          f'{"per foto":>9} {"foto salah":>11}')
    for r in ('R0', 'R2'):
        s = stat[r]
        if not s['foto']:
            continue
        print(f'{r:<6} {s["foto"]:>5} {s["petak"]:>7} {s["nyala"]:>12} '
              f'{s["nyala"]/s["foto"]:>9.2f} {s["maks"]:>11.3f}')

    print('\n"petak>=conf": jumlah petak di wajah bersih yang disebut Acne dengan '
          'peluang di atas ambang. Angka ini tidak boleh naik banyak.')
    print('"foto salah": peluang tertinggi di antara wajah bersih yang punya >=3 petak nyala.')


if __name__ == '__main__':
    main()
