"""Ukuran petak mana yang paling dekat ke "satu kotak seukuran lesi"?

Penajaman 3x3 sudah dicoba dan gagal (cakupan 0,460 -> 0,206): potongan berukuran
sepertiga petak jatuh di luar sebaran data latih, jadi model berhenti mengenalinya.

Jalan lain: perkecil petak sejak awal, karena masalahnya petak 0,15 lebar wajah
jauh lebih besar dari lesi yang hanya beberapa piksel.

Yang diukur pada tiap ukuran petak:
  - cakupan  : persen lesi anotasi yang pusatnya masuk petak yang menyala
  - kotak    : jumlah petak menyala (setelah digabung) per foto
  - rasio    : sisi petak / sisi lesi. 1,0 = sekecil lesinya
  - petak    : jumlah petak yang harus dinilai model, penentu waktu proses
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
SCAN0 = CFG['scan']
CONF = float(SCAN0.get('gate_conf', 0.22))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
UKURAN = (0.15, 0.12, 0.10)
JUMLAH_FOTO = 6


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
                                    Image.BILINEAR), dtype='float32')
                          for (x, y, z) in petak[s:s + 16]])
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index'])[:, AI].copy())
    return np.concatenate(outs)


def kandidat(arr, pts, tile_rel):
    roi = CFG['roi']
    scan = dict(SCAN0)
    scan['tile_rel'] = tile_rel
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
        area, t = scan['area_rel'][nama[key]] * fw, tile_rel * fw
        n = max(1, int((area - t) / (t * scan['stride'])) + 1)
        for iy in range(n):
            for ix in range(n):
                dy = (iy - (n - 1) / 2) * t * scan['stride']
                dx = (ix - (n - 1) / 2) * t * scan['stride']
                x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                if mask is not None and not mask.box_is_skin(x0, y0, s):
                    continue
                sk, dk, gl = SP.skin_stats(arr[y0:y0 + s, x0:x0 + s],
                                           scan.get('glare_level', 215))
                if dk < 0.1 and sk >= scan.get('skin_min', 0.6) and gl <= scan.get('glare_max', 1.0):
                    out.append((x0, y0, s))
    return out


def gabung(petak, batas_luas=0.14):
    """Sama seperti gabungBertumpuk di aplikasi."""
    sisa = list(petak)
    hasil = []
    while sisa:
        awal = sisa.pop(0)
        grup = [awal]
        ulang = True
        while ulang:
            ulang = False
            sisi = max(g[2] for g in grup)
            jarak = sisi * 0.75
            for j in range(len(sisa) - 1, -1, -1):
                px, py, ps = sisa[j]
                if not any((gx - px) ** 2 + (gy - py) ** 2 < jarak * jarak
                           for (gx, gy, _s) in grup):
                    continue
                xs = [g[0] for g in grup] + [px]
                ys = [g[1] for g in grup] + [py]
                if max(max(xs) - min(xs), max(ys) - min(ys)) + max(sisi, ps) > batas_luas * 1000:
                    pass
                grup.append(sisa.pop(j))
                ulang = True
        xs = [g[0] for g in grup]
        ys = [g[1] for g in grup]
        ss = max(g[2] for g in grup)
        hasil.append((float(np.mean(xs)), float(np.mean(ys)), ss))
    return hasil


def cakupan(kotak, lesi):
    n = 0
    for (lx, ly, lw, lh) in lesi:
        cx, cy = lx + lw / 2, ly + lh / 2
        if any(x <= cx <= x + s and y <= cy <= y + s for (x, y, s) in kotak):
            n += 1
    return n


def rasio(kotak, lesi):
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

    stat = {u: {'lesi': 0, 'cakup': 0, 'kotak': 0, 'rasio': [], 'petak': 0} for u in UKURAN}
    dipakai = 0
    for f in sorted(IMG.glob('*.jpg')):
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
        baris = []
        for u in UKURAN:
            kand = kandidat(arr, pts, u)
            if not kand:
                baris.append(f'{u}:0')
                continue
            p = jalankan(it, im, kand)
            nyala = [k for k, v in zip(kand, p) if v >= CONF]
            g = gabung(nyala)
            s = stat[u]
            s['lesi'] += len(lesi)
            s['cakup'] += cakupan(g, lesi)
            s['kotak'] += len(g)
            s['petak'] += len(kand)
            r = rasio(g, lesi)
            if not np.isnan(r):
                s['rasio'].append(r)
            baris.append(f'{u}:{len(kand)}p/{len(g)}k/{cakupan(g, lesi)}c')
        dipakai += 1
        print(f'  {dipakai}. lesi {len(lesi):>2} | ' + '  '.join(baris))

    print(f'\n{dipakai} foto, {stat[UKURAN[0]]["lesi"]} lesi anotasi')
    print(f'{"tile_rel":>9} {"cakupan":>9} {"kotak":>7} {"sisi/lesi":>10} {"petak":>7} {"petak/foto":>11}')
    for u in UKURAN:
        s = stat[u]
        if not s['lesi']:
            continue
        print(f'{u:>9} {s["cakup"]/s["lesi"]:>9.3f} {s["kotak"]:>7} '
              f'{np.mean(s["rasio"]) if s["rasio"] else float("nan"):>10.1f} '
              f'{s["petak"]:>7} {s["petak"]/dipakai:>11.0f}')


if __name__ == '__main__':
    main()
