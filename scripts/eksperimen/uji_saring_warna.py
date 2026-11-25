"""Uji beberapa aturan penyaring warna kulit, bukan hanya menebak lebih longgar.

Masalah: pada foto dengan cahaya hangat, 121 dari 301 petak (40%) ditolak oleh
`skin_stats`, sehingga kadang hanya 1 petak tersisa padahal gerbang butuh >= 3.
Aturan sekarang memakai batas YCbCr mutlak: Cr 133-173, Cb 77-127.

Cahaya hangat menaikkan Cr dan menurunkan Cb. Kulit yang sama bisa keluar batas
hanya karena suhu warna lampu, bukan karena isinya bukan kulit.

Yang diuji bukan "apakah petak bertambah", tetapi "apakah lesi yang dianotasi
tetap tercakup". Aturan yang lebih longgar tetapi membuang lesi tidak berguna.

Aturan:
  R0  batas sekarang (Cr 133-173, Cb 77-127)
  R1  seimbangkan putih dulu (gray-world), lalu batas yang sama
  R2  batas diperlebar (Cr 125-185, Cb 70-135)
  R3  relatif: kulit bila kroma mendekati median kroma wajah itu sendiri
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import selfie_patches as SP  # noqa: E402

CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
FOLDER = ROOT / 'logs/eksperimen/uji_skenario'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
PILIHAN = json.loads((FOLDER / 'pilihan.json').read_text(encoding='utf8'))
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}
SKIN_MIN = float(SCAN.get('skin_min', 0.4))


def baca_anotasi(sumber, W, H):
    """Kotak jerawat pada anotasi, dinormalkan 0-1."""
    f = LAB / f'{Path(sumber).stem}.txt'
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) < 5 or NAMA[int(p[0])] not in JERAWAT:
            continue
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append((cx * W, cy * H, w * W, h * H))
    return out


def kroma(arr):
    a = arr.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return cb, cr


def putih_seimbang(arr):
    """Gray-world: samakan rata-rata tiap kanal supaya cahaya hangat netral."""
    a = arr.astype(np.float32)
    m = a.reshape(-1, 3).mean(0)
    if min(m) < 1e-3:
        return arr
    a *= (m.mean() / m)
    return np.clip(a, 0, 255).astype(np.uint8)


def lolos(arr_tile, aturan, median_kroma=None):
    """True bila petak dianggap kulit menurut aturan tertentu."""
    a = arr_tile.astype(np.float32)
    dk = (a.max(-1) < 12).mean()
    gl = (a.min(-1) > SCAN.get('glare_level', 215)).mean()
    if dk >= 0.1 or gl > SCAN.get('glare_max', 1.0):
        return False

    if aturan == 'R1':
        cb, cr = kroma(putih_seimbang(arr_tile))
    else:
        cb, cr = kroma(arr_tile)

    if aturan in ('R0', 'R1'):
        return float(((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).mean()) >= SKIN_MIN
    if aturan == 'R2':
        return float(((cr >= 125) & (cr <= 185) & (cb >= 70) & (cb <= 135)).mean()) >= SKIN_MIN
    if aturan == 'R3':
        if median_kroma is None:
            return False
        mcb, mcr = median_kroma
        jarak = np.sqrt((cb - mcb) ** 2 + (cr - mcr) ** 2)
        return float((jarak <= 22).mean()) >= SKIN_MIN
    raise ValueError(aturan)


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    aturan = ('R0', 'R1', 'R2', 'R3')
    total = {r: [0, 0, 0] for r in aturan}   # petak, lesi tercakup, lesi total

    print(f'{"foto":<20} {"lesi":>5} ' + ' '.join(f'{r}:petak/cakup' for r in aturan))
    for kunci in ('jerawat_dan_bekas', 'hanya_jerawat', 'dahi_satu', 'hanya_bekas', 'tahi_lalat'):
        if kunci not in PILIHAN:
            continue
        foto = FOLDER / f'{kunci}.jpg'
        if not foto.exists():
            continue
        im = Image.open(foto).convert('RGB')
        arr = np.asarray(im)
        H, W = arr.shape[:2]
        _n, pts = det(arr)

        # Semua petak kandidat tanpa penyaring warna (masker geometris tetap jalan)
        roi, scan = CFG['roi'], CFG['scan']
        a, b = pts[roi['face_width_landmarks'][0]], pts[roi['face_width_landmarks'][1]]
        fw = float(np.linalg.norm(a - b))
        pusat = {k: pts[d['landmarks']].mean(0) for k, d in roi['roi'].items()}
        mask = SP.FaceMask(pts) if scan.get('feature_mask') else None

        # Nama region landmark (cheek_left) berbeda dari nama area di konfigurasi
        # (left_cheek). Petakan sama seperti app_tiles.
        pipi = sorted(['cheek_left', 'cheek_right'], key=lambda k: pusat[k][0])
        nama_area = {**SP.API_REGION, pipi[0]: 'left_cheek', pipi[1]: 'right_cheek'}

        kandidat = []
        for key in roi['roi']:
            cx, cy = pusat[key]
            region = nama_area[key]
            area, t = scan['area_rel'][region] * fw, scan['tile_rel'] * fw
            n = max(1, int((area - t) / (t * scan['stride'])) + 1)
            for iy in range(n):
                for ix in range(n):
                    dy = (iy - (n - 1) / 2) * t * scan['stride']
                    dx = (ix - (n - 1) / 2) * t * scan['stride']
                    x0, y0, s = SP.crop_box(W, H, cx + dx, cy + dy, t)
                    if mask is not None and not mask.box_is_skin(x0, y0, s):
                        continue
                    kandidat.append((x0, y0, s))

        lesi = baca_anotasi(PILIHAN[kunci]['sumber'], W, H)

        # median kroma seluruh wajah untuk aturan relatif
        semua = np.concatenate([kroma(arr[y0:y0 + s, x0:x0 + s])[0].ravel()[::7]
                                for (x0, y0, s) in kandidat[:40]]) if kandidat else None
        semua_cr = np.concatenate([kroma(arr[y0:y0 + s, x0:x0 + s])[1].ravel()[::7]
                                   for (x0, y0, s) in kandidat[:40]]) if kandidat else None
        mk = (float(np.median(semua)), float(np.median(semua_cr))) if semua is not None else None

        baris = {}
        for r in aturan:
            lolos_petak = [k for k in kandidat
                           if lolos(arr[k[1]:k[1] + k[2], k[0]:k[0] + k[2]], r, mk)]
            tercakup = 0
            for (lx, ly, lw, lh) in lesi:
                if any(k[0] <= lx <= k[0] + k[2] and k[1] <= ly <= k[1] + k[2]
                       for k in lolos_petak):
                    tercakup += 1
            baris[r] = (len(lolos_petak), tercakup)
            total[r][0] += len(lolos_petak)
            total[r][1] += tercakup
            total[r][2] += len(lesi)
        print(f'{kunci:<20} {len(lesi):>5} ' +
              ' '.join(f'{baris[r][0]:>7}/{baris[r][1]}' for r in aturan))

    print(f'\n{"TOTAL":<20} {total["R0"][2]:>5} ' +
          ' '.join(f'{total[r][0]:>7}/{total[r][1]}' for r in aturan))
    print('\nkolom: jumlah petak diterima / jumlah lesi anotasi yang tercakup')
    for r in aturan:
        hilang = total[r][2] - total[r][1]
        print(f'  {r}: {total[r][0]:4d} petak, {hilang:3d} lesi tidak tercakup')


if __name__ == '__main__':
    main()
