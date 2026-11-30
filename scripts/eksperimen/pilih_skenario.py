"""Pilih foto uji untuk tiap skenario, memakai urutan kelas yang benar.

Urutan kelas acnenew v36 menurut data.yaml:
  ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']

Skenario yang dicari:
  1. hanya jerawat aktif      : ada acne/pimple, tanpa spot/scar
  2. hanya bekas              : ada spot/scar, tanpa acne/pimple
  3. jerawat DAN bekas        : ada keduanya dalam satu wajah
  4. jerawat satu titik di dahi: satu kotak acne/pimple di bagian atas saja,
                                 tanpa lesi lain selain tahi lalat
  5. tahi lalat saja          : hanya mole1/mole2, tanpa acne/pimple/spot/scar

Untuk tiap skenario dipilih satu foto yang paling meyakinkan: kotak terbesar
dan jumlah lesi sesuai, bukan yang pertama ditemukan.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
IMG = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
OUT = ROOT / 'logs/eksperimen/uji_skenario'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']

JERAWAT = {'acne', 'pimple'}
BEKAS = {'spot', 'scar'}
TAHI = {'mole1', 'mole2'}


def baca(path, W=1.0, H=1.0):
    """Kotak per kelas: (nama_kelas, cx, cy, w, h) ternormalisasi."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding='utf8').splitlines():
        p = line.split()
        if len(p) >= 5:
            out.append((NAMA[int(p[0])], float(p[1]), float(p[2]),
                        float(p[3]), float(p[4])))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kandidat = {k: [] for k in
                ('hanya_jerawat', 'hanya_bekas', 'jerawat_dan_bekas',
                 'dahi_satu', 'tahi_lalat')}

    for f in sorted(IMG.glob('*.jpg')):
        boxes = baca(LAB / f'{f.stem}.txt')
        if not boxes:
            continue
        ada = {b[0] for b in boxes}
        n_jerawat = sum(1 for b in boxes if b[0] in JERAWAT)
        n_bekas = sum(1 for b in boxes if b[0] in BEKAS)
        n_tahi = sum(1 for b in boxes if b[0] in TAHI)
        luas = sum(b[3] * b[4] for b in boxes)

        # 1. hanya jerawat
        if n_jerawat >= 2 and n_bekas == 0:
            kandidat['hanya_jerawat'].append((luas, n_jerawat, f))

        # 2. hanya bekas
        if n_bekas >= 2 and n_jerawat == 0:
            kandidat['hanya_bekas'].append((luas, n_bekas, f))

        # 3. jerawat dan bekas bersama
        if n_jerawat >= 2 and n_bekas >= 2:
            kandidat['jerawat_dan_bekas'].append((luas, n_jerawat + n_bekas, f))

        # 4. satu jerawat di dahi, tanpa lesi lain
        jr = [b for b in boxes if b[0] in JERAWAT and b[2] < 0.35]
        lain = [b for b in boxes if b[0] in (JERAWAT | BEKAS) and b[2] >= 0.35]
        if len(jr) == 1 and not lain and n_tahi <= 1:
            kandidat['dahi_satu'].append((jr[0][3] * jr[0][4], 1, f))

        # 5. hanya tahi lalat
        if n_tahi >= 1 and n_jerawat == 0 and n_bekas == 0:
            kandidat['tahi_lalat'].append((luas, n_tahi, f))

    hasil = {}
    for nama, lst in kandidat.items():
        if not lst:
            print(f'{nama}: TIDAK ADA kandidat')
            continue
        lst.sort(reverse=True, key=lambda x: (x[0], x[1]))
        luas, n, f = lst[0]
        dst = OUT / f'{nama}.jpg'
        shutil.copy(f, dst)
        hasil[nama] = {'sumber': f.name, 'jumlah_lesi': n,
                       'jumlah_kandidat': len(lst)}
        print(f'{nama:<18} {n:2d} lesi | {len(lst):4d} kandidat | {f.name[:40]}')

    (OUT / 'pilihan.json').write_text(json.dumps(hasil, indent=2, ensure_ascii=False),
                                      encoding='utf8')
    print('\ntersimpan di', OUT)


if __name__ == '__main__':
    main()
