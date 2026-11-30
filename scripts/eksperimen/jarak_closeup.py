"""Berapa dekat pengguna harus memotret agar mode close-up berfungsi?

Konteks
-------
Enam kelas (Blackhead, Cysts, Milium, Papular, Purulent, Whitehead) bekerja pada
petak close-up: F1 0,58-0,88 pada 8.777 petak uji berlabel lengkap
(`outputs/condition_v31/hardneg/retrain_appgeom/per_kelas.json`). Tetapi pada 241
wajah selfie keenamnya muncul 0%.

Menurunkan `tile_rel` tidak menolong (sudah diuji: tetap 0,0% pada 0,15/0,10/0,07),
karena memperkecil petak hanya memperbesar piksel yang sudah ada. Yang benar-benar
menambah informasi adalah bidang pandang yang lebih sempit: kamera menangkap
milimeter kulit dengan lebih banyak piksel sensor.

Skrip ini menghitung jarak memotret yang dibutuhkan untuk itu.

Asumsi (dinyatakan terbuka, bukan hasil ukur)
---------------------------------------------
  - kamera HP 4000 px pada sisi lebar (12 MP)
  - sudut pandang 70 derajat
  - lesi harus menempati >=28 px di dalam petak 224, mengikuti ukuran lesi pada
    data pelatihan akne6 (median 28 px pada foto 640 px)
  - diameter lesi memakai ukuran khas tiap jenis, bukan hasil ukur dataset

Hasilnya perkiraan orde besaran untuk merancang UI, bukan angka presisi.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
KELUAR = ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom'

UKURAN_MM = {
    'Blackhead': 0.7,
    'Whitehead': 0.7,
    'Milium': 1.5,
    'Papular': 2.0,
    'Purulent': 3.0,
    'Cysts': 6.0,
    'Acne': 4.0,
    'Scars': 4.0,
}

BUTUH_PX = 28
KAMERA_PX = 4000
FOV_DEG = 70


def main():
    lebar_per_cm = 2 * 10 * math.tan(math.radians(FOV_DEG / 2))   # mm per cm jarak
    print(f'Kamera {KAMERA_PX} px, FOV {FOV_DEG} derajat')
    print(f'Bidang pandang {lebar_per_cm:.1f} mm per cm jarak')
    print(f'Target: lesi >= {BUTUH_PX} px\n')

    print(f'{"kelas":<12}{"diameter":>10}{"px/mm":>9}{"jarak maks":>12}')
    hasil = {}
    for nama, mm in UKURAN_MM.items():
        px_per_mm = BUTUH_PX / mm
        jarak = KAMERA_PX / px_per_mm / lebar_per_cm
        print(f'{nama:<12}{mm:>9.1f}mm{px_per_mm:>9.1f}{jarak:>10.1f} cm')
        hasil[nama] = {'diameter_mm': mm, 'jarak_maks_cm': jarak}

    print('\nMakin dekat dari angka itu makin aman. Kelompok komedo (blackhead,')
    print('whitehead) menuntut jarak paling dekat, sekitar 7 cm.')

    out = KELUAR / 'jarak_closeup.json'
    out.write_text(json.dumps({'asumsi': {'kamera_px': KAMERA_PX, 'fov_deg': FOV_DEG,
                                          'butuh_px_lesi': BUTUH_PX},
                               'hasil': hasil}, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
