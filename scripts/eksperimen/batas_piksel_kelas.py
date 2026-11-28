"""Hitung berapa piksel tiap kelas lesi pada petak aplikasi.

Acuan pengukuran: pada 400 foto selfie anotasi `acnenew` (lebar 512 px), kotak
`acne` berukuran median 12,6 px. Jerawat meradang berdiameter sekitar 4 mm,
sedangkan komedo (blackhead/whitehead) dan milia berdiameter 0,5-1,5 mm. Rasio
itu dipakai untuk memperkirakan ukuran kelas lain, karena dataset selfie yang
ada tidak menganotasi keenam kelas tersebut.

Tujuannya bukan mendapatkan angka presisi, melainkan menunjukkkan orde
besarnya: berapa piksel yang benar-benar tersedia bagi model di dalam petak
224x224. Kalau hasilnya di bawah belasan piksel, tidak ada dataset maupun
arsitektur yang bisa membedakannya pada jarak itu.
"""
import json
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
TILE_REL = CFG['scan']['tile_rel']

# Hasil ukur dari Dataset/acnenew_acne-new_v36: acne median 12,6 px, foto 512 px.
ACNE_PX = 12.6
FOTO_PX = 512
ACNE_MM = 4.0          # jerawat meradang
LEBAR_WAJAH_REL = 0.59  # wajah mengisi ~59% lebar foto selfie

# Diameter khas tiap kelas dalam mm.
MM = {
    'Acne': (3.0, 5.0),
    'Purulent': (2.0, 4.0),
    'Papular': (1.0, 3.0),
    'Cysts': (4.0, 10.0),
    'Birthmark': (5.0, 20.0),
    'Scars': (2.0, 6.0),
    'Blackhead': (0.4, 1.0),
    'Whitehead': (0.4, 1.0),
    'Milium': (1.0, 2.0),
}


def main():
    lebar_wajah = FOTO_PX * LEBAR_WAJAH_REL
    petak_px = lebar_wajah * TILE_REL
    px_per_mm = ACNE_PX / ACNE_MM

    print(f'Acuan: acne {ACNE_PX} px = {ACNE_MM} mm pada foto {FOTO_PX} px')
    print(f'Lebar wajah ~{lebar_wajah:.0f} px, petak aplikasi {petak_px:.0f} px '
          f'({TILE_REL:.0%} lebar wajah)\n')

    print(f'{"kelas":<12}{"diameter mm":>14}{"px di foto":>12}{"px di petak 224":>17}  {"status":>12}')
    hasil = {}
    for nama, (mm_kecil, mm_besar) in MM.items():
        px_kecil = mm_kecil * px_per_mm
        px_besar = mm_besar * px_per_mm
        # Perbesaran petak ke 224 berlaku untuk semua ukuran.
        skala = 224 / petak_px
        di224_kecil = px_kecil * skala
        di224_besar = px_besar * skala
        tengah = (di224_kecil + di224_besar) / 2
        status = ('terbaca' if tengah >= 24 else
                  'marginal' if tengah >= 12 else 'tidak terbaca')
        hasil[nama] = {'mm': [mm_kecil, mm_besar],
                       'px_petak_224': [round(di224_kecil, 1), round(di224_besar, 1)],
                       'status': status}
        print(f'{nama:<12}{f"{mm_kecil}-{mm_besar}":>14}'
              f'{f"{px_kecil:.1f}-{px_besar:.1f}":>12}'
              f'{f"{di224_kecil:.0f}-{di224_besar:.0f}":>17}  {status:>12}')

    print()
    print('Ambang yang dipakai: >=24 px terbaca, 12-24 px marginal, <12 px tidak terbaca.')
    print('Angka mm adalah diameter khas tiap jenis lesi, bukan hasil ukur dataset.')

    out = ROOT / 'outputs/condition_v31/hardneg/retrain_appgeom/batas_piksel_kelas.json'
    out.write_text(json.dumps({'tile_rel': TILE_REL, 'acuan': {
        'acne_px': ACNE_PX, 'foto_px': FOTO_PX, 'acne_mm': ACNE_MM},
        'hasil': hasil}, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
