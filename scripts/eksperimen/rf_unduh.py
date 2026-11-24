"""Unduh dataset Roboflow yang berisi subtipe lesi langka.

Kelas yang selama ini nol petak di domain aplikasi: Blackhead, Cysts, Milium,
Papular, Purulent, Whitehead. Dua dataset yang menyebut kelas-kelas itu dengan
jumlah gambar memadai:

  acnetypes6  Papule, Whiteheads, cyst, Blackheads, Pustule, Nodules (11.504 img)
  skinprob6   Acne-Mild, Milia, pustular, Rosacea, Blackhead, cystic (4.650 img)

faceskin13 hanya 85 gambar, jadi dilewati: terlalu kecil untuk menambah apa pun
dan hanya menambah waktu.

Kunci API dibaca dari berkas di luar repo. Format yang diminta RoBoflow adalah
YOLOv8 dengan anotasi kotak, karena label per lesi itu yang dibutuhkan, bukan
label per gambar.
"""
import sys
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
KEY = Path(sys.argv[1]).read_text(encoding='utf8').strip()
DEST = ROOT / 'Dataset/lesi_langka'
DEST.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ('acnetypes6', 'sujal-gupta-u0zee', 'acne_types_detection', 1),
    ('skinprob6', 'datsci', 'skin_problems_detection-ufw0l', 1),
]


def main():
    from roboflow import Roboflow

    rf = Roboflow(api_key=KEY)
    for name, ws, proj, ver in TARGETS:
        out = DEST / f'{name}_{proj}_v{ver}'
        if out.exists() and any(out.iterdir()):
            print(f'{name}: sudah ada di {out}, dilewati')
            continue
        print(f'\n=== mengunduh {name} ({ws}/{proj} v{ver})')
        try:
            ds = rf.workspace(ws).project(proj).version(ver).download('yolov8', location=str(out))
            print('  selesai:', ds.location)
        except Exception as e:
            print('  GAGAL:', type(e).__name__, e)


if __name__ == '__main__':
    main()
