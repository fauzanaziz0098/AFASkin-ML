"""Ekstrak dataset skinprob6 yang gagal karena nama berkas terlalu panjang.

Unduhan Roboflow berhenti dengan FileNotFoundError saat menulis ke
`skinprob6_.../test/images/acne-face-71__ProtectWyJQcm90ZWN0Il0_...jpg`.
Penyebabnya batas panjang path Windows (260 karakter), bukan berkas yang hilang.

Solusinya: unduh zhip ke folder pendek di dalam repo, lalu ekstrak sendiri dengan
awalan `\\\\?\\` yang mematikan batas panjang path. Semua tetap di dalam repo.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
KEY = (ROOT / '.secrets/roboflow_api_key').read_text(encoding='utf8').strip()
SHORT = ROOT / 'Dataset/ll'          # nama pendek supaya path berkas tetap muat
TARGET = ROOT / 'Dataset/lesi_langka/skinprob6'


def main():
    import urllib.request

    SHORT.mkdir(parents=True, exist_ok=True)
    zip_path = SHORT / 'skinprob6.zip'

    url = ('https://api.roboflow.com/dataset/skin_problems_detection-ufw0l/'
           f'download/yolov8?api_key={KEY}')
    if not zip_path.exists():
        print('mengunduh...')
        urllib.request.urlretrieve(url, zip_path)
    print('zip:', zip_path.stat().st_size // 1024 // 1024, 'MB')

    TARGET.mkdir(parents=True, exist_ok=True)
    # \\?\ mematikan batas 260 karakter sehingga nama panjang bisa ditulis
    long_target = '\\\\?\\' + str(TARGET.resolve())
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith('/'):
                continue
            dest = Path(long_target) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(dest, 'wb') as out:
                out.write(src.read())
            n += 1
    print('berkas diekstrak:', n)

    imgs = len(list(TARGET.rglob('*.jpg'))) + len(list(TARGET.rglob('*.png')))
    labs = len(list(TARGET.rglob('labels/*.txt')))
    print(f'gambar {imgs} | label {labs}')

    zip_path.unlink(missing_ok=True)
    try:
        SHORT.rmdir()
    except OSError:
        pass


if __name__ == '__main__':
    main()
