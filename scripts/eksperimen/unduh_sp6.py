"""Unduh dan ekstrak skinprob6 dengan dukungan path panjang Windows.

Roboflow menolak menulis nama berkas panjangnya sendiri karena batas 260
karakter Windows (`FileNotFoundError` pada nama seperti
`stock-photo-icepick-scars-acne-on-cheek-...jpg`). Pustaka Roboflow tidak punya
jalan keluar untuk itu.

Karena itu ekspornya diambil lewat API, lalu diunduh dan diekstrak sendiri
memakai awalan `\\\\?\\` yang mematikan batas panjang path. Semua berkas tetap di
dalam repo, di `Dataset/lesi_langka/sp6/`.
"""
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
KEY = (ROOT / '.secrets/roboflow_api_key').read_text(encoding='utf8').strip()
DEST = ROOT / 'Dataset/lesi_langka/sp6'
ZIP = ROOT / 'Dataset/lesi_langka/sp6.zip'


def export_link():
    url = ('https://api.roboflow.com/datsci/skin_problems_detection-ufw0l/1/'
           f'yolov8?api_key={KEY}')
    d = json.load(urllib.request.urlopen(url, timeout=60))
    e = d.get('export') or {}
    link = e.get('link') or e.get('url')
    if not link:
        raise SystemExit(f'ekspor belum siap: {json.dumps(e)[:200]}')
    return link


def main():
    if DEST.exists() and any(DEST.rglob('*.jpg')):
        print('sudah ada:', DEST)
    else:
        link = export_link()
        print('mengunduh ekspor...')
        urllib.request.urlretrieve(link, ZIP)
        print('zip:', ZIP.stat().st_size // 1024 // 1024, 'MB')

        DEST.mkdir(parents=True, exist_ok=True)
        # \\?\ mematikan batas 260 karakter sehingga nama panjang bisa ditulis
        base = '\\\\?\\' + str(DEST.resolve())
        n = 0
        with zipfile.ZipFile(ZIP) as z:
            for name in z.namelist():
                if name.endswith('/'):
                    continue
                target = Path(base) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(target, 'wb') as out:
                    out.write(src.read())
                n += 1
        print('berkas diekstrak:', n)
        ZIP.unlink(missing_ok=True)

    imgs = list(DEST.rglob('*.jpg')) + list(DEST.rglob('*.png'))
    labs = list(DEST.rglob('labels/*.txt'))
    print(f'gambar {len(imgs)} | label {len(labs)}')
    for y in sorted(DEST.glob('*.yaml')):
        print('yaml:', y.read_text(encoding='utf8', errors='replace')[:300])


if __name__ == '__main__':
    main()
