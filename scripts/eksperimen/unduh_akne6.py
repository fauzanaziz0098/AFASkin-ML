"""Unduh "Acne Dataset 6 Classes" lalu ukur: berapa persen fotonya wajah utuh?

Kenapa ini relevan: enam kelas yang mati di selfie (Blackhead, Cysts, Milium,
Papular, Purulent, Whitehead) tersedia di dataset close-up, tetapi di sana model
tidak pernah belajar mengenalinya pada ukuran lesi yang wajar di selfie.

Kalau ada dataset dengan kelas yang sama tetapi fotonya **wajah utuh**, itu jalan
keluar tanpa pelabelan manual. Dataset "Acne Dataset 6 Classes" di Roboflow
menggabungkan beberapa sumber dan memakai kelas blackhead, cyst, nodule, papule,
pustule — mendekati enam kelas yang dibutuhkan.

Yang diukur bukan jumlah gambarnya, tetapi **laju wajah**: berapa persen foto
yang landmark wajahnya terdeteksi. Foto close-up tidak berguna untuk melatih
petak selfie, sebesar apa pun datasetnya.
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))

import selfie_patches as SP  # noqa: E402

KEY = (ROOT / '.secrets/roboflow_api_key').read_text(encoding='utf8').strip()
DEST = ROOT / 'Dataset/lesi_langka/akne6'
ZIP = ROOT / 'Dataset/lesi_langka/akne6.zip'
PROBE = 40


def export_link(workspace, proyek, versi=1):
    url = (f'https://api.roboflow.com/{workspace}/{proyek}/{versi}/'
           f'yolov8?api_key={KEY}')
    d = json.load(urllib.request.urlopen(url, timeout=90))
    e = d.get('export') or {}
    if not e.get('link'):
        raise SystemExit(f'ekspor belum siap: {json.dumps(e)[:200]}')
    return e['link']


def unduh(link):
    if DEST.exists() and any(DEST.rglob('*.jpg')):
        print('sudah ada:', DEST)
        return
    print('mengunduh...')
    urllib.request.urlretrieve(link, ZIP)
    print('zip:', ZIP.stat().st_size // 1024 // 1024, 'MB')
    DEST.mkdir(parents=True, exist_ok=True)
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


def main():
    if not (DEST.exists() and any(DEST.rglob('*.jpg'))):
        for ws, proj in (
            ('walker-valentinus-simanjuntak', 'acne-dataset-6-classes'),
            ('skinlesions', 'acne-detection-original-3nybm'),
        ):
            try:
                print(f'mencoba {ws}/{proj}')
                unduh(export_link(ws, proj))
                break
            except SystemExit:
                raise
            except Exception as e:
                print('  gagal:', type(e).__name__, str(e)[:120])

    imgs = sorted(DEST.rglob('*.jpg')) + sorted(DEST.rglob('*.png'))
    labs = sorted(DEST.rglob('labels/*.txt'))
    print(f'\ngambar {len(imgs)} | label {len(labs)}')
    for y in sorted(DEST.rglob('*.yaml')):
        print('yaml:', y.read_text(encoding='utf8', errors='replace')[:400])

    # nama kelas dari yaml
    kelas = []
    for y in sorted(DEST.rglob('*.yaml')):
        for line in y.read_text(encoding='utf8', errors='replace').splitlines():
            if line.strip().startswith('names'):
                kelas.append(line.strip())
    if kelas:
        print('kelas:', kelas)

    det = SP.Landmarker(ROOT / 'outputs/models')
    sampel = imgs[:PROBE]
    wajah = 0
    for f in sampel:
        try:
            im = Image.open(f).convert('RGB')
            n, _pts = det(np.asarray(im))
            if n > 0:
                wajah += 1
        except Exception:
            pass
    print(f'\nlaju wajah: {wajah}/{len(sampel)} foto '
          f'({wajah / max(len(sampel), 1) * 100:.0f}%)')
    print('Ambang keputusan: >=60% berarti dataset ini layak untuk melatih petak '
          'selfie. Di bawah 30% berarti close-up lagi, tidak menolong.')

    (ROOT / 'Dataset/lesi_langka/akne6_info.json').write_text(json.dumps({
        'gambar': len(imgs), 'label': len(labs),
        'laju_wajah': wajah / max(len(sampel), 1), 'sampel': len(sampel),
    }, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
