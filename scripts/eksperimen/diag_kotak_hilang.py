"""Mengapa hanya 2 kotak muncul padahal lesinya banyak?

Pada foto `jerawat_dan_bekas.jpg` ada 24 kotak anotasi, tetapi aplikasi hanya
menggambar 2 kotak. Ada tiga tahap yang bisa membuang lesi, dan masing-masing
diukur terpisah supaya jelas mana yang bersalah:

  1. COVERAGE  - apakah lesi itu pernah masuk petak yang lolos penyaring?
                 Kandidat petak 301, tetapi hanya sebagian yang lolos topeng
                 wajah, syarat kecerahan, dan syarat warna kulit.
  2. PROBABILITAS - pada petak yang lolos, apakah peluang Acne melewati
                 `gate_conf` (0,22)?
  3. PEMBATASAN - `max_spots_per_condition` dan penggabungan kotak bertumpuk.

Kalau banyak lesi tidak pernah masuk petak yang lolos, penyebabnya cakupan
(penyaring), bukan model. Kalau masuk tetapi peluangnya rendah, penyebabnya model.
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
GATE_CONF = float(SCAN.get('gate_conf', 0.22))
MAX_SPOTS = int(SCAN.get('max_spots_per_condition', 8))
COND = ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite'
NAMA = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
JERAWAT = {'acne', 'pimple'}

FOTO = ROOT / 'logs/eksperimen/uji_skenario/jerawat_dan_bekas.jpg'
SUMBER = None


def cari_sumber():
    """Temukan berkas asli beserta labelnya dari nama yang tersimpan di pilihan.json."""
    p = ROOT / 'logs/eksperimen/uji_skenario/pilihan.json'
    d = json.loads(p.read_text(encoding='utf8'))
    return d['jerawat_dan_bekas']['sumber']


def kotak_anotasi(nama_file):
    LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
    stem = Path(nama_file).stem
    f = LAB / f'{stem}.txt'
    out = []
    if not f.exists():
        return out
    for line in f.read_text(encoding='utf8').splitlines():
        q = line.split()
        if len(q) >= 5:
            out.append((NAMA[int(q[0])], float(q[1]), float(q[2]),
                        float(q[3]), float(q[4])))
    return out


def run(it, patches):
    di = it.get_input_details()[0]
    do = it.get_output_details()[0]
    outs = []
    for s in range(0, len(patches), 16):
        batch = np.stack(patches[s:s + 16]).astype('float32')
        it.resize_tensor_input(di['index'], list(batch.shape), strict=False)
        it.allocate_tensors()
        it.set_tensor(di['index'], batch)
        it.invoke()
        outs.append(it.get_tensor(do['index']).copy())
    return np.concatenate(outs, 0) if outs else np.zeros((0, 10))


def main():
    det = SP.Landmarker(ROOT / 'outputs/models')
    im = Image.open(FOTO).convert('RGB')
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    _n, pts = det(arr)

    boxes, fw = SP.app_tiles(arr, pts, CFG)
    print(f'foto {FOTO.name} | {W}x{H} | face_width {fw:.0f} px')
    print(f'petak lolos penyaring: {len(boxes)} | gate_conf {GATE_CONF} | '
          f'max_spots {MAX_SPOTS}')

    patches = [np.asarray(im.crop((x, y, x + s, y + s)).resize((224, 224), Image.BILINEAR),
                          dtype='float32') for (x, y, s, _r) in boxes]
    it = tf.lite.Interpreter(model_content=COND.read_bytes())
    it.allocate_tensors()
    p = run(it, patches)
    acne = p[:, AI]

    print(f'\npeluang Acne per petak: median {np.median(acne):.3f} | '
          f'maks {acne.max():.3f} | >= {GATE_CONF}: {int((acne >= GATE_CONF).sum())} petak')

    # kotak anotasi asli (koordinat dinormalisasi) -> piksel
    sumber = cari_sumber()
    anot = [(c, x * W, y * H, w * W, h * H) for (c, x, y, w, h) in kotak_anotasi(sumber)]
    anot = [a for a in anot if a[0] in JERAWAT]
    print(f'kotak jerawat di anotasi: {len(anot)}')

    tertutup = 0
    kena_gate = 0
    rincian = []
    for (_c, cx, cy, bw, bh) in anot:
        x1, y1 = cx - bw / 2, cy - bh / 2
        x2, y2 = cx + bw / 2, cy + bh / 2
        best = -1.0
        covered = False
        for i, (tx, ty, ts, _r) in enumerate(boxes):
            ix = max(0.0, min(x2, tx + ts) - max(x1, tx))
            iy = max(0.0, min(y2, ty + ts) - max(y1, ty))
            inter = ix * iy
            if inter / max(bw * bh, 1e-6) >= 0.3:
                covered = True
                best = max(best, float(acne[i]))
        tertutup += int(covered)
        kena_gate += int(covered and best >= GATE_CONF)
        rincian.append((covered, best))

    print(f'\nlesi yang masuk petak lolos  : {tertutup}/{len(anot)} '
          f'({tertutup/max(len(anot),1)*100:.0f}%)')
    print(f'lesi yang juga lolos gate    : {kena_gate}/{len(anot)} '
          f'({kena_gate/max(len(anot),1)*100:.0f}%)')
    print('\nper lesi (tertutup, peluang tertinggi pada petak yang menutupinya):')
    for i, (cov, best) in enumerate(rincian, 1):
        tanda = ''
        if not cov:
            tanda = ' <-- tidak pernah masuk petak'
        elif best < GATE_CONF:
            tanda = f' <-- peluang rendah ({best:.3f})'
        print(f'  lesi {i:2d}: {"ya" if cov else "tidak":<5} {best:6.3f}{tanda}')

    hasil = {'petak_lolos': len(boxes), 'lesi': len(anot), 'tertutup': tertutup,
             'lolos_gate': kena_gate, 'gate_conf': GATE_CONF,
             'acne_median': float(np.median(acne))}
    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/diag_kotak_campuran.json'
    out.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
