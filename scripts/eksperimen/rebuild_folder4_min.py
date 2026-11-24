"""Rebuild folder [4] with only what the app actually runs.

Dropped: every .keras (training-time artefacts, several hundred MB), the two
alternative TFLite models the config keeps as fallbacks, and the evaluation
figures (they already appear in the PPT).

Kept: the three TFLite files the app loads, the config that drives them, the
metric files that justify the numbers in the report, and a short README.
"""
import shutil
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
DST = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/Pengumpulan/[4] Model Machine Learning')

if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)

FILES = [
    # model yang dijalankan aplikasi
    (ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite',
     'condition_resnet50_repaired.tflite'),
    (ROOT / 'app/flutter/afaskin/assets/ml/skin_type.tflite', 'skin_type.tflite'),
    (ROOT / 'app/flutter/afaskin/assets/ml/face_landmarks.tflite', 'face_landmarks.tflite'),
    (ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json', 'ml_config.json'),
    # bukti angka di laporan, kecil semua
    (ROOT / 'outputs/condition_v3/comparison_test.csv', 'perbandingan_kondisi_3_algoritma.csv'),
    (ROOT / 'outputs/skintype_v2/comparison_test.csv', 'perbandingan_tipekulit_3_algoritma.csv'),
    (HN / 'ft_repaired/metrik_relabel.json', 'metrik_model_terdeploy.json'),
    (ROOT / 'outputs/fusion/test_deployed.csv', 'hasil_fusion_test.csv'),
    (ROOT / 'outputs/fusion/fusion_config.json', 'kalibrasi_fusion.json'),
]

total = 0
for src, name in FILES:
    if not src.is_file():
        print(f'  LEWAT {name}: tidak ada')
        continue
    shutil.copyfile(src, DST / name)
    sz = (DST / name).stat().st_size
    total += sz
    print(f'  {name:44} {sz/1048576:7.2f} MB')

print(f'\ntotal {total/1048576:.1f} MB')
