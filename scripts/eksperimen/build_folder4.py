"""Assemble the folder [4] Model Machine Learning package.

Rule used: ship what a grader needs to (a) re-run the comparison, (b) load the
deployed model, and (c) reproduce every number quoted in the report. Everything
else stays out — the repo already holds 40+ intermediate checkpoints and pushing
them into a submission folder makes it unreadable.

Layout:
  1_Kondisi_3_Algoritma/   the 3 compared architectures (condition task)
  2_Kondisi_Terdeploy/     the model the app actually runs + its metrics
  3_TipeKulit_3_Algoritma/ the 3 compared architectures (skin-type task)
  4_Terdeploy_Aplikasi/    the TFLite files bundled in the APK
  5_Kalibrasi_dan_Metrik/  every JSON/CSV behind the reported numbers
"""
import json
import shutil
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
DST = Path('logs/eksperimen/Folder4_Model_ML')

if DST.exists():
    shutil.rmtree(DST)

PLAN = {
    '1_Kondisi_3_Algoritma': [
        (ROOT / 'outputs/condition_v3/models/ResNet50.keras', 'ResNet50_kondisi.keras'),
        (ROOT / 'outputs/condition_v3/models/MobileNetV2.keras', 'MobileNetV2_kondisi.keras'),
        (ROOT / 'outputs/condition_v3/models/CustomCNN.keras', 'CustomCNN_kondisi.keras'),
        (ROOT / 'outputs/condition_v3/comparison_test.csv', 'perbandingan_test.csv'),
        (ROOT / 'outputs/condition_v3/model_info.json', 'model_info.json'),
        (ROOT / 'outputs/condition_v3/history.json', 'history_training.json'),
    ],
    '2_Kondisi_Terdeploy': [
        (HN / 'ft_repaired/repaired_ep1.keras', 'ResNet50_latih_ulang_ep1.keras'),
        (HN / 'ft_repaired/condition_resnet50_repaired_f16.tflite',
         'condition_resnet50_repaired_f16.tflite'),
        (HN / 'ft_repaired/metrik_relabel.json', 'metrik_per_bandingkan.json'),
        (HN / 'ft_repaired/hasil.json', 'hasil_pelatihan.json'),
        (HN / 'ft_repaired/export_f16_info.json', 'info_ekspor_tflite.json'),
        (ROOT / 'outputs/condition_v31/condition_resnet50_v31.keras',
         'ResNet50_v31_sebelum_audit.keras'),
        (ROOT / 'outputs/condition_v31/ringkasan_metrik.csv', 'ringkasan_metrik_v31.csv'),
    ],
    '3_TipeKulit_3_Algoritma': [
        (ROOT / 'outputs/skintype_v2/models/best_skintype.keras',
         'ResNet50_tipekulit.keras'),
        (ROOT / 'outputs/skintype_v2/models/face_MobileNetV2.keras',
         'MobileNetV2_tipekulit.keras'),
        (ROOT / 'outputs/skintype_v2/models/face_CustomCNN.keras',
         'CustomCNN_tipekulit.keras'),
        (ROOT / 'outputs/skintype_v2/comparison_test.csv', 'perbandingan_test.csv'),
        (ROOT / 'outputs/skintype_v2/model_info.json', 'model_info.json'),
    ],
    '4_Terdeploy_Aplikasi': [
        (ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite',
         'condition_resnet50_repaired.tflite'),
        (ROOT / 'app/flutter/afaskin/assets/ml/skin_type.tflite', 'skin_type.tflite'),
        (ROOT / 'app/flutter/afaskin/assets/ml/condition_resnet50_v31.tflite',
         'condition_resnet50_v31.tflite'),
        (ROOT / 'app/flutter/afaskin/assets/ml/condition_mobilenetv2_v3.tflite',
         'condition_mobilenetv2_v3.tflite'),
        (ROOT / 'app/flutter/afaskin/assets/ml/face_landmarks.tflite',
         'face_landmarks.tflite'),
        (ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json', 'ml_config.json'),
    ],
    '5_Kalibrasi_dan_Metrik': [
        (ROOT / 'outputs/fusion/fusion_config.json', 'kalibrasi_fusion.json'),
        (ROOT / 'outputs/fusion/test_deployed.csv', 'hasil_fusion_test.csv'),
        (ROOT / 'outputs/fusion/calibration.csv', 'kalibrasi_per_model.csv'),
        (ROOT / 'outputs/fusion/sensitivity.csv', 'sensitivitas_kuesioner.csv'),
        (ROOT / 'outputs/condition_v31/kalibrasi_v31.json', 'kalibrasi_kondisi_v31.json'),
        (ROOT / 'outputs/condition_v31/kalibrasi_hadir.json', 'kalibrasi_hadir.json'),
        (ROOT / 'outputs/recommender_local/recommender_info.json',
         'info_rekomendasi.json'),
        (ROOT / 'docs/PERBANDINGAN_MODEL_DAN_AUDIT_JURNAL.md',
         'perbandingan_model_dan_audit_jurnal.md'),
    ],
}

total, missing = 0, []
for sub, files in PLAN.items():
    d = DST / sub
    d.mkdir(parents=True)
    for src, name in files:
        if not src.is_file():
            missing.append(f'{sub}/{name} <- {src}')
            continue
        dst = d / name
        shutil.copyfile(src, dst)
        sz = dst.stat().st_size
        total += sz
        print(f'  {sub}/{name:44} {sz/1048576:7.2f} MB')

print(f'\ntotal {total/1048576:.1f} MB')
if missing:
    print('\nBERKAS TIDAK ADA:')
    for m in missing:
        print('  ' + m)
