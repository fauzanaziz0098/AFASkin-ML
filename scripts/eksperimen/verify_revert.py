"""Confirm notebook 08 is back to the 10-class (9 lesion + Clear) version."""
import json
import re
from pathlib import Path

P = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL/notebooks/08_finetune_backbone.ipynb')
nb = json.loads(P.read_text(encoding='utf8'))
full = '\n'.join(''.join(c['source']) for c in nb['cells'])

m = re.search(r'CLS = \[(.*?)\]', full, re.S)
print('CLS:', ' '.join(m.group(1).split()) if m else 'TIDAK KETEMU')

for line in full.split('\n'):
    if 'finetune_manifest' in line:
        print('MANIFEST:', line.strip())
for line in full.split('\n'):
    if 'condition_ft' in line and '"' in line:
        print('OUTDIR :', line.strip())

checks = {
    'Bekas tidak ada': '"Bekas"' not in full,
    'manifest asli (bukan 11)': 'finetune_manifest.csv' in full and 'finetune_manifest11' not in full,
    'folder keluaran asli': '"condition_ft"' in full,
    'tflite asli': 'condition_resnet50_ft.tflite' in full,
    'kepala tidak diganti': 'body = Model(base.input' not in full,
    'range(9) kembali': 'range(9)' in full,
    'jumlah kelas 10': len(re.findall(r'"[A-Z][a-z]+"', m.group(1))) == 10 if m else False,
}
print()
for k, v in checks.items():
    print(f'  {"OK  " if v else "GAGAL"} {k}')
print('\nnotebook kembali ke 10 kelas:', all(checks.values()))
