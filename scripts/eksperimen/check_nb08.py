"""Static check of the 11-class notebook edit: JSON parses, every code cell is
valid Python, and the 11-class invariants hold.
"""
import ast
import json
import re
from pathlib import Path

P = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL/notebooks/08_finetune_backbone.ipynb')
nb = json.loads(P.read_text(encoding='utf8'))

MAGIC = re.compile(r'^\s*[%!]')
bad = []
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    clean = '\n'.join('' if MAGIC.match(l) else l for l in src.split('\n'))
    try:
        ast.parse(clean)
    except SyntaxError as e:
        bad.append((i, e.lineno, e.msg))
        print(f'GAGAL cell {i}: baris {e.lineno} {e.msg}')

print(f'code cells diperiksa: {sum(1 for c in nb["cells"] if c["cell_type"]=="code")}')
print('sintaks rusak:', bad or 'tidak ada')

full = '\n'.join(''.join(c['source']) for c in nb['cells'])
checks = {
    'CLS 11 kelas': '"Acne", "Bekas", "Birthmark", "Blackhead"' in full,
    'manifest11': 'finetune_manifest11.csv' in full,
    'folder keluaran 11': 'condition_ft11' in full,
    'kepala diganti': 'Model(body.input, out)' in full
                       or 'model = Model(body.input, out)' in full,
    'bobot dense diwarisi': 'set_weights' in full,
    'Bekas di gate': '"Bekas": [0, 0]' in full,
    'indeks dari CLS': 'I = {c: CLS.index(c) for c in CLS}' in full,
    'tflite 11': 'condition_resnet50_ft11.tflite' in full,
    'ringkasan 11': 'ringkasan_finetune11.json' in full,
}
for k, v in checks.items():
    print(f'  {"OK  " if v else "GAGAL"} {k}')

# pastikan tidak ada sisa angka 10 yang tertinggal di daftar kelas
if re.search(r'range\(9\)', full):
    print('  GAGAL masih ada range(9)')
if 'juml' in full:
    pass
print('\nsemua cek lulus:', all(checks.values()) and not bad)
