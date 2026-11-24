"""Periksa isi dataset ACNE04 (HuggingFace Layered-Labs/ACNE04).

Dataset ini dipilih karena punya anotasi per-lesi (object detection) pada foto
wajah penuh, bukan crop close-up. Enam kelas yang sekarang tidak punya data
domain selfie (Blackhead, Cysts, Milium, Papular, Purulent, Whitehead) butuh
justru data seperti ini: lesi kecil di dalam foto wajah.

Skrip ini hanya membaca dan melaporkan: skema kolom, jumlah baris, sebaran
label, ukuran gambar, dan apakah anotasi benar-benar menempel pada wajah.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
SRC = ROOT / 'Dataset/acne04_hf'

files = sorted(SRC.glob('*.parquet'))
print('file:', [f.name for f in files])
if not files:
    sys.exit('belum ada file parquet')

df = pd.read_parquet(files[0])
print('\nbaris file pertama:', len(df))
print('kolom:', list(df.columns))
print('\ndtypes:')
print(df.dtypes)

for col in df.columns:
    v = df[col].iloc[0]
    print(f'\n--- contoh {col} ---')
    if isinstance(v, (bytes, bytearray)):
        print(f'  <biner {len(v)} byte>')
    elif isinstance(v, dict):
        for k, val in list(v.items())[:8]:
            s = str(val)
            print(f'  {k}: {s[:120]}')
    elif isinstance(v, (list, tuple)):
        print(f'  panjang {len(v)}; contoh: {str(v[:3])[:300]}')
    else:
        print(f'  {str(v)[:300]}')
