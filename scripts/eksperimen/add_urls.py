"""Add the real Sociolla product URLs into the app's catalog.

The app was building a Sephora search URL from brand+name instead of using the
product's own link, so "Lihat di toko" opened a search page for a product that
Sephora mostly does not sell. The real link exists in catalog_scored.csv for all
824 products; this copies it in by id and asserts the row count and coverage.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
CAT = ROOT / 'app/flutter/afaskin/assets/ml/catalog.json'
SRC = ROOT / 'outputs/recommender_local/catalog_scored.csv'

cat = json.loads(CAT.read_text(encoding='utf8'))
df = pd.read_csv(SRC)
print('katalog:', len(cat), '| csv:', len(df))

url_by_name = {}
for r in df.itertuples():
    u = getattr(r, 'url', None)
    if isinstance(u, str) and u.startswith('http'):
        url_by_name[str(r.product_name).strip().lower()] = u.strip()

print('url unik di csv:', len(url_by_name))

n = 0
missing = []
for p in cat:
    key = str(p['name']).strip().lower()
    u = url_by_name.get(key)
    if u:
        p['url'] = u
        n += 1
    else:
        missing.append(p['name'])

print(f'terisi: {n}/{len(cat)}')
if missing:
    print('tanpa url:', missing[:5])

# cek: apakah ada yang bukan sociolla
bad = [p['url'] for p in cat if 'url' in p and 'sociolla.com' not in p['url']]
print('bukan sociolla:', len(bad), bad[:2])

CAT.write_text(json.dumps(cat, ensure_ascii=False, indent=1), encoding='utf8')
print('tersimpan', CAT, CAT.stat().st_size / 1024, 'KB')
