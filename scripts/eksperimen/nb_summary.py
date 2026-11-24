"""Ringkas struktur tiap notebook: judul, jumlah sel, dan isi sel markdown utama."""
import json
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL/notebooks')
files = sorted(p for p in ROOT.glob('0*.ipynb'))

for f in files:
    nb = json.loads(f.read_text(encoding='utf8'))
    cells = nb['cells']
    code = [c for c in cells if c['cell_type'] == 'code']
    md = [c for c in cells if c['cell_type'] == 'markdown']
    print('=' * 78)
    print(f'{f.name}  |  {len(cells)} sel ({len(md)} markdown, {len(code)} kode)')
    print('=' * 78)
    # judul + paragraf pembuka
    for c in md[:3]:
        t = ''.join(c['source']).strip()
        if t:
            print(t[:700])
            print('-' * 40)
    # heading lain
    heads = []
    for c in md:
        for line in ''.join(c['source']).splitlines():
            s = line.strip()
            if s.startswith('#') and len(s) > 2:
                heads.append(s)
    print('HEADING:', ' | '.join(h.replace('#', '').strip() for h in heads[:14]))
    # nama output yang ditulis
    outs = set()
    for c in code:
        src = ''.join(c['source'])
        for tok in ('outputs/', 'data/processed/'):
            i = 0
            while True:
                i = src.find(tok, i)
                if i < 0:
                    break
                j = i
                while j < len(src) and (src[j].isalnum() or src[j] in '/._-'):
                    j += 1
                outs.add(src[i:j])
                i = j
    if outs:
        print('PATH:', ', '.join(sorted(outs)[:8]))
    print()
