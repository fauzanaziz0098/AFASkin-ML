"""Unduh dataset kandidat Roboflow yang berisi subtipe lesi langka.

Enam kelas yang selama ini tidak punya data domain selfie (Blackhead, Cysts,
Milium, Papular, Purulent, Whitehead) hanya bisa dilatih kalau ada contohnya.
Tiga kandidat di Dataset/README_datasets.md menyebut kelas-kelas itu:
faceskin13, skinprob6, acnetypes6.

Kunci API dibaca dari berkas di luar repo, bukan dari argumen, supaya tidak ikut
tercetak di log atau masuk riwayat shell.
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
KEY = Path(sys.argv[1]).read_text(encoding='utf8').strip() if len(sys.argv) > 1 else ''
if not KEY:
    raise SystemExit('kunci kosong')

CANDS = {
    'faceskin13': ('yohanes-nuwara', 'face-skin-health'),
    'skinprob6': ('datsci', 'skin_problems_detection-ufw0l'),
    'acnetypes6': ('sujal-gupta-u0zee', 'acne_types_detection'),
}


def versions(ws, proj):
    url = f'https://api.roboflow.com/{ws}/{proj}?api_key={KEY}'
    with urllib.request.urlopen(url, timeout=45) as r:
        d = json.load(r)
    out = []
    for v in d.get('versions', []):
        vid = int(str(v.get('id', '')).split('/')[-1])
        aug = v.get('augmentation') or {}
        out.append({'id': vid, 'name': v.get('name', ''), 'images': v.get('images'),
                    'augmented': bool(aug)})
    return sorted(out, key=lambda x: x['id']), d.get('project', {}).get('classes', {})


def main():
    hasil = {}
    for name, (ws, proj) in CANDS.items():
        try:
            vs, classes = versions(ws, proj)
        except Exception as e:
            print(f'{name}: GAGAL {e}')
            hasil[name] = {'error': str(e)}
            continue
        cls = list(classes.values()) if isinstance(classes, dict) else classes
        print(f'\n=== {name} ({ws}/{proj})')
        print('  kelas:', cls)
        for v in vs:
            print(f"    v{v['id']:<3} images={v['images']!s:<7} aug={v['augmented']!s:<5} {v['name']}")
        hasil[name] = {'versions': vs, 'classes': cls}

    out = ROOT / 'Dataset/kandidat_info.json'
    out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
