"""Periksa urutan kelas acnenew dan pastikan label audit sebelumnya benar.

Urutan kelas di `data.yaml` acnenew v36 adalah
`['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']`, bukan urutan yang
sempat diasumsikan di beberapa skrip (`acne, pimple, scar, spot, mole1, mole2`).
Kesalahan urutan membuat `spot` (bekas hitam) terbaca sebagai `mol e2` dan
sebaliknya, sehingga pengelompokan wajah "berjerawat" lawan "bersih" pada
pengukuran sebelumnya belum tentu benar.

Skrip ini hanya membaca dan melaporkan, tanpa mengubah apa pun, supaya
kesalahannya jelas sebelum diperbaiki.
"""
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
LAB = ROOT / 'Dataset/acnenew_acne-new_v36/train/labels'
YAML = ROOT / 'Dataset/acnenew_acne-new_v36/data.yaml'

# urutan SEBENARNYA menurut data.yaml
BENAR = ['acne', 'mole1', 'mole2', 'pimple', 'scar', 'spot']
# urutan yang sempat diasumsikan di beberapa skrip (salah)
SALAH = ['acne', 'pimple', 'scar', 'spot', 'mole1', 'mole2']


def main():
    teks = YAML.read_text(encoding='utf8')
    print('data.yaml:', [ln for ln in teks.splitlines() if ln.startswith('names')])

    import re
    m = re.search(r"names:\s*\[(.*?)\]", teks, re.S)
    dari_yaml = [s.strip().strip("'\"") for s in m.group(1).split(',')] if m else []
    print('urutan dari yaml :', dari_yaml)
    print('urutan yang benar:', BENAR)
    print('cocok:', dari_yaml == BENAR)
    print()

    c = Counter()
    wajah_ada = {}
    for f in LAB.glob('*.txt'):
        for line in f.read_text(encoding='utf8').splitlines():
            p = line.split()
            if p:
                c[int(p[0])] += 1
    print('kotak per indeks:')
    for i in range(6):
        print(f'  indeks {i}: {c.get(i, 0):5d} kotak -> benar={BENAR[i]:<7} '
              f'(kalau diasumsikan salah, terbaca={SALAH[i]})')

    print('\nDampak kesalahan urutan pada pengukuran sebelumnya:')
    pasangan = [(3, 'spot'), (4, 'mole1'), (5, 'mole2')]
    for i, nama in pasangan:
        print(f'  indeks {i} aslinya {BENAR[i]:<6} dibaca sebagai {SALAH[i]}')


if __name__ == '__main__':
    main()
