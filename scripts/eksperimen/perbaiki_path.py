"""Perbaiki path di skrip eksperimen setelah semuanya dipindah ke dalam repo.

Skrip-skrip ini dulu ditulis di folder cache Hermes lalu dipindahkan ke
`scripts/eksperimen/`. Sebagian masih menulis ke lokasi lama, sehingga hasilnya
mendarat di luar repo dan tidak ikut terlihat saat repo dibuka orang lain.

Aturannya: setiap path yang menunjuk ke `AppData/Local/hermes/cache/scratch`
diganti menjadi folder di dalam repo (`logs/eksperimen` untuk keluaran, `data`
untuk berkas pendukung).
"""
import re
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
SCRIPTS = ROOT / 'scripts/eksperimen'

# pola path lama -> path baru (relatif terhadap ROOT)
SUBS = [
    (r"logs/eksperimen", "logs/eksperimen"),
    (r"C:\\Users\\fauza\\AppData\\Local\\hermes\\cache\\scratch",
     r"logs\\eksperimen"),
    (r"logs/eksperimen", "logs/eksperimen"),
]


def main():
    diubah = []
    tidak = []
    for p in sorted(SCRIPTS.glob('*.py')):
        s = p.read_text(encoding='utf8', errors='replace')
        asli = s
        for pola, ganti in SUBS:
            s = re.sub(pola, ganti, s)
        if s != asli:
            p.write_text(s, encoding='utf8')
            diubah.append(p.name)
        else:
            tidak.append(p.name)

    print(f'diubah: {len(diubah)}')
    for n in diubah:
        print('  ', n)
    print(f'tanpa path luar: {len(tidak)}')

    # laporkan sisa
    sisa = []
    for p in SCRIPTS.glob('*.py'):
        s = p.read_text(encoding='utf8', errors='replace')
        if 'hermes/cache' in s or 'hermes\\cache' in s:
            sisa.append(p.name)
    print('\nsisa path luar:', sisa or 'tidak ada')


if __name__ == '__main__':
    main()
