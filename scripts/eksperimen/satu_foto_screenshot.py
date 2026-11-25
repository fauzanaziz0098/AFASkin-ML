"""Jalankan satu foto lalu simpan tangkapan layar hasilnya.

`emu_run2.py` hanya menyimpan log teks, tidak menyimpan tangkapan layar, sehingga
kotak lesi di peta wajah tidak bisa diperiksa. Skrip ini memakai ulang alur
`emu_run2` lalu menyalin layar hasil ke `logs/eksperimen/gambar/`.
"""
import subprocess as sp
import sys
from pathlib import Path

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
S = 'emulator-5554'
GAMBAR = ROOT / 'logs/eksperimen/gambar'
RUNNER = ROOT / 'scripts/eksperimen/emu_run2.py'


def main():
    nama = sys.argv[1]
    label = Path(nama).stem
    GAMBAR.mkdir(parents=True, exist_ok=True)

    hasil = sp.run([sys.executable, '-u', str(RUNNER), nama],
                   cwd=str(ROOT), capture_output=True, text=True)
    print(hasil.stdout[-800:])
    if hasil.stderr:
        print('stderr:', hasil.stderr[-300:])

    jarak = GAMBAR / f'skenario_{label}.png'
    sp.run(['adb', '-s', S, 'shell', 'screencap', '-p', '/data/local/tmp/h.png'],
           check=False)
    sp.run(['adb', '-s', S, 'pull', '/data/local/tmp/h.png', str(jarak)], check=False)
    print('tangkapan layar:', jarak)


if __name__ == '__main__':
    main()
