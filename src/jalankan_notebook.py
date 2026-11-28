"""Jalankan notebook lalu simpan outputnya ke dalam berkas .ipynb.

Kenapa perlu skrip ini
----------------------
Sebuah notebook hanya menampilkan output bila output itu memang tersimpan di
dalam berkasnya. Notebook yang di-commit tanpa pernah dijalankan (atau yang
output-nya dibersihkan) akan terbuka kosong, sekalipun kodenya benar dan
hasilnya sudah dihitung sebelumnya.

Skrip ini menjalankan tiap notebook dengan kernel yang sama lalu menulis
kembali berkasnya lengkap dengan output, gambar, dan tabel.

Cara pakai
----------
    python src/jalankan_notebook.py                 # semua notebook yang bisa lokal
    python src/jalankan_notebook.py 01 05 07        # hanya yang disebut
    python src/jalankan_notebook.py --cek           # hanya periksa, tidak menjalankan

Notebook Colab (03, 04, 08) dilewati karena memanggil `google.colab` dan butuh
GPU. Menjalankannya di sini akan gagal, dan kegagalan itu bukan temuan baru.
Untuk ketiganya, buka di Colab lalu simpan berkasnya supaya output ikut.

Catatan
-------
- Notebook yang gagal TIDAK ditimpa. Keluarannya disimpan di
  `logs/notebook/<nama>.gagal.ipynb` agar bisa diperiksa tanpa kehilangan
  salinan hasil sebelumnya.
- Jangan jalankan skrip ini untuk membersihkan output. Perintah untuk itu ada
  di `--hapus-output`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / 'notebooks'
LOG_DIR = ROOT / 'logs' / 'notebook'
KERNEL = 'afaskin'

def hanya_colab(path: Path) -> bool:
    """True bila notebook memakai Colab tanpa penjaga sehingga gagal di lokal.

    Diperiksa dari isinya, bukan dari daftar nama: begitu sebuah notebook diberi
    percabangan `IN_COLAB`, ia otomatis dianggap bisa dijalankan lokal. Daftar
    nama yang di-hardcode akan terus salah setiap kali ada notebook yang
    diperbaiki.
    """
    import nbformat
    try:
        nb = nbformat.read(str(path), as_version=4)
    except Exception:
        return True
    teks = ''.join(''.join(c.get('source', '')) for c in nb.cells
                      if c.get('cell_type') == 'code')
    if 'google.colab' not in teks and 'nvidia-smi' not in teks:
        return False
    # Ada penjaga berarti jalur lokal sudah disiapkan.
    return not ('IN_COLAB' in teks or '"google.colab" in sys.modules' in teks
                or "'google.colab' in sys.modules" in teks)


# Notebook yang akan MELATIH ULANG model bila dijalankan sekarang, lalu menimpa
# artefak yang dipakai laporan. Notebook 04 memuat tiga model di
# `outputs/condition_v3/models/`, tetapi `history_CustomCNN.json` tidak ada, dan
# syarat muat di dalamnya adalah model DAN history sama-sama ada. Tanpa history,
# `train("CustomCNN")` menjalankan 30 epoch dari nol dan menimpa CustomCNN.keras
# yang angka laporannya sudah tercatat (Accuracy 0,4258 / F1 macro 0,4122).
# Jalankan hanya dengan `--paksa-latih` setelah mencadangkan `outputs/`.
MELATIH_ULANG = {
    '04_model_condition.ipynb': 'history_CustomCNN.json tidak ada; 30 epoch akan menimpa model',
}


def daftar(nama_pilihan: list[str]) -> list[Path]:
    semua = sorted(NB_DIR.glob('*.ipynb'))
    if not nama_pilihan:
        return semua
    hasil = []
    for pola in nama_pilihan:
        cocok = [p for p in semua if p.name.startswith(pola)]
        if not cocok:
            print(f'  ! tidak ada notebook yang cocok dengan {pola!r}')
        hasil.extend(cocok)
    return hasil


def ringkas_output(path: Path) -> tuple[int, int, int, int]:
    """Kembalikan (jumlah sel beroutput, total sel kode, gambar, tabel)."""
    nb = json.loads(path.read_text(encoding='utf8'))
    kode = [c for c in nb['cells'] if c['cell_type'] == 'code' and ''.join(c['source']).strip()]
    beroutput = gambar = tabel = 0
    for c in kode:
        outs = c.get('outputs', [])
        if outs:
            beroutput += 1
        for o in outs:
            if o.get('output_type') in ('display_data', 'execute_result'):
                data = o.get('data', {})
                if 'image/png' in data:
                    gambar += 1
                if 'text/html' in data:
                    tabel += 1
    return beroutput, len(kode), gambar, tabel


def hapus_output(path: Path) -> None:
    nb = json.loads(path.read_text(encoding='utf8'))
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf8')


def jalankan(path: Path, timeout: int = 1800) -> bool:
    """Jalankan satu notebook; True bila seluruh sel selesai tanpa galat."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(str(path), as_version=4)
    klien = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=KERNEL,
        resources={'metadata': {'path': str(path.parent)}},
        allow_errors=False,
    )
    mulai = time.time()
    try:
        klien.execute()
    except Exception as e:  # galat sel, timeout, atau kernel mati
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        aman = LOG_DIR / f'{path.stem}.gagal.ipynb'
        nbformat.write(nb, str(aman))
        print(f'  GAGAL: {type(e).__name__}: {str(e)[:160]}')
        print(f'  keluaran disimpan di {aman.relative_to(ROOT)}')
        return False

    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    detik = time.time() - mulai
    b, total, g, t = ringkas_output(path)
    print(f'  selesai {detik:.0f} detik | output {b}/{total} sel, {g} gambar, {t} tabel')
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('nama', nargs='*', help='awalan nama notebook, mis. 01 atau 05')
    ap.add_argument('--cek', action='store_true', help='hanya laporkan status output')
    ap.add_argument('--hapus-output', action='store_true', help='kosongkan output semua notebook')
    ap.add_argument('--timeout', type=int, default=1800, help='batas waktu per notebook (detik)')
    ap.add_argument('--paksa-colab', action='store_true',
                    help='coba jalankan juga notebook yang khusus Colab')
    ap.add_argument('--paksa-latih', action='store_true',
                    help='jalankan juga notebook yang akan melatih ulang dan menimpa artefak')
    a = ap.parse_args()

    pilihan = daftar(a.nama)
    if not pilihan:
        print('tidak ada notebook untuk diproses')
        return 1

    if a.hapus_output:
        for p in pilihan:
            hapus_output(p)
            print(f'output dikosongkan: {p.name}')
        return 0

    print(f'{"notebook":<28}{"output":>10}{"gambar":>8}{"tabel":>7}  status')
    gagal = 0
    for p in pilihan:
        b, total, g, t = ringkas_output(p)
        catatan = ''
        if b == 0:
            catatan = 'KOSONG'
        if hanya_colab(p) and not a.paksa_colab:
            catatan = (catatan + ' | ' if catatan else '') + 'khusus Colab, dilewati'
        elif p.name in MELATIH_ULANG and not a.paksa_latih:
            catatan = (catatan + ' | ' if catatan else '') + 'dilewati: ' + MELATIH_ULANG[p.name]
        print(f'{p.name:<28}{b:>4}/{total:<5}{g:>8}{t:>7}  {catatan}')
        if a.cek or (hanya_colab(p) and not a.paksa_colab):
            continue
        if p.name in MELATIH_ULANG and not a.paksa_latih:
            print(f'  dilewati: {MELATIH_ULANG[p.name]}')
            continue
        print(f'  menjalankan {p.name} ...')
        if not jalankan(p, a.timeout):
            gagal += 1

    if not a.cek:
        print()
        print('galat:', gagal)
        if any(hanya_colab(p) for p in pilihan):
            print('Notebook khusus Colab perlu dijalankan dan disimpan di Colab agar '
                  'output-nya tersimpan.')
    return 0 if gagal == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
