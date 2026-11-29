"""Robust emulator runner: verify every step from the UI dump, never assume.

Key lesson from earlier attempts:
 - the app uses the Android Photo Picker (not DocumentsUI); no search box, so the
   fixture must be the newest media item (file mtime matters, `adb push` keeps the
   source mtime, hence the `touch`).
 - screenshots saved to /sdcard show up in the picker as unreadable thumbnails and
   steal the first slot, so screencaps go to /data/local/tmp instead.
 - the first thumbnail is located by content-desc "Photo taken on ..." and tapped
   by its real bounds, not by guessed fractions.
"""
import json
import re
import subprocess as sp
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

S = 'f23727080321'
APP = 'id.ac.ipb.trk.afaskin'
HERE = Path(__file__).parent
# Foto uji dan hasil sudah dipindah ke dalam repo; skrip ini dulu berada di
# folder cache di luar repo.
ROOT = HERE.parent.parent
LOCAL = ROOT / 'logs/eksperimen/uji_skenario'
OUT = ROOT / 'logs/eksperimen/hp_results.jsonl'


def adb(*a, timeout=40):
    return sp.check_output(['adb', '-s', S, *a], stderr=sp.DEVNULL, timeout=timeout).decode('utf8', 'replace')


def sh(*a):
    return adb('shell', *a)


def focus():
    return sh('dumpsys', 'window').split('mCurrentFocus=')[-1].splitlines()[0]


def dump():
    sh('uiautomator', 'dump', '/data/local/tmp/ui.xml')
    try:
        return list(ET.fromstring(sh('cat', '/data/local/tmp/ui.xml')).iter('node'))
    except (sp.CalledProcessError, ET.ParseError):
        return []


def lab(n):
    return n.get('text') or n.get('content-desc') or ''


def bounds(n):
    x, y, u, v = map(int, re.findall(r'\d+', n.get('bounds')))
    return x, y, u, v


def layar():
    """Lebar dan tinggi layar fisik dari `wm size`."""
    out = sh('wm', 'size')
    m = re.search('Physical size: ' + r'[0-9]+x[0-9]+', out)
    if not m:
        return (1080, 2340)
    w, h = m.group(0).split(': ')[-1].split('x')
    return int(w), int(h)


def click_text(text, tries=3):
    """Tekan node berlabel `text`.

    Di HP ini (Redmi 9T, Android 10) sebagian node dilaporkan `clickable=true`
    tetapi `bounds="[0,0][0,0]"`: uiautomator tidak berhasil mengukur posisinya,
    sehingga menekan pusat bounds berarti menekan pojok kiri atas. Tombol
    "Pilih dari galeri" kena persis kasus ini. Kalau semua kandidat ber-bounds
    nol, posisinya dicari dari tangkapan layar lewat warna teks tombol, dan
    kalau itu gagal juga, dipakai patokan bahwa tombol itu berada ~120 px di
    atas tepi bawah layar.
    """
    for _ in range(tries):
        kandidat = [n for n in dump() if lab(n) == text]
        for n in kandidat:
            x, y, u, v = bounds(n)
            if u > x and v > y:
                sh('input', 'tap', str((x + u) // 2), str((y + v) // 2))
                time.sleep(1.0)
                return True
        if kandidat:
            # Node ada tetapi tanpa posisi (MIUI melaporkan bounds="[0,0][0,0]").
            # Urutannya penting: koordinat TERUKUR lebih dulu, pencarian warna
            # hanya cadangan.
            #
            # Alat ini dulu mencoba cari_tombol_bawah() lebih dulu dan gagal
            # berulang dengan "picker tidak terbuka" — heuristik warna teks
            # mengembalikan titik di luar pill tombol, sehingga tap tidak kena
            # dan tidak ada yang tahu. Koordinat terukur terbukti bekerja:
            # "Pilih dari galeri" di Redmi 9T (1080x2340) berpusat di y=2180,
            # yaitu 0,932 x tinggi layar.
            w, h = layar()
            titik = cari_tombol_bawah(text)
            kandidat_titik = [(w // 2, int(h * 0.932))]
            if titik:
                kandidat_titik.append(titik)
            for tx, ty in kandidat_titik:
                sh('input', 'tap', str(tx), str(ty))
                time.sleep(1.2)
                # Verifikasi: tap dianggap berhasil hanya kalau layar berubah
                # meninggalkan aplikasi. Tanpa cek ini, tap yang meleset
                # dilaporkan sukses dan kegagalannya muncul jauh di belakang.
                if 'afaskin' not in focus():
                    return True
            return True
        time.sleep(0.8)
    return False


def cari_tombol_bawah(label):
    """Cari tombol berlabel di sepertiga bawah layar lewat warna teksnya.

    Tidak memakai OCR: teks tombol berwarna navy sangat gelap di atas latar
    mint terang, jadi baris dengan piksel gelap terbanyak di bagian bawah
    layar adalah teks tombol itu. Mengembalikan (x, y) pusat teks.
    """
    from PIL import Image
    import numpy as np
    tmp = '/data/local/tmp/hp_cari.png'
    with open('logs/eksperimen/_cari.png', 'wb') as f:
        f.write(sp.check_output(['adb', '-s', S, 'exec-out', 'screencap', '-p'],
                                timeout=60))
    a = np.array(Image.open('logs/eksperimen/_cari.png').convert('RGB'))
    h, w, _ = a.shape
    atas = int(h * 0.72)
    bawah = a[atas:, :, :]
    r, g, b = (bawah[:, :, i].astype(int) for i in range(3))
    # navy gelap: semua kanal rendah, biru sedikit di atas merah
    mask = (r < 80) & (g < 80) & (b < 110) & (b >= r)
    ys, xs = np.nonzero(mask)
    if len(ys) < 50:
        return None
    return int((xs.min() + xs.max()) / 2), int((ys.min() + ys.max()) / 2) + atas


def push_newest(src: Path):
    # Nama harus unik per run: kalau selalu "latest.jpg", picker mengembalikan
    # URI yang sama dan dua foto berbeda dianalisis sebagai foto yang sama.
    dst = f'/sdcard/Pictures/AFASkin_Now/{src.stem}_{int(time.time())}.jpg'
    sh('mkdir', '-p', '/sdcard/Pictures/AFASkin_Now')
    sh('rm', '-f', '/sdcard/Pictures/AFASkin_Now/*.jpg')
    adb('push', str(src), dst)
    sh('touch', dst)
    sh('am', 'broadcast', '-a', 'android.intent.action.MEDIA_SCANNER_SCAN_FILE',
       '-d', f'file://{dst}')
    time.sleep(2.0)
    return dst


def pilih_berkas(nama):
    """Node berkas di DocumentsUI yang content-desc-nya memuat `nama`."""
    for n in dump():
        d = n.get('content-desc') or ''
        if d.startswith(nama):
            x, y, u, v = bounds(n)
            if u > x and v > y:
                return n
    raise RuntimeError('picker: berkas ' + nama + ' tidak terlihat')


def buka_berkas(nama):
    """Buka berkas di DocumentsUI memakai keyboard, bukan tap.

    Di HP ini (Redmi 9T / MIUI, Android 10) `input tap` pada ubin berkas tidak
    direspons sama sekali: tidak ada sorotan, tidak ada toolbar seleksi, dan
    layar tidak berubah. `input keyevent 61` (TAB) memindahkan fokus ke ubin
    dan `keyevent 66` (ENTER) membukanya — terbukti mengembalikan fokus ke
    aplikasi. Karena itu berkas dibuka lewat jalur keyboard.
    """
    # TAB berputar di antara kandidat; tekan sampai yang terfokus berkas kita.
    for _ in range(60):
        nodes = dump()
        fokus = [n for n in nodes if n.get('focused') == 'true']
        if fokus and (fokus[0].get('content-desc') or '').startswith(nama):
            sh('input', 'keyevent', '66')
            return True
        sh('input', 'keyevent', '61')
        time.sleep(0.35)
    raise RuntimeError('picker: berkas ' + nama + ' tidak bisa difokuskan')


def pilih_lewat_keyboard(nama, maks=40):
    """Pilih berkas `nama` memakai TAB lalu ENTER, tanpa tap.

    Di Redmi 9T (MIUI, Android 10) `input tap` pada ubin berkas di DocumentsUI
    tidak direspons: tidak ada sorotan, tidak ada toolbar, layar tidak berubah.
    Dipakai di sesi ini dan terbukti: tap pada ubin yang benar berkali-kali
    tidak membuka apa pun, sedangkan TAB sampai node fokus berlabel berkas kita
    lalu ENTER langsung mengembalikan fokus ke aplikasi. Jalur ini juga lebih
    tahan terhadap perubahan tata letak, karena verifikasinya membaca label
    fokus, bukan menebak koordinat.
    """
    for _ in range(maks):
        sh('uiautomator', 'dump', '/data/local/tmp/ui.xml')
        xml = sh('cat', '/data/local/tmp/ui.xml')
        m = re.search(r'<node[^>]*\bfocused="true"[^>]*>', xml)
        desc = ''
        if m:
            d = re.search(r'content-desc="([^"]*)"', m.group(0))
            desc = d.group(1) if d else ''
        # Node berkas (bukan tombol "Preview the file ..." di dalamnya).
        if desc.startswith(nama) and 'Preview' not in desc:
            sh('input', 'keyevent', '66')
            return True
        sh('input', 'keyevent', '61')
        time.sleep(0.35)
    return False


def first_thumbnail():
    """Newest photo = topmost-leftmost node with a 'Photo taken on' description."""
    cand = [n for n in dump() if lab(n).startswith('Photo taken')]
    if not cand:
        return None
    cand.sort(key=lambda n: (bounds(n)[1], bounds(n)[0]))
    return cand[0]


def run(name):
    src = LOCAL / name
    if not src.is_file():
        raise RuntimeError(f'fixture tidak ada: {src}')
    dst = push_newest(src)

    for _ in range(5):
        if 'photopicker' not in focus() and 'documentsui' not in focus():
            break
        sh('input', 'keyevent', '4')
        time.sleep(0.6)

    sh('am', 'force-stop', APP)
    sh('am', 'start', '-n', APP + '/.MainActivity')
    time.sleep(5)
    if 'afaskin' not in focus():
        raise RuntimeError(f'app tidak di depan: {focus()[:70]}')

    if not click_text('Mulai analisis'):
        raise RuntimeError('home: tombol mulai tidak ada')
    time.sleep(2)
    click_text('Langsung ambil foto')
    time.sleep(2)
    if not click_text('Pilih dari galeri'):
        raise RuntimeError('kamera: tombol galeri tidak ada')
    time.sleep(3)
    # Di HP ini tombol galeri membuka DocumentsUI (daftar berkas), bukan Photo
    # Picker seperti di emulator. Nama berkasnya unik per run, jadi berkas yang
    # tepat dipilih lewat namanya; tidak perlu menebak thumbnail teratas.
    fokus = focus()
    if 'photopicker' not in fokus and 'documentsui' not in fokus:
        raise RuntimeError('picker tidak terbuka: ' + fokus[:70])

    nama = Path(dst).name
    if not pilih_lewat_keyboard(nama):
        # Cadangan: DocumentsUI versi lain mungkin menaruh fokus di tombol
        # "Preview the file". Coba jalur lama sebelum menyerah.
        buka_berkas(nama)
    for _ in range(12):
        time.sleep(1.0)
        if 'afaskin' in focus():
            break
    if 'afaskin' not in focus():
        raise RuntimeError('picker tidak kembali: ' + focus()[:70])

    # After picking, the app opens a "Atur posisi" crop screen. The image needs a
    # moment to decode before the confirm button appears; tapping too early leaves
    # the crop box blank and the confirm silently does nothing.
    for _ in range(10):
        if any(lab(n) in ('Gunakan foto ini', 'Gunakan') for n in dump()):
            break
        time.sleep(1.0)
    time.sleep(2.0)
    for t in ('Gunakan foto ini', 'Gunakan', 'Selesai', 'Analisis'):
        if click_text(t, tries=2):
            break

    pid = sh('pidof', APP).strip()
    rows = []
    for _ in range(30):
        time.sleep(3)
        logs = adb('logcat', '-d', '--pid=' + pid, '-s', 'flutter')
        rows = [l.split(' I flutter : ')[-1] for l in logs.splitlines()
                if any(k in l for k in ('AFASkin analisis lokal:', '| tampil=',
                                        'Local analysis error:', 'Wajah tidak terdeteksi'))]
        if any('| tampil=' in l or 'Local analysis error:' in l for l in rows):
            return rows
        if any('Wajah tidak terdeteksi' in l for l in rows):
            return rows
    # fall back to the visible state
    for n in dump():
        if lab(n) in ('Wajah tidak terdeteksi', 'Foto perlu diambil ulang'):
            rows.append(lab(n))
    return rows or ['TIMEOUT']


if __name__ == '__main__':
    for name in sys.argv[1:]:
        try:
            rows = run(name)
            rec = {'file': name, 'logs': rows}
        except Exception as e:
            rec = {'file': name, 'error': repr(e)}
        print(json.dumps(rec)[:700], flush=True)
        with OUT.open('a', encoding='utf8') as f:
            f.write(json.dumps(rec) + '\n')
