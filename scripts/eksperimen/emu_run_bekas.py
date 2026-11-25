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

S = 'emulator-5554'
APP = 'id.ac.ipb.trk.afaskin'
HERE = Path(__file__).parent
# Foto uji dan hasil sudah dipindah ke dalam repo; skrip ini dulu berada di
# folder cache di luar repo.
ROOT = HERE.parent.parent
LOCAL = ROOT / 'logs/eksperimen/uji_skenario'
OUT = ROOT / 'logs/eksperimen/emu_ver_results_bekas.jsonl'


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


def click_text(text, tries=3):
    for _ in range(tries):
        for n in dump():
            if lab(n) == text:
                x, y, u, v = bounds(n)
                if u > x and v > y:
                    sh('input', 'tap', str((x + u) // 2), str((y + v) // 2))
                    time.sleep(1.0)
                    return True
        time.sleep(0.8)
    return False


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
    push_newest(src)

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
    if 'photopicker' not in focus():
        raise RuntimeError(f'picker tidak terbuka: {focus()[:70]}')

    thumb = first_thumbnail()
    if thumb is None:
        raise RuntimeError('picker: tidak ada thumbnail')
    x, y, u, v = bounds(thumb)
    sh('input', 'tap', str((x + u) // 2), str((y + v) // 2))
    time.sleep(3)
    if 'afaskin' not in focus():
        raise RuntimeError(f'picker tidak kembali: {focus()[:70]}')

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
