"""Evaluasi model terpasang pada petak uji resmi proyek (harness proyek sendiri).

Bedanya dengan skrip sapu ukuran petak yang sudah diarsipkan: di sini petak diambil dari
`finetune_manifest.csv` (split test), dengan geometri yang memang dipakai
melatih dan menguji model ini — pusat (x, y), sisi s, potong persegi, resize
224 px BILINEAR, nilai 0-255 tanpa pembagian. Kalau di harness ini akurasinya
tinggi tetapi pada foto close-up baru rendah, berarti masalahnya domain
(penampakan lesi nyata berbeda dari data latih), bukan geometri.

Dipisah per kelas dan per sumber, karena angka total menyesatkan: Clear
mendominasi 14.793 dari 23.971 baris test.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung pada lokasi mesin
MANIFEST = ROOT / "outputs/condition_v31/hardneg/finetune_manifest.csv"
TFLITE = ROOT / "app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite"
CLASSES = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium",
           "Papular", "Purulent", "Scars", "Whitehead", "Clear"]
PER_KELAS = 150


def main() -> None:
    import tensorflow as tf

    it = tf.lite.Interpreter(model_path=str(TFLITE))
    it.allocate_tensors()
    di = it.get_input_details()[0]
    do = it.get_output_details()[0]

    # Ambil sampel berimbang per kelas dari split test.
    kuota = {c: PER_KELAS for c in CLASSES if c != "Clear"}
    kuota["Clear"] = PER_KELAS
    sampel = []
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("split") != "test":
                continue
            lab = r["label"]
            if kuota.get(lab, 0) <= 0:
                continue
            kuota[lab] -= 1
            sampel.append(r)
            if all(v <= 0 for v in kuota.values()):
                break

    benar = Counter()
    total = Counter()
    salah_ke = defaultdict(Counter)
    for r in sampel:
        p = ROOT / r["path"]
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        x, y, s = int(r["x"]), int(r["y"]), int(r["s"])
        kotak = im.crop((x, y, x + s, y + s)).resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(kotak).astype(np.float32)[None, ...]
        it.set_tensor(di["index"], arr)
        it.invoke()
        pr = it.get_tensor(do["index"])[0]
        tebak = CLASSES[int(pr.argmax())]
        lab = r["label"]
        total[lab] += 1
        if tebak == lab:
            benar[lab] += 1
        else:
            salah_ke[lab][tebak] += 1

    print(f"petak uji (harness proyek, split test): {sum(total.values())}\n")
    print(f"{'kelas':<11}{'benar':>7}{'total':>7}{'akurasi':>9}   paling sering salah jadi")
    tb = tt = 0
    for c in CLASSES:
        if not total[c]:
            continue
        b, t = benar[c], total[c]
        tb += b
        tt += t
        top = salah_ke[c].most_common(2)
        rinci = ", ".join(f"{k} {v}" for k, v in top) or "-"
        print(f"{c:<11}{b:>7}{t:>7}{100 * b / t:>8.0f}%   {rinci}")
    print(f"\ntotal akurasi (berimbang per kelas): {tb}/{tt} = {100 * tb / max(tt, 1):.0f}%")


if __name__ == "__main__":
    main()
