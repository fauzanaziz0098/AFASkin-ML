"""Setel ulang T_fusion dan alpha tipe kulit pada kondisi aplikasi yang sebenarnya.

`tfusion_sweep.json` yang tersimpan memilih T_fusion 0,60 karena galat tampilan
paling kecil (4,4 poin) dengan akurasi 74,3%. Tetapi sweep itu dibuat dengan
kuesioner yang bervariasi (sigma 0,5..2,5). Di aplikasi, keadaan yang paling
umum berbeda: pengguna melewati Q1 sehingga terisi 3, dan Q4/Q5 tidak diisi.
Pada keadaan itu distribusi kuesioner rata (puncak 66,7%) dan angkanya jatuh ke
54-65%.

Skrip ini mengulang sweep pada dua keadaan nyata:
  A. Q1=3 saja        (pengguna melewati pertanyaan; ini kasus yang dikeluhkan)
  B. Q1, Q4, Q5 terisi (pengguna menjawab lengkap)

yang diukur: akurasi fusion pada 133 subjek uji, keyakinan rata-rata yang
ditampilkan, dan ECE. Nilai dipilih dengan aturan yang sama seperti sebelumnya:
keyakinan mendekati akurasi tanpa melewatinya, ECE terkecil.

Jalankan: python scripts/eksperimen/setel_skintype.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
ST = ROOT / "outputs/skintype_v2"
CFG = ROOT / "app/flutter/afaskin/assets/ml/ml_config.json"

K = ["dry", "normal", "oily"]
MU = {"dry": 1.5, "normal": 3.0, "oily": 4.5}
SIGMA = 0.9


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def calibrate(p, t):
    return softmax(np.log(np.clip(p, 1e-12, 1.0)) / t)


def fuse(pm, pq, alpha):
    return softmax(alpha * np.log(np.clip(pm, 1e-12, 1.0))
                   + (1 - alpha) * np.log(np.clip(pq, 1e-12, 1.0)))


def pq_of(vals):
    o = float(np.mean(vals))
    lik = np.array([np.exp(-((o - MU[k]) ** 2) / (2 * SIGMA ** 2)) for k in K])
    return lik / lik.sum()


def ece(conf, benar, n_bin=10):
    edges = np.linspace(0, 1, n_bin + 1)
    total = 0.0
    for i in range(n_bin):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        total += m.sum() * abs(benar[m].mean() - conf[m].mean())
    return total / len(conf)


def nilai(p_cnn, y, pq, t_cnn, alpha, t_fusion):
    ps = fuse(calibrate(p_cnn, t_cnn), np.tile(pq, (len(p_cnn), 1)), alpha)
    akhir = calibrate(ps, t_fusion)
    pred = akhir.argmax(1)
    conf = akhir.max(1)
    benar = pred == y
    return dict(akurasi=float(benar.mean()), conf=float(conf.mean() * 100),
                ece=float(ece(conf, benar.astype(float))),
                gap=float(conf.mean() * 100 - benar.mean() * 100))


def main():
    cfg = json.load(open(CFG, encoding="utf-8"))["skin_type"]
    p_cnn = np.load(ST / "probs_test_ResNet50.npy")
    y = np.load(ST / "y_test.npy").astype(int)
    t_cnn = float(cfg["T"])
    print(f"uji {len(y)} subjek, sebaran {np.bincount(y, minlength=3).tolist()}")
    print(f"CNN murni: akurasi {(p_cnn.argmax(1)==y).mean()*100:.2f}%")
    print(f"T model = {t_cnn:.4f}, alpha sekarang = {cfg['alpha']}, "
          f"T_fusion sekarang = {cfg['T_fusion']}\n")

    keadaan = {
        "A. Q1=3 saja (dilewati)": pq_of([3]),
        "B. Q1,Q4,Q5 terisi (2,3,4)": pq_of([2, 3, 4]),
    }

    hasil = {}
    for nama, pq in keadaan.items():
        print(f"=== {nama} ===")
        print(f"  kuesioner: dry {pq[0]:.3f} normal {pq[1]:.3f} oily {pq[2]:.3f}")
        print(f"  {'alpha':>6}{'T_fusion':>10}{'akurasi':>10}{'tampil':>8}{'gap':>7}{'ECE':>7}")
        terbaik = None
        for alpha in (0.25, 0.40, 0.55, 0.70, 0.85):
            for tf in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
                r = nilai(p_cnn, y, pq, t_cnn, alpha, tf)
                # Aturan: keyakinan tidak boleh melewati akurasi (gap <= 0),
                # lalu ECE terkecil. Bila tidak ada yang gap<=0, ambil gap terkecil.
                kunci = (abs(r["gap"]) if r["gap"] > 0 else 0, r["ece"])
                if terbaik is None or kunci < terbaik[0]:
                    terbaik = (kunci, alpha, tf, r)
                tanda = "" if r["gap"] > 0 else "  <-- tidak melebihi"
                print(f"  {alpha:>6.2f}{tf:>10.2f}{r['akurasi']*100:>9.2f}%"
                      f"{r['conf']:>7.1f}%{r['gap']:>+7.1f}{r['ece']:>7.3f}{tanda}")
        _, a, tf, r = terbaik
        print(f"  -> pilihan: alpha {a}, T_fusion {tf} "
              f"(tampil {r['conf']:.1f}%, akurasi {r['akurasi']*100:.2f}%, ECE {r['ece']:.3f})\n")
        hasil[nama] = dict(alpha=a, T_fusion=tf, **r)

    (HERE / "setel_skintype.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False))
    print("tersimpan:", HERE / "setel_skintype.json")


if __name__ == "__main__":
    main()
