"""Skin-type displayed confidence: what does the app show vs what is true?

The user sees ~52% while accuracy is 83.6%. Choose T_fusion so the displayed
confidence matches measured accuracy instead of underselling it, and prove it
on the test split rather than tuning by eye.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
ST = ROOT / 'outputs/skintype_v2'
FUS = ROOT / 'outputs/fusion'


def softmax(z):
    z = np.asarray(z, float)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def calibrate(p, t):
    return softmax(np.log(np.clip(p, 1e-9, None)) / t)


P = np.load(ST / 'probs_test_ResNet50.npy')
y = np.load(ST / 'y_test.npy')
print('test:', P.shape, '| akurasi CNN', (P.argmax(1) == y).mean().round(4))

# Kuesioner disimulasikan seperti di notebook 05: jawaban benar + noise.
cfg = json.load(open(FUS / 'fusion_config.json'))
sk = cfg['skintype']
print('skin cfg: T', sk['T'], 'alpha', sk['alpha'], 'T_fusion', sk.get('T_fusion'))

CLS = ['dry', 'normal', 'oily']
mu = np.array([sk['skin_mu'][c] for c in CLS])
sig = sk['skin_sigma']
# pemetaan label -> skor keberminyakan, sama dengan questionnaireSkin
target = np.array([{'dry': 1.5, 'normal': 3.0, 'oily': 4.5}[c] for c in
                   [CLS[i] for i in y]])

rng = np.random.default_rng(0)
reps = 8
results = {}
for T_fusion in (0.6, 0.5, 0.42, 0.35, 0.30):
    conf, correct = [], []
    for _ in range(reps):
        score = np.clip(target + rng.normal(0, 1.0, size=len(y)), 1, 5)
        pq = np.exp(-0.5 * ((score[:, None] - mu[None, :]) / sig) ** 2)
        pq /= pq.sum(1, keepdims=True)
        pc = calibrate(P, sk['T'])
        fused = softmax(sk['alpha'] * np.log(np.clip(pc, 1e-9, None)) +
                        (1 - sk['alpha']) * np.log(np.clip(pq, 1e-9, None)))
        out = calibrate(fused, T_fusion)
        conf.append(out.max(1))
        correct.append(out.argmax(1) == y)
    conf = np.concatenate(conf)
    correct = np.concatenate(correct)
    acc = correct.mean()
    mean_conf = conf.mean()
    # ECE
    bins = np.linspace(0, 1, 11)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    results[T_fusion] = dict(acc=round(float(acc), 4),
                             conf=round(float(mean_conf * 100), 1),
                             ece=round(float(e), 3),
                             gap=round(float(abs(acc - mean_conf) * 100), 1))
    print(f'T_fusion {T_fusion}: akurasi {acc*100:.1f}% | keyakinan tampil {mean_conf*100:.1f}% '
          f'| ECE {e:.3f} | selisih {abs(acc-mean_conf)*100:.1f} poin')

json.dump(results, open(ST / 'tfusion_sweep.json', 'w'), indent=1)
