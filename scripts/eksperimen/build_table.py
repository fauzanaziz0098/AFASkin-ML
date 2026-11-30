"""Build the model comparison table from real artefacts only.

Two evaluations exist and must not be mixed:
  A. outputs/condition_v3/comparison_test.csv — 3 architectures, original label
     mapping, test n=8,777. Superseded but it is what the journal reports.
  B. outputs/condition_v31/hardneg/ft_repaired/metrik_relabel.json — the deployed
     model after the label audit, test n=23,282.

Report both, plus what the app actually ships.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin

print('=== A. Perbandingan 3 arsitektur, label lama (condition_v3, test n=8.777)')
a = pd.read_csv(ROOT / 'outputs/condition_v3/comparison_test.csv')
print(a[['Model', 'Accuracy', 'F1 (macro)', 'ROC-AUC (macro OvR)', 'Parameter (juta)',
         'Latensi 1 gambar (ms)']].to_string(index=False))

print('\n=== A2. Tipe kulit, 3 arsitektur (test n=133)')
s = pd.read_csv(ROOT / 'outputs/skintype_v2/comparison_test.csv')
print(s[['Model', 'Accuracy', 'F1 (macro)', 'ROC-AUC (macro OvR)', 'Parameter (juta)']].to_string(index=False))

print('\n=== B. Model yang dipakai aplikasi, label hasil audit (test n=23.282)')
m = json.load(open(ROOT / 'outputs/condition_v31/hardneg/ft_repaired/metrik_relabel.json'))
for k in ('v3.1', 'repaired_ep1'):
    v = m[k]
    print(f"{k:14} akurasi {v['acc']:.4f} | macro-F1 {v['macro_f1']:.4f}")
    print('   F1 per kelas:', {c: round(x, 3) for c, x in v['f1'].items()})

print('\n=== C. Late fusion pada model terdeploy (outputs/fusion/test_deployed.csv)')
f = pd.read_csv(ROOT / 'outputs/fusion/test_deployed.csv')
print(f.to_string(index=False))

print('\n=== D. Rekomendasi')
r = json.load(open(ROOT / 'outputs/recommender_local/recommender_info.json'))
print(json.dumps(r, indent=1)[:400])
