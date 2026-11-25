"""Pemetaan label mana yang paling baik untuk kelas "bekas jerawat"?

Label UI aplikasi untuk `scars` adalah **"bekas jerawat"** dengan penjelasan
"noda gelap atau tekstur tidak rata". Artinya kelas itu memang dimaksudkan
mencakup dua hal: bekas hitam (`spot`) dan bopeng (`scar`). Jadi
`CLASS_MAP` yang memetakan keduanya ke Scars bukan salah tulis; ia mengikuti
kontrak tampilan.

Pertanyaan yang tersisa: apakah penggabungan itu benar-benar lebih baik daripada
memisahkannya? Diuji dengan fitur GAP yang sudah tersimpan, tiga pemetaan:

  M1 sekarang : spot -> Scars, scar -> Scars (digabung)
  M2 dipisah  : spot -> Clear, scar -> Scars (bekas hitam dianggap bukan lesi)
  M3 dibalik  : spot -> Scars, scar -> Clear (bopeng dianggap bukan lesi)

Yang dibandingkan: F1 Scars dan berapa bekas hitam yang berhasil dikenali.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'

import keras  # noqa: E402
from keras import layers  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
SI, CI = CLS.index('Scars'), CLS.index('Clear')

PETA = {
    'M1 sekarang (spot+scar->Scars)': {'Acne': 'Acne', 'Bekas': 'Scars',
                                       'Birthmark': 'Birthmark', 'Scars': 'Scars',
                                       'Clear': 'Clear'},
    'M2 spot->Clear': {'Acne': 'Acne', 'Bekas': 'Clear',
                       'Birthmark': 'Birthmark', 'Scars': 'Scars', 'Clear': 'Clear'},
    'M3 scar->Clear': {'Acne': 'Acne', 'Bekas': 'Scars',
                       'Birthmark': 'Birthmark', 'Scars': 'Clear', 'Clear': 'Clear'},
}


def latih(Xtr, ytr, Xva, yva, Xte):
    kelas = np.unique(ytr)
    cw = compute_class_weight('balanced', classes=kelas, y=ytr)
    cw_map = {int(i): float(w) for i, w in zip(kelas, cw)}
    keras.utils.set_random_seed(0)
    inp = keras.Input((2048,))
    h = layers.Dense(256, activation='relu')(inp)
    h = layers.Dropout(0.4)(h)
    out = layers.Dense(10, activation='softmax')(h)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy',
              metrics=['accuracy'])
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=128,
          class_weight=cw_map, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=6,
                                                   restore_best_weights=True,
                                                   monitor='val_accuracy')])
    return m.predict(Xte, batch_size=512, verbose=0)


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    F = np.load(AUD / 'gap_tiles.npz')['F']
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    asli = tl['label11'].to_numpy()
    sp = tl['split'].to_numpy()
    tr, va, te = sp == 'train', sp == 'valid', sp == 'test'

    hasil = {}
    for nama, peta in PETA.items():
        y = np.array([CLS.index(peta[v]) for v in asli])
        P = latih(F[tr], y[tr], F[va], y[va], F[te])
        pred = P.argmax(1)
        f1 = f1_score(y[te], pred, labels=range(10), average=None, zero_division=0)
        mf1 = float(f1_score(y[te], pred, labels=range(10), average='macro',
                             zero_division=0))
        # berapa petak bekas hitam yang dikenali sebagai Scars
        m_bekas = (asli[te] == 'Bekas')
        kenal = float((pred[m_bekas] == SI).mean()) if m_bekas.any() else float('nan')
        m_scar = (asli[te] == 'Scars')
        kenal_scar = float((pred[m_scar] == SI).mean()) if m_scar.any() else float('nan')
        hasil[nama] = {'macro_f1': mf1, 'scars_f1': float(f1[SI]),
                       'acne_f1': float(f1[CLS.index('Acne')]),
                       'clear_f1': float(f1[CI]),
                       'bekas_dikenali': kenal, 'scar_dikenali': kenal_scar}
        print(f'\n=== {nama}')
        print(f'  macro-F1 {mf1:.3f} | Scars F1 {f1[SI]:.3f} | '
              f'Acne F1 {f1[CLS.index("Acne")]:.3f} | Clear F1 {f1[CI]:.3f}')
        print(f'  bekas hitam dikenali sebagai Scars: {kenal*100:.1f}%')
        print(f'  bopeng dikenali sebagai Scars     : {kenal_scar*100:.1f}%')

    p = AUD / 'banding_pemetaan.json'
    p.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', p)


if __name__ == '__main__':
    main()
