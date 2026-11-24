"""Two-stage scoring: wide tile for context + tight centre crop for lesion detail.

Measured facts that motivate it:
  * at training geometry (lesion = 31% of patch) the deployed model scores every
    class: Acne 89%, Birthmark 97%, Blackhead 76%, Milium 79%, Purulent 55%,
    Whitehead 51%, Cysts 48%, Papular 43%, Scars 28%;
  * at app geometry (lesion = 26% of a face-width tile) six classes never appear,
    because they were never trained on that framing.

So the knowledge exists and is lost by framing. Test whether scoring both windows
per tile and combining recovers the rare classes, using held-out data only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
OUT = AUD / 'twostage'
OUT.mkdir(exist_ok=True)

CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]
IMG_TILES = HN / 'ft_tiles2' / 'img'
TIGHT = 0.45


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
          'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}

deployed = keras.models.load_model(HN / 'ft_repaired' / 'repaired_ep1.keras',
                                  compile=False, custom_objects=CUSTOM)
cut_i = max(i for i, l in enumerate(deployed.layers) if l.name in ('l2norm', 'gap'))
feat = keras.Model(deployed.input, deployed.layers[cut_i].output)


def feats(paths, tight, batch=96):
    """Fitur GAP untuk tile lebar (tight=False) atau crop tengah ketat."""
    out = []
    for i in range(0, len(paths), batch):
        arrs = []
        for p in paths[i:i + batch]:
            try:
                im = Image.open(p).convert('RGB')
            except Exception:
                arrs.append(np.zeros((224, 224, 3), np.float32))
                continue
            if tight:
                w, h = im.size
                s = int(min(w, h) * tight)
                x0, y0 = (w - s) // 2, (h - s) // 2
                im = im.crop((x0, y0, x0 + s, y0 + s))
            arrs.append(np.asarray(im.resize((224, 224), Image.BICUBIC), np.float32))
        out.append(feat.predict(np.stack(arrs), batch_size=batch, verbose=0))
        if (i // batch) % 25 == 0:
            print(f'    {i}/{len(paths)}', flush=True)
    F = np.concatenate(out)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-class', type=int, default=150)
    args = ap.parse_args()

    # ---- petak acnenew non-latih (domain selfie) ----
    tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
    te = tl[tl.split == 'test'].reset_index(drop=True)
    print('petak acnenew uji:', len(te), '|', te.label.value_counts().to_dict())
    paths7 = [IMG_TILES / n for n in te.name]

    cache7 = OUT / 'f_acnenew_test.npz'
    if cache7.is_file():
        Fw7, Ft7 = np.load(cache7)['wide'], np.load(cache7)['tight']
    else:
        print('  fitur lebar:'); Fw7 = feats(paths7, False)
        print('  fitur ketat:'); Ft7 = feats(paths7, True)
        np.savez_compressed(cache7, wide=Fw7, tight=Ft7)

    # ---- crop ketat acne9 (sumber kelas langka) ----
    idxp = OUT / 'acne9_patches.csv'
    if idxp.is_file():
        p9 = pd.read_csv(idxp)
    else:
        import yaml
        from pathlib import Path as P2
        DS = ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1'
        names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']
        rows, per = [], {c: 0 for c in CLS}
        files = sorted((DS / 'test' / 'labels').glob('*.txt'))
        import random
        random.seed(5)
        random.shuffle(files)
        dst = OUT / 'patch9'
        dst.mkdir(exist_ok=True)
        for lp in files:
            img = DS / 'test' / 'images' / (lp.stem + '.jpg')
            if not img.is_file():
                continue
            if all(per[c] >= args.per_class for c in CLS if c != 'Clear'):
                break
            arr = np.asarray(Image.open(img).convert('RGB'))
            H, W = arr.shape[:2]
            for line in lp.read_text().splitlines():
                q = line.split()
                if len(q) < 5:
                    continue
                c = names[int(q[0])]
                if c not in per or per[c] >= args.per_class:
                    continue
                cx, cy = float(q[1]) * W, float(q[2]) * H
                bw, bh = float(q[3]) * W, float(q[4]) * H
                s = max(bw, bh) * 2.2
                if s < 40:
                    continue
                x0 = int(min(max(0, cx - s / 2), max(0, W - s)))
                y0 = int(min(max(0, cy - s / 2), max(0, H - s)))
                ss = int(min(s, W - x0, H - y0))
                if ss < 40:
                    continue
                nm = f'{lp.stem[:40]}_{len(rows)}.jpg'
                Image.fromarray(arr[y0:y0 + ss, x0:x0 + ss]).resize(
                    (224, 224), Image.BICUBIC).save(dst / nm, quality=92)
                rows.append(dict(name=nm, label=c))
                per[c] += 1
        p9 = pd.DataFrame(rows)
        p9.to_csv(idxp, index=False)
        print('patch acne9 dibuat:', dict(per))

    print('patch acne9 uji:', len(p9), '|', p9.label.value_counts().to_dict())
    paths9 = [OUT / 'patch9' / n for n in p9.name]
    cache9 = OUT / 'f_acne9_patches.npz'
    if cache9.is_file():
        F9 = np.load(cache9)['F']
    else:
        print('  fitur patch acne9:'); F9 = feats(paths9, False)
        np.savez_compressed(cache9, F=F9)

    # ---- kepala terdeploy, dipakai sebagai penilai (menerima vektor GAP 2048) ----
    hin = keras.Input((Fw7.shape[1],))
    z = hin
    for l in deployed.layers[cut_i + 1:]:
        z = l(z)
    head = keras.Model(hin, z)
    Pw7 = head.predict(Fw7, batch_size=1024, verbose=0)
    Pt7 = head.predict(Ft7, batch_size=1024, verbose=0)
    P9 = head.predict(F9, batch_size=1024, verbose=0)

    y7 = np.array([CLS.index(l) for l in te.label])
    y9 = np.array([CLS.index(l) for l in p9.label])

    def rep(tag, pred, y, classes=CLS):
        print(f'\n=== {tag}')
        print(f'  akurasi {(pred==y).mean():.3f} | F1 makro '
              f'{f1_score(y, pred, average="macro"):.3f}')
        for i, c in enumerate(classes):
            sel = y == i
            if sel.sum() < 5:
                continue
            print(f'  {c:10} n={sel.sum():4} benar {100*(pred[sel]==i).mean():5.1f}%')

    rep('acne9 patch ketat, tile-lebar saja', P9.argmax(1), y9)
    rep('acnenew selfie, tile-lebar saja', Pw7.argmax(1), y7)
    rep('acnenew selfie, crop ketat saja', Pt7.argmax(1), y7)

    # gabungan: rerata geometrik dari dua jendela, lalu argmax
    for w in (0.3, 0.5, 0.7):
        mix = (Pw7 ** (1 - w)) * (Pt7 ** w)
        rep(f'acnenew selfie, gabungan lebar+ketat (bobot ketat {w})', mix.argmax(1), y7)


if __name__ == '__main__':
    main()
