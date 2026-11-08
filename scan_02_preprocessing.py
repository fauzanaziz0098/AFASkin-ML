import os, sys, json, shutil, time, zipfile, urllib.request
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
DRIVE_DIR = Path("/content/drive/MyDrive/AFASkin")      # ubah kalau folder di Drive berbeda
WORK = Path("/content/afaskin")                         # salinan proyek di Colab
CACHE_DATASETS_TO_DRIVE = True                          # simpan dataset ke Drive untuk sesi berikutnya

# (nama folder seperti di config.py, workspace, project, versi Roboflow)
ROBOFLOW_SETS = {
    "acne9_acne-detection-nv9i6_v1": ("skin-care-d6meh", "acne-detection-nv9i6", 1),
    "acnenew_acne-new_v36": ("buyumedatasets", "acne-new", 36),
}

def roboflow_key():
    try:
        from google.colab import userdata
        return userdata.get("ROBOFLOW_API_KEY")
    except Exception:
        import getpass
        return getpass.getpass("Roboflow API key: ").strip()

def roboflow_download(ws, proj, ver, dest, key, fmt="yolov11"):
    """Ekspor dataset lewat REST API Roboflow (tanpa paket roboflow), lalu ekstrak ke dest."""
    url = f"https://api.roboflow.com/{ws}/{proj}/{ver}/{fmt}?api_key={key}"
    for _ in range(60):                                  # ekspor baru bisa butuh beberapa menit
        with urllib.request.urlopen(url, timeout=60) as r:
            info = json.load(r)
        link = (info.get("export") or {}).get("link")
        if link:
            break
        print("  menunggu Roboflow menyiapkan ekspor..."); time.sleep(10)
    else:
        raise RuntimeError(f"Ekspor {ws}/{proj} v{ver} belum siap, jalankan ulang sel ini.")
    tmp = dest.with_suffix(".zip")
    urllib.request.urlretrieve(link, tmp)
    with zipfile.ZipFile(tmp) as z:
        z.extractall(dest)
    tmp.unlink()

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    code_zip = DRIVE_DIR / "afaskin_code.zip"
    assert code_zip.exists(), f"Upload afaskin_code.zip ke {DRIVE_DIR} dulu (python src/make_colab_code.py)"
    with zipfile.ZipFile(code_zip) as z:
        z.extractall(WORK)                               # selalu timpa: kode terbaru dari Drive
    !pip -q install mediapipe
    os.chdir(WORK)

    data_dir = WORK / "Dataset" / "tambahan"; data_dir.mkdir(parents=True, exist_ok=True)
    key = None
    for name, (ws, proj, ver) in ROBOFLOW_SETS.items():
        dest = data_dir / name
        cached = DRIVE_DIR / "datasets" / f"{name}.zip"
        if dest.exists():
            print(f"{name}: sudah ada")
        elif cached.exists():
            print(f"{name}: ekstrak dari Drive"); zipfile.ZipFile(cached).extractall(dest)
        else:
            key = key or roboflow_key()
            print(f"{name}: unduh dari Roboflow ({ws}/{proj} v{ver})")
            roboflow_download(ws, proj, ver, dest, key)
            if CACHE_DATASETS_TO_DRIVE:
                cached.parent.mkdir(parents=True, exist_ok=True)
                shutil.make_archive(str(cached.with_suffix("")), "zip", dest)
                print(f"  disalin ke {cached}")
        print("  isi:", sorted(p.name for p in dest.iterdir()))
    for d in ["data/processed", "data/models", "reports/figures"]:
        (WORK / d).mkdir(parents=True, exist_ok=True)
print("Colab" if IN_COLAB else "Lokal", "| folder kerja:", Path.cwd())
import sys, json, shutil
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight

import config as C
import data_utils as U
import selfie_patches as SP

for d in [C.PROCESSED_DIR, C.FIG_DIR, C.MODEL_CACHE]:
    d.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
def savefig(name):
    plt.tight_layout(); plt.savefig(C.FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight"); plt.show()
P = dict(
    seed=42,
    val_size=0.15, test_size=0.15,      # sisanya (70%) untuk train
    train_keep_copies=True,             # train memakai semua salinan Roboflow (variasi tambahan);
                                        # valid/test hanya 1 salinan per foto asli
    patch_size=224,                     # ukuran input model kondisi kulit
    patch_margin=0.5,                   # crop diperbesar 50% dari box untuk konteks sekitar lesi
    min_box_px=12,                      # box dengan sisi < 12 px (pada 640x640) dibuang, terlalu sedikit informasi
    min_patch_px=32,                    # sisi crop minimal 32 px
    max_dark_frac=0.15,                 # patch dengan >15% piksel hitam (sisa rotasi/mosaik) dibuang
    acne_cap={"train": 6000, "valid": 1200, "test": 1200},   # undersampling kelas Acne
    clear_per_image=2,                  # maksimum patch Clear per foto
    clear_min_skin=0.6,                 # patch Clear harus >= 60% piksel kulit
    # --- bagian B: acne-new (foto wajah penuh) ---
    selfie_scales=(0.8, 1.0, 1.25),     # variasi sisi patch terhadap patch aplikasi (15% lebar wajah)
    selfie_jitter=0.25,                 # lesi digeser acak di dalam patch (di aplikasi lesi tidak selalu di tengah)
    selfie_min_box_rel=0.006,           # lesi < 0,6% lebar wajah (±3 px di selfie) dibuang
    selfie_clear_per_image=3,           # patch Clear per foto (patch aplikasi yang tidak mengenai lesi)
    selfie_repeat={"Birthmark": 2, "Scars": 2},   # train: 2 patch berbeda per lesi untuk kelas yang sedikit
    selfie_cap={"train": 3000, "valid": 600, "test": 600},  # batas patch per kelas per split
)
rng = np.random.default_rng(P["seed"])
OUT_COND = C.PROCESSED_DIR / "condition"
SPLITS = ["train", "valid", "test"]
P
imgs, boxes = U.index_yolo(C.ACNE9_DIR, C.CONDITION_CLASSES)
boxes = boxes.merge(imgs[["path", "source_id"]], left_on="image", right_on="path").drop(columns=["path", "split"])
boxes["side_px"] = np.sqrt(boxes["area"]) * 640

# frekuensi kelas dihitung per foto asli; label stratifikasi = kelas paling langka di foto itu
freq = boxes.groupby("class")["source_id"].nunique()
src_c = (boxes.groupby("source_id")["class"].agg(lambda s: min(set(s), key=freq.get))
              .rename("strat").reset_index())
src_c["split"] = U.split_by_group(src_c, group_col="source_id", label_col="strat",
                                  val_size=P["val_size"], test_size=P["test_size"], seed=P["seed"]).values
imgs = imgs.drop(columns="split").merge(src_c[["source_id", "split"]], on="source_id").sort_values("path")
keep = (imgs.split == "train") if P["train_keep_copies"] else pd.Series(False, index=imgs.index)
imgs_sel = pd.concat([imgs[keep], imgs[~keep].drop_duplicates("source_id")])

leak = U.leakage_report(imgs_sel)
assert leak.foto_asli_sama.sum() == 0, "masih ada leakage!"
display(leak)
display(pd.crosstab(src_c.strat, src_c.split)[SPLITS].reindex(C.CONDITION_CLASSES))
bx = boxes.merge(imgs_sel[["path", "split"]], left_on="image", right_on="path").drop(columns="path")
before = pd.crosstab(bx["class"], bx.split)[SPLITS]
bx = bx[bx.side_px >= P["min_box_px"]]
parts = []
for sp in SPLITS:
    b = bx[bx.split == sp]
    acne = b[b["class"] == "Acne"]
    acne = acne.sample(min(len(acne), P["acne_cap"][sp]), random_state=P["seed"])
    parts += [b[b["class"] != "Acne"], acne]
bx = pd.concat(parts)
after = pd.crosstab(bx["class"], bx.split)[SPLITS]
display(pd.concat({"sebelum": before, "sesudah_filter": after}, axis=1).reindex(C.CONDITION_CLASSES))
if OUT_COND.exists():
    shutil.rmtree(OUT_COND)
rows, dropped = [], {"dark": 0}
for img_path, g in bx.groupby("image"):
    im = Image.open(img_path).convert("RGB"); W, H = im.size
    for i, r in enumerate(g.rename(columns={"class": "cls"}).itertuples()):
        side = max(max(r.w * W, r.h * H) * (1 + P["patch_margin"]), P["min_patch_px"])
        patch = U.crop_square(im, r.x * W, r.y * H, side)
        arr = np.asarray(patch)
        if U.dark_fraction(arr) > P["max_dark_frac"]:
            dropped["dark"] += 1; continue
        cls = r.cls
        dst = OUT_COND / r.split / cls / f"{U.short_name(img_path)}_{i}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        patch.resize((P["patch_size"],) * 2, Image.BICUBIC).save(dst, quality=95)
        rows.append({"file": str(dst.relative_to(C.PROCESSED_DIR)), "split": r.split, "label": cls,
                     "source_id": r.source_id, "box_px": round(r.side_px, 1), "source": "acne9"})
lesion = pd.DataFrame(rows)
print("Patch lesi tersimpan:", len(lesion), "| dibuang karena area hitam:", dropped["dark"])
lesion_sides = (bx.side_px.values * (1 + P["patch_margin"])).clip(min=48)
target = lesion.groupby(["split", "label"]).size().groupby("split").median().astype(int)
clear_rows, all_boxes = [], boxes.groupby("image")
for sp in SPLITS:
    cand = imgs_sel[imgs_sel.split == sp].drop_duplicates("source_id").sample(frac=1, random_state=P["seed"])
    n = 0
    for r in cand.itertuples():
        if n >= target[sp]:
            break
        im = Image.open(r.path).convert("RGB"); W, H = im.size
        g = all_boxes.get_group(r.path)
        bpx = np.c_[(g.x - g.w/2) * W, (g.y - g.h/2) * H, (g.x + g.w/2) * W, (g.y + g.h/2) * H]
        for j, (cx, cy, s) in enumerate(U.sample_clear_boxes(W, H, bpx, lesion_sides, P["clear_per_image"], rng)):
            patch = U.crop_square(im, cx, cy, s); arr = np.asarray(patch)
            if U.dark_fraction(arr) > 0.02 or U.skin_fraction(arr) < P["clear_min_skin"]:
                continue
            dst = OUT_COND / sp / "Clear" / f"{U.short_name(r.path)}_c{j}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            patch.resize((P["patch_size"],) * 2, Image.BICUBIC).save(dst, quality=95)
            clear_rows.append({"file": str(dst.relative_to(C.PROCESSED_DIR)), "split": sp, "label": "Clear",
                               "source_id": r.source_id, "box_px": round(s, 1), "source": "acne9"}); n += 1
clear = pd.DataFrame(clear_rows)
print("Patch Clear:", clear.split.value_counts().to_dict(), "| target:", target.to_dict())
fig, axes = plt.subplots(2, 8, figsize=(13, 3.6))
for a, f in zip(axes.flat, clear.sample(16, random_state=0).file):
    a.imshow(Image.open(C.PROCESSED_DIR / f)); a.axis("off")
fig.suptitle("Contoh patch kelas Clear")
savefig("prep_clear_samples")
import yaml
names = yaml.safe_load((C.ACNENEW_DIR / "data.yaml").read_text())["names"]
s_imgs, s_boxes = U.index_yolo(C.ACNENEW_DIR, names)
s_boxes["cls"] = s_boxes["class"].map(SP.CLASS_MAP)
print("Kelas asli:", names, "| tidak terpetakan (dibuang):", s_boxes.cls.isna().sum())
s_boxes = s_boxes.dropna(subset=["cls"])
display(pd.crosstab(s_boxes["class"], s_boxes.cls))
print("Foto:", len(s_imgs), "| foto tanpa box:", (s_imgs.n_boxes == 0).sum())
cache = C.PROCESSED_DIR / "acnenew_landmarks.json"
LM = json.loads(cache.read_text()) if cache.exists() else {}
todo = [p for p in s_imgs.path if p not in LM]
if todo:
    lm = SP.Landmarker(C.MODEL_CACHE)
    for k, path in enumerate(todo):
        n, pts = lm(np.asarray(Image.open(path).convert("RGB")))
        LM[path] = pts.round(2).tolist() if n == 1 else None
        if k % 500 == 0: print(f"  {k}/{len(todo)}")
    cache.write_text(json.dumps(LM))
s_imgs["face_ok"] = s_imgs.path.map(lambda p: LM.get(p) is not None)
print("Foto dengan tepat satu wajah:", s_imgs.face_ok.sum(), "dari", len(s_imgs))
s_imgs = s_imgs[s_imgs.face_ok]

freq_s = s_boxes.groupby("cls")["image"].nunique()
strat = s_boxes.groupby("image")["cls"].agg(lambda s: min(set(s), key=freq_s.get)).rename("strat")
s_imgs = s_imgs.merge(strat, left_on="path", right_index=True, how="left").fillna({"strat": "Clear"})
s_imgs["split"] = U.split_by_group(s_imgs, group_col="source_id", label_col="strat",
                                   val_size=P["val_size"], test_size=P["test_size"], seed=P["seed"]).values
assert U.leakage_report(s_imgs).foto_asli_sama.sum() == 0
display(pd.crosstab(s_imgs.strat, s_imgs.split)[SPLITS])
rng_s = np.random.default_rng(P["seed"])
cfg_app = SP.load_app_config(ROOT)
by_img = s_boxes.groupby("image")
s_rows, used = [], {(sp, c): 0 for sp in SPLITS for c in C.CONDITION_CLASSES + ["Clear"]}
for r in s_imgs.sample(frac=1, random_state=P["seed"]).itertuples():
    im = Image.open(r.path).convert("RGB"); W, H = im.size
    g = by_img.get_group(r.path) if r.path in by_img.groups else s_boxes.iloc[:0]
    bxs = [(b.x * W, b.y * H, b.w * W, b.h * H, b.cls) for b in g.itertuples()]
    if r.split == "train":
        bxs += [b for b in bxs for _ in range(P["selfie_repeat"].get(b[4], 1) - 1)]
    out = SP.make_patches(im, bxs, np.array(LM[r.path]), cfg_app, rng_s, size=P["patch_size"],
                          jitter=P["selfie_jitter"], scales=P["selfie_scales"],
                          n_clear=P["selfie_clear_per_image"], min_box_rel=P["selfie_min_box_rel"])
    for j, (patch, cls, info) in enumerate(out):
        if used[(r.split, cls)] >= P["selfie_cap"][r.split]:
            continue
        used[(r.split, cls)] += 1
        dst = OUT_COND / r.split / cls / f"s_{U.short_name(r.path)}_{j}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        patch.save(dst, quality=95)
        s_rows.append({"file": str(dst.relative_to(C.PROCESSED_DIR)), "split": r.split, "label": cls,
                       "source_id": "acnenew/" + r.source_id, "box_px": info["tile_px"], "source": "selfie",
                       "box_rel": info.get("box_rel")})
selfie = pd.DataFrame(s_rows)
display(pd.crosstab(selfie.label, selfie.split)[SPLITS].reindex(C.CONDITION_CLASSES + ["Clear"]).fillna(0).astype(int))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
axes[0].hist((bx.side_px / 640).clip(0, 0.5), 40, alpha=.7, label="acne9 (relatif lebar foto close-up)")
axes[0].hist(selfie.box_rel.dropna().clip(0, 0.5), 40, alpha=.7, label="acne-new (relatif lebar wajah)")
axes[0].set_title("Ukuran lesi"); axes[0].legend()
lab = selfie[selfie.label != "Clear"]
axes[1].hist((lab.box_rel / cfg_app["scan"]["tile_rel"]).clip(0, 1.5), 40)
axes[1].set_title("Lesi selfie relatif terhadap sisi patch aplikasi")
savefig("prep_selfie_lesion_scale")

show = pd.concat([d.sample(min(len(d), 8), random_state=0) for _, d in selfie.groupby("label")])
fig, axes = plt.subplots(4, 8, figsize=(13, 7))
for a, (f, lbl) in zip(axes.flat, zip(show.file, show.label)):
    a.imshow(Image.open(C.PROCESSED_DIR / f)); a.set_title(lbl, fontsize=8); a.axis("off")
for a in axes.flat[len(show):]: a.axis("off")
fig.suptitle("Contoh patch selfie (sama dengan yang dilihat aplikasi)"); savefig("prep_selfie_samples")
cond_manifest = pd.concat([lesion, clear, selfie], ignore_index=True)
cond_manifest.to_csv(C.PROCESSED_DIR / "condition_manifest.csv", index=False)
COND_CLASSES = C.CONDITION_CLASSES + ["Clear"]

final = pd.crosstab(cond_manifest.label, cond_manifest.split)[SPLITS].reindex(COND_CLASSES)
final["total"] = final.sum(axis=1)
display(final)
display(pd.crosstab([cond_manifest.source, cond_manifest.label], cond_manifest.split)[SPLITS])
assert U.leakage_report(cond_manifest).foto_asli_sama.sum() == 0

cw = compute_class_weight("balanced", classes=np.array(COND_CLASSES),
                          y=cond_manifest.query("split == 'train'").label)
cond_cw = dict(zip(COND_CLASSES, cw.round(4)))
display(pd.Series(cond_cw, name="class_weight"))

ax = final[SPLITS].plot.barh(stacked=True, figsize=(8, 4.5))
ax.set_title("Jumlah patch per kelas setelah preprocessing")
savefig("prep_condition_final_distribution")
meta = {"params": P, "condition_classes": COND_CLASSES,
        "class_weight": {"condition": cond_cw},
        "counts": {"condition": final[SPLITS].to_dict()},
        "sources": {"acne9": "Roboflow skin-care-d6meh/acne-detection-nv9i6 v1",
                    "selfie": "Roboflow buyumedatasets/acne-new v36"}}
(C.PROCESSED_DIR / "preprocess_params.json").write_text(json.dumps(meta, indent=2, default=int))

shutil.copy(C.PROCESSED_DIR / "condition_manifest.csv", OUT_COND / "condition_manifest.csv")
shutil.copy(C.PROCESSED_DIR / "preprocess_params.json", OUT_COND / "preprocess_params.json")
z = shutil.make_archive(str(C.PROCESSED_DIR / "afaskin_condition_v2"), "zip", OUT_COND)
print(f"{Path(z).name}: {Path(z).stat().st_size / 1e6:.0f} MB")
if IN_COLAB:
    shutil.copy(z, DRIVE_DIR / Path(z).name)
    print("Disalin ke", DRIVE_DIR / Path(z).name, "-> lanjut ke notebook 04")
