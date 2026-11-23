"""
AFASkin - downloader dataset (Roboflow/Kaggle) ke folder Dataset/.

Jalankan dari folder ini:
    pip install roboflow kaggle
    python download_datasets.py            # sumber Roboflow aktif
    python download_datasets.py --only acne9 skintype4

API key:
  - Roboflow : env ROBOFLOW_API_KEY (atau diminta saat jalan).
               Ambil di https://app.roboflow.com -> Settings -> API Keys (akun gratis cukup).
  - Kaggle   : file ~/.kaggle/kaggle.json (Windows: C:\\Users\\<nama>\\.kaggle\\kaggle.json)
               dari https://www.kaggle.com/settings -> "Create New Token".
"""
import argparse, getpass, json, os, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# key: (workspace, project, format, keterangan)
ROBOFLOW = {
    # Dataset utama proposal. v4 & v5 yang sudah diunduh hanya 1 kelas;
    # script ini menampilkan semua versi supaya kamu pilih versi 9 kelas.
    "acne9":      ("skin-care-d6meh", "acne-detection-nv9i6", "yolov11",
                   "Acne Detection (versi 9 kelas) - dataset utama proposal, CC BY 4.0"),
    # Foto wajah PENUH (domain selfie): lesi kecil seperti yang dilihat aplikasi. Versi 36 = 3239 gambar
    # tanpa augmentasi/resize. Dipakai notebook 02 bagian B untuk melatih ulang model kondisi kulit.
    "acnenew":    ("buyumedatasets", "acne-new", "yolov11",
                   "acne-new: acne, pimple, scar, spot, mole1, mole2 pada foto wajah penuh - CC BY 4.0, 3.2k img"),
    # Tambahan kelas lesi (perlu harmonisasi label, lihat README)
    "acnetypes6": ("sujal-gupta-u0zee", "acne_types_detection", "yolov11",
                   "Acne Types: Blackheads, Whiteheads, Papule, Pustule, Nodules, Cyst - MIT"),
    "faceskin13": ("yohanes-nuwara", "face-skin-health", "yolov11",
                   "Face skin health: 13 kelas incl. milium, papular, purulent, acne_scars, whitehead - CC BY 4.0, 870 img"),
    "skinprob6":  ("datsci", "skin_problems_detection-ufw0l", "yolov11",
                   "Skin problems: Acne-Mild, Blackhead, Milia, Rosacea, cystic, pustular - CC BY 4.0"),
    # Tipe kulit tambahan (punya kelas combination)
    "skintype4":  ("theaskin", "skin-types2", "folder",
                   "Skin types2: normal, combination, dry, oily - klasifikasi, CC BY 4.0, ~1.4k img"),
    # Tipe kulit dengan bounding box wajah (label kelas = tipe kulit)
    "skinmoni":   ("5-bersaudara-aeejb", "klasifikasi-jenis-kulit-wajah-moni-yq7jl", "yolov11",
                   "Klasifikasi Jenis Kulit Wajah (moni): normal, combination, dry, oily + box wajah - CC BY 4.0, ~4.4k img"),
}

FIXED_VERSION = {"acne9": 1, "acnenew": 36, "skintype4": 1, "skinmoni": 11}

KAGGLE = {
    # Katalog produk + ingredients yang lebih besar dari cosmetics.csv
    "sephora":    ("nadyinky/sephora-products-and-skincare-reviews",
                   "Sephora products (product_info.csv berisi ingredients) + reviews"),
}


def rf_key():
    k = os.environ.get("ROBOFLOW_API_KEY")
    return k or getpass.getpass("Roboflow API key: ").strip()


def rf_versions(key, ws, proj):
    url = f"https://api.roboflow.com/{ws}/{proj}?api_key={key}"
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.load(r)
    out = []
    for v in data.get("versions", []):
        vid = int(str(v.get("id", "")).split("/")[-1])
        aug = v.get("augmentation") or {}
        out.append((vid, v.get("name", ""), v.get("images"), bool(aug)))
    return sorted(out), data.get("project", {}).get("classes", {})


def download_roboflow(name, key, pick_version=None):
    from roboflow import Roboflow
    ws, proj, fmt, desc = ROBOFLOW[name]
    print(f"\n=== [{name}] {desc}")
    try:
        versions, classes = rf_versions(key, ws, proj)
    except Exception as e:
        print("  gagal ambil daftar versi:", e); versions, classes = [], {}
    for vid, vname, n, aug in versions:
        print(f"  v{vid:<3} images={n!s:<6} augmented={aug!s:<5} {vname}")
    if classes:
        print("  kelas (versi terbaru):", ", ".join(classes))
    if pick_version is None:
        if name in FIXED_VERSION:
            pick_version = FIXED_VERSION[name]
        elif name == "acne9" and versions:
            s = input("  Nomor versi 9 kelas yang mau diunduh (lihat nama versi di atas / web Roboflow): ").strip()
            pick_version = int(s)
        else:
            pick_version = versions[-1][0] if versions else 1
    # Nama folder SkinMoni dipertahankan untuk kompatibilitas konfigurasi.
    dirname = f"{name}_{proj}_v{pick_version}"
    base = os.path.join(HERE, "arsip") if name in {"acnetypes6", "faceskin13", "skinprob6"} else HERE
    os.makedirs(base, exist_ok=True)
    dest = os.path.join(base, dirname)
    rf = Roboflow(api_key=key)
    rf.workspace(ws).project(proj).version(pick_version).download(fmt, location=dest)
    print("  -> tersimpan di", dest)


def download_kaggle(name):
    slug, desc = KAGGLE[name]
    print(f"\n=== [{name}] {desc}")
    dest = os.path.join(HERE, "arsip", name)
    os.makedirs(dest, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "datasets", "download", "-d", slug,
                    "-p", dest, "--unzip"], check=False)
    print("  -> tersimpan di", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="pilih: " + " ".join(list(ROBOFLOW) + list(KAGGLE)))
    ap.add_argument("--acne9-version", type=int, help="nomor versi 9 kelas (lewati prompt)")
    a = ap.parse_args()
    targets = a.only or ["acne9", "acnenew", "skintype4", "skinmoni"]
    key = rf_key() if any(t in ROBOFLOW for t in targets) else None
    for t in targets:
        try:
            if t in ROBOFLOW:
                download_roboflow(t, key, a.acne9_version if t == "acne9" else None)
            elif t in KAGGLE:
                download_kaggle(t)
            else:
                print("tidak dikenal:", t)
        except Exception as e:
            print(f"  [{t}] GAGAL: {e}")
