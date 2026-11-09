"""Lokasi folder dan dataset AFASkin. Semua notebook mengambil path dari sini."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ZIP_DIR = ROOT / "Dataset"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
# MODEL_DIR dihapus: folder models/ hanya berisi .gitkeep dan tidak dipakai notebook
RECO_DIR = ROOT / "recommender"

# nama_folder_hasil_ekstrak: nama file zip di folder Dataset/
# (Acne Detection v4 & v5 tidak dipakai lagi: keduanya bagian dari v1 9 kelas di bawah)
DATASETS = {
    "skintype": "archive.zip",                                     # Oily/Dry/Normal (Kaggle)
    "cosmetics": "archive3.zip",                                   # cosmetics.csv (Sephora)
}

# Roboflow Acne Detection v1 "All label" (9 kelas, YOLOv11), diunduh lewat Dataset/download_datasets.py
ACNE9_DIR = ZIP_DIR / "acne9_acne-detection-nv9i6_v1"
# Roboflow BuyumeDatasets acne-new v36: foto wajah penuh (domain selfie), lihat src/selfie_patches.py
ACNENEW_DIR = ZIP_DIR / "acnenew_acne-new_v36"
MODEL_CACHE = ROOT / "data" / "models"          # face_landmarker.task (diunduh otomatis)

SKIN_TYPES = ["dry", "normal", "oily"]

# 9 kelas kondisi kulit sesuai proposal (+ "Clear" untuk kulit tanpa lesi)
CONDITION_CLASSES = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium",
                     "Papular", "Purulent", "Scars", "Whitehead"]

# Bahan aktif yang dipantau beserta sinonimnya (huruf kecil).
# Ini titik awal tabel sinonim; lengkapi berdasarkan literatur dermatologi.
ACTIVE_INGREDIENTS = {
    "Niacinamide": ["niacinamide", "nicotinamide", "vitamin b3"],
    "Salicylic Acid": ["salicylic acid", "beta hydroxy acid", "bha", "willow bark extract"],
    "Hyaluronic Acid": ["hyaluronic acid", "sodium hyaluronate", "hydrolyzed hyaluronic acid"],
    "Retinol": ["retinol", "retinyl palmitate", "retinal", "retinaldehyde", "hydroxypinacolone retinoate"],
    "Centella Asiatica": ["centella asiatica", "madecassoside", "asiaticoside", "cica", "madecassic acid"],
    "Ceramide": ["ceramide np", "ceramide ap", "ceramide eop", "ceramide ns", "ceramide"],
    "AHA": ["glycolic acid", "lactic acid", "mandelic acid", "alpha hydroxy acid"],
    "Azelaic Acid": ["azelaic acid", "potassium azeloyl diglycinate"],
    "Vitamin C": ["ascorbic acid", "ascorbyl glucoside", "sodium ascorbyl phosphate",
                  "magnesium ascorbyl phosphate", "ethyl ascorbic acid", "tetrahexyldecyl ascorbate"],
    "Zinc": ["zinc pca", "zinc oxide", "zinc gluconate"],
    "Tea Tree": ["tea tree", "melaleuca alternifolia"],
    "Panthenol": ["panthenol", "pro-vitamin b5", "provitamin b5"],
    "Benzoyl Peroxide": ["benzoyl peroxide"],
    "Alpha Arbutin": ["alpha-arbutin", "alpha arbutin", "arbutin"],
    "Glycerin": ["glycerin", "glycerol"],
    "Squalane": ["squalane"],
    "Sunscreen Filter": ["zinc oxide", "titanium dioxide", "avobenzone", "octinoxate", "ethylhexyl methoxycinnamate",
                         "homosalate", "octisalate", "octocrylene", "oxybenzone", "bis-ethylhexyloxyphenol methoxyphenyl triazine",
                         "diethylamino hydroxybenzoyl hexyl benzoate", "ethylhexyl triazone", "tinosorb"],
    # Bahan yang sering perlu dihindari
    "Comedogenic Oil": ["coconut oil", "cocos nucifera oil", "isopropyl myristate", "isopropyl palmitate",
                        "cocoa butter", "theobroma cacao seed butter", "wheat germ oil"],
    "Heavy Occlusive": ["petrolatum", "mineral oil", "paraffinum liquidum", "lanolin"],
    "Essential Oil": ["lavender oil", "lavandula angustifolia oil", "peppermint oil", "mentha piperita oil",
                      "eucalyptus globulus leaf oil", "citrus aurantium dulcis peel oil", "limonene", "linalool"],
    # Bahan yang sering dihindari kulit sensitif
    "Fragrance": ["fragrance", "parfum", "perfume"],
    "Alcohol Denat": ["alcohol denat", "denatured alcohol", "sd alcohol", "ethanol"],
}
