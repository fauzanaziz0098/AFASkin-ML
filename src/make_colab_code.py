"""Kemas kode yang dibutuhkan notebook 02 di Google Colab menjadi `outputs/packages/afaskin_code.zip`.

Isi zip mengikuti struktur folder proyek, sehingga `config.py` di Colab menemukan path yang sama:
  src/config.py, src/data_utils.py, src/selfie_patches.py
  app/flutter/afaskin/assets/ml/ml_config.json   (ROI & parameter pemindaian aplikasi)

Jalankan ulang setiap kali file di atas berubah, lalu upload zip ke Google Drive `MyDrive/AFASkin/`:
    python src/make_colab_code.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["src/config.py", "src/data_utils.py", "src/selfie_patches.py",
         "src/build_condition_v3.py",
         "app/flutter/afaskin/assets/ml/ml_config.json"]

out = ROOT / "outputs" / "packages" / "afaskin_code.zip"
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, f)
print(f"{out} ({out.stat().st_size / 1e3:.0f} KB): {', '.join(FILES)}")
