"""Hasilkan `lib/features/analysis/ingredient_guide.dart` dari
`recommender/ingredient_mapping.csv`.

Sumber tunggal tetap CSV itu (yang sudah memuat rujukan), jadi aplikasi tidak
mengarang isinya sendiri. Jalankan ulang setiap kali CSV berubah:

    python src/make_ingredient_guide.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "recommender" / "ingredient_mapping.csv"
OUT = ROOT / "app" / "flutter" / "afaskin" / "lib" / "features" / "analysis" / "ingredient_guide.dart"

# Kalimat manfaat. Diturunkan dari kolom `note` di CSV dan dirujuk ke rujukan
# yang sama; ditulis ulang agar terbaca pengguna, bukan istilah internal.
BENEFIT = {
    "Salicylic Acid": "BHA larut minyak, membersihkan sumbatan di dalam pori.",
    "Benzoyl Peroxide": "Membunuh bakteri penyebab jerawat.",
    "Azelaic Acid": "Meredakan peradangan sekaligus memudarkan bekas kehitaman.",
    "Niacinamide": "Menenangkan peradangan dan mengatur produksi minyak.",
    "Retinol": "Mempercepat pergantian sel kulit dan merangsang kolagen.",
    "Tea Tree": "Antibakteri alami, bukti ilmiahnya masih terbatas.",
    "Vitamin C": "Antioksidan yang membantu memudarkan noda gelap.",
    "AHA": "Mengelupas sel kulit mati di lapisan permukaan.",
    "Alpha Arbutin": "Menghambat pembentukan melanin pada noda gelap.",
    "Sunscreen Filter": "Melindungi kulit dari sinar UV agar bekas tidak makin gelap.",
    "Hyaluronic Acid": "Menjaga kelembapan kulit tanpa menyumbat pori.",
    "Comedogenic Oil": "Minyak atau ester yang mudah menyumbat pori.",
    "Heavy Occlusive": "Krim sangat tebal yang bisa memicu milia.",
    # Dipakai target tipe kulit & sensitivitas (belum ditampilkan di layar hasil,
    # tapi wajib ada agar CSV dan aplikasi tetap sinkron).
    "Glycerin": "Menarik air ke lapisan kulit sehingga tetap lembap.",
    "Ceramide": "Memperkuat lapisan pelindung kulit.",
    "Squalane": "Melembapkan tanpa terasa berat atau berminyak.",
    "Panthenol": "Menenangkan kulit dan membantu memperbaiki lapisan pelindung.",
    "Centella Asiatica": "Menenangkan kemerahan dan iritasi.",
    "Zinc": "Mengontrol minyak dan meredakan peradangan.",
    "Alcohol Denat": "Alkohol yang bisa membuat kulit kering dan terasa perih.",
    "Fragrance": "Pewangi yang berpotensi memicu iritasi.",
    "Essential Oil": "Minyak esensial yang berpotensi mengiritasi kulit sensitif.",
}

ENUM = {
    "Acne": "acne", "Birthmark": "birthmark", "Blackhead": "blackhead",
    "Cysts": "cysts", "Milium": "milium", "Papular": "papular",
    "Purulent": "purulent", "Scars": "scars", "Whitehead": "whitehead",
}


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'").replace("$", "\\$")


def main() -> None:
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["target_type"] != "condition":
            continue
        by[r["target"]].append(r)

    missing = {r["ingredient"] for r in rows} - set(BENEFIT)
    if missing:
        raise SystemExit(f"kandungan belum punya kalimat manfaat: {sorted(missing)}")

    out = [
        "// GENERATED FILE - jangan diedit manual.",
        "// Sumber: recommender/ingredient_mapping.csv",
        "// Bangkitkan ulang: python src/make_ingredient_guide.py",
        "",
        "import 'package:afaskin/data/models/models.dart';",
        "",
        "/// Peran sebuah kandungan untuk suatu kondisi.",
        "enum IngredientRole {",
        "  /// Membantu memperbaiki kondisi.",
        "  recommended,",
        "",
        "  /// Sebaiknya dihindari karena memperburuk kondisi.",
        "  avoid,",
        "}",
        "",
        "/// Satu kandungan aktif beserta manfaat dan rujukannya.",
        "class IngredientInfo {",
        "  const IngredientInfo({",
        "    required this.name,",
        "    required this.benefit,",
        "    required this.source,",
        "    this.role = IngredientRole.recommended,",
        "  });",
        "",
        "  final String name;",
        "",
        "  /// Manfaat singkat dalam bahasa sehari-hari.",
        "  final String benefit;",
        "",
        "  /// Rujukan ilmiah/medis di balik peran kandungan ini.",
        "  final String source;",
        "",
        "  final IngredientRole role;",
        "",
        "  bool get isAvoid => role == IngredientRole.avoid;",
        "}",
        "",
        "abstract final class IngredientGuide {",
        "  /// Kandungan per kondisi kulit, urut dari bobot terbesar.",
    ]

    for target in ("Acne", "Papular", "Purulent", "Blackhead", "Whitehead",
                   "Milium", "Cysts", "Scars", "Birthmark"):
        key = ENUM[target]
        entries = sorted(by[target], key=lambda r: (r["role"] != "recommended", -float(r["weight"])))
        out.append(f"  static const List<IngredientInfo> _{key} = <IngredientInfo>[")
        for r in entries:
            role = "IngredientRole.avoid" if r["role"] == "avoid" else "IngredientRole.recommended"
            out.append(
                "    IngredientInfo("
                f"name: '{esc(r['ingredient'])}', "
                f"benefit: '{esc(BENEFIT[r['ingredient']])}', "
                f"source: '{esc(r['source'])}', "
                f"role: {role}),"
            )
        out.append("  ];")
        out.append("")

    out += [
        "  /// Perawatan dasar saat tidak ada kondisi khusus yang terdeteksi.",
        "  static const List<IngredientInfo> basic = <IngredientInfo>[",
    ]
    for r in sorted(by.get("Clear", []), key=lambda r: -float(r["weight"])):
        out.append(
            "    IngredientInfo("
            f"name: '{esc(r['ingredient'])}', "
            f"benefit: '{esc(BENEFIT[r['ingredient']])}', "
            f"source: '{esc(r['source'])}'),"
        )
    out += [
        "  ];",
        "",
        "  /// Kandungan untuk sebuah kondisi; kosong bila kondisi tidak dikenal.",
        "  static List<IngredientInfo> forCondition(SkinConditionLabel c) => switch (c) {",
        "    SkinConditionLabel.acne => _acne,",
        "    SkinConditionLabel.papular => _papular,",
        "    SkinConditionLabel.purulent => _purulent,",
        "    SkinConditionLabel.blackhead => _blackhead,",
        "    SkinConditionLabel.whitehead => _whitehead,",
        "    SkinConditionLabel.milium => _milium,",
        "    SkinConditionLabel.cysts => _cysts,",
        "    SkinConditionLabel.scars => _scars,",
        "    SkinConditionLabel.birthmark => _birthmark,",
        "    SkinConditionLabel.unknown => const <IngredientInfo>[],",
        "  };",
        "}",
        "",
    ]
    OUT.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"tulis {OUT.relative_to(ROOT)} ({len(out)} baris, {len(rows)} baris CSV)")


if __name__ == "__main__":
    main()
