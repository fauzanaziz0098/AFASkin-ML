"""Teks untuk aplikasi: kuesioner, deskripsi kondisi, dan penjelasan bahan aktif (Bahasa Indonesia)."""

FREQ = ["Tidak pernah", "Jarang", "Kadang-kadang", "Sering", "Hampir selalu"]
AMOUNT = ["Tidak ada", "Sedikit", "Cukup banyak", "Banyak", "Sangat banyak"]


def _q(qid, text, labels):
    return {"id": qid, "text": text,
            "scale": {"min": 1, "max": 5, "min_label": labels[0], "max_label": labels[-1], "labels": labels}}


# Kuesioner proposal (Q1-Q7). Skor dan bobot fusion (notebook 05) dihitung untuk pertanyaan INI,
# jadi isinya jangan diubah tanpa menjalankan ulang notebook 05.
QUESTIONNAIRE = {
    "version": "2026-11-afaskin-fusion",
    "questions": [
        _q("q1", "Bagaimana kondisi kulit wajahmu 2–3 jam setelah mencuci muka?",
           ["Sangat kering / ketarik", "Agak kering", "Normal / nyaman", "Agak berminyak", "Sangat berminyak / mengkilap"]),
        _q("q2", "Seberapa sering kulitmu iritasi (perih, gatal, atau memerah) setelah memakai produk skincare?",
           ["Tidak pernah", "Jarang", "Kadang-kadang", "Sering", "Sangat sering"]),
        _q("q3", "Seberapa sering kamu mengalami jerawat yang meradang (merah, bengkak, atau bernanah)?", FREQ),
        _q("q4", "Seberapa berminyak area T-zone (dahi, hidung, dagu) di siang hari?",
           ["Tidak berminyak", "Sedikit", "Cukup", "Berminyak", "Sangat berminyak"]),
        _q("q5", "Seberapa sering kulitmu terasa kering, kasar, atau mengelupas?", FREQ),
        _q("q6", "Seberapa banyak komedo hitam atau putih di wajahmu?", AMOUNT),
        _q("q7", "Seberapa banyak bekas jerawat (noda gelap atau bopeng) di wajahmu?", AMOUNT),
    ],
}

CONDITION_TEXT = {
    "acne": ("jerawat", "Jerawat ringan akibat peradangan pada folikel rambut."),
    "birthmark": ("tanda lahir", "Tanda lahir atau tahi lalat. Bukan masalah skincare; periksakan ke dokter bila bentuk atau warnanya berubah."),
    "blackhead": ("komedo hitam", "Komedo terbuka akibat pori tersumbat sebum."),
    "cysts": ("jerawat kistik", "Jerawat besar yang dalam dan nyeri. Sebaiknya ditangani dokter kulit."),
    "milium": ("milia", "Benjolan putih kecil berisi keratin, sering muncul di sekitar mata dan pipi."),
    "papular": ("papula", "Benjolan kecil kemerahan tanpa nanah, tanda pori meradang."),
    "purulent": ("pustula", "Jerawat bernanah akibat infeksi bakteri di pori. Jangan dipencet."),
    "scars": ("bekas jerawat", "Noda gelap atau tekstur tidak rata yang tertinggal setelah jerawat sembuh."),
    "whitehead": ("komedo putih", "Komedo tertutup: sumbatan pori yang tertutup lapisan kulit tipis."),
    "clear": ("kulit bersih", "Tidak terlihat masalah kulit yang menonjol."),
}
SKIN_TEXT = {"oily": "kulit berminyak", "dry": "kulit kering", "normal": "kulit normal", "sensitive": "kulit sensitif"}

ACTIVE_TEXT = {
    "Niacinamide": "Membantu mengontrol minyak, meredakan kemerahan, dan menyamarkan noda",
    "Salicylic Acid": "BHA larut minyak yang membersihkan pori dari dalam",
    "Benzoyl Peroxide": "Antibakteri untuk bakteri penyebab jerawat",
    "Azelaic Acid": "Antibakteri dan anti-inflamasi, sekaligus memudarkan noda",
    "Retinol": "Mempercepat pergantian sel dan mencegah pori tersumbat",
    "AHA": "Eksfoliasi permukaan kulit agar tekstur lebih halus",
    "Vitamin C": "Antioksidan yang memudarkan noda gelap",
    "Alpha Arbutin": "Mencerahkan noda bekas jerawat",
    "Hyaluronic Acid": "Humektan yang menarik air ke kulit",
    "Ceramide": "Memperbaiki dan menjaga skin barrier",
    "Glycerin": "Humektan yang menjaga kelembapan",
    "Squalane": "Emolien ringan yang melembutkan kulit",
    "Panthenol": "Menenangkan dan melembapkan",
    "Centella Asiatica": "Menenangkan kulit yang meradang",
    "Zinc": "Membantu mengontrol minyak",
    "Tea Tree": "Antibakteri alami (bukti masih terbatas)",
    "Sunscreen Filter": "Melindungi dari sinar UV agar noda tidak makin gelap",
}

DISCLAIMER = ("Hasil ini bukan diagnosis medis. Model AFASkin bisa salah; konsultasikan ke dokter kulit untuk "
              "jerawat parah, kista, atau perubahan tahi lalat.")
