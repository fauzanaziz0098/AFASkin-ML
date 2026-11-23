# Log lokal AFASkin

Satu lokasi untuk log workspace. `ml/` berisi log proyek ML, `flutter/` berisi log aplikasi lokal, `dataset/` berisi log pengambilan data, dan `outputs/` memuat log dari eksperimen output. Log tidak masuk Git. Arahkan log baru ke sini, misalnya `python src/train_condition_v3.py > logs/ml/train_condition.log 2>&1` setelah direktori `logs/ml/` tersedia.