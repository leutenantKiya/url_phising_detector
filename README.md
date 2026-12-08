# Cek URL Phishing (PhiUSIIL)

Proyek final Machine Learning: deteksi URL phishing dari fitur domain pada dataset PhiUSIIL, dengan uji ketahanan terhadap domain homograph seperti `pаypal.com` (huruf `а` Cyrillic).

## Menjalankan

```bash
uv sync
uv run python scripts/train.py
uv run streamlit run app.py
```

`scripts/train.py` memakai `data/PhiUSIIL_Phishing_URL_Dataset.csv`, atau mengunduhnya dari UCI kalau belum ada. Hasilnya `models/phishguard_windows.joblib` (kalau dijalankan di Windows) atau `models/phishguard_linux.joblib` (Linux/macOS), `reports/metrics.json`, dan `reports/eda.json`, yang dibaca oleh `app.py`.

## Isi folder

- `src/phishguard/features.py`: normalisasi URL ke domain, fitur domain (skenario B), dan fitur homograph (skenario C). Dipakai juga oleh notebook.
- `scripts/train.py`: training skenario A, B, C dan ekspor model untuk app.
- `app.py`: dashboard Streamlit dengan kolom pencarian URL.
- `notebooks/phishguard_kaggle.ipynb`: notebook lengkap (EDA, pre-processing, lima model, evaluasi) untuk diunggah ke Kaggle.

## Notebook di Kaggle

Unggah notebook, lalu tambahkan dataset PhiUSIIL sebagai input, atau aktifkan Internet di pengaturan notebook agar file diunduh dari UCI.

Dataset: PhiUSIIL Phishing URL Dataset, UCI Machine Learning Repository ID 967, lisensi CC BY 4.0 (Prasad & Chandra, 2024).
