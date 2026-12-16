# Notebook Anggota A

Folder ini berisi notebook pengerjaan Anggota A untuk proyek Sistem Deteksi Berita Hoaks Berbahasa Indonesia. Semua notebook dijalankan di Google Colab dengan dataset dari Google Drive kelompok (lihat `README.md` di root, bagian 3).

| Tugas | Notebook | Isi | Hasil |
|---|---|---|---|
| A1 | `EDA_Preprocessing_V3_1.ipynb` | Preprocessing V3 (Tahap 2): membangun dataset operasional dari 4 sumber RAW, indeks `random_split` dan `temporal_*`, statistik EDA | `DATASET_V3_KANDIDAT_OPERASIONAL.csv` (Drive) |
| A2 | `A2_PEMBERSIHAN_V3_1_COLAB.ipynb` | Pembersihan V3.1, menghasilkan kolom `text_clean_v31` | `DATASET_V3_1_KANDIDAT_OPERASIONAL.csv` (Drive), `results/anggota_a/CONTOH_PERUBAHAN_V31.csv`, `RINGKASAN_V31.json` |
| A3 | `A3_KESETARAAN_PREPROCESSING_V31_COLAB.ipynb` | Audit kesetaraan preprocessing aplikasi vs dataset (500 berita per sumber) | `results/anggota_a/AUDIT_KESETARAAN_A3_500_PER_SUMBER.csv`, `RINGKASAN_A3.json` |
| A4 | `A4_E3_Fitur_Gaya.ipynb` | Eksperimen E3: fitur gaya dengan Logistic Regression | `results/anggota_a/E3_*` |
| A5 | `A5_E4_Kontrol_Panjang.ipynb` | Eksperimen E4 resmi: kontrol panjang teks (dikerjakan Anggota D) | `results/anggota_a/E4_*` |

Skrip A5 juga tersedia di luar notebook: `scripts/anggota_a/a5_e4_kontrol_panjang.py`.

Dataset berukuran besar disimpan di Google Drive kelompok dan tidak di-commit ke Git.
