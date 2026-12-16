# Skrip Anggota B

Skrip untuk tugas Anggota B yang dijalankan oleh anggota lain. Skrip B1–B3 milik Anggota B ada di `notebooks/anggota_b/scripts/`.

| Skrip | Notebook | Contoh pemakaian |
|---|---|---|
| `e5_kata_pemicu.py` (E5, dijalankan Anggota D) | `notebooks/anggota_b/E5_Kata_Pemicu.ipynb` | `python scripts/anggota_b/e5_kata_pemicu.py --dataset /path/DATASET_V3_1_KANDIDAT_OPERASIONAL.csv --outdir results/anggota_b` |

Skrip E5 membaca data lewat `prototipe/anggota_c/scripts/_common.read_rows`, sehingga partisi UJI ditolak. Skrip berhenti jika SHA-256 dataset bukan V3.1 atau jika LinearSVM bersih tidak mengulang macro-F1 B1 (0,993256).

Kebutuhan: Python 3.10+, pandas, numpy, scikit-learn 1.6.1, lime, matplotlib. Waktu jalan sekitar 6 menit di CPU (LIME paling lama).
