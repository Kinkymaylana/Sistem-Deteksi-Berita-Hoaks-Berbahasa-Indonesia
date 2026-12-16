# Hasil Anggota D

## D1 — Verifikasi `src/evaluate.py`
- `D1_RINGKASAN.json`: SHA-256 dataset, versi Python dan scikit-learn, serta jumlah angka yang cocok dan berbeda per file
- `D1_VERIFIKASI_EVALUATE.csv`: satu baris per angka yang dibandingkan (file, baris, kolom, nilai B, nilai ulang, cocok)

Kedua file berasal dari notebook `notebooks/anggota_d/D1_Verifikasi_Evaluate.ipynb` yang dijalankan dengan file V3.1 milik A pada 23 Nov.

**Hasil:** 500 dari 501 angka sama dengan hasil B. Satu-satunya beda adalah *p-value* E1 SVM (0,002 vs 0,000), dan kesimpulannya tetap sama. Penjelasan lengkap ada di `scripts/anggota_d/README.md`.

## D2 — Kunci UJI
- `PEMBEKUAN_UJI_DRAF.json`: draf lima keputusan kelompok (K1–K5), disepakati 23 Nov 2026
- `PEMBEKUAN_UJI.json`: pembekuan final dari `scripts/anggota_d/d2_bekukan.py` (23 Nov 2026, 18.48 WIB): versi data, SHA-256 dataset, keputusan K1–K5, dan SHA-256 13 file kode dan model
- `uji_log.csv`: catatan setiap akses UJI. Ada 7 run, masing-masing dibuka tepat sekali

Cara pakai dijelaskan di `scripts/anggota_d/README.md` bagian D2.

## D3 — Evaluasi agen di VALIDASI
Diisi dari `notebooks/anggota_d/D3_Evaluasi_Agen.ipynb` (file V3.1 milik A):
- `D3_RINGKASAN_SISTEM.csv`, `D3_LAPISAN.csv`, `D3_PER_SUMBER.csv`
- `D3_RISK_COVERAGE.csv`, `D3_RISK_COVERAGE.png`
- `D3_KESALAHAN_AGEN.csv`, `D3_PREDIKSI_AGEN_VALIDASI.csv`, `D3_METADATA.json`

Penjelasan dan temuan ada di `scripts/anggota_d/README.md` bagian D3.

## D4 — UJI final
Diisi dari `notebooks/anggota_d/D4_UJI_Final.ipynb`, dijalankan satu kali pada 23 Nov 2026:
- `D4_UJI_RINGKASAN.csv`: macro-F1, CI 95%, akurasi, dan metrik lain untuk 7 run UJI
- `D4_UJI_SIGNIFIKANSI.csv`: E1 di UJI (mentah − bersih) dengan paired bootstrap
- `D4_UJI_AGEN_SISTEM.csv`, `D4_UJI_AGEN_LAPISAN.csv`: agen utuh dibanding model saja, per C_FN dan per lapisan
- `D4_PREDIKSI_UJI_*.csv`: prediksi per berita untuk setiap run
- `D4_METADATA.json`, `experiments_uji.csv`

**UJI sudah dibuka dan tidak boleh dijalankan ulang.**

## D5 — Apple-to-apple dengan penelitian sebelumnya
Dibuat oleh `scripts/anggota_d/d5_apple_to_apple.py`, hanya dengan LATIH dan VALIDASI (UJI tidak dibaca):
- `D5_APPLE_TO_APPLE.csv`: model kelompok (TF-IDF + NB/SVM) dijalankan dengan pengaturan tiga makalah pembanding, dengan teks mentah dan teks bersih V3.1
- `D5_APPLE_TO_APPLE_S2_PER_SEED.csv`: 10 seed untuk setup Tobing dkk. (2025)
- `D5_METADATA.json`: SHA-256 dataset, konfigurasi, dan penyimpangan dari setiap makalah

Setup S0 (protokol kelompok) mengulang angka B1 persis (NB 0,974802; SVM 0,993256), sebagai cek konsistensi.

## D6 — E6 uji lintas dataset eksternal
Dibuat oleh `scripts/anggota_d/d6_e6_lintas_dataset.py` (notebook `notebooks/anggota_d/D6_E6_Lintas_Dataset.ipynb`). Data utama hanya LATIH dan VALIDASI (UJI tidak dibaca). Dataset eksternal: *Indonesian Hoax News Detection Dataset* (Rahutomo, Yanuar, Asmara; Mendeley Data 2018, doi 10.17632/p3hfgr5j3m.1), berkas `600 news with valid hoax label.csv`, SHA-256 `8c16f1e6…631f67`. Berkas ini tidak di-commit.

- `E6_RINGKASAN.csv`: macro-F1 + CI 95%, AUC, galat, dan porsi prediksi HOAKS untuk model E1 (NB, SVM; mentah, bersih) dan model beku agen (ambang 0,5 dan 2/7). Baris "eksternal semua" adalah sensitivitas dengan berita irisan.
- `E6_MENTAH_VS_BERSIH.csv`: paired bootstrap mentah − bersih.
- `E6_AGEN.csv`: agen utuh (*coverage*, galat, kerugian harapan dengan C_FN = 5).
- `E6_KATA_PENYEBAB_GALAT.csv`: kata yang paling mendorong salah tuduh dan hoaks lolos (LinearSVM bersih, kontribusi eksak).
- `E6_PREDIKSI_PER_BERITA.csv`: prediksi setiap model per berita eksternal, kemiripan dengan LATIH, dan keputusan agen. Teks berita tidak disimpan.
- `E6_LINTAS_DATASET.png`, `E6_METADATA.json`.

| Model (599 berita, 1 irisan dikeluarkan) | Teks | Macro-F1 eksternal [CI 95%] | VALIDASI |
|---|---|---|---|
| ComplementNB | mentah / bersih | 0,440 / 0,441 | 0,979 / 0,975 |
| LinearSVM | mentah / bersih | 0,526 / 0,553 | 0,997 / 0,993 |
| Model agen (LinearSVM + Platt), ambang 0,5 | bersih | **0,532** [0,493; 0,573] | 0,993 |

H9 (macro-F1 ≥ 0,75) tidak terpenuhi; AUC semua model 0,53–0,54. Model E1 yang dilatih ulang mengulang B1 di VALIDASI persis (SVM mentah 0,997051 dan bersih 0,993256; NB mentah 0,979047 dan bersih 0,974802).
