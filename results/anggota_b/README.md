# Hasil Pengujian Anggota B

Folder ini menyimpan hasil pemodelan baseline, kalibrasi probabilitas, statistik token, dan eksperimen IndoBERT oleh **Anggota B**, serta E5 (kata pemicu) yang dijalankan Anggota D untuk tugas B.

Semua hasil dievaluasi pada partisi `VALIDASI`, dengan korpus **V3.1**:
- file `DATASET_V3_1_KANDIDAT_OPERASIONAL.csv`, kolom `text_clean_v31`;
- versi data `V3.1_A2_PROVISIONAL`;
- SHA-256 `a790c0a6…bb295`.

Kecuali file yang ditandai **arsip V3**. Hasil di partisi UJI ada di `results/anggota_d/D4_*`.

## B1 — Tuning hyperparameter
- `B1_TUNING_RESULTS_V31.csv`: macro-F1 setiap kombinasi model × α/C × teks bersih/mentah.
- `B1_EXPERIMENTS_TUNING_V31.csv`: log lengkap dengan format kolom `src/evaluate.py`.

Hasil tuning yang dipakai kelompok: **ComplementNB α = 0,1** (bersih 0,9748; mentah 0,9790) dan **LinearSVM C = 1,0** (bersih 0,9933; mentah 0,9971).

## B2 — Eksperimen baseline (E1, E2, judul saja, E4 versi B)
- `B2_BASELINE_METADATA.json`
- `B2_EXPERIMENTS_BASELINE.csv`
- `B2_E1_SHORTCUT_ANALYSIS.csv`
- `B2_E2_TEMPORAL_ANALYSIS.csv`
- `B2_TITLE_ONLY_ANALYSIS.csv`
- `B2_E4_LENGTH_CONTROL_ANALYSIS.csv`: versi awal B. **E4 resmi adalah `results/anggota_a/E4_*`** (A5, keputusan K4).

> Baris ComplementNB di file-file B2 memakai **α = 1,0**, sedangkan baris LinearSVM memakai konfigurasi final (C = 1,0). Hasil NB dengan α = 0,1 disimpan dengan akhiran `_NB_ALPHA01` (lihat `notebooks/anggota_b/README.md`, catatan 2).

## B3 — Kalibrasi Platt & model card (`LinearSVM_calibrated`)
- `B3_MODEL_CARD_BASELINE.json`
- `B3_RELIABILITY_BINS_SVM.csv`
- `B3_SELECTIVE_RISK_COVERAGE_SVM.csv`
- `Biner Model SVM Calibrated/LinearSVM_v31.joblib` (sebelum kalibrasi) dan `LinearSVM_calibrated_v31.joblib` (sesudah kalibrasi). File kedua identik dengan `prototipe/anggota_c/models/LinearSVM_calibrated_v31.joblib` (SHA-256 `7d8da944…51cbd6`), yaitu file yang dibekukan untuk UJI. **Jangan ganti nama folder ini**, karena `prototipe/anggota_c/src/agent.py` (file beku) merujuk ke sini.

## B4 — Statistik panjang token IndoBERT
- `TOKEN_INDOBERT.json`

## B5 — Fine-tuning & Temperature Scaling IndoBERT (`random_split`, 3 seed)
- `B5_INDOBERT_RANDOM_METADATA.json` (**V3.1**, `text_clean_v31`)
- `experiments_indobert_random_split_text_clean_v31_head_tail_ls10_mask10.csv` (**V3.1, hasil final**): macro-F1 0,9987 ± 0,0004, ECE 0,155 ± 0,001
- `reliability_diagram_indobert_random_split.png` (**V3.1**)
- `experiments_indobert_random_split_text_clean_head_tail_ls10_mask10.csv` (**arsip V3**, dengan label smoothing dan masking): macro-F1 0,9983, ECE 0,153
- `experiments_indobert_random_split.csv` (**arsip V3**, tanpa label smoothing dan masking): macro-F1 0,9990, ECE 0,0015

Checkpoint `.pt` dan dataset disimpan di luar Git, di Google Drive `/content/drive/MyDrive/PSP_IndoBERT_Checkpoints_S2/`.

## E5 — Analisis kata pemicu (dijalankan Anggota D)
Skrip `scripts/anggota_b/e5_kata_pemicu.py`, notebook `notebooks/anggota_b/E5_Kata_Pemicu.ipynb`. Protokol Desain Tahap 2 subbab 2.7.2, dengan dua penyimpangan:
1. **300 berita VALIDASI** (150 VALID, 150 HOAKS, seed 42), bukan UJI, karena UJI sudah dikunci.
2. **Pemeriksaan manual 50 kata tersering oleh dua anggota tidak dilakukan** (keputusan kelompok). Kategori ditetapkan hanya dengan daftar kata tertulis di `E5_METADATA.json`; kata yang kategorinya bisa diperdebatkan ditandai `meragukan`.

- `E5_KATA_PEMICU_PER_BERITA.csv`: 10 kata pemicu per berita × model × kondisi × metode (17.891 baris; berita yang sangat pendek punya kurang dari 10 kata), dengan bobot, arah, kategori, rincian K3, dan tanda kata meragukan.
- `E5_RINGKASAN.csv`: porsi K1/K2/K3 (K3 dirinci menjadi isi, kata fungsi, kata pelaporan, angka), skor *shortcut* dengan CI 95%, uji mentah vs bersih, dan Jaccard LIME vs bobot eksak.
- `E5_KATA_TERSERING.csv`: 50 kata tersering per kondisi (LinearSVM, bobot eksak), dengan kategori, rincian K3, dan tanda `meragukan`.
- `E5_KATA_PEMICU.png`: komposisi kategori dan kata tersering per arah.
- `E5_METADATA.json`: daftar kata setiap kategori, konfigurasi, macro-F1 model yang dijelaskan.

Kategori: **K1** penanda sumber/format (nama portal, label eksplisit seperti "salah", "hoaks", gaya situs cek fakta seperti "narasi", "penjelasan", "referensi", "sumber", sisa navigasi "baca juga"), **K2** gaya dan ajakan ("viral", "sebarkan", singkatan pesan berantai seperti "yg"), **K3** sisanya.

| LinearSVM, bobot eksak | K1 | K2 | K3 (kata isi saja) | Skor *shortcut* |
|---|---|---|---|---|
| mentah | 39,1% | 3,0% | 57,9% (33,1%) | 0,421 [0,402; 0,440] |
| bersih | 3,7% | 4,1% | 92,2% (48,6%) | 0,078 [0,063; 0,095] |

Model yang dijelaskan dilatih ulang dengan konfigurasi B1. LinearSVM (mentah 0,997051, bersih 0,993256) dan ComplementNB bersih (0,974802) sama persis dengan B1. ComplementNB mentah menghasilkan 0,978635, sedikit berbeda dari 0,979047 di `B1_TUNING_RESULTS_V31.csv`; konfigurasi yang sama yang dijalankan langsung dari CSV juga menghasilkan 0,978635. Selisih ini tidak memengaruhi E5.
