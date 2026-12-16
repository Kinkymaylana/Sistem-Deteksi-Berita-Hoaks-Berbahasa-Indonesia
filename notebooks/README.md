# Sistem Deteksi Berita Hoaks Berbahasa Indonesia

**Agen hibrida untuk mendeteksi berita hoaks berbahasa Indonesia, dengan evaluasi *shortcut learning*.**

**Pengantar Sistem Pintar (PSP)**, Dikerjakan oleh **Kelompok 5**.

Sistem ini membaca sebuah berita (judul dan isi), lalu memberi salah satu dari tiga keputusan: **HOAKS**, **VALID**, atau **PERLU VERIFIKASI**. Keputusan disertai peluang hoaks yang terkalibrasi, alasan, hoaks lama yang mirip, dan penjelasan kata-kata yang paling berpengaruh.

Pertanyaan utama penelitian ini bukan hanya seberapa akurat sistemnya. Kami ingin tahu **apakah detektor benar-benar membaca isi berita, atau memanfaatkan jalan pintas (*shortcut*)** seperti penanda sumber, gaya tulisan, dan panjang teks.

![Graphical abstract](dokumentasi/gambar/graphical_abstract.png)

---

## Daftar isi

1. [Ringkasan hasil](#1-ringkasan-hasil)
2. [Pertanyaan penelitian dan jawabannya](#2-pertanyaan-penelitian-dan-jawabannya)
3. [Dataset](#3-dataset)
4. [Arsitektur sistem](#4-arsitektur-sistem)
5. [Struktur repositori](#5-struktur-repositori)
6. [Cara menjalankan](#6-cara-menjalankan)
7. [Protokol evaluasi](#7-protokol-evaluasi)
8. [Hasil lengkap](#8-hasil-lengkap)
9. [Keterbatasan](#9-keterbatasan)
10. [Anggota dan peran](#10-anggota-dan-peran)
11. [Dokumen proyek](#11-dokumen-proyek)

---

## 1. Ringkasan hasil

Semua angka berasal dari file di folder [`results/`](results/). Metrik utama adalah **macro-F1** dengan CI 95% dari bootstrap 1000 kali (seed 42).

| Temuan | Angka | Sumber |
|---|---|---|
| Model yang **hanya menghitung jumlah kata** sudah sangat akurat | macro-F1 **0,950** | [`E4_METRIK_VALIDASI.csv`](results/anggota_a/E4_METRIK_VALIDASI.csv) |
| Saat panjang teks disamakan, kedua model **turun signifikan** | NB −0,018, SVM −0,017 (p < 0,001) | [`E4_RINGKASAN_SELISIH.csv`](results/anggota_a/E4_RINGKASAN_SELISIH.csv) |
| SVM yang diberi potongan pendek berita asli **menuduh hampir separuhnya hoaks** | 1.022 dari 2.087 (macro-F1 0,643) | [`E4_METRIK_VALIDASI.csv`](results/anggota_a/E4_METRIK_VALIDASI.csv) |
| Nilai akhir di data UJI, dibuka **satu kali** | SVM macro-F1 **0,9945** (VALIDASI 0,9933) | [`D4_UJI_RINGKASAN.csv`](results/anggota_d/D4_UJI_RINGKASAN.csv) |
| Setelah pembersihan V3.1, penanda sumber **tidak lagi** memengaruhi SVM secara signifikan | selisih mentah − bersih 0,0013, p = 0,113 | [`D4_UJI_SIGNIFIKANSI.csv`](results/anggota_d/D4_UJI_SIGNIFIKANSI.csv) |
| Ada pergeseran waktu | SVM 0,995 (2021) → **0,983** (2022–2023) | [`D4_UJI_RINGKASAN.csv`](results/anggota_d/D4_UJI_RINGKASAN.csv) |
| Agen hampir tidak pernah menuduh berita asli | **2 dari 2.087** berita asli di UJI; ECE 0,0023; ~20 ms per berita | [`D4_UJI_RINGKASAN.csv`](results/anggota_d/D4_UJI_RINGKASAN.csv) |
| Di dataset lain (600 berita Mendeley), semua model **turun mendekati tebakan acak** | model agen macro-F1 **0,532** (target 0,75), AUC 0,54 | [`E6_RINGKASAN.csv`](results/anggota_d/E6_RINGKASAN.csv) |

**Kesimpulan singkat:** di dalam dataset utama, model sebagian memakai panjang, gaya, dan topik sebagai jalan pintas, tetapi tetap mencapai macro-F1 0,96–0,98 setelah panjang dikontrol. *Shortcut* penanda sumber sebagian besar tertutup oleh pembersihan V3.1 (porsinya di kata pemicu SVM turun dari 39% ke 4%, E5). Namun di dataset lain (E6), semua model turun ke macro-F1 0,44–0,55, mendekati tebakan acak. Artinya skor tinggi di dataset utama **tidak bisa dibaca sebagai kemampuan memeriksa kebenaran isi**: model terutama membedakan gaya tulisan dan topik kedua sumber. Keterbatasan terbesarnya adalah label yang identik dengan sumber berita.

---

## 2. Pertanyaan penelitian dan jawabannya

| No | Pertanyaan | Jawaban | Eksperimen |
|---|---|---|---|
| 1 | Sejauh mana model memakai isi berita dibanding *shortcut*? | Sebagian memakai *shortcut*. Fitur gaya saja 0,956, jumlah kata saja 0,947, judul saja (SVM) 0,998. Setelah panjang dikontrol, model tetap 0,96–0,98 | E3, E4, judul saja |
| 2 | Bagaimana penghapusan indikator *shortcut* memengaruhi performa? | Di UJI, NB turun signifikan (0,008), SVM tidak (0,001; p = 0,113) | E1 (VALIDASI dan UJI) |
| 3 | Bagaimana generalisasi temporal dibanding split acak? | Lintas waktu: SVM turun dari 0,995 (2021) ke 0,983 (2022–2023), terutama karena menuduh 62 berita Kompas yang lebih baru. Lintas dataset: model agen turun ke 0,532 pada 600 berita Mendeley | E2 + UJI temporal, E6 |
| 4 | Fitur linguistik apa yang paling memengaruhi prediksi? | Pada teks mentah, 39% bobot kata pemicu SVM berasal dari penanda sumber ("salah", "cnn", "baca juga"). Pada teks bersih tinggal 4% (penanda + gaya 8%), tetapi hampir separuh bobot dipegang kata fungsi dan kata pelaporan ("yang", "itu", "dalam", "kata") yang mencerminkan gaya penulisan media. Sisa jejak situs cek fakta: "sumber", "narasi", "penjelasan" | E5 (VALIDASI, 300 berita), E4 |

---

## 3. Dataset

### 3.1 Sumber

Dataset dasar: **[Indonesian Fact and Hoax Political News](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news/data)** (Kaggle), gabungan empat sumber.

| Sumber | Label | Jumlah (V3.1) | Tahun |
|---|---|---|---|
| CNN Indonesia | VALID | 9.625 | 2021–2023 |
| Tempo | VALID | 6.586 | 2022–2023 |
| Kompas | VALID | 4.656 | 2017–2023 |
| TurnBackHoax (Mafindo) | HOAKS | 8.322 | 2015–2023 |
| **Total** | | **29.189** | 20.867 VALID (71,5%), 8.322 HOAKS (28,5%) |

### 3.2 Versi V3.1 (korpus operasional)

Teks asli memuat penanda yang membocorkan label, misalnya "Baca juga:", "KOMPAS.com –", "Jakarta, CNN Indonesia --", kredit foto, dan tag "[SALAH]" di judul TurnBackHoax. Sebelum dibersihkan, **10.855 berita VALID (52%)** memuat penanda navigasi. Versi **V3.1** (Anggota A) membuang penanda-penanda itu, dan hasilnya disimpan di kolom `text_clean_v31`.

| Berkas | Ukuran | SHA-256 |
|---|---|---|
| `DATASET_V3_1_KANDIDAT_OPERASIONAL.csv` | 175.489.858 byte | `a790c0a6175455f385529f98a48dbd5ee8d939805494168ad698bd56343bb295` |

File dataset tidak disimpan di repo karena ukurannya. Unduh dari [Google Drive](https://drive.google.com/file/d/1ieiaAy7ZquHqGEZdzInb_yc1Ix9mmh4f/view?usp=drive_link), lalu cek SHA-256-nya:

```bash
# Linux / macOS
sha256sum DATASET_V3_1_KANDIDAT_OPERASIONAL.csv
# Windows
certutil -hashfile DATASET_V3_1_KANDIDAT_OPERASIONAL.csv SHA256
```

Kolom utama: `raw_id`, `source`, `label` (0 = VALID, 1 = HOAKS), `year`, `title`, `url`, `text_raw`, `text_clean_v31`, `word_count_v31`, `random_split`, `temporal_main`, `temporal_split`.

### 3.3 Pembagian data

| Skema | LATIH | VALIDASI | UJI | Fungsi |
|---|---|---|---|---|
| `random_split` (acak berstrata 80/10/10) | 23.351 | 2.919 | 2.919 | Evaluasi utama |
| `temporal_main` (Kompas + TurnBackHoax) | 6.944 (2015–2020) | 2.288 (2021) | 3.746 (2022–2023) | Ketahanan terhadap berita yang lebih baru |

Semua penyetelan dilakukan di VALIDASI. **Data UJI dikunci** dan hanya dibuka satu kali di akhir (lihat [bagian 7](#7-protokol-evaluasi)).

---

## 4. Arsitektur sistem

Sistem dibangun sebagai **agen tunggal dengan arsitektur hibrida empat lapisan**: lapisan reaktif yang cepat ditambah lapisan deliberatif yang mempertimbangkan biaya keputusan.

![Arsitektur agen hibrida empat lapisan](dokumentasi/gambar/arsitektur_agen.png)

*Sumber gambar: [`dokumentasi/gambar/arsitektur_agen.dot`](dokumentasi/gambar/arsitektur_agen.dot) (Graphviz). Ubah file `.dot`, lalu buat ulang gambarnya dengan `dot -Tpng -Gdpi=170 arsitektur_agen.dot -o arsitektur_agen.png`.*

**Ambang keputusan** diturunkan dari biaya kesalahan, bukan dipilih manual: hoaks lolos C_FN = 5, berita asli dituduh hoaks C_FP = 2, diserahkan ke manusia C_R = 1. Dengan aturan Chow, τ_rendah = C_R/C_FN = 0,20 dan τ_tinggi = 1 − C_R/C_FP = 0,50.

| Komponen | Konfigurasi |
|---|---|
| Representasi | TF-IDF, n-gram (1, 2), `min_df` 2, `sublinear_tf`, maks. 200.000 fitur |
| Model agen | LinearSVC, C = 1,0, `class_weight="balanced"`, dikalibrasi Platt (sigmoid) |
| Pembanding | ComplementNB α = 0,1 (hasil tuning); IndoBERT `indobenchmark/indobert-base-p1` (head-tail 256 token, 3 seed) |
| Aturan bahasa | Porsi kata yang termasuk 500 kata tersering di LATIH; ambang τ_bahasa = persentil ke-1 LATIH (0,100); teks < 8 kata ditahan |
| Pencarian hoaks serupa | Kemiripan kosinus TF-IDF terhadap hoaks LATIH, τ_mirip = 0,90 |
| Penjelasan | Kontribusi bobot SVM per kata + LIME |

---

## 5. Struktur repositori

```
.
├── README.md                      ← dokumen ini
├── dokumentasi/                   ← laporan evaluasi (Tahap 4, revisi akhir) dan ringkasan anggota
├── notebooks/                     ← notebook Google Colab per anggota
│   ├── anggota_a/                 ← EDA, pembersihan V3.1 (A2), kesetaraan preprocessing (A3), E3, E4
│   ├── anggota_b/                 ← statistik token, fine-tuning IndoBERT (B4, B5), E5 kata pemicu
│   │   └── scripts/               ← B1 tuning, B2 eksperimen E1/E2/E4/judul saja, B3 kalibrasi
│   └── anggota_d/                 ← D1 verifikasi, D3 evaluasi agen, D4 UJI final
├── scripts/                       ← skrip Python yang dipanggil notebook
│   ├── anggota_a/                 ← a5_e4_kontrol_panjang.py
│   ├── anggota_b/                 ← e5_kata_pemicu.py (dijalankan Anggota D)
│   └── anggota_d/                 ← d1 verifikasi, d2 kunci UJI, d3 evaluasi agen, d4 UJI final, d5 apple-to-apple, d6 lintas dataset (E6)
├── prototipe/anggota_c/           ← prototipe agen dan aplikasi
│   ├── app/app.py                 ← aplikasi Streamlit
│   ├── src/                       ← agent, reactive, preprocess, explain, batch, evaluate, uji_lock
│   ├── models/                    ← SVM terkalibrasi, indeks hoaks serupa, aturan bahasa, model card
│   ├── scripts/                   ← membangun aturan bahasa/indeks, uji fungsional, latensi, paritas
│   ├── tests/                     ← tes otomatis (pytest)
│   └── results/                   ← uji fungsional, latensi, paritas preprocessing
└── results/                       ← semua hasil eksperimen
    ├── anggota_a/                 ← E3 (fitur gaya), E4 (kontrol panjang), audit V3.1
    ├── anggota_b/                 ← tuning, E1, E2, judul saja, kalibrasi, IndoBERT, E5 kata pemicu
    └── anggota_d/                 ← verifikasi D1, evaluasi agen D3, pembekuan dan UJI final D4, apple-to-apple D5
```

Setiap folder punya `README.md` sendiri yang menjelaskan isi dan cara menjalankannya.

---

## 6. Cara menjalankan

### 6.1 Persiapan

- **Python 3.11** (model disimpan dengan Python 3.11.9).
- **scikit-learn 1.6.1**, wajib versi ini. File `.joblib` tidak dijamin terbaca di versi lain.

**Windows:**
```bat
git clone https://github.com/Kinkymaylana/Sistem-Deteksi-Berita-Hoaks-Berbahasa-Indonesia.git
cd Sistem-Deteksi-Berita-Hoaks-Berbahasa-Indonesia\prototipe\anggota_c
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/Kinkymaylana/Sistem-Deteksi-Berita-Hoaks-Berbahasa-Indonesia.git
cd Sistem-Deteksi-Berita-Hoaks-Berbahasa-Indonesia/prototipe/anggota_c
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 6.2 Menjalankan aplikasi

Aplikasi **tidak membutuhkan dataset**, karena model dan indeks sudah ada di `prototipe/anggota_c/models/`.

```bash
streamlit run app/app.py
```

Aplikasi terbuka di `http://localhost:8501`, dengan dua tab:
- **Periksa Satu Berita:** isi judul dan isi berita, lalu klik **Analisis Berita**.
- **Analisis Banyak Berita (CSV):** unggah CSV berisi kolom judul dan isi. Hasilnya diurutkan dari peluang hoaks tertinggi.

### 6.3 Menjalankan tes

```bash
python -m pytest tests -q
```

Hasil yang diharapkan: **123 passed**. Tes memakai data sintetis, kecuali tes aplikasi dengan Streamlit asli yang memakai model di `models/`.

### 6.4 Mereproduksi eksperimen

Eksperimen dijalankan di **Google Colab** dengan dataset V3.1 dari Drive. Buka notebook di Colab, isi `DATASET_PATH`, lalu pilih *Runtime → Run all*.

| Eksperimen | Notebook / skrip | Hasil |
|---|---|---|
| Pembersihan V3.1, kesetaraan preprocessing | `notebooks/anggota_a/A2_…`, `A3_…` | `results/anggota_a/` |
| E3 fitur gaya | `notebooks/anggota_a/A4_E3_Fitur_Gaya.ipynb` | `results/anggota_a/E3_*` |
| E4 kontrol panjang | `notebooks/anggota_a/A5_E4_Kontrol_Panjang.ipynb` | `results/anggota_a/E4_*` |
| Tuning, E1, E2, judul saja, kalibrasi | `notebooks/anggota_b/scripts/B1_tune.py`, `B2_run_experiments.py`, `B3_calibrate.py` | `results/anggota_b/B1_*`, `B2_*`, `B3_*` |
| IndoBERT | `notebooks/anggota_b/B5_INDOBERT_FINETUNE_COLAB.ipynb` (GPU) | `results/anggota_b/B5_*`, `experiments_indobert_*` |
| E5 kata pemicu (XAI) | `notebooks/anggota_b/E5_Kata_Pemicu.ipynb` (memanggil `scripts/anggota_b/e5_kata_pemicu.py`) | `results/anggota_b/E5_*` |
| Verifikasi modul evaluasi | `notebooks/anggota_d/D1_Verifikasi_Evaluate.ipynb` | `results/anggota_d/D1_*` |
| Evaluasi agen di VALIDASI | `notebooks/anggota_d/D3_Evaluasi_Agen.ipynb` | `results/anggota_d/D3_*` |
| Pembekuan dan UJI final | `notebooks/anggota_d/D4_UJI_Final.ipynb` | `results/anggota_d/D4_*`, `uji_log.csv` |
| Apple-to-apple dengan penelitian sebelumnya | `notebooks/anggota_d/D5_Apple_to_Apple.ipynb` (memanggil `scripts/anggota_d/d5_apple_to_apple.py`) | `results/anggota_d/D5_*` |
| E6 lintas dataset eksternal | `notebooks/anggota_d/D6_E6_Lintas_Dataset.ipynb` (memanggil `scripts/anggota_d/d6_e6_lintas_dataset.py`; butuh CSV Mendeley) | `results/anggota_d/E6_*` |

Skrip B dijalankan dari root repo dengan `PYTHONPATH` diarahkan ke prototipe. Nilai bawaan `--data` dan `--text-col` masih V3, jadi selalu isi keduanya. Gunakan `--nb-alpha 0.1` untuk ComplementNB hasil tuning:

```bash
PYTHONPATH=prototipe/anggota_c python notebooks/anggota_b/scripts/B2_run_experiments.py \
  --data <CSV V3.1> --text-col text_clean_v31 --data-version V3.1_A2_PROVISIONAL --nb-alpha 0.1
```

Jalur keluaran lengkap ada di [`notebooks/anggota_b/README.md`](notebooks/anggota_b/README.md).

**UJI sudah dibuka dan tidak boleh dijalankan ulang.** Untuk melihat status kuncinya:
```bash
python scripts/anggota_d/d2_status_uji.py
```

---

## 7. Protokol evaluasi

![Alur metodologi eksperimen](dokumentasi/gambar/metodologi_eksperimen.png)

Semua penyetelan dan eksperimen dilakukan di LATIH dan VALIDASI. Konfigurasi dibekukan lebih dulu, baru kemudian UJI dibuka satu kali.

| Aturan | Penerapan |
|---|---|
| Satu alat ukur untuk semua anggota | [`prototipe/anggota_c/src/evaluate.py`](prototipe/anggota_c/src/evaluate.py). Seluruh angka B dihitung ulang dengan modul ini: **500 dari 501 angka sama persis** ([`D1_RINGKASAN.json`](results/anggota_d/D1_RINGKASAN.json)) |
| Metrik | Macro-F1 + CI 95% (bootstrap 1000×, seed 42), P/R/F1 per kelas, ECE (10 bin), Brier, Precision@50/100, *coverage*, kerugian harapan (C_FN 3/5/10) |
| Uji signifikansi | Bootstrap berpasangan 1000×, satu arah |
| Penyetelan | Hanya di VALIDASI |
| Kunci UJI | [`prototipe/anggota_c/src/uji_lock.py`](prototipe/anggota_c/src/uji_lock.py): UJI hanya terbuka dengan `--final`, setelah 5 keputusan kelompok (K1–K5) dibekukan, dengan SHA-256 data dan 13 file kode/model yang cocok |
| Pembekuan | 23 November 2026, 18.48 WIB, disetujui Anggota A–D ([`PEMBEKUAN_UJI.json`](results/anggota_d/PEMBEKUAN_UJI.json)) |
| Akses UJI | 7 run, masing-masing dibuka **tepat sekali**, tanpa ada yang ditolak, gagal, atau diulang ([`uji_log.csv`](results/anggota_d/uji_log.csv)) |

---

## 8. Hasil lengkap

### 8.1 VALIDASI (2.919 berita)

**Tuning dan E1 (teks mentah vs bersih).** Sumber: [`B1_TUNING_RESULTS_V31.csv`](results/anggota_b/B1_TUNING_RESULTS_V31.csv), [`B2_E1_SHORTCUT_ANALYSIS.csv`](results/anggota_b/B2_E1_SHORTCUT_ANALYSIS.csv)

| Model | Pengaturan | Teks mentah | Teks bersih (V3.1) |
|---|---|---|---|
| ComplementNB | α = 1,0 (bawaan) | 0,9450 | 0,9290 |
| ComplementNB | **α = 0,1 (dipakai)** | 0,9790 | **0,9748** |
| LinearSVM | **C = 1,0 (dipakai)** | 0,9971 | **0,9933** |
| LinearSVM | C = 10 | 0,9975 | 0,9941 |

**E2, judul saja, E3, E4.** Sumber: [`B2_EXPERIMENTS_BASELINE.csv`](results/anggota_b/B2_EXPERIMENTS_BASELINE.csv), [`E3_ABLATION_METRIK_VALIDASI.csv`](results/anggota_a/E3_ABLATION_METRIK_VALIDASI.csv), [`E4_METRIK_VALIDASI.csv`](results/anggota_a/E4_METRIK_VALIDASI.csv)

| Eksperimen | Kondisi | Macro-F1 |
|---|---|---|
| E2 temporal (`temporal_main`, VALIDASI 2021) | LinearSVM | 0,9952 |
| Judul saja | LinearSVM / ComplementNB (α = 1,0) | 0,9979 / 0,9561 |
| E3 fitur gaya (Logistic Regression) | 5 fitur gaya / jumlah kata saja / gaya tanpa jumlah kata | 0,956 / 0,947 / 0,861 |
| E4 cek desain (jumlah kata saja) | normal → panjang disamakan | 0,950 → **0,482** |
| E4 ComplementNB (α = 0,1) | normal / disamakan / silang | 0,975 / 0,957 / 0,948 |
| E4 LinearSVM (C = 1) | normal / disamakan / silang | 0,993 / 0,977 / **0,643** |

**Kalibrasi dan IndoBERT.** Sumber: [`B3_MODEL_CARD_BASELINE.json`](results/anggota_b/B3_MODEL_CARD_BASELINE.json), [`B5_INDOBERT_RANDOM_METADATA.json`](results/anggota_b/B5_INDOBERT_RANDOM_METADATA.json), [`D3_METADATA.json`](results/anggota_d/D3_METADATA.json)

| Model | Macro-F1 | ECE |
|---|---|---|
| LinearSVM tanpa kalibrasi | 0,9933 | 0,215 |
| LinearSVM + Platt | 0,9928 | 0,0039 (cross-fit 0,0042) |
| IndoBERT (3 seed) | 0,9987 ± 0,0004 | 0,155 (kalibrasi gagal) |

**Evaluasi agen (C_FN = 5).** Sumber: [`D3_RINGKASAN_SISTEM.csv`](results/anggota_d/D3_RINGKASAN_SISTEM.csv)

| Sistem | Salah tuduh | Hoaks lolos | Ditolak | Kerugian harapan |
|---|---|---|---|---|
| Model, ambang 0,5 | 6 | 11 | 0 | 0,0230 |
| Model, ambang biaya 2/7 | 9 | 7 | 0 | 0,0182 |
| Model + penolakan | 6 | 5 | 10 | **0,0161** |
| Agen utuh | 6 | 5 | 35 | 0,0247 |

**E5 kata pemicu (300 berita VALIDASI, 10 kata teratas per berita).** Sumber: [`E5_RINGKASAN.csv`](results/anggota_b/E5_RINGKASAN.csv)

| Model, metode | Teks | K1 penanda sumber | K2 gaya | K3 kata lain (kata isi saja) | Skor *shortcut* K1+K2 [CI 95%] |
|---|---|---|---|---|---|
| LinearSVM, bobot eksak | mentah | 39,1% | 3,0% | 57,9% (33,1%) | 0,421 [0,402; 0,441] |
| LinearSVM, bobot eksak | bersih | 3,7% | 4,1% | 92,2% (48,6%) | 0,078 [0,063; 0,095] |
| LinearSVM, LIME | mentah | 5,0% | 1,8% | 93,2% (75,3%) | 0,068 [0,056; 0,080] |
| LinearSVM, LIME | bersih | 1,0% | 2,6% | 96,4% (58,8%) | 0,036 [0,026; 0,048] |
| ComplementNB, bobot eksak | mentah | 9,9% | 3,1% | 87,0% (84,7%) | 0,130 [0,114; 0,148] |
| ComplementNB, bobot eksak | bersih | 2,1% | 3,2% | 94,7% (92,1%) | 0,053 [0,041; 0,067] |

Pembersihan menurunkan skor *shortcut* di semua baris (paired bootstrap, p < 0,001). Target H8 (K3 > 60% pada teks bersih) tercapai. Namun K3 juga memuat kata fungsi seperti "yang", "itu", "dalam"; jika hanya kata isi yang dihitung, LinearSVM bersih tinggal 48,6%. LIME dan bobot eksak hanya berbagi sekitar sepertiga kata (Jaccard 0,21 mentah, 0,31 bersih).

![E5 kata pemicu](results/anggota_b/E5_KATA_PEMICU.png)

### 8.2 UJI (dibuka satu kali, 23 November 2026)

Sumber: [`D4_UJI_RINGKASAN.csv`](results/anggota_d/D4_UJI_RINGKASAN.csv), [`D4_UJI_SIGNIFIKANSI.csv`](results/anggota_d/D4_UJI_SIGNIFIKANSI.csv), [`D4_UJI_AGEN_SISTEM.csv`](results/anggota_d/D4_UJI_AGEN_SISTEM.csv)

| Run | n UJI | Macro-F1 | CI 95% | Salah tuduh | Hoaks lolos |
|---|---|---|---|---|---|
| ComplementNB, mentah | 2.919 | 0,9828 | [0,9780; 0,9881] | 21 | 20 |
| ComplementNB, bersih | 2.919 | 0,9747 | [0,9688; 0,9810] | 27 | 33 |
| LinearSVM, mentah | 2.919 | 0,9958 | [0,9928; 0,9979] | 0 | 10 |
| **LinearSVM, bersih** | 2.919 | **0,9945** | [0,9912; 0,9971] | 1 | 12 |
| ComplementNB, temporal 2022–2023 | 3.746 | 0,9793 | [0,9747; 0,9841] | 15 | 62 |
| LinearSVM, temporal 2022–2023 | 3.746 | 0,9830 | [0,9786; 0,9873] | 62 | 1 |
| Model di dalam agen (Platt) | 2.919 | 0,9941 | [0,9908; 0,9967] | 2 | 12 |

| E1 di UJI (mentah − bersih) | Selisih | CI 95% | p |
|---|---|---|---|
| ComplementNB | 0,0080 | [0,0047; 0,0117] | < 0,001 |
| LinearSVM | 0,0013 | [−0,0004; 0,0030] | 0,113 |

| Agen di UJI (C_FN = 5) | Salah tuduh | Hoaks lolos | Ditolak | Kerugian harapan |
|---|---|---|---|---|
| Model, ambang biaya | 8 | 8 | 0 | 0,0192 |
| Model + penolakan | 2 | 7 | 15 | **0,0185** |
| Agen utuh | 2 | 7 | 47 | 0,0295 |

Agen utuh di UJI: *coverage* 0,984, ECE 0,0023, latensi p50 20 ms / p95 29 ms (Colab CPU). Penyaring bahasa menahan 32 berita, dan semuanya hoaks yang sebenarnya sudah ditebak benar oleh model. Biaya ini sudah diterima kelompok dan dilaporkan sebagai keterbatasan.

**Catatan:** ECE LinearSVM *baseline* (sekitar 0,21–0,26) memakai sigmoid dari skor SVM yang tidak dikalibrasi, sehingga tidak bermakna sebagai ukuran kalibrasi.

### 8.3 Dataset eksternal (E6, 600 berita Mendeley)

Sumber: [`E6_RINGKASAN.csv`](results/anggota_d/E6_RINGKASAN.csv), [`E6_MENTAH_VS_BERSIH.csv`](results/anggota_d/E6_MENTAH_VS_BERSIH.csv), [`E6_AGEN.csv`](results/anggota_d/E6_AGEN.csv). Model diuji tanpa latih ulang pada 599 berita (228 hoaks; 1 berita yang juga ada di LATIH dikeluarkan).

| Model | Teks | VALIDASI | Eksternal [CI 95%] | AUC | Prediksi HOAKS |
|---|---|---|---|---|---|
| ComplementNB | mentah / bersih | 0,979 / 0,975 | 0,440 [0,401; 0,477] / 0,441 [0,402; 0,480] | 0,53 / 0,54 | 71% / 71% |
| LinearSVM | mentah / bersih | 0,997 / 0,993 | 0,526 [0,487; 0,564] / 0,553 [0,515; 0,594] | 0,53 / 0,54 | 54% / 49% |
| LinearSVM terkalibrasi (model agen), ambang 0,5 | bersih | 0,993 | **0,532** [0,493; 0,573] | 0,54 | 55% |

Porsi hoaks sebenarnya 38%. H9 (macro-F1 ≥ 0,75) **tidak terpenuhi**. LinearSVM bersih sedikit lebih baik daripada mentah (selisih 0,028, CI [0,010; 0,048]), sesuai dugaan bahwa penanda sumber tidak membantu di luar dataset utama. Agen utuh menolak 16,5% berita (UJI: 1,6%), tetapi tetap salah menuduh 191 berita asli; kerugian harapannya 1,37 per berita (UJI: 0,030). ECE model agen 0,365 (UJI: 0,0023).

Penyebab galat ([`E6_KATA_PENYEBAB_GALAT.csv`](results/anggota_d/E6_KATA_PENYEBAB_GALAT.csv)): berita asli dituduh hoaks karena kata "hoax", "beredar", "foto", "anda" dan topik kesehatan ("kanker", "darah", "stroke"), yang di data latih khas TurnBackHoax. Hoaks lolos karena kata fungsi "itu", "yang", "dalam", "dan", pola yang sama dengan temuan E5: model menganggap gaya tulisan berita sebagai tanda VALID.

![E6 lintas dataset](results/anggota_d/E6_LINTAS_DATASET.png)

### 8.4 Prototipe

| Pengujian | Hasil | Sumber |
|---|---|---|
| Uji fungsional 10 skenario (berita valid, hoaks, teks pendek, bahasa Inggris, hoaks beredar ulang, input kosong, judul saja, teks sangat panjang, CSV 20 berita, tombol Jelaskan) | 10/10 lulus | [`uji_fungsional.csv`](prototipe/anggota_c/results/uji_fungsional.csv) |
| Latensi total per berita (laptop, Windows) | p50 15 ms, p95 22 ms | [`latency.csv`](prototipe/anggota_c/results/latency.csv) |
| Kesetaraan preprocessing aplikasi vs dataset | 99,7% teks identik, 0 keputusan berbeda | [`D3_METADATA.json`](results/anggota_d/D3_METADATA.json) |

---

## 9. Keterbatasan

1. **Label identik dengan sumber.** Semua hoaks berasal dari TurnBackHoax, dan semua berita asli dari tiga media. Model bisa belajar gaya sumber, bukan kebenaran isi.
2. **Hoaks berupa ringkasan klaim dari situs cek fakta**, bukan hoaks yang beredar langsung di media sosial. Kinerja pada hoaks "liar" belum diuji.
3. **Model tidak tergeneralisasi ke dataset lain.** Pada 600 berita Mendeley (E6), macro-F1 turun ke 0,44–0,55. Kedua kelas di dataset itu ditulis sebagai berita dan membahas topik yang sama, sehingga petunjuk gaya dan topik yang dipelajari model tidak berlaku. Agen ini hanya layak dipakai untuk teks yang mirip data latihnya.
4. **E5 dijalankan di VALIDASI, bukan UJI** seperti rencana, karena UJI sudah dikunci. Kategori kata ditetapkan dengan daftar kata oleh peneliti. Pemeriksaan manual 50 kata tersering oleh dua anggota, yang ada di protokol, tidak dilakukan atas keputusan kelompok. Huruf kapital dan tanda baca berulang tidak terukur karena hilang saat tokenisasi.
5. **Kalibrasi IndoBERT gagal** (ECE 0,155), sehingga agen memakai LinearSVM.
6. **Aturan bahasa** menahan sekitar 1% teks berbahasa Indonesia, termasuk hoaks yang sebenarnya sudah ditebak benar.
7. **Kunci UJI bersifat prosedural.** Setiap akses lewat kode tercatat, tetapi file CSV tetap bisa dibuka manual.

---

## 10. Anggota dan peran

| Peran | Nama | NIM | Tanggung jawab utama |
|---|---|---|---|
| Perwakilan, **C — Prototipe** | Kinky Maylana Prakoso | 2646000122 | Agen 4 lapisan, aturan bahasa, indeks hoaks serupa, penjelasan, uji fungsional, latensi |
| **A — Data** | Bintang Ula Nur Maghfiroh | 2646000104 | EDA, pembersihan V3.1, audit kesetaraan preprocessing, E3 fitur gaya, aplikasi Streamlit versi akhir |
| **B — Model** | Fayza Avieninda | 2646000120 | Tuning, E1/E2/judul saja, kalibrasi Platt, statistik token, fine-tuning IndoBERT, draf laporan evaluasi |
| **D — Evaluasi** | Lovely Ito Panjaitan | 2646000118 | E4 kontrol panjang, modul evaluasi bersama dan verifikasi, kunci UJI, evaluasi agen, UJI final |

---

## 11. Dokumen proyek

| Dokumen | Lokasi |
|---|---|
| Folder proyek (proposal, desain teknis, laporan per tahap, slide) | [Google Drive Kelompok 5](https://drive.google.com/drive/folders/1hgdbvI4sKahXzLR-TY0mFeUbIYye2bG6?usp=sharing) |
| Laporan evaluasi dan pengujian (Tahap 4, revisi 17 Des 2026: hasil UJI, D5, E5, E6) | [`dokumentasi/4. Laporan Evaluasi dan Pengujian Sistem.docx`](dokumentasi/) |
| Detail notebook dan hasil per anggota | [`notebooks/anggota_a/`](notebooks/anggota_a/README.md), [`notebooks/anggota_b/`](notebooks/anggota_b/README.md), [`results/anggota_a/`](results/anggota_a/README.md), [`results/anggota_b/`](results/anggota_b/README.md) |
| Detail evaluasi Anggota D (D1–D6) | [`scripts/anggota_d/README.md`](scripts/anggota_d/README.md) |
| Detail prototipe | [`prototipe/anggota_c/README.md`](prototipe/anggota_c/README.md) |

### Sitasi dataset

- Dataset dasar: *Indonesian Fact and Hoax Political News*, Kaggle (linkgish). https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news
- Dataset eksternal E6: F. Rahutomo, I. Yanuar, dan R. A. Asmara, *Indonesian Hoax News Detection Dataset*, Mendeley Data, 2018, doi: 10.17632/p3hfgr5j3m.1.
