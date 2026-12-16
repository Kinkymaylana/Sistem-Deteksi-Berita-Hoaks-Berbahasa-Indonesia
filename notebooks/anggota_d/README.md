# Notebook Anggota D

| Notebook | Isi | Hasil |
|---|---|---|
| `D1_Verifikasi_Evaluate.ipynb` | Menjalankan ulang B2 dan B3 dengan `src/evaluate.py`, lalu membandingkan angkanya dengan `results/anggota_b/` | `HASIL_D1_VERIFIKASI.zip`: simpan `D1_RINGKASAN.json` dan `D1_VERIFIKASI_EVALUATE.csv` ke `results/anggota_d/` |
| `D3_Evaluasi_Agen.ipynb` | Menjalankan agen utuh milik C pada VALIDASI dan membandingkannya dengan model saja (C_FN 3/5/10) | `HASIL_D3_EVALUASI_AGEN.zip`: salin semua file `D3_*` ke `results/anggota_d/` |
| `D4_UJI_Final.ipynb` | Tahap 1 membekukan konfigurasi. Tahap 2 menjalankan 7 run UJI satu kali lewat kunci D2 | `PEMBEKUAN_UJI.json` (commit sebelum tahap 2) dan `HASIL_D4_UJI.zip` (salin ke `results/anggota_d/`) |
| `D5_Apple_to_Apple.ipynb` | Menjalankan model kelompok dengan pengaturan data tiga makalah pembanding (teks mentah dan bersih), hanya LATIH dan VALIDASI | `HASIL_D5_APPLE_TO_APPLE.zip`: salin ketiga file `D5_*` ke `results/anggota_d/` |
| `D6_E6_Lintas_Dataset.ipynb` | E6: menguji model E1 dan model beku agen pada dataset eksternal Mendeley (600 berita) tanpa latih ulang | `HASIL_E6_LINTAS_DATASET.zip`: salin ketujuh file `E6_*` ke `results/anggota_d/` |

Cara menjalankan:
1. Buka notebook di Colab.
2. Isi `REPO_URL`, atau kosongkan lalu unggah zip repo.
3. Sesuaikan `DATASET_PATH` dengan letak file V3.1 di Drive.
4. Pilih Runtime → Run all.

D1, D3, D5, dan D6 hanya memakai LATIH dan VALIDASI (D6 juga membaca dataset eksternal, yang diisi di `EKSTERNAL_PATH`). D4 adalah satu-satunya notebook yang membuka UJI, dan sudah dijalankan pada 23 Nov 2026. Penjelasan modul ada di `scripts/anggota_d/README.md`.
