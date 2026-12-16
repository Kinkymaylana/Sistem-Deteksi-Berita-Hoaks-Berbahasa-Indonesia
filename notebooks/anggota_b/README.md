# Notebook & Skrip Anggota B

Folder ini berisi skrip dan notebook pengerjaan **Anggota B** untuk proyek Sistem Deteksi Berita Hoaks Berbahasa Indonesia: pemodelan baseline, eksperimen anti-shortcut, kalibrasi probabilitas, dan fine-tuning IndoBERT.

Semua pekerjaan di folder ini memakai korpus **V3.1**:
- file `DATASET_V3_1_KANDIDAT_OPERASIONAL.csv`, kolom `text_clean_v31`;
- SHA-256 `a790c0a6…bb295`;
- versi data tercatat `V3.1_A2_PROVISIONAL` di `results/anggota_b/B2_BASELINE_METADATA.json`, `B3_MODEL_CARD_BASELINE.json`, dan `B5_INDOBERT_RANDOM_METADATA.json`.

Evaluasi hanya memakai partisi `VALIDASI`. Partisi `UJI` dibuka satu kali oleh Anggota D pada 23 November 2026 (`notebooks/anggota_d/D4_UJI_Final.ipynb`).

## Cakupan pekerjaan

| Tugas | File | Isi | Hasil utama (VALIDASI) |
|---|---|---|---|
| **B1** | `scripts/B1_tune.py` | Tuning `ComplementNB` (α ∈ {0,1; 0,5; 1,0}) dan `LinearSVM` (C ∈ {0,1; 1; 10}), teks bersih dan mentah | Dipilih **NB α = 0,1** (macro-F1 0,9748) dan **SVM C = 1,0** (0,9933) |
| **B2** | `scripts/B2_run_experiments.py` | E1 mentah vs bersih, E2 temporal 2021 (`temporal_main` dan `temporal_split`), judul saja, E4 kontrol panjang versi B | SVM: E1 0,9971 vs 0,9933; E2 0,9952 / 0,9877; judul saja 0,9979 |
| **B3** | `scripts/B3_calibrate.py` | Kalibrasi Platt (`LinearSVM_calibrated`), aturan penolakan Chow, model card | ECE 0,2147 → 0,0039; macro-F1 0,9928 |
| **B4** | `B4_TOKEN_INDOBERT.ipynb` | Statistik panjang token IndoBERT (`indobenchmark/indobert-base-p1`, batas 256 token) | 93,89% berita valid dan 7,89% hoaks lebih dari 256 token → pemotongan `head_tail` |
| **B5** | `B5_INDOBERT_FINETUNE_COLAB.ipynb` | Fine-tuning 3 seed (42, 123, 2026), LLRD 0,9, lr 2e-5, label smoothing 0,1, masking token 10%, Temperature Scaling | macro-F1 **0,9987 ± 0,0004**; ECE setelah kalibrasi **0,155** (T ≈ 1,416) |
| **E5** (dijalankan D) | `E5_Kata_Pemicu.ipynb` → `scripts/anggota_b/e5_kata_pemicu.py` | Kata pemicu 300 berita VALIDASI: bobot eksak NB/SVM dan LIME, kategori K1/K2/K3, mentah vs bersih | Skor *shortcut* SVM 0,421 → 0,078; porsi K3 bersih 92% (kata isi 49%) |

## Catatan penting

1. **E4 resmi adalah hasil A5**, yaitu `notebooks/anggota_a/A5_E4_Kontrol_Panjang.ipynb` dan `results/anggota_a/E4_*` (keputusan kelompok K4). `B2_E4_LENGTH_CONTROL_ANALYSIS.csv` adalah versi awal B dan tidak dipakai di laporan.
2. **Nilai α ComplementNB di B2.** File B2 di `results/anggota_b/` dijalankan dengan NB α = 1,0, yaitu nilai bawaan sebelum tuning. Angka E1 untuk NB α = 0,1 ada di `results/anggota_b/B1_TUNING_RESULTS_V31.csv` (mentah 0,9790; bersih 0,9748). Untuk menjalankan B2 dengan α = 0,1:
   ```bash
   PYTHONPATH=prototipe/anggota_c python notebooks/anggota_b/scripts/B2_run_experiments.py \
     --data <CSV V3.1> --text-col text_clean_v31 --data-version V3.1_A2_PROVISIONAL --nb-alpha 0.1 \
     --experiments-log results/anggota_b/B2_EXPERIMENTS_BASELINE_NB_ALPHA01.csv \
     --e1-out results/anggota_b/B2_E1_SHORTCUT_ANALYSIS_NB_ALPHA01.csv \
     --e2-out results/anggota_b/B2_E2_TEMPORAL_ANALYSIS_NB_ALPHA01.csv \
     --title-out results/anggota_b/B2_TITLE_ONLY_ANALYSIS_NB_ALPHA01.csv \
     --e4-out results/anggota_b/B2_E4_LENGTH_CONTROL_ANALYSIS_NB_ALPHA01.csv
   ```
   Nilai bawaan `--nb-alpha` adalah 1,0, sehingga file B2 yang ada tetap bisa direproduksi. Akhiran `_NB_ALPHA01` mencegah file α = 1,0 tertimpa. Hasil LinearSVM akan sama dengan file lama, karena C dan seed tidak berubah.
3. **Kalibrasi IndoBERT pada konfigurasi final gagal** (ECE sekitar 0,155, rata-rata 3 seed). Run arsip V3 tanpa label smoothing dan masking (`experiments_indobert_random_split.csv`, 10 Nov) punya ECE 0,0015. Dugaan paling kuat: label smoothing 0,1 membuat peluang IndoBERT tidak pernah mendekati 0 atau 1, dan Temperature Scaling dengan satu parameter tidak bisa memperbaikinya. Dugaan ini belum diuji tersendiri. Karena kalibrasinya gagal, agen memakai LinearSVM terkalibrasi Platt (ECE 0,0039).
4. Model yang dipakai agen, `LinearSVM_calibrated_v31.joblib`, disimpan di `results/anggota_b/Biner Model SVM Calibrated/` dan disalin tanpa diubah ke `prototipe/anggota_c/models/`. SHA-256 keduanya sama, `7d8da944…51cbd6`.

## Penyimpanan

Cache tokenisasi (`.pt`), checkpoint IndoBERT, dan dataset disimpan di Google Drive kelompok (`/content/drive/MyDrive/PSP_IndoBERT_Checkpoints_S2/`), tidak di Git.

## Cara menjalankan skrip

Jalankan dari root repo, dengan Python 3.11 dan scikit-learn 1.6.1 (`prototipe/anggota_c/requirements.txt`). Ketiga skrip mengimpor `src/evaluate.py`, jadi `PYTHONPATH` perlu diarahkan ke `prototipe/anggota_c`. Nilai bawaan `--data` dan `--text-col` masih mengarah ke V3 (`text_clean`), jadi **selalu isi kedua argumen itu**:

```bash
PYTHONPATH=prototipe/anggota_c python notebooks/anggota_b/scripts/B1_tune.py --help
PYTHONPATH=prototipe/anggota_c python notebooks/anggota_b/scripts/B2_run_experiments.py --help
PYTHONPATH=prototipe/anggota_c python notebooks/anggota_b/scripts/B3_calibrate.py --help
```

Hapus `--help` setelah semua jalur keluaran (`--output`, `--experiments-log`, `--model-out`, dan seterusnya) diisi, supaya file di `results/anggota_b/` tidak tertimpa tanpa sengaja.

Di Windows (cmd), ganti awalan `PYTHONPATH=...` dengan `set PYTHONPATH=prototipe\anggota_c` di baris tersendiri, dan ganti `\` di akhir baris dengan `^`.
