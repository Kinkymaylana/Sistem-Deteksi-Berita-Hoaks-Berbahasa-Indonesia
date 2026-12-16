"""D5 - Perbandingan apple-to-apple dengan penelitian sebelumnya (Fase 2.2).

Model kelompok (TF-IDF + ComplementNB / LinearSVM, konfigurasi B1) dijalankan
ulang dengan PENGATURAN masing-masing makalah pembanding, supaya angka kelompok
bisa dibandingkan dengan angka mereka pada syarat yang sama. Setiap setup juga
diulang dengan teks bersih V3.1, sehingga terlihat berapa bagian skor yang
berasal dari penanda sumber.

Setup:
  S0 protokol Kelompok 5   : teks bersih V3.1, LATIH penuh -> VALIDASI penuh
                              (harus mengulang angka B1 persis; cek konsistensi)
  S1 Rachmawati & Darmawan : huruf kecil + buang tanda baca/angka, penanda
     (CommIT 2024)            sumber dibiarkan, data tidak diseimbangkan,
                              akurasi + macro-F1
  S2 Tobing dkk.            : tag "[HOAKS]"/"[SALAH]" di judul dibuang, huruf
     (JAIC 9(2) 2025)         kecil + buang tanda baca; undersampling 911 per
                              kelas untuk latih (= 1.822 baris latih mereka);
                              VALIDASI diseimbangkan (832 + 832); akurasi + ROC
                              AUC; diulang 10 seed
  S3 Hati & Sulistiani      : huruf kecil + buang tanda baca, penanda sumber
     (JAIC 9(3) 2025)         dibiarkan; oversampling kelas HOAKS SEBELUM split
                              acak 80/20 (seperti makalah) vs SESUDAH split
                              (prosedur benar); gabungan LATIH + VALIDASI

Riadi dkk. (JUTIF 2025, lintas waktu) tidak diulang di sini: padanannya sudah
ada di E2 (VALIDASI 2021) dan UJI temporal (D4).

UJI TIDAK DIBACA. Data dibaca lewat prototipe/anggota_c/scripts/_common.read_rows,
yang menolak split UJI. Semua metrik memakai src/evaluate.py (modul bersama).

Pemakaian (dari root repo):
    python scripts/anggota_d/d5_apple_to_apple.py \
        --dataset /path/DATASET_V3_1_KANDIDAT_OPERASIONAL.csv --outdir results/anggota_d
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

REPO = Path(__file__).resolve().parents[2]
PROTO = REPO / "prototipe" / "anggota_c"
sys.path.insert(0, str(PROTO))
sys.path.insert(0, str(PROTO / "scripts"))
from _common import read_rows  # noqa: E402  (menolak UJI)
from src.evaluate import calculate_metrics  # noqa: E402

SHA_V31 = "a790c0a6175455f385529f98a48dbd5ee8d939805494168ad698bd56343bb295"
SEED = 42
N_SEEDS_S2 = 10
N_PER_CLASS_S2 = 911          # 1.822 baris latih Tobing dkk. / 2 kelas
TAG_JUDUL = re.compile(r"^\s*(\[[^\]]{1,40}\]\s*)+")
NON_ALPHA = re.compile(r"[^a-z\s]+")
SPASI = re.compile(r"\s+")


def tfidf() -> TfidfVectorizer:
    # Konfigurasi B1 (notebooks/anggota_b/scripts/B1_tune.py)
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)


def models() -> dict:
    return {
        "ComplementNB": lambda: ComplementNB(alpha=0.1),
        "LinearSVM": lambda: LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=3000),
    }


def normalisasi(teks: str, buang_tag: bool = False) -> str:
    """Huruf kecil + buang tanda baca, simbol, dan angka (seperti S1-S3)."""
    t = TAG_JUDUL.sub("", teks) if buang_tag else teks
    t = NON_ALPHA.sub(" ", t.lower())
    return SPASI.sub(" ", t).strip()


def skor(clf, X) -> tuple[np.ndarray, np.ndarray]:
    """Prediksi dan skor kontinu (untuk ROC AUC)."""
    pred = clf.predict(X)
    if hasattr(clf, "predict_proba"):
        s = clf.predict_proba(X)[:, 1]
    else:
        s = clf.decision_function(X)
    return pred, s


def evaluasi(y, pred, s, **extra) -> dict:
    m = calculate_metrics(y, pred)          # tanpa y_prob: skor SVM tidak terkalibrasi
    m["roc_auc"] = round(float(roc_auc_score(y, s)), 6)
    m.update(extra)
    return m


def latih_uji(train_txt, y_tr, test_txt, y_te, **extra) -> list[dict]:
    vec = tfidf()
    X_tr = vec.fit_transform(train_txt)
    X_te = vec.transform(test_txt)
    out = []
    for nama, buat in models().items():
        clf = buat().fit(X_tr, y_tr)
        pred, s = skor(clf, X_te)
        out.append(evaluasi(y_te, pred, s, model=nama, n_latih=len(y_tr), **extra))
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--outdir", default=str(REPO / "results" / "anggota_d"))
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    sha = sha256(Path(a.dataset))
    if sha != SHA_V31:
        sys.exit(f"SHA-256 dataset {sha[:16]}... bukan V3.1 ({SHA_V31[:16]}...). Berhenti.")

    rows, counts = read_rows(a.dataset, ["raw_id", "label", "text_raw", "text_clean_v31"])
    df = pd.DataFrame(rows)
    assert set(df["random_split"]) <= {"LATIH", "VALIDASI"}, "UJI terbaca"
    df["label"] = df["label"].astype(int)
    df["s1_raw"] = df["text_raw"].map(normalisasi)
    df["s1_clean"] = df["text_clean_v31"].map(normalisasi)
    df["s2_raw"] = df["text_raw"].map(lambda t: normalisasi(t, buang_tag=True))
    latih = df[df.random_split == "LATIH"].reset_index(drop=True)
    valid = df[df.random_split == "VALIDASI"].reset_index(drop=True)
    print(f"LATIH {len(latih)} | VALIDASI {len(valid)} | UJI tidak dibaca ({counts.get('UJI', 0)} baris dilewati)")

    hasil, per_seed = [], []
    t0 = time.time()

    # S0 - protokol Kelompok 5 (harus = B1: NB 0,974802; SVM 0,993256)
    hasil += latih_uji(latih.text_clean_v31, latih.label, valid.text_clean_v31, valid.label,
                       setup="S0_protokol_kelompok5", teks="bersih_v31", data_latih="LATIH penuh",
                       data_evaluasi="VALIDASI penuh (2.087 VALID / 832 HOAKS)")
    print(f"S0 selesai ({time.time() - t0:.0f} dtk)")

    # S1 - Rachmawati & Darmawan (2024)
    for kol, teks in [("s1_raw", "mentah"), ("s1_clean", "bersih_v31")]:
        hasil += latih_uji(latih[kol], latih.label, valid[kol], valid.label,
                           setup="S1_rachmawati_2024", teks=teks, data_latih="LATIH penuh",
                           data_evaluasi="VALIDASI penuh (2.087 VALID / 832 HOAKS)")
    print(f"S1 selesai ({time.time() - t0:.0f} dtk)")

    # S2 - Tobing dkk. (2025): undersampling, evaluasi seimbang, 10 seed
    for kol, teks in [("s2_raw", "mentah_tanpa_tag"), ("s1_clean", "bersih_v31")]:
        for i in range(N_SEEDS_S2):
            seed = SEED + i
            tr = pd.concat([g.sample(N_PER_CLASS_S2, random_state=seed) for _, g in latih.groupby("label")])
            va = pd.concat([valid[valid.label == 1],
                            valid[valid.label == 0].sample((valid.label == 1).sum(), random_state=seed)])
            for m in latih_uji(tr[kol], tr.label, va[kol], va.label,
                               setup="S2_tobing_2025", teks=teks, seed=seed,
                               data_latih=f"LATIH undersampling {N_PER_CLASS_S2} per kelas",
                               data_evaluasi="VALIDASI seimbang (832 / 832)"):
                per_seed.append(m)
    s2 = pd.DataFrame(per_seed)
    for (teks, model), g in s2.groupby(["teks", "model"]):
        r = {"setup": "S2_tobing_2025", "teks": teks, "model": model,
             "data_latih": g.data_latih.iloc[0], "data_evaluasi": g.data_evaluasi.iloc[0],
             "n_latih": int(g.n_latih.iloc[0]), "n": int(g.n.iloc[0]), "n_seed": len(g)}
        for k in ["accuracy", "roc_auc", "macro_f1", "f1_hoaks", "f1_valid", "precision_hoaks", "recall_hoaks"]:
            r[k] = round(float(g[k].mean()), 6)
            r[f"{k}_sd"] = round(float(g[k].std(ddof=1)), 6)
        r["macro_f1_ci_95"] = f"rentang seed [{g.macro_f1.min():.4f}, {g.macro_f1.max():.4f}]"
        hasil.append(r)
    print(f"S2 selesai ({time.time() - t0:.0f} dtk)")

    # S3 - Hati & Sulistiani (2025): oversampling sebelum vs sesudah split 80/20
    pool = df.reset_index(drop=True)
    rng = np.random.RandomState(SEED)

    def oversample(d: pd.DataFrame) -> pd.DataFrame:
        minor = d[d.label == 1]
        tambah = minor.sample(int((d.label == 0).sum() - len(minor)), replace=True, random_state=SEED)
        return pd.concat([d, tambah]).reset_index(drop=True)

    def split80(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        idx = rng.permutation(len(d))
        cut = int(0.8 * len(d))
        return d.iloc[idx[:cut]], d.iloc[idx[cut:]]

    for kol, teks in [("s1_raw", "mentah"), ("s1_clean", "bersih_v31")]:
        rng = np.random.RandomState(SEED)
        tr_a, te_a = split80(oversample(pool))                 # seperti makalah
        bocor = float(te_a.raw_id.isin(set(tr_a.raw_id)).mean())
        hasil += latih_uji(tr_a[kol], tr_a.label, te_a[kol], te_a.label,
                           setup="S3_hati_2025_oversampling_sebelum_split", teks=teks,
                           data_latih="LATIH+VALIDASI, oversampling lalu split 80/20",
                           data_evaluasi="20% hasil split (berisi duplikat)",
                           porsi_uji_juga_di_latih=round(bocor, 4))
        rng = np.random.RandomState(SEED)
        tr_b, te_b = split80(pool)                             # prosedur benar
        tr_b = oversample(tr_b)
        bocor = float(te_b.raw_id.isin(set(tr_b.raw_id)).mean())
        hasil += latih_uji(tr_b[kol], tr_b.label, te_b[kol], te_b.label,
                           setup="S3_hati_2025_oversampling_sesudah_split", teks=teks,
                           data_latih="LATIH+VALIDASI, split 80/20 lalu oversampling latih",
                           data_evaluasi="20% hasil split (tanpa duplikat)",
                           porsi_uji_juga_di_latih=round(bocor, 4))
    print(f"S3 selesai ({time.time() - t0:.0f} dtk)")

    kolom = ["setup", "teks", "model", "data_latih", "data_evaluasi", "n_latih", "n", "n_seed",
             "accuracy", "accuracy_sd", "roc_auc", "roc_auc_sd", "macro_f1", "macro_f1_sd",
             "macro_f1_ci_95", "f1_hoaks", "f1_valid", "precision_hoaks", "recall_hoaks",
             "fp", "fn", "porsi_uji_juga_di_latih"]
    tabel = pd.DataFrame(hasil)
    tabel = tabel[[k for k in kolom if k in tabel.columns]]
    tabel.to_csv(out / "D5_APPLE_TO_APPLE.csv", index=False)
    s2.to_csv(out / "D5_APPLE_TO_APPLE_S2_PER_SEED.csv", index=False)

    meta = {
        "eksperimen": "D5 apple-to-apple dengan penelitian sebelumnya (Fase 2.2)",
        "dataset_file": Path(a.dataset).name, "dataset_sha256": sha,
        "split_dibaca": ["LATIH", "VALIDASI"], "uji_dibaca": False,
        "tfidf": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True, "max_features": 200000},
        "model": {"ComplementNB": {"alpha": 0.1},
                  "LinearSVM": {"C": 1.0, "class_weight": "balanced", "max_iter": 3000}},
        "seed": SEED, "n_seed_s2": N_SEEDS_S2, "n_per_kelas_s2": N_PER_CLASS_S2,
        "metrik": "src/evaluate.py calculate_metrics (tanpa y_prob) + sklearn roc_auc_score",
        "catatan_roc_auc": "NB: predict_proba; SVM: decision_function (AUC hanya butuh urutan skor)",
        "penyimpangan_dari_makalah": {
            "semua": "model pembanding (CNN, LSTM, GRU, IndoBERT) diganti TF-IDF + NB/SVM; "
                     "yang disamakan adalah data, pembersihan, penyeimbangan, split, dan metrik",
            "S1": "stopword removal, lemmatization, dan filter frekuensi token tidak diulang",
            "S2": "split 70/15/15 Tobing diganti LATIH/VALIDASI kelompok; ukuran latih disamakan",
            "S3": "SMOTE pada vektor FastText diganti duplikasi acak (random oversampling) "
                  "pada teks, karena TF-IDF dibangun dari teks",
        },
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "durasi_detik": round(time.time() - t0, 1),
        "dijalankan": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "D5_METADATA.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(tabel[["setup", "teks", "model", "accuracy", "roc_auc", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
