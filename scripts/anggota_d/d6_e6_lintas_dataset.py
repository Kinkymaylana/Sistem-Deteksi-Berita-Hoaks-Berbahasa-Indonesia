"""D6 / E6 - Uji lintas dataset eksternal (generalisasi zero-shot).

Mengikuti Desain Tahap 2 subbab 2.4.4 dan Tabel kriteria E6:
  - Dataset eksternal: Indonesian Hoax News Detection Dataset (Rahutomo, Yanuar,
    Asmara; Mendeley Data 2018, doi 10.17632/p3hfgr5j3m.1), berkas
    "600 news with valid hoax label.csv".
  - Dataset eksternal TIDAK dipakai untuk pelatihan, pemilihan hyperparameter,
    maupun kalibrasi. Hanya untuk pengujian.
  - Teks eksternal dibersihkan dengan fungsi yang sama dengan aplikasi
    (src/preprocess.clean_text, V3.1).
  - Model yang diuji:
      a. model E1: ComplementNB (alpha 0,1) dan LinearSVM (C 1) konfigurasi B1,
         dilatih di LATIH pada teks mentah dan teks bersih;
      b. model beku agen: LinearSVM_calibrated_v31.joblib (dipakai saat UJI),
         dengan ambang 0,5, ambang biaya 2/7, dan agen utuh (scope_guard,
         find_similar, aturan Chow).
  - Metrik: macro-F1 dengan CI 95% bootstrap; mentah vs bersih dengan paired
    bootstrap. Target H9: macro-F1 model beku >= 0,75 tanpa latih ulang.
  - Berita eksternal yang juga ada di LATIH dikeluarkan dari evaluasi utama dan
    dilaporkan terpisah. Satu berita dianggap irisan jika cosine TF-IDF dengan
    salah satu berita LATIH >= 0,90 (ambang lapisan find_similar), ATAU jika
    >= 50% rangkaian 5 kata berturut-turutnya ada di berita LATIH yang sama
    (menangkap salinan yang terpotong; diperiksa pada 5 kandidat cosine teratas).

UJI TIDAK DIBACA: data utama dibaca lewat prototipe/anggota_c/scripts/_common.read_rows.
File model beku hanya dibaca, tidak diubah.

Pemakaian (dari root repo):
    python scripts/anggota_d/d6_e6_lintas_dataset.py \
        --dataset /path/DATASET_V3_1_KANDIDAT_OPERASIONAL.csv \
        --eksternal "/path/600 news with valid hoax label.csv" \
        --outdir results/anggota_d
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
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
from sklearn.metrics.pairwise import linear_kernel
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

REPO = Path(__file__).resolve().parents[2]
PROTO = REPO / "prototipe" / "anggota_c"
sys.path.insert(0, str(PROTO))
sys.path.insert(0, str(PROTO / "scripts"))
from _common import read_rows  # noqa: E402  (menolak UJI)
from src.agent import load_default_agent  # noqa: E402
from src.evaluate import (  # noqa: E402
    calculate_metrics, paired_bootstrap_test, thresholds_from_costs,
)
from src.preprocess import clean_text  # noqa: E402

SHA_V31 = "a790c0a6175455f385529f98a48dbd5ee8d939805494168ad698bd56343bb295"
SEED = 42
TAU_MIRIP = 0.90
TAU_CONTAIN = 0.50
SHINGLE = 5
KANDIDAT = 5
TARGET_H9 = 0.75
C_FP, C_FN, C_R = 2.0, 5.0, 1.0
B1 = {("ComplementNB", "mentah"): 0.979047, ("ComplementNB", "bersih"): 0.974802,
      ("LinearSVM", "mentah"): 0.997051, ("LinearSVM", "bersih"): 0.993256}
# Kata yang menandai berita klarifikasi (membahas hoaks): untuk menguji dugaan bahwa
# berita asli eksternal dituduh hoaks karena isinya membantah hoaks.
RE_KLARIFIKASI = re.compile(r"\b(hoax|hoaks|bohong|tidak benar|isu|beredar|klarifikasi|kabar)\b")
LABEL_HOAKS = {"hoax", "hoaks", "hoak", "fake", "palsu", "1", "true_hoax"}
LABEL_VALID = {"valid", "fakta", "real", "asli", "benar", "non-hoax", "nonhoax", "0"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def baca_eksternal(path: Path, text_col: str | None, label_col: str | None) -> tuple[pd.DataFrame, dict]:
    """Baca CSV Mendeley tanpa menebak isi: encoding dan pemisah dideteksi, kolom bisa dipaksa."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin1"):
        try:
            teks = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    contoh = teks[:20000]
    try:
        sep = csv.Sniffer().sniff(contoh, delimiters=";,\t|").delimiter
    except csv.Error:
        sep = ";" if contoh.count(";") > contoh.count(",") else ","
    df = pd.read_csv(io.StringIO(teks), sep=sep, dtype=str, keep_default_na=False, engine="python")
    df.columns = [c.strip() for c in df.columns]
    if label_col is None:
        cocok = [c for c in df.columns
                 if set(df[c].str.strip().str.lower().unique()) <= (LABEL_HOAKS | LABEL_VALID)
                 and df[c].str.strip().str.lower().isin(LABEL_HOAKS).any()]
        if len(cocok) != 1:
            sys.exit(f"Kolom label tidak bisa ditentukan otomatis (kandidat {cocok}). Kolom: {list(df.columns)}. "
                     f"Pakai --label-col.")
        label_col = cocok[0]
    if text_col is None:
        lain = [c for c in df.columns if c != label_col]
        text_col = max(lain, key=lambda c: df[c].str.len().mean())
    lab = df[label_col].str.strip().str.lower()
    tak_dikenal = sorted(set(lab) - LABEL_HOAKS - LABEL_VALID)
    if tak_dikenal:
        sys.exit(f"Nilai label tidak dikenal di kolom {label_col}: {tak_dikenal}")
    out = pd.DataFrame({"id_eksternal": np.arange(len(df)), "teks": df[text_col].astype(str),
                        "label": lab.isin(LABEL_HOAKS).astype(int)})
    info = {"encoding": enc, "pemisah": sep, "kolom": list(df.columns), "kolom_teks": text_col,
            "kolom_label": label_col, "nilai_label_asli": sorted(set(df[label_col].str.strip()))}
    return out, info


def shingles(teks: str) -> set:
    w = teks.lower().split()
    return {" ".join(w[i:i + SHINGLE]) for i in range(max(0, len(w) - SHINGLE + 1))}


def penyebab_galat(Xe, w, names, y, pred, top=20) -> pd.DataFrame:
    """Kata yang paling mendorong galat LinearSVM bersih (kontribusi eksak x_j * w_j, rata-rata per berita).

    salah_tuduh : berita VALID yang diprediksi HOAKS, kata dengan dorongan terbesar ke HOAKS.
    hoaks_lolos : berita HOAKS yang diprediksi VALID, kata dengan dorongan terbesar ke VALID.
    """
    baris = []
    for jenis, mask, arah in [("salah_tuduh", (pred == 1) & (y == 0), 1), ("hoaks_lolos", (pred == 0) & (y == 1), -1)]:
        if mask.sum() == 0:
            continue
        M = Xe[mask].multiply(w).tocsc()
        tot = np.asarray(M.sum(0)).ravel() / mask.sum()
        ada = np.asarray((Xe[mask] > 0).sum(0)).ravel() / mask.sum()
        for peringkat, i in enumerate(np.argsort(-arah * tot)[:top], 1):
            baris.append({"jenis_galat": jenis, "n_berita": int(mask.sum()), "peringkat": peringkat, "kata": names[i],
                          "rerata_kontribusi": round(float(tot[i]), 4), "porsi_berita_memuat": round(float(ada[i]), 4)})
    return pd.DataFrame(baris)


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)


def baris_metrik(nama, kondisi, y, pred, prob=None, skor=None, **extra):
    m = calculate_metrics(y, pred, prob, seed=SEED)
    s = skor if skor is not None else prob
    r = {"model": nama, "kondisi": kondisi, **extra,
         "n": m["n"], "macro_f1": m["macro_f1"], "macro_f1_ci_95": m["macro_f1_ci_95"],
         "macro_f1_ci_low": m["macro_f1_ci_low"], "accuracy": m["accuracy"],
         "f1_hoaks": m["f1_hoaks"], "precision_hoaks": m["precision_hoaks"], "recall_hoaks": m["recall_hoaks"],
         "f1_valid": m["f1_valid"], "recall_valid": m["recall_valid"],
         "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
         "porsi_prediksi_hoaks": round(float(np.mean(pred)), 4),
         "auc": round(float(roc_auc_score(y, s)), 4) if s is not None else None, "ece": m["ece"]}
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description="E6 uji lintas dataset eksternal")
    ap.add_argument("--dataset", required=True, help="CSV V3.1 (data utama)")
    ap.add_argument("--eksternal", required=True, help="CSV Mendeley '600 news with valid hoax label.csv'")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--outdir", default=str(REPO / "results" / "anggota_d"))
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if sha256(Path(a.dataset)) != SHA_V31:
        sys.exit("SHA-256 dataset utama bukan V3.1. Berhenti.")
    sha_ext = sha256(Path(a.eksternal))
    ext, info = baca_eksternal(Path(a.eksternal), a.text_col, a.label_col)
    ext["teks_bersih"] = [clean_text(t) for t in ext.teks]
    ext["n_kata_bersih"] = ext.teks_bersih.str.split().str.len()
    print(f"Eksternal: {len(ext)} berita | HOAKS {int(ext.label.sum())} | VALID {int((1 - ext.label).sum())} "
          f"| kolom teks '{info['kolom_teks']}', label '{info['kolom_label']}' | SHA-256 {sha_ext[:12]}...")

    rows, counts = read_rows(a.dataset, ["raw_id", "label", "source", "text_raw", "text_clean_v31"])
    df = pd.DataFrame(rows)
    assert set(df.random_split) <= {"LATIH", "VALIDASI"}, "UJI terbaca"
    df["label"] = df["label"].astype(int)
    latih = df[df.random_split == "LATIH"].reset_index(drop=True)
    valid = df[df.random_split == "VALIDASI"].reset_index(drop=True)
    print(f"LATIH {len(latih)} | VALIDASI {len(valid)} | UJI tidak dibaca ({counts.get('UJI', 0)} baris dilewati)")

    # ---------------- Irisan dengan LATIH dan duplikat internal ----------------
    vs = TfidfVectorizer(sublinear_tf=True).fit(latih.text_clean_v31)
    sim = linear_kernel(vs.transform(ext.teks_bersih), vs.transform(latih.text_clean_v31))
    j = sim.argmax(axis=1)
    ext["cosine_maks_latih"] = sim[np.arange(len(ext)), j].round(4)
    ext["sumber_terdekat_latih"] = latih.source.values[j]
    ext["label_terdekat_latih"] = latih.label.values[j]
    contain = []
    for i, teks in enumerate(ext.teks_bersih):
        sh = shingles(teks)
        best = 0.0
        if sh:
            for k in np.argsort(-sim[i])[:KANDIDAT]:
                best = max(best, len(sh & shingles(latih.text_clean_v31.iat[k])) / len(sh))
        contain.append(round(best, 4))
    ext["containment_maks_latih"] = contain
    ext["irisan_latih"] = (ext.cosine_maks_latih >= TAU_MIRIP) | (ext.containment_maks_latih >= TAU_CONTAIN)
    ext["duplikat_internal"] = ext.teks_bersih.duplicated(keep="first")
    del sim
    utama = ext[~ext.irisan_latih].reset_index(drop=True)
    print(f"Irisan dengan LATIH (cosine >= {TAU_MIRIP} atau containment 5-gram >= {TAU_CONTAIN}): "
          f"{int(ext.irisan_latih.sum())} | "
          f"duplikat internal: {int(ext.duplikat_internal.sum())} | dievaluasi: {len(utama)}")

    # ---------------- Model E1 (NB, SVM; mentah, bersih) ----------------
    hasil, prediksi, cek = [], {}, {}
    kolom = {"mentah": ("text_raw", "teks"), "bersih": ("text_clean_v31", "teks_bersih")}
    for knd, (kol_latih, kol_ext) in kolom.items():
        vec = tfidf()
        X = vec.fit_transform(latih[kol_latih])
        Xv, Xe = vec.transform(valid[kol_latih]), vec.transform(utama[kol_ext])
        Xa = vec.transform(ext[kol_ext])
        for nama, clf in [("ComplementNB", ComplementNB(alpha=0.1)),
                          ("LinearSVM", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=3000))]:
            clf.fit(X, latih.label)
            pv = clf.predict(Xv)
            mv = calculate_metrics(valid.label, pv, seed=SEED)["macro_f1"]
            cek[f"{nama}_{knd}"] = mv
            pe = clf.predict(Xe)
            prediksi[(nama, knd)] = pe
            ext[f"pred_{nama}_{knd}"] = clf.predict(Xa)
            if nama == "LinearSVM":
                skor = clf.decision_function(Xe)
            else:  # ComplementNB: selisih skor kelas HOAKS - VALID (sama dengan dasar predict)
                jll = Xe @ clf.feature_log_prob_.T
                skor = np.asarray(jll[:, 1] - jll[:, 0]).ravel()
            r = baris_metrik(nama, knd, utama.label, pe, skor=skor, data="eksternal tanpa irisan",
                             macro_f1_validasi=mv)
            r["penurunan_dari_validasi"] = round(mv - r["macro_f1"], 4)
            hasil.append(r)
            if nama == "LinearSVM" and knd == "bersih":
                galat = penyebab_galat(Xe, clf.coef_.ravel(), vec.get_feature_names_out(), utama.label.values, pe)
                ada = utama.teks_bersih.str.lower().str.contains(RE_KLARIFIKASI).values
                v = utama.label.values == 0
                cek_klarifikasi = {
                    "model": "LinearSVM bersih", "pola": RE_KLARIFIKASI.pattern,
                    "valid_memuat_kata_klarifikasi": int((v & ada).sum()),
                    "valid_tanpa_kata_klarifikasi": int((v & ~ada).sum()),
                    "salah_tuduh_jika_memuat": round(float(pe[v & ada].mean()), 4),
                    "salah_tuduh_jika_tidak": round(float(pe[v & ~ada].mean()), 4),
                    "porsi_valid_latih_memuat": round(float(latih[latih.label == 0].text_clean_v31.str.lower()
                                                            .str.contains(RE_KLARIFIKASI).mean()), 4),
                    "porsi_hoaks_latih_memuat": round(float(latih[latih.label == 1].text_clean_v31.str.lower()
                                                            .str.contains(RE_KLARIFIKASI).mean()), 4),
                }
    galat.to_csv(out / "E6_KATA_PENYEBAB_GALAT.csv", index=False)
    for (nama, knd), v in B1.items():
        if knd == "bersih" or nama == "LinearSVM":
            assert abs(cek[f"{nama}_{knd}"] - v) < 1e-6, f"{nama} {knd} tidak sama dengan B1: {cek[f'{nama}_{knd}']}"

    # ---------------- Model beku agen ----------------
    agen = load_default_agent()
    model = agen.model
    kelas = list(model.classes_)
    p_ext = model.predict_proba(list(utama.teks_bersih))[:, kelas.index(1)]
    p_all = model.predict_proba(list(ext.teks_bersih))[:, kelas.index(1)]
    ext["p_hoaks_model_beku"] = p_all.round(6)
    tau_low, tau_high = thresholds_from_costs(C_FP, C_FN, C_R)
    tau_biaya = C_FP / (C_FP + C_FN)
    for nama_amb, amb in [("ambang 0,5", 0.5), ("ambang biaya 2/7", tau_biaya)]:
        pe = (p_ext >= amb).astype(int)
        r = baris_metrik("LinearSVM beku (agen)", "bersih", utama.label, pe, p_ext,
                         data="eksternal tanpa irisan", ambang=nama_amb)
        hasil.append(r)
    prediksi[("beku", "0,5")] = (p_ext >= 0.5).astype(int)

    # agen utuh
    keputusan, lapisan = [], []
    for t in ext.teks:
        o = agen.predict(None, t)
        keputusan.append(o["action"])
        lapisan.append(o["layer"])
    ext["keputusan_agen"] = keputusan
    ext["lapisan_agen"] = lapisan
    au = ext[~ext.irisan_latih]
    y = au.label.values
    dec = au.keputusan_agen.values
    putus = dec != "PERLU VERIFIKASI"
    pred = (dec == "HOAKS").astype(int)
    fp = int(((pred == 1) & (y == 0) & putus).sum())
    fn = int(((pred == 0) & (y == 1) & putus).sum())
    tolak = int((~putus).sum())
    m_sel = calculate_metrics(y[putus], pred[putus], seed=SEED)
    agen_ring = {
        "data": "eksternal tanpa irisan", "n": int(len(au)), "coverage": round(float(putus.mean()), 4),
        "ditolak": tolak, "macro_f1_yang_diputuskan": m_sel["macro_f1"],
        "macro_f1_ci_95_yang_diputuskan": m_sel["macro_f1_ci_95"],
        "salah_tuduh_fp": fp, "hoaks_lolos_fn": fn,
        "kerugian_harapan": round((C_FP * fp + C_FN * fn + C_R * tolak) / len(au), 4),
        "kerugian_tanpa_agen_ambang_biaya": round(
            (C_FP * int(((p_ext >= tau_biaya) & (utama.label.values == 0)).sum())
             + C_FN * int(((p_ext < tau_biaya) & (utama.label.values == 1)).sum())) / len(utama), 4),
        "tau_rendah": tau_low, "tau_tinggi": tau_high,
        **{f"lapisan_{k}": int(v) for k, v in au.lapisan_agen.value_counts().items()},
        **{f"keputusan_{k.replace(' ', '_')}": int(v) for k, v in au.keputusan_agen.value_counts().items()},
    }
    pd.DataFrame([agen_ring]).to_csv(out / "E6_AGEN.csv", index=False)

    # ---------------- Mentah vs bersih (paired bootstrap) ----------------
    uji = []
    for nama in ("ComplementNB", "LinearSVM"):
        t = paired_bootstrap_test(utama.label, prediksi[(nama, "mentah")], prediksi[(nama, "bersih")], seed=SEED)
        uji.append({"model": nama, "data": "eksternal tanpa irisan", **t})
    pd.DataFrame(uji).to_csv(out / "E6_MENTAH_VS_BERSIH.csv", index=False)

    # ---------------- Sensitivitas: semua berita (termasuk irisan) ----------------
    for nama in ("ComplementNB", "LinearSVM"):
        for knd in ("mentah", "bersih"):
            hasil.append(baris_metrik(nama, knd, ext.label, ext[f"pred_{nama}_{knd}"].values,
                                      data="eksternal semua (sensitivitas)"))
    hasil.append(baris_metrik("LinearSVM beku (agen)", "bersih", ext.label, (p_all >= 0.5).astype(int), p_all,
                              data="eksternal semua (sensitivitas)", ambang="ambang 0,5"))
    ring = pd.DataFrame(hasil)
    beku = ring[(ring.model == "LinearSVM beku (agen)") & (ring.data == "eksternal tanpa irisan")
                & (ring.ambang == "ambang 0,5")].iloc[0]
    ring["lulus_h9"] = None
    ring.loc[beku.name, "lulus_h9"] = bool(beku.macro_f1 >= TARGET_H9)
    ring.to_csv(out / "E6_RINGKASAN.csv", index=False)

    simpan = ["id_eksternal", "label", "n_kata_bersih", "cosine_maks_latih", "containment_maks_latih",
              "sumber_terdekat_latih",
              "label_terdekat_latih", "irisan_latih", "duplikat_internal",
              *[f"pred_{m}_{k}" for m in ("ComplementNB", "LinearSVM") for k in ("mentah", "bersih")],
              "p_hoaks_model_beku", "keputusan_agen", "lapisan_agen"]
    ext[simpan].to_csv(out / "E6_PREDIKSI_PER_BERITA.csv", index=False)

    gambar(ring, out / "E6_LINTAS_DATASET.png")

    meta = {
        "eksperimen": "E6 uji lintas dataset eksternal", "dijalankan_oleh": "Anggota D",
        "protokol": "Desain Tahap 2, subbab 2.4.4 dan tabel kriteria E6",
        "dataset_utama_sha256": SHA_V31, "split_dibaca": ["LATIH", "VALIDASI"], "uji_dibaca": False,
        "dataset_eksternal": {
            "nama": "Indonesian Hoax News Detection Dataset (Rahutomo, Yanuar, Asmara; Mendeley Data 2018)",
            "doi": "10.17632/p3hfgr5j3m.1", "berkas": Path(a.eksternal).name, "sha256": sha_ext, **info,
            "n": int(len(ext)), "n_hoaks": int(ext.label.sum()), "n_valid": int((1 - ext.label).sum()),
            "aturan_irisan": f"cosine TF-IDF >= {TAU_MIRIP} atau containment {SHINGLE}-gram kata >= {TAU_CONTAIN} "
                             f"(5 kandidat cosine teratas di LATIH)",
            "irisan_latih": int(ext.irisan_latih.sum()),
            "irisan_hanya_dari_containment": int(((ext.cosine_maks_latih < TAU_MIRIP) & ext.irisan_latih).sum()),
            "irisan_latih_per_label": {str(k): int(v) for k, v in ext[ext.irisan_latih].label.value_counts().items()},
            "duplikat_internal": int(ext.duplikat_internal.sum()),
            "n_dievaluasi": int(len(utama)), "n_hoaks_dievaluasi": int(utama.label.sum()),
            "median_kata_bersih": float(ext.n_kata_bersih.median()),
            "kurang_dari_8_kata": int((ext.n_kata_bersih < 8).sum()),
        },
        "model": {"tfidf": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True, "max_features": 200000},
                  "ComplementNB": {"alpha": 0.1}, "LinearSVM": {"C": 1.0, "class_weight": "balanced"},
                  "model_beku": Path(getattr(agen, "model_path", "")).resolve().relative_to(REPO.resolve()).as_posix(), "agen_status": agen.status()},
        "macro_f1_validasi_model_e1": cek, "target_h9": TARGET_H9,
        "cek_dugaan_berita_klarifikasi": cek_klarifikasi,
        "biaya": {"C_FP": C_FP, "C_FN": C_FN, "C_R": C_R},
        "keterbatasan": ["IndoBERT tidak diuji (butuh GPU; kalibrasinya juga gagal di B5)",
                         "Topik dataset eksternal lebih beragam dan berasal dari 2017",
                         "Label eksternal hasil voting tiga penilai, bukan dari situs cek fakta"],
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "durasi_detik": round(time.time() - t0, 1), "dijalankan": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "E6_METADATA.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    pd.set_option("display.width", 220)
    print(ring[["model", "kondisi", "data", "ambang", "n", "macro_f1", "macro_f1_ci_95", "auc", "macro_f1_validasi",
                "penurunan_dari_validasi", "porsi_prediksi_hoaks", "recall_hoaks", "recall_valid"]].to_string(index=False))
    print(pd.DataFrame(uji)[["model", "delta_observed", "delta_ci_95", "p_value"]].to_string(index=False))
    print(json.dumps(agen_ring, ensure_ascii=False))
    print("macro-F1 VALIDASI model E1:", cek)


def gambar(ring: pd.DataFrame, path: Path) -> None:
    """Macro-F1 di VALIDASI vs dataset eksternal (tanpa irisan), dengan CI 95% dan garis target 0,75."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#1f2933", "#5f6b7a", "#e5e7eb"
    c_val, c_ext = "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": ink, "ytick.color": muted})
    r = ring[ring.data == "eksternal tanpa irisan"].copy()
    r = r[(r.model != "LinearSVM beku (agen)") | (r.ambang == "ambang 0,5")]
    label = [f"{'NB' if m == 'ComplementNB' else ('SVM' if m == 'LinearSVM' else 'SVM beku')}\n{k}"
             for m, k in zip(r.model, r.kondisi)]
    val = [v if pd.notna(v) else 0.9928 for v in r.macro_f1_validasi]  # model beku: B3, VALIDASI 0,9928
    x = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - 0.19, val, 0.36, color=c_val, label="VALIDASI (dataset utama)", edgecolor="white", linewidth=2)
    err = np.array([r.macro_f1 - r.macro_f1_ci_low, [float(c.strip("[]").split(",")[1]) - f
                    for c, f in zip(r.macro_f1_ci_95, r.macro_f1)]])
    ax.bar(x + 0.19, r.macro_f1, 0.36, color=c_ext, label="Dataset eksternal (CI 95%)", edgecolor="white", linewidth=2,
           yerr=err, error_kw={"ecolor": ink, "elinewidth": 1, "capsize": 3})
    for xi, v in zip(x, val):
        ax.text(xi - 0.19, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color=ink)
    for xi, v, hi in zip(x, r.macro_f1, err[1]):
        ax.text(xi + 0.19, v + hi + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, color=ink)
    ax.axhline(TARGET_H9, color=muted, linewidth=1, linestyle=(0, (4, 3)), label="Target H9 = 0.75", zorder=0)
    ax.set_xticks(x, label)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Macro-F1: dataset utama vs dataset eksternal", loc="left", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3, frameon=False, fontsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
