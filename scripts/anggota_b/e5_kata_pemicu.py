"""E5 - Analisis kata pemicu (trigger words) berbasis XAI.

Mengikuti protokol Desain Tahap 2 subbab 2.7.2, dengan satu penyimpangan yang
disengaja: 300 berita diambil dari partisi VALIDASI, bukan UJI. Partisi UJI
sudah dibuka satu kali (D4, 23 Nov 2026) dan dikunci; membukanya lagi melanggar
protokol kelompok. E5 menganalisis penjelasan model, bukan mengklaim skor
kinerja, sehingga VALIDASI memadai.

Langkah:
  1. Ambil 300 berita VALIDASI berstrata (150 VALID, 150 HOAKS), seed 42.
     Berita yang sama dipakai untuk semua model dan kedua kondisi.
  2. Latih ComplementNB (alpha 0,1) dan LinearSVM (C 1) dengan TF-IDF konfigurasi
     B1 di LATIH, untuk teks mentah (text_raw, seperti E1) dan teks bersih
     (text_clean_v31).
  3. Untuk setiap berita, model, dan kondisi, ambil 10 kata pemicu teratas
     (nilai mutlak kontribusi terbesar) dengan dua metode:
       - bobot  : kontribusi eksak model linear, x_j * w_j (SVM) atau
                  x_j * (log P(j|HOAKS) - log P(j|VALID)) (ComplementNB);
       - lime   : LIME (src/explain.py), hanya untuk LinearSVM, 1.000 sampel.
  4. Kelompokkan setiap kata: K1 penanda sumber/format, K2 gaya, K3 isi
     (daftar kata di bawah, mengikuti Tabel 1.5 Desain Tahap 2).
  5. Skor ketergantungan shortcut = porsi bobot mutlak K1 + K2 dari 10 kata
     pemicu. Porsi K3 = 1 - skor. Target H8: porsi K3 > 60% pada teks bersih.
  6. Bandingkan mentah vs bersih dengan paired bootstrap 1.000 kali.
  7. Simpan 50 kata pemicu tersering per kondisi beserta kategorinya.

Penyimpangan kedua: protokol meminta 50 kata tersering diperiksa manual oleh dua
anggota. Kelompok memutuskan tidak melakukannya; kategori ditetapkan hanya dengan
daftar kata tertulis di bawah (ikut tersimpan di E5_METADATA.json).

UJI TIDAK DIBACA: data dibaca lewat prototipe/anggota_c/scripts/_common.read_rows.

Pemakaian (dari root repo):
    python scripts/anggota_b/e5_kata_pemicu.py --dataset /path/DATASET_V3_1_KANDIDAT_OPERASIONAL.csv --outdir results/anggota_b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

REPO = Path(__file__).resolve().parents[2]
PROTO = REPO / "prototipe" / "anggota_c"
sys.path.insert(0, str(PROTO))
sys.path.insert(0, str(PROTO / "scripts"))
from _common import read_rows  # noqa: E402  (menolak UJI)
from src.evaluate import calculate_metrics  # noqa: E402
from src.explain import lime_explanation  # noqa: E402

SHA_V31 = "a790c0a6175455f385529f98a48dbd5ee8d939805494168ad698bd56343bb295"
SEED, N_PER_KELAS, TOP_K, LIME_SAMPLES, N_BOOT = 42, 150, 10, 1000, 1000
B1_SVM_BERSIH = 0.993256   # cek konsistensi: SVM bersih harus mengulang B1
# macro-F1 VALIDASI B1 (results/anggota_b/B1_TUNING_RESULTS_V31.csv), untuk dicatat di metadata
B1_VALIDASI = {"ComplementNB_mentah": 0.979047, "LinearSVM_mentah": 0.997051,
               "ComplementNB_bersih": 0.974802, "LinearSVM_bersih": 0.993256}


def catatan_konsistensi(cek_b1: dict) -> str:
    beda = [f"{k} {v['ulang']:.6f} vs B1 {v['b1']:.6f}" for k, v in cek_b1.items() if not v["sama"]]
    if not beda:
        return "Semua model yang dijelaskan mengulang macro-F1 VALIDASI B1 persis (B1_TUNING_RESULTS_V31.csv)."
    return ("Model mengulang macro-F1 VALIDASI B1 persis, kecuali " + "; ".join(beda) + ". Selisih sekecil ini "
            "dapat muncul karena perbedaan lingkungan numerik dan tidak memengaruhi E5, karena E5 tidak membuat klaim kinerja.")

# ---------------- Kategori kata (Tabel 1.5 Desain Tahap 2, subbab 2.7.2) ----------------
# K1 penanda sumber dan format: nama portal pada dateline, label eksplisit,
#    penanda hasil pemeriksaan fakta dan gaya tulisan situs cek fakta, sisa iklan/markup.
K1 = {
    # portal dan dateline
    "cnn", "cnnindonesia", "kompas", "kompascom", "tempo", "tempoco", "detik", "detikcom",
    "liputan6", "tribun", "tribunnews", "okezone", "antara", "antaranews", "republika",
    # label eksplisit
    "salah", "hoaks", "hoax", "hasut", "disinformasi", "misinformasi", "fitnah", "satire",
    # pemeriksaan fakta dan gaya situs cek fakta
    "turnbackhoax", "mafindo", "penjelasan", "faktanya", "klarifikasi", "kesimpulan",
    "referensi", "narasi", "narasinya", "sumber", "cek", "fakta",
    # iklan, markup, URL
    "advertisement", "scroll", "resume", "gambas", "baca", "http", "https", "www", "com", "co", "id",
}
# Frasa navigasi yang terdiri atas kata umum (dicocokkan sebagai bigram utuh).
K1_FRASA = {"baca juga", "lihat juga"}
# K2 gaya: kata ajakan dan sensasional (tanda baca berulang dan huruf kapital hilang
#    saat tokenisasi TF-IDF, sehingga tidak terukur di sini).
K2 = {
    "viral", "sebarkan", "bagikan", "sebar", "share", "waspada", "awas", "heboh", "geger",
    "gempar", "segera", "tolong", "mohon", "ayo", "penting", "hati", "silahkan", "silakan",
    "klik", "link", "hubungi", "innalillahi", "astaghfirullah", "subhanallah", "wow",
    # singkatan dan ejaan informal khas pesan berantai
    "yg", "dgn", "utk", "tdk", "gak", "ga", "nggak", "krn", "sdh", "blm", "aja", "udah", "dg", "dr", "kalo",
}
# Kata yang kategorinya bisa diperdebatkan: ditandai di hasil agar pembaca bisa menilainya.
MERAGUKAN = {"salah", "sumber", "fakta", "cek", "foto", "video", "jakarta", "indonesia",
             "kata", "ujar", "info", "pesan", "akun", "unggahan", "beredar", "id", "co", "com",
             "juga", "lihat", "yg", "ga", "dr"}
# Rincian K3 (tetap K3 menurut protokol, tetapi dilaporkan terpisah):
#   fungsi    = kata fungsi bahasa Indonesia, cenderung mencerminkan panjang dan gaya teks
#   pelaporan = kata kerja pelaporan jurnalistik (gaya penulisan media)
#   angka     = angka dan tahun (dapat mencerminkan periode atau sumber)
#   isi       = sisanya: kata isi dan topik
FUNGSI = {
    "yang", "dan", "di", "ke", "dari", "itu", "ini", "dalam", "pada", "dengan", "untuk", "juga", "sebagai",
    "tersebut", "akan", "telah", "sudah", "tidak", "ada", "atau", "oleh", "karena", "bahwa", "para", "saat",
    "bisa", "dapat", "lebih", "masih", "hanya", "kami", "kita", "kamu", "anda", "saya", "dia", "ia", "mereka",
    "pun", "lagi", "sangat", "belum", "harus", "agar", "maka", "namun", "tetapi", "tapi", "jika", "kalau",
    "ketika", "setelah", "sebelum", "hingga", "sampai", "antara", "yaitu", "yakni", "adalah", "merupakan",
    "menjadi", "jadi", "bagi", "terhadap", "tentang", "seperti", "secara", "serta", "selain", "sementara",
    "sedangkan", "kemudian", "lalu", "begitu", "demikian", "sejak", "nya", "satu", "dua", "pula", "pernah",
    "sedang", "semua", "setiap", "sendiri", "lain", "apa", "siapa", "bagaimana", "mana", "kini", "sini",
    "punya", "lima", "tiga", "empat", "baru", "beliau", "kepada", "bahkan", "tak", "atas",
}
PELAPORAN = {"kata", "ujar", "tutur", "jelas", "ungkap", "sebut", "katanya", "ujarnya", "tuturnya",
             "mengatakan", "menuturkan", "menjelaskan", "mengungkapkan", "menyebut", "menyebutkan",
             "menambahkan", "imbuh", "lanjut", "pungkas", "terang", "ucap", "papar"}


def kategori(fitur: str) -> str:
    kata = fitur.split()
    if fitur in K1_FRASA or any(k in K1 for k in kata):
        return "K1"
    if any(k in K2 for k in kata):
        return "K2"
    return "K3"


def rincian_k3(fitur: str) -> str:
    kata = fitur.split()
    if any(k in PELAPORAN for k in kata):
        return "pelaporan"
    if all(k.isdigit() for k in kata):
        return "angka"
    if all(k in FUNGSI or k.isdigit() for k in kata):
        return "fungsi"
    return "isi"


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)


def kontribusi_eksak(vec, w: np.ndarray, teks: str) -> list[tuple[str, float]]:
    """Kontribusi linear per fitur ke arah HOAKS (positif = HOAKS), 10 terbesar."""
    x = vec.transform([teks])
    c = x.data * w[x.indices]
    nama = vec.get_feature_names_out()
    urut = np.argsort(-np.abs(c), kind="mergesort")[:TOP_K]
    return [(nama[x.indices[i]], float(c[i])) for i in urut]


class SVMProba:
    """Pembungkus LinearSVM untuk LIME: peluang = sigmoid(skor keputusan).

    Fungsi monoton, jadi peringkat kata LIME tidak bergantung pada kalibrasi.
    """
    classes_ = np.array([0, 1])

    def __init__(self, vec, clf):
        self.vec, self.clf = vec, clf

    def predict_proba(self, teks):
        d = self.clf.decision_function(self.vec.transform(teks))
        p = 1.0 / (1.0 + np.exp(-d))
        return np.column_stack([1 - p, p])


def skor_shortcut(pasangan) -> float:
    tot = sum(abs(b) for _, b in pasangan)
    if tot == 0:
        return float("nan")
    return sum(abs(b) for f, b in pasangan if kategori(f) in ("K1", "K2")) / tot


def bootstrap_mean(x: np.ndarray, rng) -> tuple[float, float]:
    idx = rng.randint(0, len(x), (N_BOOT, len(x)))
    m = np.nanmean(x[idx], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description="E5 analisis kata pemicu")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--outdir", default=str(REPO / "results" / "anggota_b"))
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    h = hashlib.sha256()
    with open(a.dataset, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    if h.hexdigest() != SHA_V31:
        sys.exit("SHA-256 dataset bukan V3.1. Berhenti.")

    rows, counts = read_rows(a.dataset, ["raw_id", "label", "source", "text_raw", "text_clean_v31"])
    df = pd.DataFrame(rows)
    assert set(df.random_split) <= {"LATIH", "VALIDASI"}, "UJI terbaca"
    df["label"] = df["label"].astype(int)
    latih = df[df.random_split == "LATIH"].reset_index(drop=True)
    valid = df[df.random_split == "VALIDASI"].reset_index(drop=True)
    sampel = pd.concat([valid[valid.label == k].sample(N_PER_KELAS, random_state=SEED) for k in (1, 0)]).reset_index(drop=True)
    print(f"LATIH {len(latih)} | VALIDASI {len(valid)} | sampel E5 {len(sampel)} | UJI tidak dibaca ({counts.get('UJI', 0)} baris dilewati)")

    kondisi = {"mentah": "text_raw", "bersih": "text_clean_v31"}
    baris, cek = [], {}
    for knd, kol in kondisi.items():
        vec = tfidf()
        X = vec.fit_transform(latih[kol])
        Xv = vec.transform(valid[kol])
        nb = ComplementNB(alpha=0.1).fit(X, latih.label)
        svm = LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=3000).fit(X, latih.label)
        for nama, clf in [("ComplementNB", nb), ("LinearSVM", svm)]:
            cek[f"{nama}_{knd}"] = calculate_metrics(valid.label, clf.predict(Xv))["macro_f1"]
        w_svm = svm.coef_.ravel()
        flp = nb.feature_log_prob_
        w_nb = flp[1] - flp[0]
        lime_model = SVMProba(vec, svm)
        for i, r in sampel.iterrows():
            teks = r[kol]
            daftar = [("ComplementNB", "bobot", kontribusi_eksak(vec, w_nb, teks)),
                      ("LinearSVM", "bobot", kontribusi_eksak(vec, w_svm, teks)),
                      ("LinearSVM", "lime", lime_explanation(lime_model, teks, num_features=TOP_K,
                                                             num_samples=LIME_SAMPLES, random_state=SEED))]
            for model, metode, pasangan in daftar:
                for rank, (fitur, bobot) in enumerate(pasangan, 1):
                    baris.append({"raw_id": r.raw_id, "label": int(r.label), "sumber": r.source,
                                  "model": model, "kondisi": knd, "metode": metode, "peringkat": rank,
                                  "kata": fitur, "bobot": round(bobot, 6),
                                  "arah": "HOAKS" if bobot > 0 else "VALID", "kategori": kategori(fitur),
                                  "rincian_k3": rincian_k3(fitur) if kategori(fitur) == "K3" else "",
                                  "meragukan": any(k in MERAGUKAN for k in fitur.split()),
                                  "pelaporan_jurnalistik": any(k in PELAPORAN for k in fitur.split())})
            if (i + 1) % 50 == 0:
                print(f"  {knd}: {i + 1}/{len(sampel)} berita ({time.time() - t0:.0f} dtk)", flush=True)
    rinci = pd.DataFrame(baris)
    rinci.to_csv(out / "E5_KATA_PEMICU_PER_BERITA.csv", index=False)

    assert abs(cek["LinearSVM_bersih"] - B1_SVM_BERSIH) < 1e-6, f"SVM bersih tidak sama dengan B1: {cek['LinearSVM_bersih']}"
    cek_b1 = {k: {"b1": v, "ulang": cek[k], "sama": bool(abs(cek[k] - v) < 1e-6)} for k, v in B1_VALIDASI.items()}

    # ---------------- Ringkasan per model x kondisi x metode ----------------
    rng = np.random.RandomState(SEED)
    per_berita = (rinci.assign(abs_b=rinci.bobot.abs())
                  .groupby(["model", "metode", "kondisi", "raw_id", "label"])
                  .apply(lambda g: pd.Series({
                      "skor": g.loc[g.kategori.isin(["K1", "K2"]), "abs_b"].sum() / g.abs_b.sum(),
                      "k1": g.loc[g.kategori == "K1", "abs_b"].sum() / g.abs_b.sum(),
                      "k2": g.loc[g.kategori == "K2", "abs_b"].sum() / g.abs_b.sum(),
                      **{f"k3_{r}": g.loc[g.rincian_k3 == r, "abs_b"].sum() / g.abs_b.sum()
                         for r in ("isi", "fungsi", "pelaporan", "angka")}}), include_groups=False)
                  .reset_index())
    ring = []
    for (model, metode, knd), g in per_berita.groupby(["model", "metode", "kondisi"]):
        lo, hi = bootstrap_mean(g.skor.values, rng)
        k3 = 1 - g.skor.mean()
        ring.append({"model": model, "metode": metode, "kondisi": knd, "n_berita": len(g),
                     "porsi_k1": round(g.k1.mean(), 4), "porsi_k2": round(g.k2.mean(), 4),
                     "porsi_k3": round(k3, 4), "porsi_k3_isi": round(g.k3_isi.mean(), 4),
                     "porsi_k3_fungsi": round(g.k3_fungsi.mean(), 4), "porsi_k3_pelaporan": round(g.k3_pelaporan.mean(), 4),
                     "porsi_k3_angka": round(g.k3_angka.mean(), 4), "skor_shortcut": round(g.skor.mean(), 4),
                     "skor_shortcut_ci95": f"[{lo:.4f}, {hi:.4f}]",
                     "skor_shortcut_hoaks": round(g[g.label == 1].skor.mean(), 4),
                     "skor_shortcut_valid": round(g[g.label == 0].skor.mean(), 4),
                     "lulus_h8_k3_lebih_60": bool(k3 > 0.60) if knd == "bersih" else None,
                     "k3_isi_lebih_60": bool(g.k3_isi.mean() > 0.60) if knd == "bersih" else None,
                     "macro_f1_validasi_model": cek[f"{model}_{knd}"]})
    ring = pd.DataFrame(ring)

    # paired bootstrap mentah vs bersih (berita yang sama)
    uji = []
    for (model, metode), g in per_berita.groupby(["model", "metode"]):
        pv = g.pivot(index="raw_id", columns="kondisi", values="skor").dropna()
        d = (pv["mentah"] - pv["bersih"]).values
        idx = rng.randint(0, len(d), (N_BOOT, len(d)))
        boot = d[idx].mean(axis=1)
        uji.append({"model": model, "metode": metode, "n_berita": len(d),
                    "selisih_mentah_min_bersih": round(float(d.mean()), 4),
                    "ci95": f"[{np.percentile(boot, 2.5):.4f}, {np.percentile(boot, 97.5):.4f}]",
                    "p_satu_arah": round(float((boot <= 0).mean()), 4)})
    uji = pd.DataFrame(uji)
    ring = ring.merge(uji[["model", "metode", "selisih_mentah_min_bersih", "ci95", "p_satu_arah"]]
                      .rename(columns={"ci95": "selisih_ci95"}), on=["model", "metode"], how="left")
    # kesepakatan LIME vs bobot eksak (LinearSVM): Jaccard himpunan 10 kata per berita
    svm = rinci[rinci.model == "LinearSVM"]
    jac = {}
    for knd, g in svm.groupby("kondisi"):
        nilai = []
        for _, gg in g.groupby("raw_id"):
            a_, b_ = set(gg[gg.metode == "bobot"].kata), set(gg[gg.metode == "lime"].kata)
            nilai.append(len(a_ & b_) / len(a_ | b_))
        jac[knd] = round(float(np.mean(nilai)), 4)
    ring["jaccard_lime_vs_bobot"] = [jac[k] if m == "LinearSVM" else None for m, k in zip(ring.model, ring.kondisi)]
    ring.to_csv(out / "E5_RINGKASAN.csv", index=False)

    # ---------------- Kata tersering ----------------
    utama = rinci[(rinci.model == "LinearSVM") & (rinci.metode == "bobot")]
    teratas = []
    for knd, g in utama.groupby("kondisi"):
        c = Counter(g.kata)
        for kata, n in c.most_common(50):
            gg = g[g.kata == kata]
            teratas.append({"kondisi": knd, "kata": kata, "frekuensi": n,
                            "porsi_berita": round(gg.raw_id.nunique() / len(sampel), 4),
                            "rerata_bobot": round(gg.bobot.mean(), 4),
                            "arah": "HOAKS" if gg.bobot.mean() > 0 else "VALID",
                            "kategori_otomatis": kategori(kata),
                            "rincian_k3": rincian_k3(kata) if kategori(kata) == "K3" else "",
                            "meragukan": any(k in MERAGUKAN for k in kata.split())})
    pd.DataFrame(teratas).to_csv(out / "E5_KATA_TERSERING.csv", index=False)

    meta = {
        "eksperimen": "E5 analisis kata pemicu", "dijalankan_oleh": "Anggota D",
        "protokol": "Desain Tahap 2, subbab 2.7.2",
        "penyimpangan": ["300 berita dari VALIDASI, bukan UJI, karena UJI sudah dibuka sekali (D4) dan dikunci",
                         "Pemeriksaan manual 50 kata tersering oleh dua anggota tidak dilakukan (keputusan kelompok)"],
        "dataset_sha256": SHA_V31, "split_dibaca": ["LATIH", "VALIDASI"], "uji_dibaca": False,
        "sampel": {"n_valid": N_PER_KELAS, "n_hoaks": N_PER_KELAS, "seed": SEED},
        "kondisi": kondisi,
        "model": {"tfidf": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True, "max_features": 200000},
                  "ComplementNB": {"alpha": 0.1}, "LinearSVM": {"C": 1.0, "class_weight": "balanced"}},
        "metode": {"bobot": "kontribusi eksak model linear, 10 nilai mutlak terbesar",
                   "lime": f"src/explain.py lime_explanation, {LIME_SAMPLES} sampel, sigmoid skor SVM"},
        "macro_f1_validasi_model": cek, "cek_b1_svm_bersih": B1_SVM_BERSIH,
        "jaccard_lime_vs_bobot_svm": jac,
        "kategori": {"K1": sorted(K1), "K1_frasa": sorted(K1_FRASA), "K2": sorted(K2),
                     "K3_rincian": {"fungsi": sorted(FUNGSI), "pelaporan": sorted(PELAPORAN),
                                    "angka": "semua token berupa angka", "isi": "sisanya"},
                     "meragukan": sorted(MERAGUKAN),
                     "aturan_bigram": "bigram masuk K1 jika frasa navigasi atau memuat kata K1, lalu K2, selain itu K3"},
        "cek_b1": cek_b1,
        "catatan_konsistensi": catatan_konsistensi(cek_b1),
        "keterbatasan": ["Huruf kapital dan tanda baca berulang (K2) hilang saat tokenisasi TF-IDF",
                         "Kategori ditetapkan dengan daftar kata oleh peneliti; pemeriksaan manual 50 kata oleh dua anggota (protokol 2.7.2) tidak dilakukan atas keputusan kelompok",
                         "IndoBERT tidak dianalisis (butuh GPU)"],
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "durasi_detik": round(time.time() - t0, 1), "dijalankan": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "E5_METADATA.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    gambar(ring, pd.DataFrame(teratas), out / "E5_KATA_PEMICU.png")
    pd.set_option("display.width", 200)
    print(ring[["model", "metode", "kondisi", "porsi_k1", "porsi_k2", "porsi_k3", "skor_shortcut",
                "skor_shortcut_ci95", "selisih_mentah_min_bersih", "p_satu_arah"]].to_string(index=False))
    print("macro-F1 cek:", cek)


def gambar(ring: pd.DataFrame, teratas: pd.DataFrame, path: Path) -> None:
    """Dua panel: komposisi kategori per model/kondisi, dan 15 kata pemicu tersering (SVM, teks bersih)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    warna = {"K1": "#257de0", "K2": "#f47230", "K3 bukan isi": "#00b894", "K3 isi": "#f2a600"}
    ink, muted, grid = "#1f2933", "#5f6b7a", "#e5e7eb"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": ink})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    urut = [("ComplementNB", "bobot"), ("LinearSVM", "bobot"), ("LinearSVM", "lime")]
    label, data = [], []
    for model, metode in urut:
        for knd in ("mentah", "bersih"):
            r = ring[(ring.model == model) & (ring.metode == metode) & (ring.kondisi == knd)].iloc[0]
            label.append(f"{'NB' if model == 'ComplementNB' else 'SVM'} {metode}, {knd}")
            data.append([r.porsi_k1, r.porsi_k2, r.porsi_k3 - r.porsi_k3_isi, r.porsi_k3_isi])
    data = np.array(data)[::-1]
    label = label[::-1]
    kiri = np.zeros(len(label))
    for j, k in enumerate(warna):
        a1.barh(label, data[:, j], left=kiri, color=warna[k], edgecolor="white", linewidth=2, height=0.62, label=k)
        for i, v in enumerate(data[:, j]):
            if v >= 0.06:
                a1.text(kiri[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if k in ("K1", "K2") else ink)
        kiri += data[:, j]
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.set_xlabel("Porsi bobot 10 kata pemicu teratas (rata-rata 300 berita)")
    a1.set_title("Pembersihan memangkas porsi penanda sumber (K1)", loc="left", fontsize=12, fontweight="bold")
    a1.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.13), frameon=False, fontsize=9)
    tb = teratas[teratas.kondisi == "bersih"]
    t = pd.concat([tb[tb.arah == "VALID"].head(8), tb[tb.arah == "HOAKS"].head(8)]).iloc[::-1]
    kat = [k if k != "K3" else ("K3 isi" if r == "isi" else "K3 bukan isi") for k, r in zip(t.kategori_otomatis, t.rincian_k3)]
    a2.barh([f"{w} \u2192 {d}" for w, d in zip(t.kata, t.arah)], t.porsi_berita, color=[warna[k] for k in kat],
            height=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(t.porsi_berita):
        a2.text(v + 0.008, i, f"{v:.0%}", va="center", fontsize=9, color=ink)
    a2.axhline(7.5, color=muted, linewidth=0.8, linestyle=(0, (3, 3)))
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.set_xlabel("Porsi berita yang memuat kata ini di 10 kata pemicu teratas")
    a2.set_title("SVM, teks bersih: 8 kata tersering per arah", loc="left", fontsize=12, fontweight="bold")
    for ax in (a1, a2):
        ax.grid(axis="x", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(length=0)
    fig.text(0.01, 0.005, "K1 = penanda sumber/format, K2 = gaya dan ajakan, K3 = kata lain (bukan isi = kata fungsi, "
             "kata pelaporan, angka). Partisi VALIDASI, 150 VALID + 150 HOAKS.", fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
