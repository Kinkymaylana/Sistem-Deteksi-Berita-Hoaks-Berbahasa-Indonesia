"""Membuat graphical abstract Kelompok 5 (SVG -> PNG dengan rsvg-convert).

Semua angka berasal dari folder results/ di repo:
  data & V3.1      : results/anggota_a/RINGKASAN_V31.json
  E3, E4           : results/anggota_a/E3_ABLATION_METRIK_VALIDASI.csv, E4_RINGKASAN_SELISIH.csv
  E1 di UJI, agen  : results/anggota_d/D4_UJI_SIGNIFIKANSI.csv, D4_UJI_RINGKASAN.csv, D4_UJI_AGEN_SISTEM.csv
  E2               : results/anggota_b/B2_E2_TEMPORAL_ANALYSIS.csv
Jalankan: python buat_graphical_abstract.py  (menghasilkan graphical_abstract.svg dan .png)
"""
import subprocess
from html import escape

W, H = 1800, 1060
FONT = "Inter, 'DejaVu Sans', sans-serif"
INK, MUTED, LINE, CARD = "#1f2933", "#5f6b7a", "#c9d1d9", "#f6f8fa"
GREEN, GREEN_BG = "#2e7d32", "#dff3e4"
RED, RED_BG = "#c0392b", "#fde2e1"
AMBER, AMBER_BG = "#b7791f", "#fff4d6"
BLUE, BLUE_BG = "#3b6fd4", "#e8f0fe"
out = []


def t(x, y, s, size=16, weight=400, fill=INK, anchor="start", extra=""):
    out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}" {extra}>{escape(s)}</text>')


def rect(x, y, w, h, fill="none", stroke=LINE, rx=12, sw=1.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, color=MUTED):
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2.5" marker-end="url(#ah)"/>')


def pill(x, y, w, label, fg, bg, size=14):
    rect(x, y, w, 30, fill=bg, stroke=fg, rx=15, sw=1.5)
    t(x + w / 2, y + 20, label, size=size, weight=600, fill=fg, anchor="middle")


def card_header(x, y, n, title):
    out.append(f'<circle cx="{x + 34}" cy="{y + 36}" r="17" fill="{INK}"/>')
    t(x + 34, y + 42, str(n), size=17, weight=700, fill="#ffffff", anchor="middle")
    t(x + 62, y + 43, title, size=21, weight=700)


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
out.append(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker></defs>')
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# Judul
t(40, 66, "Apakah detektor hoaks berbahasa Indonesia membaca isi berita, atau memakai jalan pintas?", 33, 700)
t(40, 104, "Sistem Deteksi Berita Hoaks Berbahasa Indonesia dengan Evaluasi Shortcut Learning  ·  Kelompok 5, "
   "Pengantar Sistem Pintar 2026, Magister Ilmu Komputer, Universitas Brawijaya", 17, 400, MUTED)

# Baris 1: lima tahap
cw, ch, gap, y0 = 316, 420, 35, 136
xs = [40 + i * (cw + gap) for i in range(5)]
for i, x in enumerate(xs):
    rect(x, y0, cw, ch, fill=CARD)
    if i < 4:
        arrow(x + cw + 4, y0 + ch / 2, x + cw + gap - 4, y0 + ch / 2)

# 1 Data
x = xs[0]
card_header(x, y0, 1, "Data")
t(x + 24, y0 + 86, "Kaggle: Indonesian Fact and", 16, 400, MUTED)
t(x + 24, y0 + 108, "Hoax Political News", 16, 400, MUTED)
t(x + 24, y0 + 162, "29.189", 40, 700)
t(x + 24, y0 + 188, "berita setelah seleksi", 16, 400, MUTED)
bx, by, bw = x + 24, y0 + 214, cw - 48
parts = [("CNN Indonesia", 9625, GREEN, 1.0), ("Tempo", 6586, GREEN, 0.75), ("Kompas", 4656, GREEN, 0.5),
         ("TurnBackHoax", 8322, RED, 1.0)]
total = sum(p[1] for p in parts)
cx = bx
for name, n, col, op in parts:
    w = bw * n / total
    out.append(f'<rect x="{cx:.1f}" y="{by}" width="{w - 2:.1f}" height="26" fill="{col}" fill-opacity="{op}"/>')
    cx += w
rows = [("CNN Indonesia", "9.625", GREEN), ("Tempo", "6.586", GREEN), ("Kompas", "4.656", GREEN),
        ("TurnBackHoax", "8.322", RED)]
for j, (name, n, col) in enumerate(rows):
    yy = by + 56 + j * 26
    t(bx, yy, name + (" (HOAKS)" if col == RED else " (VALID)"), 16, 400)
    t(bx + bw, yy, n, 16, 600, col, "end")
rect(x + 24, y0 + ch - 54, cw - 48, 34, fill=AMBER_BG, stroke=AMBER, rx=8, sw=1.2)
t(x + cw / 2, y0 + ch - 31, "Risiko: label identik dengan sumber", 15, 600, AMBER, "middle")

# 2 Pembersihan
x = xs[1]
card_header(x, y0, 2, "Pembersihan V3.1")
t(x + 24, y0 + 86, "Penanda yang membocorkan label", 16, 400, MUTED)
t(x + 24, y0 + 108, "dibuang dari teks:", 16, 400, MUTED)
for j, s in enumerate(["[SALAH] di judul hoaks", "Jakarta, CNN Indonesia --", "KOMPAS.com –", "Baca juga: …",
                       "Foto: KOMPAS.com/…"]):
    yy = y0 + 132 + j * 40
    rect(x + 24, yy, cw - 48, 30, fill="#ffffff", stroke=LINE, rx=6, sw=1)
    t(x + 38, yy + 21, s, 15, 500, RED, extra='text-decoration="line-through"')
t(x + 24, y0 + 352, "Berita VALID yang memuat", 16, 400, MUTED)
t(x + 24, y0 + 390, "10.855 → 0", 30, 700, GREEN)

# 3 Split
x = xs[2]
card_header(x, y0, 3, "Pembagian data")
bw = cw - 48


def split_bar(yy, title, segs):
    t(x + 24, yy, title, 16, 600)
    tot = sum(s[1] for s in segs)
    cx = x + 24
    for lab, n, col, txt in segs:
        w = bw * n / tot
        out.append(f'<rect x="{cx:.1f}" y="{yy + 12}" width="{w - 2:.1f}" height="28" fill="{col}"/>')
        cx += w
    cx = x + 24
    for lab, n, col, txt in segs:
        w = bw * n / tot
        cx += w
    return yy + 40


split_bar(y0 + 92, "Acak berstrata 80/10/10", [("LATIH", 23351, "#9aa5b1", ""), ("VAL", 2919, BLUE, ""),
                                                   ("UJI", 2919, INK, "")])
t(x + 24, y0 + 158, "LATIH 23.351", 14, 400, MUTED)
t(x + cw - 24, y0 + 158, "VAL 2.919 · UJI 2.919", 14, 400, MUTED, "end")
split_bar(y0 + 196, "Temporal (Kompas + TurnBackHoax)", [("L", 6944, "#9aa5b1", ""), ("V", 2288, BLUE, ""),
                                                            ("U", 3746, INK, "")])
t(x + 24, y0 + 262, "≤ 2020", 14, 400, MUTED)
t(x + 24 + bw * 6944 / 12978 + 4, y0 + 262, "2021", 14, 400, MUTED)
t(x + cw - 24, y0 + 262, "2022–2023", 14, 400, MUTED, "end")
rect(x + 24, y0 + 288, cw - 48, 116, fill="#ffffff", stroke=INK, rx=10, sw=1.5)
t(x + 40, y0 + 322, "UJI dikunci", 18, 700)
t(x + 40, y0 + 348, "SHA-256 data + 13 file kode/model,", 15, 400, MUTED)
t(x + 40, y0 + 370, "dibuka sekali setelah 5 keputusan", 15, 400, MUTED)
t(x + 40, y0 + 392, "kelompok dibekukan", 15, 400, MUTED)

# 4 Agen
x = xs[3]
card_header(x, y0, 4, "Agen hibrida")
layers = [("L0 Persepsi", "pembersihan yang sama"), ("L1 Reaktif", "penyaring + hoaks serupa"),
          ("L2 Deliberatif", "SVM + Platt + aturan Chow"), ("L3 Aktuator", "Streamlit + Jelaskan")]
for j, (a, b) in enumerate(layers):
    yy = y0 + 74 + j * 62
    rect(x + 24, yy, cw - 48, 46, fill="#ffffff", stroke=BLUE if j == 2 else LINE, rx=8, sw=1.5 if j == 2 else 1)
    t(x + 38, yy + 20, a, 15, 700)
    t(x + 38, yy + 38, b, 14, 400, MUTED)
    if j < 3:
        arrow(x + cw / 2, yy + 47, x + cw / 2, yy + 61)
t(x + 24, y0 + 334, "Tiga keputusan berbasis biaya:", 15, 600, MUTED)
pill(x + 24, y0 + 344, 128, "HOAKS", RED, RED_BG)
pill(x + cw - 24 - 128, y0 + 344, 128, "VALID", GREEN, GREEN_BG)
pill(x + 24, y0 + 380, cw - 48, "PERLU VERIFIKASI", AMBER, AMBER_BG)

# 5 Evaluasi
x = xs[4]
card_header(x, y0, 5, "Evaluasi")
items = [("E1", "teks mentah vs bersih"), ("E2", "lintas waktu"), ("E3", "fitur gaya saja"),
         ("E4", "panjang disamakan"), ("", "judul saja"), ("D5", "apple-to-apple, 3 makalah"),
         ("UJI", "final, 7 run, sekali buka")]
for j, (a, b) in enumerate(items):
    yy = y0 + 92 + j * 32
    t(x + 24, yy, a, 15, 700, BLUE if a == "UJI" else INK)
    t(x + 70, yy, b, 15, 400)
rect(x + 24, y0 + 316, cw - 48, 58, fill="#ffffff", stroke=LINE, rx=8, sw=1.2, dash="5 4")
t(x + 38, y0 + 340, "Lanjutan: E5 kata pemicu,", 14, 400, MUTED)
t(x + 38, y0 + 362, "E6 lintas dataset", 14, 400, MUTED)
t(x + 24, y0 + 400, "macro-F1 + CI 95%, paired bootstrap, ECE", 14, 600, MUTED)

# Baris 2: temuan
ty = 600
t(40, ty, "Temuan utama", 24, 700)
fw, fgap, fy, fh = 546, 41, ty + 20, 340
finds = [
    (RED, RED_BG, "Jalan pintas gaya dan panjang itu nyata", "0,956",
     "macro-F1 dari 5 fitur gaya saja, tanpa membaca isi berita",
     ["Panjang berita disamakan: macro-F1 SVM turun 0,017", "dan NB turun 0,018 (keduanya p < 0,001)"]),
    (GREEN, GREEN_BG, "Penanda sumber sudah tertutup oleh V3.1", "p = 0,113",
     "di UJI, pembersihan tidak lagi menurunkan skor SVM (Δ 0,001)",
     ["NB masih bergantung pada penanda:", "Δ 0,008 (p < 0,001)"]),
    (BLUE, BLUE_BG, "Agen tetap andal pada data yang dikunci", "0,994",
     "macro-F1 di UJI, dengan ECE 0,0023",
     ["2 dari 2.087 berita asli dituduh hoaks", "SVM lintas waktu: 0,995 (2021) → 0,983 (2022–2023)"]),
]
for i, (col, bg, title, big, sub, lines) in enumerate(finds):
    x = 40 + i * (fw + fgap)
    rect(x, fy, fw, fh, fill=bg, stroke=col, rx=14, sw=2)
    t(x + 28, fy + 48, title, 22, 700, col)
    t(x + 28, fy + 140, big, 64, 700, INK)
    t(x + 28, fy + 180, sub, 17, 500, INK)
    out.append(f'<line x1="{x + 28}" y1="{fy + 212}" x2="{x + fw - 28}" y2="{fy + 212}" stroke="{col}" stroke-opacity="0.35" stroke-width="1.5"/>')
    for j, s in enumerate(lines):
        t(x + 28, fy + 248 + j * 28, s, 17, 400, INK)

t(40, H - 28, "Semua angka dari folder results/ di repo GitHub Kelompok 5. Partisi UJI dibuka satu kali pada 23 November 2026. "
   "Dataset: Kaggle (linkgish), versi V3.1.", 15, 400, MUTED)
out.append("</svg>")

open("graphical_abstract.svg", "w", encoding="utf-8").write("\n".join(out))
subprocess.run(["rsvg-convert", "-w", str(W * 2), "-o", "graphical_abstract.png", "graphical_abstract.svg"], check=True)
print("ok")
