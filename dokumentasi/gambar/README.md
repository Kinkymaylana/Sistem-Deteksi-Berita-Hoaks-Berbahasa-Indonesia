# Gambar proyek

| Gambar | Sumber yang bisa diedit | Cara membuat ulang | Dipakai di |
|---|---|---|---|
| `graphical_abstract.png` | `graphical_abstract.svg`, dibuat oleh `buat_graphical_abstract.py` | `python buat_graphical_abstract.py` (butuh `rsvg-convert` dan font Inter) | README, slide Progres 4, paper |
| `arsitektur_agen.png` | `arsitektur_agen.dot` | `dot -Tpng -Gdpi=170 arsitektur_agen.dot -o arsitektur_agen.png` | README bagian 4, paper bab III |
| `metodologi_eksperimen.png` | `metodologi_eksperimen.dot` | `dot -Tpng -Gdpi=170 metodologi_eksperimen.dot -o metodologi_eksperimen.png` | README bagian 7, paper bab III |

Semua angka di `graphical_abstract` berasal dari folder `results/`. Jika ada angka yang berubah, ubah di `buat_graphical_abstract.py`, lalu buat ulang gambarnya. Jangan mengedit PNG secara langsung.

Graphical abstract juga bisa diedit di Inkscape atau Figma dengan membuka file `.svg`.
