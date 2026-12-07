# Pencarian Gambar–Teks Lintas Bahasa pada SEA-VL Indonesian Subset

IF25-40304 Pembelajaran Mesin Multimodal · Ganjil 2026/2027 · **Kelompok 09 (vegapunk)**
Dosen pengampu: I Wayan Wiprayoga Wisesa

Proyek akhir (M0–M4): mencari gambar dari caption bahasa Indonesia (dan sebaliknya)
memakai encoder pra-latih yang **dibekukan**. Tidak ada pelatihan model, semuanya
berjalan di **CPU**.

## Anggota dan peran

| # | Nama | NIM | Peran |
|---|---|---|---|
| 1 | Silvia | 123140133 | Data dan Etika Data |
| 2 | Atalie Salsabila | 123140027 | Baseline dan Pipeline |
| 3 | Riyan Sandi Prayoga | 123140176 | Eksperimen Penyejajaran/Fusi |
| 4 | Muhammad Rafly Yahya Ramadhan | 123140148 | Evaluasi dan Uji Kasus Sulit |
| 5 | Tri Putri Sormin | 123140013 | Integrasi dan Koordinasi |

## Metode final (dikunci untuk test privat)

**V1b + CSLS (K = 10)**, satu arah `teks_ID->gambar`:

1. Caption Indonesia diterjemahkan ke Inggris dengan `facebook/nllb-200-distilled-600M`
   (`num_beams=4`, `max_new_tokens=160`, `max_length=200`).
2. Teks Inggris di-embed oleh menara teks CLIP asli, gambar oleh `clip-ViT-B-32`
   (`sentence-transformers/clip-ViT-B-32`, beku).
3. Skor kosinus dikoreksi dengan CSLS (K = 10) untuk mengurangi hubness.
4. Top-10 gambar per query ditulis ke CSV.

Test **tidak** dipakai untuk menyetel apa pun. Skor test tidak kami hitung karena kunci
jawaban dipegang dosen pengampu.

## Hasil pada val (N = 275, teks ID → gambar)

| Varian | R@1 |
|---|---|
| V0 baseline (CLIP multibahasa) | 0,196 |
| V1b terjemahan NLLB | 0,309 |
| V1b + CSLS (K = 10), metode final | 0,342 |

Metrik lengkap (R@1/5/10, mAP@10), per kategori, dan interval kepercayaan ada di laporan
ringkasan dan di folder `hasil/` tiap milestone. Recall dan mAP dihitung dari `val.csv`;
perbandingan random vs grouped split ada di `M4/`.

## Struktur repositori

```
M0/  cek_bundel.ipynb            pemeriksaan bundel data
M1/  m1_baseline.ipynb           baseline V0 (+ hasil/, README di readme.md)
M2/  m2_varian.ipynb             varian V0, V1, V2a, V2b, V2 (+ hasil/)
M3/  m3_kasus_sulit.ipynb        uji kasus sulit (+ hasil/, README.md)
M4/  m4_prediksi_test.ipynb      prediksi test privat + visualisasi hasil
     predict_test.py             skrip mandiri yang sama dengan notebook
     m4_split_exp.py             random vs grouped split (train + val)
     hasil/                      hasil_test.csv, terjemahan_test.csv
```

Penamaan: varian terjemahan NLLB bernama **V2b** di notebook M2 dan M3, dan **V1b** di
laporan. Keduanya sama.

## Prasyarat

- Python 3.10+ (dijalankan pada 3.12.10, Windows 11, CPU 12 core)
- `pip install numpy pandas torch transformers sentence-transformers matplotlib pillow gdown jupyter`
- Versi saat dijalankan: numpy 2.5.4, torch 2.15.0+cpu, sentence-transformers 6.3.0
- Model diunduh otomatis dari Hugging Face pada pemakaian pertama. NLLB-200 distilled
  600M berukuran sekitar 2–3 GB.
- Bundel data dari dosen tidak disertakan di repo (`bundle-mahasiswa/`: `train.csv`,
  `val.csv`, `images/`; dan `bundle-test.zip` untuk M4).

## Cara menjalankan ulang

Letakkan `bundle-mahasiswa/` di sebelah folder repo (atau ubah `DIR` di sel pertama
tiap notebook), lalu jalankan tiap notebook berurutan dengan *Run All*:

```
jupyter nbconvert --to notebook --execute M1/m1_baseline.ipynb
jupyter nbconvert --to notebook --execute M2/m2_varian.ipynb
jupyter nbconvert --to notebook --execute M3/m3_kasus_sulit.ipynb
```

M2 dan M3 memakai cache embedding val dari M1 (`val_img.npy`, `val_txt_id.npy`,
275 × 512), yang dibuat otomatis oleh M1. Terjemahan NLLB seluruh val butuh sekitar
30 menit di CPU.

### M4: prediksi test

```
gdown 1jP33ClKZx8S8FbkNPr46aJyRfrMrqnMy -O bundle-test.zip
python M4/predict_test.py --bundle bundle-test.zip --inspect   # cek isi bundel, tidak menulis hasil
python M4/predict_test.py --bundle bundle-test.zip --out hasil_test_kelompok_09.csv
python M4/predict_test.py --selftest .                         # uji inti metode pada val
```

Skrip memvalidasi keluarannya: 181 query × top-10 = 1.810 baris, kolom
`arah,query_id,rank,hasil_id`, id gambar ada di galeri (416 gambar). Pengajuan test hanya
boleh satu kali, jadi `--inspect` dijalankan lebih dulu. Notebook `M4/m4_prediksi_test.ipynb`
menjalankan alur yang sama dan membuat visualisasi top-5 untuk delapan query acak.

### M4: random vs grouped split

```
python M4/m4_split_exp.py . hasil_split
```

Membandingkan 20 split random dan 20 split grouped (kelompok dari duplikat gambar dengan
dHash ≤ 5, caption identik, dan kemiripan token Jaccard ≥ 0,8), seed 42–61.

## Seed dan determinisme

- Seed **42** untuk `random`, `numpy`, `torch`, dan bootstrap (1.000 resample).
- Split perbandingan memakai seed 42–61 (20 run per skema).
- Tidak ada pelatihan dengan gradient, dan embedding deterministik, sehingga hasil
  yang sama didapat pada CPU yang sama (selisih pembulatan kecil antar mesin mungkin
  muncul di digit ketiga).

## Aturan yang dipatuhi

- Encoder dibekukan; tidak ada data di luar bundel dari dosen.
- Hiperparameter dipilih dari `train.csv` dan `val.csv`; test privat tidak disentuh
  untuk penyetelan.
- Seluruh angka yang dilaporkan berasal dari eksekusi sendiri.
- CSLS bersifat transduktif: skor tiap query bergantung pada isi galeri (tanpa label).

## Atribusi data

Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan dari
SEACrowd/sea-vl_crowdsourcing, lisensi **CC BY-SA 4.0**
(https://creativecommons.org/licenses/by-sa/4.0/). Hasil turunan yang dibagikan memakai
lisensi yang sama.

Sitasi: Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a
Multicultural Vision-Language Dataset for Southeast Asia*, ACL.
