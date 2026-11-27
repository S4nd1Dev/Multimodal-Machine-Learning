# M3 · Uji kasus sulit (Kelompok 09 · vegapunk)

IF25-40304 Pembelajaran Mesin Multimodal · Ganjil 2026/2027

Uji kasus sulit untuk sistem pencarian gambar dan teks pada SEA-VL subset Indonesia.
Encoder pra-latih dibekukan (hanya inferensi), CPU saja. Tidak ada pelatihan, tidak ada
penyetelan dari hasil, dan test set privat tidak disentuh.

## Isi folder

```
M3/
  m3_kasus_sulit.ipynb   notebook utama (uji otomatis, lima kasus rinci, keterwakilan data)
  hasil/                 keluaran: tabel CSV dan gambar
  cache/                 dibuat otomatis (embedding perturbasi)
  README.md              berkas ini
```

## Cara menjalankan

1. Siapkan bundel data dari dosen (`train.csv`, `val.csv`, folder `images/`). Atur `DIR` di
   awal notebook ke folder itu (bawaan: `../bundle-mahasiswa`).
2. Siapkan cache baseline `val_img.npy` dan `val_txt_id.npy` (embedding gambar dan caption
   Indonesia split val dari M1/M2, 275 × 512, sudah dinormalisasi L2). Letakkan di `M3/cache/`,
   atau atur `CACHE_BASE` ke folder cache M2 (bawaan: `../M2/cache`). Cache train bersifat opsional.
3. Pasang paket, lalu jalankan semua sel (Run All):

```
pip install numpy pandas torch transformers sentence-transformers matplotlib pillow
```

Model diunduh dari Hugging Face pada pemakaian pertama. NLLB-200 distilled 600M berukuran
besar (kira-kira 2 sampai 3 GB). Pengujian lima kasus lewat terjemahan dapat dimatikan dengan
`PAKAI_MT = False`.

## Yang dilakukan notebook

1. **Suite otomatis (297 pasangan).** Dari caption val dibuat versi yang salah dengan satu
   perubahan: objek (kontrol), atribut (warna), penanda budaya (wilayah), negasi (dengan →
   tanpa), dan relasi (kata arah dibalik). Sistem dianggap benar bila gambar lebih mirip
   dengan caption asli daripada caption yang diubah. Aturan perubahan ditetapkan sebelum
   melihat skor dan hanya dipakai untuk diagnostik. Sebagian kecil hasil perubahannya kurang
   gramatikal.
2. **Lima kasus rinci.** Satu gambar untuk tiap jenis (negasi, atribut, budaya, relasi,
   objek), dipilih secara acak dengan seed tetap, bukan dirancang manual. Probabilitas tiap
   kandidat dihitung sebagai softmax(100 × kosinus). Kasus diuji pada V0 (baseline M1) dan
   pada terjemahan NLLB (V1b di laporan). Gambar ditampilkan agar dapat diperiksa dengan mata.
3. **Uji lima arah.** Satu query dibandingkan dengan lima gambar kasus.
4. **Keterwakilan wilayah dan kategori** dari kata kunci caption (bukan anotasi wilayah).

## Keluaran di `hasil/`

| Berkas | Isi |
|---|---|
| `m3_suite_perturbasi.csv` | tiap pasangan: caption asli, caption diubah, skor, P(asli) |
| `m3_akurasi_per_tipe.csv`, `.png` | akurasi per jenis perubahan dengan CI95 bootstrap |
| `m3_lima_kasus.csv`, `.png` | lima kasus rinci: P(kandidat benar) dan P(pengecoh) |
| `m3_terjemahan_lima_kasus.csv` | hasil terjemahan NLLB untuk lima kasus |
| `m3_keterwakilan_wilayah.csv` | sebutan wilayah dalam caption |

## Ringkasan hasil (val, N = 275)

Suite otomatis: 188 dari 297 pasangan memilih caption asli (63,3%; acak 50%).

| Jenis | n | Akurasi |
|---|---|---|
| objek (kontrol) | 79 | 0,658 |
| negasi | 101 | 0,663 |
| budaya | 72 | 0,625 |
| relasi | 16 | 0,562 |
| atribut | 29 | 0,517 |

Selisih objek dan relasi (+0,096) belum meyakinkan (CI95 [−0,180; +0,371]). Rincian dan analisis
ada di laporan M3.

## Catatan penting

- **Penamaan.** Varian terjemahan NLLB bernama **V2b** di notebook ini dan **V1b** di laporan
  M2 dan M3. Keduanya sama.
- **Seed** 42 untuk `random`, `numpy`, `torch`, dan bootstrap (1000 resample). Embedding
  deterministik.
- **Tidak diuji di M3:** varian V3 (fusi dan CSLS).
- **Probabilitas** adalah softmax dengan skala logit 100, bukan probabilitas kebenaran yang
  terkalibrasi.

## Perangkat

CPU saja (tanpa GPU), Windows 11, 12 core, Python 3.12.10, numpy 2.5.4, torch 2.15.0+cpu,
sentence-transformers 6.3.0.

## Atribusi data

Data: SEA-VL Indonesian subset (KORIKA-AI/sea-vl_crowdsourcing_id), diturunkan dari
SEACrowd/sea-vl_crowdsourcing, lisensi CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). Hasil turunan yang dibagikan memakai
lisensi yang sama. Sitasi: Cahyawijaya et al. (2025), *Crowdsource, Crawl, or Generate?
Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL.
