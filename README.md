# Tugas 3 - Penerapan Metode Pengolahan Dataset (Kelompok 13)

Mata kuliah **Advanced Artificial Intelligence** - S2 PJJ Informatika, Universitas AMIKOM Yogyakarta
Dosen: Dr. Mohamad Ilyas Abas, M.Kom - Tenggat di Waskita: **Sabtu, 26 Desember 2026, pukul 23.59**

## Materi Kelompok 13

**Klasifikasi Komentar YouTube untuk Identifikasi Promosi Judi Online**

- [Demo Model B dan Knowledge Base](https://robilprogramer.github.io/saring-komentar/) dan [presentasi di browser](https://robilprogramer.github.io/saring-komentar/presentasi.html)
- [Unduh laporan PDF](https://github.com/robilprogramer/ai-kelompok-13/raw/main/Tugas%203%20Penerapan%20Metode%20-%20Kelompok%2013.pdf) atau [versi Word](https://github.com/robilprogramer/ai-kelompok-13/raw/main/Tugas%203%20Penerapan%20Metode%20-%20Kelompok%2013.docx)
- [Notebook presentasi](Presentasi_Kelompok_13.ipynb), [panduan demo](Pemeriksaan_Tugas.md) dan [kode QR](QR-Saring-Komentar.png)
- [Perbandingan model](eksperimen_svm/README.md), [evaluasi KB](eksperimen_svm/kb_b/README.md) dan [katalog aturan](eksperimen_svm/kb_b/katalog.csv)

Model B memakai **25.806 komentar latih**. Normalisasi aktif secara bawaan. Apriori menghasilkan 21 aturan, 14 di antaranya kuat. P001 meminta tinjauan apabila kata utuh *login* dan *gacor* muncul bersama.

### Pengujian pada 4.797 komentar YouTube baru

| Keputusan | Akurasi | F1-macro | Recall | Promosi terlewat | Normal ditandai |
|---|---:|---:|---:|---:|---:|
| Model B tanpa aturan | 99,62% | 98,93% | 97,86% | 10 | 8 |
| Model B dan KB lama | 99,00% | 97,23% | 97,86% | 10 | 38 |
| Model B dan KB terbarui | 99,58% | 98,82% | 98,07% | 9 | 11 |

Antrean R1–R3 memuat 458 dari 467 promosi dan 11 komentar normal. Dibanding SVM saja, moderator mendapat satu promosi tambahan dan tiga komentar normal tambahan. SVM memberikan label dan aturan menentukan prioritas. R0 diperiksa terpisah. Hasil pada simulasi konteks masih terbatas dengan F1-macro antrean 64,62% pada 199 contoh yang dapat dinilai.

### Menjalankan demo

Tanpa Python, unduh [HTML mandiri](https://github.com/robilprogramer/ai-kelompok-13/raw/main/eksperimen_svm/kb_b/demo_model_b.html) dan buka di browser. Pilih **Ejaan diubah** dan matikan atau aktifkan normalisasi. Gunakan **Manajemen Knowledge Base** untuk menguji draf dan mengatur status aturan. Perubahan serta catatan evaluasi disimpan di browser. Ekspor kasus hanya jika aman membagikan isi komentar.

Untuk Python 3.12 di Windows, jalankan dari folder utama. Data NLTK diunduh saat penggunaan pertama. Muat hanya model tepercaya.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-teruji.txt
.\.venv\Scripts\python.exe -m pip install ipykernel matplotlib-inline
.\.venv\Scripts\python.exe -X utf8 demo_model_b.py --interaktif
.\.venv\Scripts\python.exe -X utf8 -m unittest -q test_kbs test_ketahanan test_apriori_model_b
```

Klik dua kali **Demo Kelompok 13.cmd** untuk menjalankan antarmuka teks. Notebook memakai kernel dari lingkungan Python tersebut. Semua model dan metrik untuk presentasi sudah tersedia di repo.

### Reproduksi pelatihan dan pengujian

Dataset awal berasal dari [yaemico versi 3](https://www.kaggle.com/datasets/yaemico/judionline/versions/3). Unduh [kyyyy8 versi 2](https://www.kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube/versions/2) dan simpan arsip asli sebagai `eksperimen_svm/kyyyy8_v2.zip`. Arsip tambahan dan CSV yang memuat teks baru tetap lokal. Model B tidak menggunakan data augmentasi. Model C menjadi pembanding.

Dengan Node.js dan Python tersedia, jalankan perintah berikut untuk mengulang eksperimen. Perintah ini memperbarui artefak lokal. Hasil perbandingan tersedia di `eksperimen_svm/metrik.csv` dan `eksperimen_svm/kb_b/metrik.csv`.

```powershell
.\.venv\Scripts\python.exe -X utf8 retraining_svm.py
.\.venv\Scripts\python.exe -X utf8 bandingkan_svm.py
.\.venv\Scripts\python.exe -X utf8 apriori_model_b.py
```

Untuk menerbitkan demo versi B, gunakan `eksperimen_svm/kb_b/demo_model_b.html` sebagai `index.html` pada [repo GitHub Pages](https://github.com/robilprogramer/saring-komentar). Salin `Presentasi_Kelompok_13.html` sebagai `presentasi.html`. Versi di `demo_web/index.html` adalah arsip A untuk uji ketahanan awal.

### Reproduksi tahap awal

Eksperimen awal memakai 6.616 data latih dan 1.654 data uji. Versi Python awal mencapai akurasi 98,55% tanpa normalisasi. Skrip berikut mempertahankan jalur evaluasi A.

```powershell
.\.venv\Scripts\python.exe tugas3_pipeline.py --ulang
.\.venv\Scripts\python.exe kbs.py --siapkan
.\.venv\Scripts\python.exe kbs.py --evaluasi
.\.venv\Scripts\python.exe demo_web/ekspor.py
.\.venv\Scripts\python.exe uji_ketahanan.py
```

## Isi penugasan

Slide dosen "Tugas Mata Kuliah AI" poin 3 meminta: *"Buat pengolahan dataset dengan metode yang sesuai, bisa berupa
model regresi, klasifikasi, klastering, dan asosiasi."*

Di kelas 10 Desember 2026 dosen menegaskan (rekaman kelas Pak Ferry, menit 77 dan 106):
- Tugas 3 dikerjakan **sampai penerapan metode** pada dataset hasil Tugas 2.
- Source code lengkap (import library, load dataset, preprocessing, pemodelan, evaluasi metrik, knowledge base)
  dipresentasikan pada **Tugas 4**, tanpa PPT, dan satu orang dari kelompok wajib hadir.
- **UAS** berupa paper dari pendahuluan sampai kesimpulan.

Karena label yang diprediksi berupa kelas, klasifikasi dijadikan metode utama. Regresi, klastering, dan asosiasi
tetap dijalankan sebagai pembanding dan pelengkap.

## Berkas utama

| Berkas | Isi |
| --- | --- |
| `Tugas 3 Penerapan Metode - Kelompok 13.pdf` | Laporan untuk dikumpulkan |
| `Tugas 3 Penerapan Metode - Kelompok 13.docx` | Versi yang bisa diedit (format sama dengan laporan Tugas 2) |
| `praolahan.py` | Pra-pemrosesan Tugas 2 yang diulang (10.230 menjadi 8.270 komentar) dan pembagian data 80:20 |
| `tugas3_pipeline.py` | Klasifikasi, regresi, klastering, asosiasi, dan evaluasinya |
| `indobert_pipeline.py` | Model jaringan saraf IndoBERT (embedding beku dan fine-tuning) |
| `buat_grafik.py`, `laporan_tools.py`, `buat_laporan.py` | Pembuat grafik dan laporan |
| `dataset/` | Dataset mentah (Kaggle yaemico/judionline v3) dan hasil pra-pemrosesan |
| `bukti/` | Seluruh angka hasil: metrik, matriks konfusi, itemset, aturan asosiasi, fitur menonjol |
| `grafik/` | Sebelas grafik laporan (PNG) |
| `model/` | Model arsip. Bobot IndoBERT fine-tuning tidak tersedia dalam folder ini |

## Skrip tambahan untuk arsip Tugas 3

```bash
pip install -r requirements.txt          # tambahkan torch dan transformers untuk IndoBERT
python indobert_pipeline.py              # opsional, sekitar 30 menit di CPU (--hanya-embedding untuk bagian embedding saja)
python buat_grafik.py                    # grafik ke folder grafik/
python buat_laporan.py                   # memakai sampul laporan yang tersedia
```

Skrip tambahan ini menulis ke lokasi arsip. Simpan salinan sebelum membuat laporan ulang. Ekspor kembali ke PDF di Word setelah memeriksa hasil.

## Ringkasan arsip Tugas 3 (data uji, 1.654 komentar)

| Model | Akurasi | F1-macro | F1 promosi | AUC |
| --- | --- | --- | --- | --- |
| SVM (LinearSVC) | 0,9855 | 0,9830 | 0,9764 | 0,9973 |
| Regresi logistik | 0,9843 | 0,9815 | 0,9743 | 0,9976 |
| IndoBERT fine-tuning (3 epoch, terbaik epoch 2) | 0,9837 | 0,9807 | 0,9730 | 0,9937 |
| JST (MLP) | 0,9825 | 0,9794 | 0,9714 | 0,9969 |
| Random forest | 0,9807 | 0,9771 | 0,9681 | 0,9946 |
| Naive Bayes | 0,9716 | 0,9669 | 0,9545 | 0,9947 |
| K-NN | 0,9595 | 0,9525 | 0,9342 | 0,9917 |
| Decision tree | 0,9468 | 0,9376 | 0,9136 | 0,9371 |
| IndoBERT embedding + regresi logistik | 0,9105 | 0,8964 | 0,8582 | 0,9664 |

Model terbaik pada eksperimen awal adalah **SVM (LinearSVC)** pada fitur karakter TF-IDF (2-5 gram), F1-macro 0,9830 pada data uji.
Fine-tuning IndoBERT (27,8 menit di CPU) mencapai F1-macro 0,9807, jadi model klasik tetap lebih praktis untuk dataset ini.

- Fitur karakter TF-IDF mengalahkan fitur kata: F1-macro validasi silang 0,9789 lawan 0,9585.
- Regresi: logistik MAE 0,065, R2 0,925; linear (Ridge) MAE 0,100, R2 0,894, dengan 40,1% prediksi di luar 0-1.
- Klastering: silhouette K-Means tertinggi hanya 0,067 dan ARI mendekati nol, jadi klaster tidak mengikuti label.
- Asosiasi: 19 aturan berkonsekuen JUDOL, misalnya {alexis17} dengan confidence 1,000 dan lift 3,24.

## Arsip sebelum pelatihan ulang

- `bukti/04_fitur_menonjol.json`: potongan karakter berkoefisien terbesar pada regresi logistik.
- `bukti/07_aturan_asosiasi.csv`: aturan JIKA-MAKA hasil Apriori (support, confidence, lift).
- `model/model_klasifikasi_terbaik.joblib`: model terbaik beserta vektornya, siap dipanggil untuk prediksi.

Aturan dalam arsip di atas diperoleh dari seluruh data dan hanya untuk eksplorasi. Skrip `kbs.py` mempertahankan Model A untuk reproduksi tahap awal. Gunakan `demo_model_b.py` untuk sistem terbaru. Hasil demonstrasi dan naskah tersedia melalui tautan di bagian awal.

## Anggota Kelompok 13

Robil (26.55.1969), Hendrik J Mendrofa (26.55.1032), Mohammad Fathan (26.55.1073),
Figo Briadi Dinis Machado (26.55.1948), Riza Noor Ferdiyan (26.55.1981)
