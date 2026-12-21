# Tugas 3 - Penerapan Metode Pengolahan Dataset (Kelompok 13)

Mata kuliah **Advanced Artificial Intelligence** - S2 PJJ Informatika, Universitas AMIKOM Yogyakarta
Dosen: Dr. Mohamad Ilyas Abas, M.Kom - Tenggat di Waskita: **Sabtu, 26 Desember 2026, pukul 23.59**

## Mulai dari sini

**[Buka demo Saring Komentar](https://robilprogramer.github.io/saring-komentar/)** · [Sumber demo publik](https://github.com/robilprogramer/saring-komentar)

[Unduh kode QR untuk presentasi](QR-Saring-Komentar.png)

### Menunjukkan cara kerja aturan saat presentasi

1. Buka [Manajemen Knowledge Base](https://robilprogramer.github.io/saring-komentar/#kelola). Bandingkan hasil **Sebelum pengaturan** dengan **Dengan aturan aktif** pada komentar “silahkan login dijamin pasti gacor”.
2. Matikan dan aktifkan P001. SVM tetap memprediksi normal dengan margin −0,3001. Kombinasi kata utuh **login DAN gacor** meminta tinjauan manual sehingga R4 menjadi R3. Ini contoh aturan manual, belum divalidasi oleh pakar independen.
3. Gunakan **Tambah aturan**, pilih DAN atau ATAU, lalu **Uji draf** sebelum menyimpan. Aturan pakar hanya menambah permintaan tinjauan. Prioritas tinggi R1 tetap memerlukan SVM positif dan aturan Apriori kuat. Di luar cakupan model tetap R0.
4. Buka **Apriori** dan cari “menang”. Angka support, confidence, dan lift berasal dari data latih. Anda dapat mematikan aturan untuk simulasi tanpa mengubah hasil penambangan.
5. Di halaman pemeriksaan, pilih **Catat salah prediksi** hanya jika label biner SVM keliru. Periksa koreksi yang ditawarkan dan simpan. [Catatan evaluasi](https://robilprogramer.github.io/saring-komentar/#kasus) menyimpan keputusan awal dan memungkinkan pengujian ulang sesuai konfigurasi saat ini.

Perubahan pengunjung dan catatan tersimpan di browser masing-masing. **Ekspor aturan** memuat aturan pakar serta ID Apriori yang dinonaktifkan, tanpa isi catatan. **Impor aturan** meminta konfirmasi sebelum mengganti konfigurasi lokal. **Ekspor kasus JSON** memuat teks komentar, jadi periksa kerahasiaannya sebelum berbagi. Penghapusan data browser dapat menghilangkan perubahan.

Program Python dan notebook mempertahankan evaluasi asli. Lapisan aturan pakar berada di aplikasi web. Untuk mengubah aturan awal bagi pengunjung baru, edit `demo_web/aturan_pakar.json` dan ekspor ulang. Uji hasil ekspor dengan `node --test demo_web/uji_web.cjs`. Konfigurasi yang sudah disimpan di browser tetap didahulukan.

Pilih contoh atau ketik komentar untuk melihat prediksi SVM, aturan Apriori yang cocok dan rekomendasi moderator. Inferensi berjalan di browser pengguna. Untuk cadangan tanpa jaringan, buka `demo_web/index.html` dari salinan lokal.

1. Baca [pemeriksaan empat poin dan naskah presentasi](Pemeriksaan_Tugas.md).
2. Buka [kode dan hasil dalam HTML](Presentasi_Kelompok_13.html) atau [notebook yang bisa dijalankan](Presentasi_Kelompok_13.ipynb).
3. Untuk menjalankan versi Python di Windows setelah menyiapkan lingkungan, klik dua kali **Demo Kelompok 13.cmd**. Enam contoh tampil lebih dulu. Ketik komentar sendiri dan tekan Enter. Tekan Enter tanpa teks untuk mengakhiri.

Perintah PowerShell dari direktori proyek jika menggunakan lingkungan yang sudah disiapkan

```powershell
.\.venv\Scripts\python.exe kbs.py --demo
.\.venv\Scripts\python.exe kbs.py --teks "Semoga tim Indonesia menang di final besok"
.\.venv\Scripts\python.exe kbs.py --evaluasi
.\.venv\Scripts\python.exe -m unittest -v test_kbs
```

### Menyiapkan komputer lain

Gunakan Python 3.12. Aktifkan internet saat memasang paket dan menjalankan pra-pemrosesan pertama kali untuk mengunduh punkt_tab serta stopwords. Setelah itu data NLTK tersedia di `.nltk_data`. Folder `.venv` bersifat lokal dan tidak perlu disalin.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-teruji.txt
.\.venv\Scripts\python.exe kbs.py --demo
```

Notebook memerlukan kernel Python dengan `ipykernel` dan `matplotlib-inline`. Pilih interpreter `.venv` di VS Code atau Jupyter. Untuk menambahkan kernel pada instalasi baru, jalankan `.\.venv\Scripts\python.exe -m pip install ipykernel matplotlib-inline`.

### Mengulang eksperimen dari nol

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="2"
.\.venv\Scripts\python.exe tugas3_pipeline.py --ulang
.\.venv\Scripts\python.exe periksa_hasil.py
.\.venv\Scripts\python.exe kbs.py --siapkan
.\.venv\Scripts\python.exe kbs.py --evaluasi
```

Argumen `--ulang` menyimpan keluaran di `hasil_ulang/`. Tanpa argumen tersebut, skrip menulis ke folder laporan lama. Gunakan `--ulang` untuk menjaga arsip kelompok. Sumber utama demo adalah `hasil_ulang/model/model_klasifikasi_terbaik.joblib` dan `hasil_ulang/basis_pengetahuan.json`. Muat hanya model dari sumber tepercaya.

### Memperbarui demo publik

Setelah melatih model SVM dan membuat aturan, jalankan `.\.venv\Scripts\python.exe demo_web/ekspor.py` dengan Node.js tersedia. Ekspor mencocokkan prediksi dan keputusan JavaScript dengan Python pada data uji dan contoh tambahan. Untuk konfigurasi model yang berbeda, periksa juga isi penjelasan di `demo_web/template.html`.

Repo situs berada di folder `publik` pada komputer pengembang. Jika bekerja dari salinan baru, jalankan `git clone https://github.com/robilprogramer/saring-komentar.git publik` sekali. Untuk menerbitkan pembaruan, salin hanya `demo_web/index.html` ke `publik/index.html`, periksa perubahan, lalu commit dan push dari folder `publik`. GitHub Pages memakai direktori utama cabang `main`. Simpan dataset, laporan dan identitas anggota di repo privat.

Hasil baru memakai TF-IDF di dalam lipatan validasi dan memilih pemenang dari F1-macro validasi tujuh model. Dua model IndoBERT diverifikasi dari prediksi arsip. Angka validasi dan beberapa parameter dapat berbeda dari laporan awal. Bukti pengujian ada di `hasil_ulang/audit.json`, `hasil_ulang/evaluasi_kbs.json` dan `hasil_ulang/log.txt`.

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
python buat_laporan.py                   # butuh laporan Tugas 2 di folder induk sebagai templat sampul
```

Skrip tambahan ini menulis ke lokasi arsip. Templat sampul Tugas 2 tidak ada di paket. Demo tidak memerlukannya.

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

Model terbaik: **SVM (LinearSVC)** pada fitur karakter TF-IDF (2-5 gram), F1-macro 0,9830 pada data uji.
Fine-tuning IndoBERT (27,8 menit di CPU) mencapai F1-macro 0,9807, jadi model klasik tetap lebih praktis untuk dataset ini.

- Fitur karakter TF-IDF mengalahkan fitur kata: F1-macro validasi silang 0,9789 lawan 0,9585.
- Regresi: logistik MAE 0,065, R2 0,925; linear (Ridge) MAE 0,100, R2 0,894, dengan 40,1% prediksi di luar 0-1.
- Klastering: silhouette K-Means tertinggi hanya 0,067 dan ARI mendekati nol, jadi klaster tidak mengikuti label.
- Asosiasi: 19 aturan berkonsekuen JUDOL, misalnya {alexis17} dengan confidence 1,000 dan lift 3,24.

## Perbedaan bahan awal dan demo Tugas 4

- `bukti/04_fitur_menonjol.json`: potongan karakter berkoefisien terbesar pada regresi logistik.
- `bukti/07_aturan_asosiasi.csv`: aturan JIKA-MAKA hasil Apriori (support, confidence, lift).
- `model/model_klasifikasi_terbaik.joblib`: model terbaik beserta vektornya, siap dipanggil untuk prediksi.

Aturan dalam arsip di atas diperoleh dari seluruh data dan hanya untuk eksplorasi. Demo `kbs.py` membentuk aturan lagi dari 6.616 komentar latih, menghitung kontribusi fitur dari SVM sendiri, lalu menentukan prioritas tinjauan. Hasil demonstrasi dan naskah tersedia melalui tautan di bagian awal.

## Anggota Kelompok 13

Robil (26.55.1969), Hendrik J Mendrofa (26.55.1032), Mohammad Fathan (26.55.1073),
Figo Briadi Dinis Machado (26.55.1948), Riza Noor Ferdiyan (26.55.1981)
