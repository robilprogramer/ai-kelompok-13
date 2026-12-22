# Perbandingan SVM sebelum dan sesudah pelatihan ulang

Buka [perbandingan.html](perbandingan.html) langsung di browser. Semua model sudah disertakan. Pilih data uji, aktifkan atau matikan normalisasi, lalu masukkan komentar sendiri. Angka menunjukkan prediksi SVM tanpa Apriori atau aturan pakar.

## Keputusan eksperimen

**Model B layak diuji lebih lanjut.** Pada data YouTube tambahan, B dan C menangkap 457 dari 467 promosi saat normalisasi aktif. B salah menandai delapan komentar normal dan C sembilan. Selisih satu komentar belum cukup untuk memastikan keunggulan. B juga mendeteksi lebih banyak promosi pada uji tiga pola nama dan simulasi konteks. C memberikan F1-macro tertinggi pada variasi ejaan. Model lama tetap dipakai dalam aplikasi utama.

| Data dengan normalisasi | Baris bersama | F1-macro A | F1-macro B | F1-macro C |
|---|---:|---:|---:|---:|
| YouTube lama | 1.654 | 98,37% | 98,72% | 98,72% |
| YouTube baru | 4.797 | 86,12% | 98,93% | 98,87% |
| Variasi ejaan | 6.502 | 98,24% | 98,36% | 98,52% |
| Simulasi konteks | 199 | 51,55% | 59,68% | 55,28% |

Pada variasi ejaan, C menurunkan salah tanda dari 36 menjadi 8 dibanding A, tetapi menaikkan jumlah promosi terlewat dari 61 menjadi 73. Pada 196 promosi dengan pola nama yang disisihkan, recall A/B/C mencapai 37,76% / 83,67% / 82,14%. Ketika gaya karakter pada contoh yang sama diseragamkan dengan NFKC, recall turun menjadi 27,04% / 61,22% / 57,65%. Pengujian ini hanya mencakup kelas positif. Perubahan gaya huruf dan karakter lain dapat memengaruhi prediksi.

Pada contoh pengguna dengan ejaan tersamar, ketiga SVM masih menilai normal setelah normalisasi. P001 pada aplikasi dapat meminta tinjauan tambahan. Ketiga model juga salah menandai kalimat peringatan di demo. Kumpulkan data tentang konteks larangan, edukasi dan promosi tanpa nama sebelum penerapan. Hindari memilih model berdasarkan akurasi saja.

## Asal dan pemisahan data

Data tambahan berasal dari [kyyyy8, Dataset Komentar Judi Online di Youtube, versi 2](https://www.kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube/versions/2). Kaggle mencantumkan Apache 2.0. Penyedia menyatakan anotasi manual 0 untuk nonjudi dan 1 untuk judi. Definisi ini berpotensi lebih luas daripada promosi. Label sumber belum diaudit satu per satu. Gunakan berkas ZIP asli bernama `kyyyy8_v2.zip` di folder ini. Kolom teks dan label kedua CSV identik, sehingga hanya `dataset_komentar_all.csv` yang dipakai.

1. Dari 45.592 baris, ada 34.593 pasangan teks dan label unik. Filter panjang 10–70 karakter bersih dan kunci minimal lima karakter menyisakan 25.100. Penyaringan terhadap arsip, konflik dan duplikat menyisakan 24.184 kelompok.
2. Cadangkan 196 komentar yang memuat pola pstoto, surya88 atau timo4d setelah NFKC, huruf kecil dan penghapusan pemisah. Tidak ada kecocokan pola ini pada data latih. Ejaan lain dari nama yang sama masih mungkin ada. Dari sisanya, pisahkan 19.190 untuk latih dan 4.798 untuk uji secara terstratifikasi dengan seed 42. Tidak ada metadata pembagian per kanal atau video.
3. A memuat artefak lama. B melatih ulang TF-IDF dan LinearSVC dengan 6.616 baris lama ditambah 19.190 baris baru. C memakai data B dan 12.545 variasi buatan hanya dari data latih. Huruf diganti angka, titik disisipkan, karakter Unicode tebal digunakan, vokal diulang atau karakter tak terlihat disisipkan. Satu kata diubah per baris terpilih. Label mengikuti sumber. Total C sebanyak 38.351 baris termasuk 5.809 promosi.
4. Semua model memakai parameter lama, termasuk n-gram karakter 2–5, min_df 3, maksimum 50.000 fitur, C 2 dan bobot kelas seimbang. Normalisasi opsional diterapkan saat inferensi. Uji asli dan simulasi tidak digunakan untuk menyetel parameter.
5. Dalam `metrik.csv`, populasi `semua` menghitung metrik pada baris yang dapat diproses masing-masing model dan mencatat R0 secara terpisah. Populasi `bersama` memakai irisan tiga model dalam satu mode. Populasi `ketat` juga menyisihkan keluarga komentar yang memiliki kemiripan dengan data latih menurut kunci normalisasi. ID pada `prediksi.csv` perlu dibaca bersama kolom set dan jenis. Nilai −1 berarti di luar cakupan.

Pada pemeriksaan ketat, 1.587 komentar asli tersisa dengan F1-macro A/B/C sebesar 98,23% / 98,60% / 98,60%. Hasil uji YouTube baru tetap sama. Pengelompokan ini tidak mendeteksi semua parafrasa. Data uji lama pernah dianalisis sebelumnya. Variasi ejaan saling terkait dan 200 simulasi belum divalidasi manusia. Jangan menggabungkan seluruh pengujian sebagai observasi independen.

## Menjalankan ulang secara lokal

Dari direktori utama dengan lingkungan Python proyek, Node.js, arsip Kaggle dan artefak evaluasi lama tersedia, jalankan perintah berikut.

```powershell
.\.venv\Scripts\python.exe -X utf8 retraining_svm.py
.\.venv\Scripts\python.exe -X utf8 bandingkan_svm.py
```

`audit.json` mencatat jumlah baris, sidik berkas dan versi scikit-learn. Model B tersimpan di `tambahan.joblib`, C di `augmentasi.joblib`. Keduanya memakai format paket Moderator yang sama seperti model A. Halaman HTML memuat ringkasan jumlah latih untuk eksperimen ini. Perbarui ringkasan jika sumber atau metode berubah.
