# Naskah presentasi Kelompok 13

[Presentasi di browser](https://robilprogramer.github.io/saring-komentar/presentasi.html) · [Notebook](Presentasi_Kelompok_13.ipynb) · [Demo](https://robilprogramer.github.io/saring-komentar/)

## 1. Latar belakang dan tujuan

Komentar tentang dampak judi bisa memuat istilah yang sama dengan iklan. Nama promosi juga bisa disamarkan. Tujuan kami membantu moderator memutuskan komentar mana yang perlu dibaca lebih dahulu. Sistem memberikan alasan dan tidak menghapus komentar.

## 2. Pra-pemrosesan

Tunjukkan bagian 2 notebook. Dari 10.230 komentar awal, tersisa 8.270 setelah pembersihan teks, pembatasan panjang, pemeriksaan konflik label dan penghapusan duplikat. Data awal terbagi menjadi 6.616 komentar latih dan 1.654 komentar uji. Sumber kedua menyumbang 19.190 komentar latih baru. Data uji dan variasi sintetis tidak masuk pembentukan aturan.

## 3. Metode dan pemilihan model

Tunjukkan bagian 3–5. Kami memilih SVM dengan TF-IDF karakter 2–5 gram. A memakai data awal. B menambah data YouTube sehingga memiliki 25.806 komentar latih. C menambahkan 12.545 variasi sintetis. Pada 4.797 komentar baru yang dapat dinilai bersama, B dan C mendeteksi 457 dari 467 promosi. B salah menandai delapan komentar normal, C sembilan. Kami memilih B untuk demo dan mengakui selisihnya kecil.

## 4. Evaluasi dan demonstrasi sistem

1. Buka panel perbandingan dengan normalisasi aktif dan pilih YouTube baru. SVM B saja mencapai F1-macro 98,93%. Setelah aturan, F1-macro antrean menjadi 98,82% dan recall naik dari 97,86% ke 98,07%.
2. Pilih **Ejaan diubah**. Matikan dan aktifkan normalisasi. P001 mengenali “login” dan “gacor”. R3 meminta tinjauan walaupun model memberi label normal.
3. Buka **Manajemen Knowledge Base**. Cari “ketik” di Apriori. Dari 21 aturan aktif, 14 memiliki confidence minimal 90%. Confidence “menang” turun dari 93,51% ke 53,17%, sehingga aturan itu diarsipkan. Tunjukkan contoh **Sepak bola**.
4. Matikan sementara P001 dan uji kembali contoh login. Aktifkan lagi sesudah demo. Perubahan dan catatan evaluasi tersimpan di browser masing-masing.
5. Pilih **Salah deteksi** untuk menjelaskan risiko. Pada 199 simulasi konteks yang belum diverifikasi manusia, F1-macro antrean hanya 64,62%. Moderator harus tetap membaca konteks.

Periksa bahwa konfigurasi bawaan aktif sebelum presentasi. Angka pada panel berasal dari evaluasi tersimpan dan tidak berubah ketika aturan lokal diedit.
