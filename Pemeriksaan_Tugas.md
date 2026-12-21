# Pemeriksaan tugas AI Kelompok 13

**Kesimpulan awal.** Berkas awal sudah kuat untuk Tugas 3 tentang penerapan metode. Jika dinilai terhadap seluruh slide, latar belakang perlu diperjelas dan sistem berbasis pengetahuan masih berupa rencana. [Notebook presentasi](Presentasi_Kelompok_13.ipynb) melengkapi keduanya. [Versi HTML](Presentasi_Kelompok_13.html) bisa langsung dibuka tanpa menjalankan Python.

## Cakupan empat poin

| Poin pada slide | Penilaian terhadap berkas awal | Bukti kelengkapan saat ini |
|---|---|---|
| 1. Latar belakang dan tujuan sistem | Sebagian. Laporan Tugas 3 langsung membahas data dan rancangan. | Bagian 1 notebook menjelaskan masalah moderator, pengguna, risiko salah klasifikasi dan tujuan sistem. |
| 2. Pra-pemrosesan | Tersedia dan dapat direproduksi. | [praolahan.py](praolahan.py), bagian 2 notebook dan [jumlah per tahap](hasil_ulang/bukti/01_data.json). |
| 3. Pengolahan dengan metode sesuai | Terpenuhi. Slide memberi pilihan metode. Kelompok juga mengeksplorasi keempatnya. | [tugas3_pipeline.py](tugas3_pipeline.py) dan [hasil eksperimen](hasil_ulang/bukti/hasil_semua.json). |
| 4. Presentasi, evaluasi dan sistem dari model terbaik | Evaluasi sudah ada. Laporan awal menyebut sistem sebagai rencana Tugas 4. | Bagian 4 notebook, [mesin inferensi](kbs.py), [19 aturan latih](hasil_ulang/basis_pengetahuan.json) dan [evaluasi sistem](hasil_ulang/evaluasi_kbs.json). Presentasi di kelas tetap perlu dilakukan kelompok. |

Gunakan laporan lama sebagai arsip Tugas 3. Untuk menunjukkan keempat poin secara utuh, sertakan notebook atau HTML serta demo. Catatan kelompok dalam README memisahkan Tugas 3 dan presentasi Tugas 4. Gambar soal sendiri tidak menetapkan format atau tenggat.

## Naskah presentasi sekitar lima menit

### 1. Mengapa kasus ini penting? · 40 detik

“Bayangkan dua komentar. Yang pertama berterima kasih atas pembahasan dampak judi online. Yang kedua mengajak orang bermain tanpa menuliskan kata ‘judi’. Jika moderator hanya mencari kata tertentu, diskusi edukatif bisa ikut diblokir dan promosi terselubung bisa lolos. Tujuan kami adalah membantu moderator memilih komentar yang perlu diperiksa terlebih dahulu dan menjelaskan alasannya.”

### 2. Bagaimana kami menyiapkan data? · 50 detik

“Kami menggunakan 10.230 komentar YouTube berlabel. Hanya teks komentar menjadi masukan model. Kami membersihkan emoji, URL, sebutan akun dan tagar, menyeragamkan huruf, memecah teks menjadi token, lalu membuang kata umum. Setelah pembersihan, kami membuang 381 komentar di luar 10–70 karakter, 15 baris dengan label bertentangan dan 1.564 duplikat. Tersisa 5.720 komentar normal dan 2.550 promosi. Pembagian terstratifikasi mempertahankan proporsi kelas pada 6.616 data latih dan 1.654 data uji.”

### 3. Mengapa memilih SVM? · 60 detik

“Masalah kami memiliki dua label sehingga klasifikasi paling sesuai. Kami menguji TF-IDF kata, karakter, dan gabungan. Potongan karakter dapat mempertahankan sebagian pola saat ejaan berubah. Pada evaluasi ulang, fitur karakter meraih F1-macro validasi 0,9790 dengan regresi logistik. Selanjutnya kami membandingkan tujuh klasifikator. LinearSVC dengan C sebesar 2 memperoleh rata-rata F1-macro validasi tertinggi, yaitu 0,9845. F1-macro memberi bobot sama pada dua kelas, sedangkan tebakan selalu normal saja sudah menghasilkan akurasi sekitar 69,17%.”

“Ridge kami jadikan pembanding karena keluarannya bisa di luar rentang nol sampai satu. Klaster K-Means kurang sesuai dengan label asli. Apriori justru membantu menjelaskan pola yang sering menyertai promosi.”

### 4. Apa arti hasil pengujian? · 50 detik

| Label asli | Prediksi normal | Prediksi promosi |
|---|---:|---:|
| Normal | 1.134 | 10 |
| Promosi | 14 | 496 |

“Model menjawab benar pada 1.630 dari 1.654 komentar, sehingga akurasinya 98,55%. Dari 506 komentar yang ditandai, 496 memang promosi menurut label. Itulah presisi 98,02%. Dari 510 promosi yang tersedia, 496 ditemukan. Itulah recall 97,25%. F1-macro uji sebesar 0,9830. Empat belas promosi masih lolos dan sepuluh komentar normal ikut ditandai.”

### 5. Bagaimana pengetahuan dipakai? · 100 detik

Buka **Demo Kelompok 13.cmd** atau jalankan [sel demonstrasi](Presentasi_Kelompok_13.ipynb). Perlihatkan tiga contoh berikut.

| Masukan | Yang terlihat | Hal yang dijelaskan |
|---|---|---|
| Terima kasih sudah membahas dampak judi online | R4, tidak diprioritaskan | Menyebut topik belum tentu mengajak orang bermain. |
| Semoga tim Indonesia menang di final besok | R3, tinjau manual | Aturan *menang* cocok dengan confidence sekitar 93,51%, sedangkan SVM memberi label normal. |
| Semoga rezeki keluarga kita lancar | R1, prioritas tinggi | Contoh kesalahan pada kalimat buatan. Semua 117 komentar latih yang berisi token *rezeki* berlabel promosi. Di luar sampel, kata itu dapat dipakai dalam doa. |

“Faktanya berupa token, hasil SVM dan aturan yang cocok. Basis pengetahuan menyimpan 19 aturan JIKA–MAKA. Mesin inferensi memilih anjuran R0 sampai R4 dan menjelaskan alasan. Aturan dianggap kuat pada confidence minimal 90% sebagai pilihan desain demo. Angka tersebut belum dioptimalkan. Kami tidak menghapus komentar secara otomatis.”

| Keputusan | Kondisi | Normal | Promosi |
|---|---|---:|---:|
| R0 · Di luar cakupan | Panjang tidak sesuai atau tidak ada fitur dikenal | 0 | 0 |
| R1 · Prioritas tinggi | SVM positif, ada aturan kuat | 2 | 248 |
| R2 · Tinjau manual | SVM positif, tidak ada aturan kuat | 8 | 248 |
| R3 · Tinjau manual | SVM normal, ada aturan kuat | 1 | 1 |
| R4 · Tidak diprioritaskan | SVM normal, tidak ada aturan kuat | 1.133 | 13 |

“Jika R1–R3 masuk antrean, moderator akan melihat 508 komentar, termasuk 497 promosi. Dibanding SVM saja ada satu promosi tambahan yang tertangkap dan satu komentar normal tambahan yang ikut ditinjau. Jumlah kesalahan tetap 24. Nilai tambah sistem adalah urutan prioritas dan alasan yang bisa diperiksa.”

## Jawaban untuk pertanyaan dosen

**Apakah data uji ikut membentuk aturan?** Analisis Apriori dalam laporan awal memakai 8.270 komentar untuk eksplorasi. Demo membentuk ulang aturan dari data latih saja. Keduanya menghasilkan 19 aturan, tetapi statistiknya berbeda. Contohnya, support *alexis17* pada seluruh data 5,55% dan pada data latih 5,61%.

**Apakah model terbaik dipilih dari data uji?** Kode awal memilih pemenang berdasarkan F1-macro uji. Versi baru memilihnya berdasarkan rata-rata validasi lima lipatan dan melatih TF-IDF di setiap lipatan. Data uji yang sama sudah pernah dilihat dalam eksperimen awal, sehingga hasil ini merupakan reproduksi dan belum menjadi validasi eksternal yang sepenuhnya baru.

**Mengapa ada angka berbeda dengan laporan?** Perbaikan validasi mengubah beberapa nilai. Misalnya K-NN kini memilih 9 tetangga, sebelumnya 15. F1-macro uji SVM tetap sama. Nilai validasi fitur memakai regresi logistik dan nilai validasi SVM berasal dari tahap yang berbeda.

**Bagaimana dengan IndoBERT?** [Pemeriksaan skor](periksa_hasil.py) menghitung ulang metrik sembilan model dari label uji, prediksi dan skor yang tersimpan. Dua eksperimen IndoBERT tidak dilatih ulang. F1-macro fine-tuning pada arsip sebesar 0,9807. Pemilihan ulang berbasis validasi mencakup tujuh model non-IndoBERT.

**Apakah confidence 100% berarti pasti promosi?** Angka itu mendeskripsikan sampel latih. Margin SVM juga bukan peluang. Kontribusi fitur lokal pada demo berasal dari bobot SVM dikalikan TF-IDF. Fitur regresi logistik di laporan awal menggambarkan model lain.

**Apakah hasilnya berlaku untuk video baru?** Pada [uji tambahan](hasil_ulang/audit.json) lima lipatan yang memisahkan 32 video berdasarkan ID, rerata F1-macro SVM 0,9685. Setiap teks unik dihubungkan dengan video dari kemunculan pertama yang dipertahankan. Pengujian ini memakai konfigurasi tetap dan korpus yang sama. Uji berikutnya sebaiknya memakai periode berbeda, peninjauan label manual dan contoh penyamaran baru.

**Bagaimana jika dosen ingin melihat kode?** Mulai dari fungsi `bersihkan_teks` dan `proses`, lanjutkan ke `dalam_lipatan` dan `GridSearchCV`, lalu buka `buat_basis`, `Moderator.periksa`, `putuskan` dan `evaluasi`. Perintah lengkap tersedia di [README](README.md).
