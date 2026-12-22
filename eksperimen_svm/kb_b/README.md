# Model B dan Knowledge Base

Buka [demo online](https://robilprogramer.github.io/saring-komentar/) atau unduh [demo offline](demo_model_b.html), lalu pilih **Bandingkan hasil uji Model B dan aturan moderator**. Panel memakai hasil konfigurasi bawaan. Halaman manajemen mendukung pengujian dan perubahan aturan secara lokal. Normalisasi ejaan aktif saat demo dibuka. Pada situs yang sama, konfigurasi sebelumnya tetap digunakan kecuali ID Apriori yang sudah diarsipkan. P001 berasal dari berkas pakar proyek. Perubahan pribadi pada penyimpanan browser lain tidak disertakan.

## Rekomendasi

Gunakan Model B dan KB yang statistiknya diperbarui untuk demonstrasi antrean moderator. Pada 4.797 kasus YouTube baru yang dapat diproses semua konfigurasi, antrean ini menangkap 458 dari 467 promosi. Dari empat komentar yang masuk antrean hanya karena aturan, satu berlabel promosi dan tiga berlabel normal. Semua 84 komentar prioritas tinggi R1 pada kelompok ini berlabel promosi. Periksa konteks sebelum mengambil tindakan.

Jika targetnya F1-macro tertinggi pada kelompok YouTube baru, Model B saja sedikit lebih baik. Hasil ini belum menetapkan satu konfigurasi terbaik untuk seluruh jenis komentar.

| Konfigurasi dengan normalisasi | F1-macro antrean | Recall | Terlewat | Normal ikut ditinjau |
|---|---:|---:|---:|---:|
| A dan KB lama | 85,09% | 65,31% | 162 | 66 |
| B tanpa aturan | 98,93% | 97,86% | 10 | 8 |
| B dan KB lama | 97,23% | 97,86% | 10 | 38 |
| B dan penggabungan langsung | 97,18% | 98,07% | 9 | 40 |
| B dan KB terbarui | 98,82% | 98,07% | 9 | 11 |

### Hasil lain dengan normalisasi

| Kelompok | Jumlah bersama | F1-macro B saja | B dan KB lama | B dan KB terbarui |
|---|---:|---:|---:|---:|
| YouTube lama | 1.654 | 98,72% | 98,65% | 98,79% |
| Variasi ejaan | 6.502 | 98,36% | 98,28% | 98,46% |
| Simulasi konteks | 199 | 59,68% | 61,38% | 64,62% |

Pada simulasi, P001 sendiri bersama B mencapai F1-macro 66,21%. Apriori menambah tiga salah tanda tanpa menambah promosi yang masuk antrean. Pada 196 promosi dengan pola nama yang disisihkan, KB terbarui menjaring 165. Setelah gaya Unicode diseragamkan, hasilnya turun menjadi 122. Kedua kelompok tersebut berisi promosi saja. Simulasi belum divalidasi manusia dan variasi dari sumber yang sama saling terkait. Jangan menjumlahkan kumpulan tersebut sebagai sampel independen.

## Cara penggabungan

1. Gunakan kembali Model B yang sudah terlatih. Bentuk transaksi dari 6.616 komentar latih lama dan 19.190 komentar latih tambahan dari [kyyyy8 versi 2](https://www.kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube/versions/2). Sebanyak 3.906 dari 25.806 transaksi berlabel promosi. Data uji dan augmentasi tidak masuk Apriori. Label mengikuti sumber dan mungkin mencakup pembahasan judi yang lebih luas.
2. Ambang support 1% mengharuskan sedikitnya 259 transaksi positif di data B. Hanya satu aturan lolos, sedangkan data tambahan saja menghasilkan nol. Percobaan kedua mempertahankan jumlah minimum awal, yaitu pembulatan ke atas 1% dari 6.616 atau 67 transaksi positif. Ini setara sekitar 0,260% pada data B. Confidence minimal 60%, lift minimal 1,2 dan maksimal dua kata pemicu. Aturan kuat memiliki confidence minimal 90%.
3. Pada ambang 67, data tambahan sendiri menghasilkan empat aturan. Seluruh transaksi B menghasilkan 21 aturan, termasuk keempat kondisi tersebut. Dari 19 aturan lama, 11 lolos kembali. Sepuluh kondisi baru mendapatkan ID B01–B10. Delapan kondisi yang gugur tetap tercatat di katalog. Aturan lama yang lolos mempertahankan ID. Semua statistik aktif dihitung dari data latih B.
4. Hanya 14 dari 21 aturan Apriori yang kuat. Aturan lemah ditampilkan sebagai informasi. P001 memakai kondisi login DAN gacor. Semua aturan memengaruhi rekomendasi dan tidak mengubah margin atau label SVM. R1–R3 berarti masuk antrean, R4 tidak diprioritaskan dan R0 diperiksa terpisah.

Contoh kata “menang” turun dari confidence 93,51% menjadi 53,17% dan diarsipkan. Kalimat “Semoga tim Indonesia menang di final besok” berubah dari R3 ke R4. Komentar “silahkan l0g1n dijamin pasti g.a.c.o.r” tetap diberi label normal oleh SVM, lalu P001 meminta tinjauan R3 setelah normalisasi. Waspadai kata umum seperti “ketik”, “rezeki”, dan “cuan” yang tetap bisa menandai komentar biasa.

## Berkas dan reproduksi

- [Katalog aturan](katalog.csv) membandingkan confidence lama dan baru untuk 29 kondisi unik. [Basis gabungan](basis_gabungan.json) berisi 21 kondisi aktif dan [hasil Apriori](hasil_apriori.json) menyimpan empat penggalian terpisah. ID mentah di berkas terakhir hanya berlaku dalam masing-masing penggalian.
- [Metrik](metrik.csv) mencakup sembilan konfigurasi, dua mode, enam kelompok dan tiga populasi. Populasi semua mencatat R0, bersama memakai baris yang dapat dinilai oleh A dan B, dan ketat menyaring juga keluarga masukan yang mirip data latih sesuai eksperimen SVM. [Keputusan per baris](keputusan.csv) berisi ID dan kode tanpa teks komentar.
- Penggabungan langsung mempertahankan statistik aturan lama lalu menambah sepuluh kondisi baru. KB terbarui hanya memakai aturan yang lolos dalam data B ditambah P001. Skenario B_apriori tidak memakai P001 dan B_pakar hanya memakai P001. B_tambahan memakai hasil 67 kemunculan pada data tambahan saja dan P001.
- Jalankan dari direktori utama proyek dengan Python lingkungan proyek dan Node.js. Perintah ini memerlukan data dan model eksperimen sebelumnya.

```powershell
.\.venv\Scripts\python.exe -X utf8 apriori_model_b.py
.\.venv\Scripts\python.exe -X utf8 -m unittest -q test_kbs test_ketahanan test_apriori_model_b
```
