# -*- coding: utf-8 -*-
"""
buat_laporan.py - Menyusun laporan Tugas 3 (DOCX) dari hasil di folder bukti/ dan grafik/.
Format mengikuti laporan Tugas 2 Kelompok 13; sampulnya diambil dari laporan tersebut.
Jalankan : python buat_laporan.py        (setelah buat_grafik.py)
Keluaran : Tugas 3 Penerapan Metode - Kelompok 13.docx (di folder ini)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from laporan_tools import Laporan, angka, persen, ribu
from praolahan import BASE, bagi_data

INDUK = BASE.parent
NAMA_BERKAS = "Tugas 3 Penerapan Metode - Kelompok 13.docx"
KELUARAN = BASE / NAMA_BERKAS  # disalin ke folder induk (INDUK) setelah pemeriksaan selesai
BUKTI, GRAFIK = BASE / "bukti", BASE / "grafik"

# ============================ data hasil ============================
baca = lambda nama: json.loads((BUKTI / nama).read_text(encoding="utf-8"))
H, FP = baca("hasil_semua.json"), baca("04_fitur_menonjol.json")
SKOR = np.load(BUKTI / "skor_uji.npz")
y_uji = SKOR["y_uji"]
D, FPR, K, KL, R = H["data"], H["fitur"]["perbandingan"], H["ketidakseimbangan"], H["klasifikasi"], H["regresi"]
KS, A = H["klastering"], H["asosiasi"]
KM = {int(k): v for k, v in KS["kmeans"].items()}
k_sil = int(KS["k_terbaik_silhouette"])
HW = {float(k): v for k, v in KS["hierarki"].items()}
DB = {float(k): v for k, v in KS["dbscan"].items()}
eps_t = float(KS["eps_terbaik"])
RL, RG, RB = R["regresi_linear"], R["regresi_logistik"], R["baseline_rerata"]

NAMA_ID = {"Naive Bayes": "Naive Bayes", "Regresi Logistik": "Regresi logistik", "SVM": "SVM (LinearSVC)",
           "Decision Tree": "Decision tree", "K-NN": "K-NN", "Random Forest": "Random forest", "JST (MLP)": "JST (MLP)"}
INDO = {"IndoBERT fine-tuning": "finetune", "IndoBERT embedding + regresi logistik": "embedding_lr"}
ADA_INDO = (BUKTI / "08_indobert.json").exists()
I = baca("08_indobert.json") if ADA_INDO else None
SEMUA = {NAMA_ID[k]: v for k, v in KL.items()}
if ADA_INDO:
    SEMUA.update({n: I[j] for n, j in INDO.items()})
terurut = sorted(SEMUA, key=lambda k: -SEMUA[k]["f1_macro"])
TERBAIK, KEDUA = terurut[0], terurut[1]
TERBAIK_KLASIK = max(KL, key=lambda k: (KL[k]["f1_macro"], KL[k]["f1_judol"]))
svm, m = KL["SVM"], KL[TERBAIK_KLASIK]
r4 = lambda x: angka(x, 4)
r3 = lambda x: angka(x, 3)
r2 = lambda x: angka(x, 2)
minus = lambda s: s.replace("-", "−")  # tanda minus tipografis

df = pd.read_csv(BASE / "dataset" / "hasil_preprocessing_tugas2.csv")
teks_uji = bagi_data(df)[1].values

template = INDUK / "Tugas 2 Preposesing data - Kelompok 13.docx"
lap = Laporan(template if template.exists() else KELUARAN)
lap.ubah_sampul({"TUGAS 2": "TUGAS 3", "PENGUMPULAN DAN PREPORSESING DATA": "PENERAPAN METODE PENGOLAHAN DATASET"})
lap.judul("PENERAPAN METODE PADA DATA HASIL PRA-PEMROSESAN")

# ============================ 1. Data dan Rancangan Pemodelan ============================
lap.bab("Data dan Rancangan Pemodelan")
lap.paragraf("Tugas 3 ini melanjutkan Tugas 2. Data yang dipakai masih 8.270 komentar hasil pra-pemrosesan, yaitu "
             + ribu(D["normal_akhir"]) + " komentar normal (label 0) dan " + ribu(D["promosi_akhir"])
             + " komentar promosi judi online (label 1). Penugasan pada slide dosen meminta pengolahan dataset dengan metode "
             "yang sesuai, yang bisa berupa regresi, klasifikasi, klastering, maupun asosiasi. Karena yang ingin diprediksi "
             "berupa kelas, klasifikasi dijadikan metode utama. Tiga metode lain tetap dijalankan sebagai pembanding dan "
             "pelengkap, mengikuti urutan materi Topik 8 sampai Topik 11.")
lap.paragraf("Data dibagi menjadi data latih 80% (" + ribu(D["latih"]) + " komentar) dan data uji 20% (" + ribu(D["uji"])
             + " komentar). Pembagiannya stratified, artinya proporsi kedua kelas di data uji sama dengan di data latih. "
             "Model hanya belajar dari data latih, sedangkan seluruh angka kinerja di laporan ini dihitung pada data uji. "
             "Pemilihan parameter memakai validasi silang lima lipatan pada data latih, dan seed 42 dipakai di semua tahap "
             "supaya hasilnya dapat diulang.")
lap.tabel("Tabel 1.1 Jumlah Komentar per Tahap dan per Kelas",
          ["Tahap", "Normal (0)", "Promosi (1)", "Total", "Rasio normal : promosi"],
          [["Data mentah", ribu(D["normal_mentah"]), ribu(D["promosi_mentah"]), ribu(D["data_mentah"]), r2(D["normal_mentah"] / D["promosi_mentah"]) + " : 1"],
           ["Setelah pra-pemrosesan", ribu(D["normal_akhir"]), ribu(D["promosi_akhir"]), ribu(D["data_akhir"]), r2(D["normal_akhir"] / D["promosi_akhir"]) + " : 1"],
           ["Data latih (80%)", ribu(D["latih_normal"]), ribu(D["latih_promosi"]), ribu(D["latih"]), "2,24 : 1"],
           ["Data uji (20%)", ribu(D["uji_normal"]), ribu(D["uji_promosi"]), ribu(D["uji"]), "2,24 : 1"]],
          [4.6, 2.4, 2.4, 2.0, 3.6])
lap.gambar(GRAFIK / "g01_distribusi_label.png",
           "Gambar 1.1 Jumlah komentar normal dan promosi pada tiga tahap data", 10.8)

lap.subbab("1.1 Ekstraksi Fitur")
lap.paragraf("Teks harus diubah menjadi angka sebelum dapat dihitung oleh model. Kami memakai TF-IDF, yang memberi bobot "
             "lebih besar pada kata atau potongan karakter yang sering muncul di satu komentar tetapi jarang muncul di "
             "komentar lain. Tiga susunan fitur dibandingkan memakai regresi logistik dengan validasi silang lima lipatan: "
             "kata (unigram dan bigram), karakter (2 sampai 5 gram), serta gabungan keduanya. Kamus fitur dibentuk hanya dari "
             "data latih. Hasil pembandingannya ada pada Tabel 1.2.")
nama_fitur = {"kata": "Kata (unigram dan bigram)", "karakter": "Karakter (2–5 gram)", "gabungan": "Gabungan kata dan karakter"}
lap.tabel("Tabel 1.2 Perbandingan Susunan Fitur TF-IDF (regresi logistik, validasi silang 5-fold)",
          ["Susunan fitur", "Jumlah fitur", "F1-macro", "Simpangan baku"],
          [[nama_fitur[k], ribu(FPR[k]["jumlah_fitur"]), r4(FPR[k]["f1_macro_cv"]), r3(FPR[k]["sd_cv"])] for k in ("kata", "karakter", "gabungan")],
          [6.4, 2.8, 2.9, 2.9])
selisih_kata = FPR["karakter"]["f1_macro_cv"] - FPR["kata"]["f1_macro_cv"]
lap.paragraf("Fitur karakter terpilih karena F1-macro-nya paling tinggi, yaitu " + r4(FPR["karakter"]["f1_macro_cv"])
             + ". Selisihnya dengan fitur gabungan memang tipis (" + r4(FPR["gabungan"]["f1_macro_cv"])
             + "), tetapi jumlah fiturnya lebih sedikit sehingga pelatihannya lebih ringan. Keunggulannya terhadap fitur kata "
             "cukup jauh, sekitar " + angka(selisih_kata * 100, 1) + " poin. Hal ini berkaitan dengan catatan di laporan Tugas 2: "
             "penulisan bergaya seperti 𝐒𝐆𝐈𝟖𝟖 atau 𝑨𝑳𝑬𝑿𝑰𝑺17 dianggap token yang berbeda dari sgi88 dan alexis17. Fitur kata "
             "mudah tertipu oleh penulisan semacam itu, sedangkan potongan karakter seperti “88” atau “lexis” tetap terbaca "
             "walaupun katanya menempel pada kata lain. Mulai bagian ini, semua model klasifikasi memakai "
             + ribu(FPR["karakter"]["jumlah_fitur"]) + " fitur karakter.")

lap.subbab("1.2 Ketidakseimbangan Kelas")
lap.paragraf("Kelas normal dua kali lebih banyak daripada kelas promosi. Model yang dilatih tanpa penanganan cenderung "
             "memihak kelas mayoritas, sehingga komentar promosi berisiko lolos. Tiga cara dibandingkan pada regresi logistik: "
             "tanpa penanganan, bobot kelas balanced, dan SMOTE. SMOTE menambah sampel promosi sintetis dan hanya diterapkan "
             "pada bagian latih di setiap lipatan, tidak pada data uji. Hasilnya ditunjukkan pada Tabel 1.3.")
lap.tabel("Tabel 1.3 Pengaruh Penanganan Ketidakseimbangan Kelas (regresi logistik, data uji)",
          ["Cara", "Presisi promosi", "Recall promosi", "F1-macro"],
          [[k.capitalize() if k != "class_weight balanced" else "Bobot kelas balanced", r4(K[k]["presisi_judol"]), r4(K[k]["recall_judol"]), r4(K[k]["f1_macro"])]
           for k in ("tanpa penanganan", "class_weight balanced", "SMOTE")],
          [6.0, 3.0, 3.0, 3.0])
lap.gambar(GRAFIK / "g02_fitur_dan_kelas.png",
           "Gambar 1.2 Perbandingan susunan fitur TF-IDF (kiri) dan penanganan ketidakseimbangan kelas (kanan)", 13.8)
lap.paragraf("Tanpa penanganan, recall kelas promosi hanya " + r4(K["tanpa penanganan"]["recall_judol"]) + ". Artinya sekitar "
             + persen(1 - K["tanpa penanganan"]["recall_judol"]) + " komentar promosi salah ditebak sebagai normal. Bobot kelas "
             "balanced menaikkan recall menjadi " + r4(K["class_weight balanced"]["recall_judol"]) + " dengan mengorbankan sedikit "
             "presisi, dan F1-macro naik dari " + r4(K["tanpa penanganan"]["f1_macro"]) + " menjadi " + r4(K["class_weight balanced"]["f1_macro"])
             + ". Hasil SMOTE hampir sama (" + r4(K["SMOTE"]["f1_macro"]) + "), tetapi biaya latihnya lebih besar karena jumlah baris "
             "data bertambah. Karena itu bobot kelas balanced dipakai untuk model yang mendukungnya, yaitu regresi logistik, SVM, "
             "decision tree, dan random forest. Naive Bayes dan jaringan saraf MLP tidak punya opsi bobot kelas, sehingga keduanya "
             "memakai SMOTE. K-NN tidak diberi penanganan khusus.")

# ============================ 2. Klasifikasi ============================
lap.bab("Klasifikasi")
lap.paragraf("Klasifikasi termasuk supervised learning karena data latihnya sudah berlabel. Tujuh model dibandingkan dan "
             "semuanya dibahas pada Topik 8 (Klasifikasi). Setiap model dicoba dengan beberapa nilai parameter seperti pada Tabel 2.1. Nilai "
             "yang memberi F1-macro terbaik pada validasi silang dipakai untuk melatih ulang model pada seluruh data latih.")
DICARI = {
    "Naive Bayes": "alpha = 0,1; 0,5; 1,0",
    "Regresi Logistik": "C = 0,5; 1; 2; 5",
    "SVM": "C = 0,1; 0,5; 1; 2",
    "Decision Tree": "max_depth = 10; 20; tanpa batas; min_samples_leaf = 1; 5",
    "K-NN": "k = 3; 5; 9; 15 (jarak kosinus)",
    "Random Forest": "200 pohon; max_features = √p atau 10%",
    "JST (MLP)": "64 neuron tersembunyi; alpha = 0,0001; 0,001",
}


def teks_param(d):
    if "max_depth" in d:
        return "max_depth = " + ("tanpa batas" if d["max_depth"] is None else str(d["max_depth"])) + "; min_samples_leaf = " + str(d["min_samples_leaf"])
    if "max_features" in d:
        return "max_features = √p" if d["max_features"] == "sqrt" else "max_features = 10%"
    (k, v), = d.items()
    return k + " = " + str(v).replace(".", ",")


PENANGANAN = {"SMOTE": "SMOTE", "class_weight balanced": "Bobot kelas balanced", "tidak ada": "Tidak ada"}
urut_model = sorted(KL, key=lambda k: -KL[k]["f1_macro"])
lap.tabel("Tabel 2.1 Model, Parameter yang Dicoba, dan Parameter Terpilih",
          ["Model", "Parameter yang dicoba → parameter terpilih", "Penanganan kelas"],
          [[NAMA_ID[k], DICARI[k] + " → " + teks_param(KL[k]["parameter_terbaik"]), PENANGANAN[KL[k]["penanganan_kelas"]]] for k in urut_model],
          [3.0, 7.6, 3.4], rata_kolom=["left", "left", "left"])
lap.paragraf("Kinerja pada data uji dirangkum pada Tabel 2.2 dan Gambar 2.1. SVM menjadi yang terbaik di antara model klasik "
             "dengan akurasi " + r4(svm["akurasi"]) + " dan F1-macro " + r4(svm["f1_macro"]) + ". Regresi logistik menyusul dengan F1-macro "
             + r4(KL["Regresi Logistik"]["f1_macro"]) + ", lalu jaringan saraf MLP (" + r4(KL["JST (MLP)"]["f1_macro"]) + ") dan random forest ("
             + r4(KL["Random Forest"]["f1_macro"]) + "). Urutan ketujuh model pada data uji sama persis dengan urutan pada validasi "
             "silang, jadi hasilnya tidak berubah ketika model diuji pada data yang belum pernah dilihat.")
lap.tabel("Tabel 2.2 Kinerja Model Klasifikasi pada Data Uji",
          ["Model", "Akurasi", "Presisi", "Recall", "F1-macro", "F1 promosi", "AUC", "F1-macro CV"],
          [[NAMA_ID[k], r4(KL[k]["akurasi"]), r4(KL[k]["presisi_macro"]), r4(KL[k]["recall_macro"]), r4(KL[k]["f1_macro"]),
            r4(KL[k]["f1_judol"]), r4(KL[k]["auc"]), r4(KL[k]["f1_macro_cv"])] for k in urut_model],
          [3.0, 1.5, 1.5, 1.5, 1.9, 1.8, 1.4, 1.9],
          keterangan="Presisi dan recall dihitung sebagai rata-rata macro dari kedua kelas. F1-macro CV adalah rata-rata validasi silang "
                     "5-fold pada data latih.")
lap.gambar(GRAFIK / "g03_perbandingan_model.png",
           "Gambar 2.1 F1-macro dan F1 kelas promosi setiap model pada data uji")
lap.paragraf("Decision tree dan K-NN tertinggal cukup jauh, dengan F1-macro " + r4(KL["Decision Tree"]["f1_macro"]) + " dan "
             + r4(KL["K-NN"]["f1_macro"]) + ". Keduanya kesulitan pada data teks berdimensi tinggi yang sebagian besar nilainya nol. "
             "Decision tree harus memilih satu fitur sebagai titik belah di setiap cabang, padahal ciri promosi tersebar pada banyak "
             "potongan karakter. K-NN mengandalkan kemiripan antar komentar, padahal dua komentar promosi bisa sama sekali tidak mirip "
             "selain sama-sama menyebut nama situs.")

lap.subbab("2.1 Matriks Konfusi dan Kurva ROC")
pred = SKOR["svm_pred"]
fn = teks_uji[(pred == 0) & (y_uji == 1)]
fp = teks_uji[(pred == 1) & (y_uji == 0)]
lap.paragraf("Gambar 2.2 memuat matriks konfusi empat model terbaik. Pada SVM, " + ribu(svm["tn"] + svm["tp"]) + " dari " + ribu(D["uji"])
             + " komentar uji ditebak dengan benar. Ada " + ribu(svm["fn"]) + " komentar promosi yang lolos sebagai normal dan " + ribu(svm["fp"])
             + " komentar normal yang dianggap promosi. Contoh kesalahannya ditampilkan pada Tabel 2.3. Komentar promosi yang lolos "
             "umumnya menyamarkan nama situsnya dengan spasi, garis bawah, atau huruf bergaya Unicode. Beberapa di antaranya bahkan "
             "tampak salah label, misalnya komentar tentang isi video yang diberi label promosi. Sebaliknya, komentar normal yang dianggap "
             "promosi mengandung kata yang sering dipakai promosi seperti menang, deposit, dan main, padahal konteksnya bukan judi.")
def pilih(daftar, kata_kunci):
    hasil = []
    for kunci in kata_kunci:
        cocok = [t for t in daftar if kunci in t]
        if cocok:
            hasil.append(cocok[0].replace("\u200b", ""))
    return hasil


contoh = [["Promosi ditebak normal", t, "1 → 0"] for t in pilih(fn, ["𝑵 𝐔 𝑻 8 8", "░m░░a░", "m_a_n_d", "buseettt", "meledak"])]
contoh += [["Normal ditebak promosi", t, "0 → 1"] for t in pilih(fp, ["auto menang", "deposit", "pubg", "kalah menang", "cumi darat"])]
lap.tabel("Tabel 2.3 Contoh Kesalahan SVM pada Data Uji",
          ["Jenis kesalahan", "Komentar (setelah pra-pemrosesan)", "Label → prediksi"], contoh, [3.9, 8.2, 1.9],
          rata_kolom=["left", "left", "center"])
lap.gambar(GRAFIK / "g04_confusion_matrix.png", "Gambar 2.2 Matriks konfusi empat model terbaik pada data uji", 13.8)
lap.gambar(GRAFIK / "g05_kurva_roc.png", "Gambar 2.3 Kurva ROC model klasifikasi pada data uji", 11.5)
auc_max, auc_min = max(KL, key=lambda k: KL[k]["auc"]), min(KL, key=lambda k: KL[k]["auc"])
lap.paragraf("Kurva ROC pada Gambar 2.3 memperlihatkan pertukaran true positive rate dan false positive rate pada berbagai nilai "
             "ambang. Semua model "
             "berada jauh di atas garis tebakan acak. AUC terendah dimiliki " + NAMA_ID[auc_min] + " (" + r4(KL[auc_min]["auc"])
             + ") dan tertinggi " + NAMA_ID[auc_max] + " (" + r4(KL[auc_max]["auc"]) + "). Menariknya, regresi logistik memiliki AUC "
             "tertinggi walaupun F1-macro-nya sedikit di bawah SVM. Artinya urutan skor yang dihasilkan regresi logistik sedikit lebih "
             "baik, tetapi pada ambang 0,5 SVM memotongnya di posisi yang lebih tepat. F1-macro tetap dipakai untuk memilih model "
             "karena angka itu mengukur hasil akhir setelah prediksi dipotong pada ambang tertentu.")

lap.subbab("2.2 Jaringan Saraf IndoBERT (Transformer)")
if ADA_INDO:
    E, FT = I["embedding_lr"], I["finetune"]
    P = FT["parameter_terbaik"]
    epoch_total = int(I.get("epoch_finetune", P.get("epoch", 3)))
    epoch_baik = int(I.get("epoch_terbaik", epoch_total))
    label_ft = f"Fine-tuning, {epoch_total} epoch" + ("" if epoch_baik == epoch_total else f" (terbaik epoch {epoch_baik})")
    menit_ft = f"{FT['waktu_latih_detik'] / 60:.1f}".replace(".", ",")
    lap.paragraf("Sebagai pembanding model klasik, kami melatih IndoBERT (indolem/indobert-base-uncased), model transformer pralatih "
                 "untuk bahasa Indonesia. Dua cara dicoba. Pertama, hasil embedding IndoBERT dengan encoder dibekukan, diikuti regresi "
                 f"logistik. Kedua, fine-tuning seluruh parameter dengan learning rate {angka(P['lr'], 5)}, batch {P['batch']}, selama {epoch_total} "
                 "epoch di CPU" + (f", disertai pemanasan {P['warmup']} dan pemotongan gradien pada norma {angka(P['potong_gradien'], 1)}"
                                   if "warmup" in P else "")
                 + ". Sebagian kecil data latih (10%) dipisahkan sebagai data validasi untuk memilih epoch terbaik, sehingga data uji "
                 "tetap tidak disentuh selama pelatihan. Pembagian data latih dan data uji sama dengan model klasik. Pada cara pertama, "
                 "regresi logistiknya memakai bobot kelas balanced, sedangkan fine-tuning tidak memakai penambahan bobot kelas. Waktu latih "
                 "cara pertama mencakup ekstraksi embedding dan pelatihan regresi logistiknya.")
    lap.tabel("Tabel 2.4 Kinerja IndoBERT pada Data Uji",
              ["Cara", "Akurasi", "F1-macro", "F1 promosi", "AUC", "Waktu latih"],
              [["Embedding beku + regresi logistik", r4(E["akurasi"]), r4(E["f1_macro"]), r4(E["f1_judol"]), r4(E["auc"]),
                f"{E.get('waktu_embedding_detik', 0) + E['waktu_latih_detik']:.0f} detik"],
               [label_ft, r4(FT["akurasi"]), r4(FT["f1_macro"]), r4(FT["f1_judol"]), r4(FT["auc"]), menit_ft + " menit"]],
              [5.6, 1.9, 1.9, 2.0, 1.6, 2.0])
    selisih = abs(FT["f1_macro"] - svm["f1_macro"])
    if selisih < 0.00005:
        banding = "setara dengan SVM"
    else:
        banding = ("lebih tinggi " if FT["f1_macro"] > svm["f1_macro"] else "lebih rendah ") + r3(selisih) + " dibanding SVM"
    kalimat_buka = "Fine-tuning IndoBERT menghasilkan akurasi " + r4(FT["akurasi"]) + " dan F1-macro " + r4(FT["f1_macro"]) + ", angka ini " + banding + ". "
    if FT["f1_macro"] <= E["f1_macro"] + 0.02:
        # pelatihan tidak membawa kenaikan berarti: dilaporkan apa adanya
        kalimat_isi = ("Berbeda dari harapan, fine-tuning tidak memberi kenaikan berarti dibanding embedding beku. Peluang kelas promosi "
                       "yang keluar dari model hampir sama untuk semua komentar, sehingga sebagian besar komentar diprediksi normal. "
                       "Hal ini menunjukkan pelatihan transformer pada data sekecil ini sangat peka terhadap pengaturan learning rate; "
                       "pembaruan bobot yang terlalu besar pada awal pelatihan dapat merusak representasi pralatihnya. ")
    else:
        kalimat_isi = ("Embedding beku tanpa fine-tuning tertinggal (F1-macro " + r4(E["f1_macro"]) + "), karena keluaran mentah "
                       "transformer belum tentu langsung cocok untuk tugas klasifikasi. Fine-tuning menyesuaikan seluruh parameter "
                       "model ke data ini, sehingga kenaikannya besar. ")
    kalimat_biaya = ("Harganya, waktu latih menjadi " + menit_ft + " menit pada CPU, sedangkan SVM hanya butuh beberapa detik. ")
    if FT["f1_macro"] <= svm["f1_macro"]:
        kalimat_biaya += ("Untuk dataset sekecil ini, model klasik dengan fitur karakter sudah sangat kuat sehingga transformer tidak "
                          "memberi keunggulan yang sebanding dengan biaya pelatihannya.")
    else:
        kalimat_biaya += "Kenaikannya kecil bila dibanding biaya pelatihannya, sehingga model klasik tetap lebih praktis."
    lap.paragraf(kalimat_buka + kalimat_isi + kalimat_biaya)
else:
    lap.paragraf("Model transformer IndoBERT belum dijalankan pada laporan ini.")

lap.subbab("2.3 Fitur yang Paling Menonjol")


def tanpa_ganda(daftar, n):
    """Ambil n fitur pertama setelah spasi dibuang dan duplikat dibuang, urutan tetap."""
    keluar = []
    for t, _ in daftar:
        t = t.strip()
        if t not in keluar:
            keluar.append(t)
        if len(keluar) == n:
            break
    return keluar


def rantai(daftar):
    """Gabungkan daftar menjadi 'a, b, dan c'."""
    return daftar[0] if len(daftar) == 1 else ", ".join(daftar[:-1]) + ", dan " + daftar[-1]


def kutip(daftar):
    return rantai([f"“{t}”" for t in daftar])


kata_p, kata_n = tanpa_ganda(FP["mendorong_promosi"], 6), tanpa_ganda(FP["mendorong_normal"], 6)
tambahan_p = list(dict.fromkeys(t.strip() for t, _ in FP["mendorong_promosi"] if t.strip() in ("lexis", "alexi", "gac")))
delapan = list(dict.fromkeys(t.strip() for t, _ in FP["mendorong_promosi"] if t.strip() and set(t.strip()) <= set("8𝟖𝟴")))
GAYA = {"8": "biasa", "𝟖": "tebal", "𝟴": "tebal sans-serif"}
kalimat_gaya = ""
if len(delapan) >= 2:
    kalimat_gaya = ("Potongan " + kutip(delapan) + " tampak sama, tetapi sebenarnya angka delapan yang ditulis dengan gaya huruf berbeda, "
                    "yaitu berturut-turut " + rantai([GAYA[t[0]] for t in delapan]) + ". ")
lap.paragraf("Salah satu kelebihan regresi logistik adalah koefisiennya dapat dibaca langsung. Gambar 2.4 memuat 15 potongan karakter "
             "dengan koefisien terbesar ke arah kelas promosi dan ke arah kelas normal. Koefisien positif terbesar dimiliki potongan "
             + kutip(kata_p) + ". Potongan “77”, “17”, dan “88” adalah bagian dari nama situs seperti mandalika77, alexis17, dan eton88, "
             "sedangkan “ki” berasal dari kata yang sering muncul di komentar promosi seperti bikin, rezeki, dan mikirin. "
             + kalimat_gaya
             + "Sedikit di bawahnya ada " + kutip(tambahan_p) + ", yang merujuk pada alexis17 dan gacor. "
             "Di sisi kelas normal, koefisien terbesar dimiliki " + kutip(kata_n)
             + ", yaitu kata dan potongan kata percakapan sehari-hari. Temuan ini sekaligus menjelaskan keunggulan fitur karakter: "
             "nama situs tetap terbaca walaupun ditulis dengan huruf bergaya seperti 𝟖𝟖 atau 𝟴𝟴. Daftar tersebut akan dipakai pada Tugas 4 "
             "sebagai parameter knowledge base, misalnya aturan JIKA komentar mengandung “lexis” ATAU “88” MAKA diduga promosi.")
lap.gambar(GRAFIK / "g11_fitur_menonjol.png",
           "Gambar 2.4 15 potongan karakter dengan koefisien regresi logistik terbesar ke arah kelas promosi (kiri) dan kelas normal (kanan)", 13.8)

# ============================ 3. Regresi ============================
lap.bab("Regresi")
lap.paragraf("Regresi dipakai untuk meramal nilai kontinu, sedangkan label kasus ini hanya berupa 0 dan 1. Agar regresi tetap "
             "bisa diterapkan, label 0 dan 1 diperlakukan sebagai bilangan yang diramalkan. Dua bentuk regresi dibandingkan pada fitur "
             "yang sama. Regresi linear memakai regularisasi Ridge dengan alpha dipilih dari 0,01 sampai 100 melalui validasi silang. "
             "Regresi logistik memakai fungsi sigmoid sehingga keluarannya berupa peluang. Sebagai pembanding ditambahkan baseline yang "
             "selalu menebak rata-rata label data latih.")
lap.paragraf("Empat metrik regresi dari materi kuliah dihitung pada data uji: MAE, MSE, RMSE, dan R². MAPE tidak dipakai karena "
             "labelnya memuat nilai 0 sehingga pembaginya menjadi nol.")
lap.tabel("Tabel 3.1 Hasil Regresi pada Data Uji",
          ["Model", "MAE", "MSE", "RMSE", "R²", "Rentang prediksi", "Luar 0–1", "F1-macro"],
          [["Baseline rata-rata", angka(RB["mae"], 3), angka(RB["mse"], 3), angka(RB["rmse"], 3), angka(RB["r2"], 3), "0,31 – 0,31", "–", "–"],
           ["Regresi linear (Ridge)", angka(RL["mae"], 3), angka(RL["mse"], 3), angka(RL["rmse"], 3),
            angka(RL["r2"], 3), minus(r2(RL["prediksi_min"])) + " – " + r2(RL["prediksi_maks"]), persen(RL["di_luar_0_1"]), r4(RL["f1_macro"])],
           ["Regresi logistik", angka(RG["mae"], 3), angka(RG["mse"], 3), angka(RG["rmse"], 3),
            angka(RG["r2"], 3), r2(RG["prediksi_min"]) + " – " + r2(RG["prediksi_maks"]), persen(RG["di_luar_0_1"]), r4(RG["f1_macro"])]],
          [3.2, 1.1, 1.1, 1.2, 1.0, 2.8, 1.5, 1.7],
          keterangan="Regresi linear memakai Ridge dengan α = " + str(RL["alpha"]).replace(".", ",") + " dan regresi logistik dengan C = "
                     + str(RG["C"]).replace(".", ",") + ". Rentang prediksi = nilai minimum sampai maksimum prediksi pada data uji; "
                     "Luar 0–1 = bagian prediksi di luar rentang 0 sampai 1; F1-macro dihitung setelah prediksi dipotong pada ambang 0,5.")
lap.gambar(GRAFIK / "g06_regresi.png",
           "Gambar 3.1 Sebaran nilai prediksi regresi linear (kiri) dan regresi logistik (kanan) pada data uji; garis putus-putus adalah ambang 0,5", 13.8)
lap.paragraf("Dilihat dari keempat metrik errornya, regresi logistik jelas lebih baik. MAE-nya " + angka(RG["mae"], 3) + " berbanding "
             + angka(RL["mae"], 3) + " pada regresi linear, dan R²-nya " + angka(RG["r2"], 3) + " berbanding " + angka(RL["r2"], 3)
             + ". Perbedaan yang paling mencolok ada pada rentang nilai prediksi. Regresi linear menghasilkan nilai minimum " + minus(r2(RL["prediksi_min"]))
             + " dan maksimum " + r2(RL["prediksi_maks"]) + ", sehingga " + persen(RL["di_luar_0_1"])
             + " prediksinya jatuh di luar 0 dan 1. Nilai negatif atau di atas 1 itu tidak punya arti sebagai peluang kelas. Regresi "
             "logistik tidak pernah keluar dari rentang 0–1. Menariknya, setelah prediksi dipotong pada 0,5, F1-macro keduanya hampir "
             "sama: " + r4(RL["f1_macro"]) + " untuk regresi linear dan " + r4(RG["f1_macro"]) + " untuk regresi logistik. Jumlah komentar "
             "yang salah tebak hanya berselisih " + str(abs(int(round((RL["akurasi"] - RG["akurasi"]) * D["uji"])))) + " dari " + ribu(D["uji"])
             + ". Jadi keduanya sama-sama mampu memisahkan kelas, tetapi regresi logistik lebih tepat "
             "dipilih karena galatnya lebih kecil dan keluarannya selalu berupa peluang yang sah.")

# ============================ 4. Klastering ============================
lap.bab("Klastering")
lap.paragraf("Klastering termasuk unsupervised learning karena label tidak dipakai saat mengelompokkan. Fitur TF-IDF kata dari "
             "seluruh " + ribu(D["data_akhir"]) + " komentar diringkas menjadi 100 dimensi dengan SVD, lalu setiap vektor dinormalisasi. "
             "Tiga algoritma dari Topik 10 (Klastering) dicoba: K-Means untuk k = 2 sampai 10, klasterisasi hierarki metode Ward, dan DBSCAN. "
             "Evaluasi memakai silhouette (makin besar makin baik), Davies-Bouldin (makin kecil makin baik), dan Calinski-Harabasz "
             "(makin besar makin baik). Label asli hanya dipakai belakangan untuk mengukur sejauh mana klaster cocok dengan kelas, "
             "yaitu melalui ARI dan NMI. Nilai ARI mendekati 1 berarti klaster persis mengikuti label, dan mendekati 0 berarti "
             "pengelompokannya setara dengan menebak acak.")
lap.paragraf("Hasil K-Means untuk setiap k ditampilkan pada Tabel 4.1. Inertia turun dari " + ribu(KM[2]["inertia"]) + " pada k = 2 "
             "menjadi " + ribu(KM[10]["inertia"]) + " pada k = 10, tetapi tidak ada titik belah yang tegas pada Gambar 4.1: penambahan "
             "delapan klaster hanya mengurangi inertia sekitar " + angka((1 - KM[10]["inertia"] / KM[2]["inertia"]) * 100, 0)
             + "%. Nilai silhouette tertinggi ada pada k = " + str(k_sil) + " (" + r4(KM[k_sil]["silhouette"])
             + "), tetapi angka itu termasuk sangat lemah karena jauh di bawah 0,25. Davies-Bouldin juga tetap besar untuk semua k. "
             "Artinya komentar-komentar ini tidak membentuk kelompok yang benar-benar terpisah.")
lap.tabel("Tabel 4.1 Hasil K-Means untuk Setiap Jumlah Klaster",
          ["k", "Inertia", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "ARI", "NMI"],
          [[str(k), ribu(KM[k]["inertia"]), r4(KM[k]["silhouette"]), r4(KM[k]["davies_bouldin"]), angka(KM[k]["calinski_harabasz"], 1),
            minus(r4(KM[k]["ari"])), r4(KM[k]["nmi"])] for k in sorted(KM)],
          [1.1, 2.3, 2.2, 2.5, 2.7, 1.7, 1.5], padat=True)
lap.gambar(GRAFIK / "g07_elbow_kmeans.png", "Gambar 4.1 Metode elbow (kiri) serta nilai silhouette dan ARI untuk setiap k (kanan)", 13.8)
ari_maks = max(KM, key=lambda k: KM[k]["ari"])
kemurnian = [KM[k]["kemurnian"] for k in KM if k >= 4]
lap.paragraf("Kecocokan klaster dengan label asli juga rendah. ARI untuk k = 2 justru " + minus(r3(KM[2]["ari"])) + ", sedangkan ARI "
             "terbesar hanya " + r3(KM[ari_maks]["ari"]) + " pada k = " + str(ari_maks) + ". Kemurnian klaster " + angka(min(kemurnian), 2) + "–"
             + angka(max(kemurnian), 2) + " untuk k ≥ 4 juga hanya sedikit di atas " + angka(D["normal_akhir"] / D["data_akhir"], 3)
             + " yang akan diperoleh bila semua komentar dimasukkan "
             "ke satu klaster saja. Gambar 4.2 memperlihatkan hal itu: komentar promosi (merah) tersebar di mana-mana dan tidak "
             "mengumpul pada satu wilayah. Jadi klastering tidak dapat menggantikan klasifikasi pada kasus ini. Hal itu wajar dilihat "
             "dari sifat datanya. Perbedaan promosi dan normal ditentukan oleh beberapa kata kunci tertentu seperti nama situs, bukan "
             "oleh kesamaan topik keseluruhan. Komentar normal sendiri sangat beragam, mulai dari percakapan tentang isi video sampai "
             "balasan biasa.")
def baris_klaster(nama, param, m, noise="0%"):
    return [nama, param, str(m["jumlah_klaster"]), noise, angka(m["silhouette"], 3), angka(m["davies_bouldin"], 3),
            angka(m["calinski_harabasz"], 1), minus(angka(m["ari"], 3)), angka(m["nmi"], 3)]


lap.tabel("Tabel 4.2 Perbandingan Algoritma Klastering",
          ["Algoritma", "Parameter", "Klaster", "Noise", "Silhouette", "DB", "CH", "ARI", "NMI"],
          [baris_klaster("K-Means", "k = 2", KM[2]),
           baris_klaster("K-Means", "k = " + str(k_sil), KM[k_sil]),
           baris_klaster("Ward (hierarki)", "k = 2", HW[2.0]),
           baris_klaster("Ward (hierarki)", "k = " + str(k_sil), HW[float(k_sil)]),
           baris_klaster("DBSCAN", "ε = " + r2(eps_t) + "; minPts\u00a0=\u00a05", DB[eps_t], persen(DB[eps_t]["bagian_noise"]))],
          [2.5, 1.9, 1.5, 1.3, 2.0, 1.1, 1.1, 1.5, 1.1], rata_kolom=["left", "left"] + ["center"] * 7,
          keterangan="DB = Davies-Bouldin (makin kecil makin baik); CH = Calinski-Harabasz (makin besar makin baik); Klaster = jumlah "
                     "klaster yang terbentuk. Pada DBSCAN, silhouette, DB, dan CH dihitung hanya dari komentar yang masuk klaster (bukan noise).")

lap.gambar(GRAFIK / "g08_sebaran_klaster.png",
           "Gambar 4.2 Sebaran komentar pada dua dimensi SVD pertama: menurut label asli (kiri), klaster K-Means k = 2 (tengah), dan klaster K-Means k = "
           + str(k_sil) + " (kanan)", 13.8)
eps_kecil = min(DB)
lap.paragraf("Hierarki Ward memberi pola yang sama seperti K-Means: silhouettenya lebih rendah dan ARI-nya tetap mendekati nol. "
             "DBSCAN baru menemukan klaster ketika epsilon besar, yaitu " + r2(eps_t) + ". Pada ε = " + r2(eps_kecil) + " hampir semua komentar "
             "dianggap noise (" + persen(DB[eps_kecil]["bagian_noise"]) + "). Hasil akhirnya " + str(DB[eps_t]["jumlah_klaster"])
             + " klaster kecil dengan " + persen(DB[eps_t]["bagian_noise"]) + " komentar sebagai noise. Silhouette DBSCAN yang tampak tinggi ("
             + r4(DB[eps_t]["silhouette"]) + ") hanya dihitung dari komentar yang masuk klaster, jadi tidak sebanding dengan K-Means. "
             "Klaster kecil tersebut kemungkinan besar adalah komentar yang nyaris identik, misalnya spam dengan sedikit variasi. "
             "Temuan ini berguna untuk pembersihan data, tetapi tidak untuk membedakan kelas.")

# ============================ 5. Asosiasi ============================
lap.bab("Asosiasi")
lap.paragraf("Asosiasi mencari paket kata yang sering muncul bersama. Setiap komentar diperlakukan sebagai satu transaksi berisi "
             "kata-katanya, dan satu item bernama JUDOL ditambahkan pada komentar berlabel promosi. Hanya kata yang muncul di "
             "minimal 1% komentar yang dipakai supaya jumlah itemnya terkendali, yaitu " + str(A["jumlah_item"])
             + " item. Algoritma Apriori dijalankan dengan support minimum 1%, lalu aturan disaring dengan confidence minimum 60% "
             "dan lift minimal 1,2.")
lap.paragraf("Support mengukur seberapa sering paket kata muncul, confidence mengukur seberapa sering konsekuen muncul bila "
             "anteseden ada, dan lift membandingkan confidence dengan kemunculan konsekuen secara umum. Lift di atas 1 berarti "
             "anteseden memperbesar peluang konsekuen, sedangkan lift sama dengan 1 berarti keduanya tidak berhubungan.")
lap.gambar(GRAFIK / "g09_kata_sering.png",
           "Gambar 5.1 Dua belas kata yang paling sering muncul pada komentar promosi (kiri) dan komentar normal (kanan)", 13.8)
kp, kn = A["kata_sering"]["promosi"], A["kata_sering"]["normal"]
lap.paragraf("Gambar 5.1 memperlihatkan kata yang paling sering muncul di tiap kelas. Pada komentar promosi, “" + kp[0][0] + "” muncul di "
             + persen(kp[0][2]) + " komentar, diikuti “" + kp[1][0] + "” (" + persen(kp[1][2]) + ") dan “" + kp[2][0] + "” (" + persen(kp[2][2])
             + "). Penulisan bergaya “" + kp[3][0] + "” juga muncul di " + persen(kp[3][2]) + " komentar. Pada komentar normal, yang paling "
             "sering adalah kata sapaan dan kata percakapan seperti “" + kn[0][0] + "”, “" + kn[1][0] + "”, dan “"
             + kn[2][0] + "”. Kata yang paling sering di kelas normal pun baru mencapai " + persen(kn[0][2])
             + ", jauh di bawah “" + kp[0][0] + "” di kelas promosi. Perbedaan kosakata inilah yang membuat klasifikasi "
             "menjadi mudah pada dataset ini.")
top = A["top_aturan_judol"]
banyak_conf1 = sum(1 for r in top if r["confidence"] >= 0.999)
lap.paragraf("Dengan pengaturan tersebut ditemukan " + str(A["jumlah_itemset"]) + " itemset dan " + str(A["jumlah_aturan"])
             + " aturan, dan seluruhnya berkonsekuen JUDOL. Tabel 5.1 memuat sepuluh aturan teratas. Aturan {" + top[0]["antecedents"]
             + "} → JUDOL misalnya muncul di " + persen(top[0]["support"], 2) + " komentar dengan confidence " + r3(top[0]["confidence"])
             + " dan lift " + r2(top[0]["lift"]) + ". Confidence 1,000 berarti setiap komentar yang memuat kata tersebut pasti "
             "berlabel promosi, tanpa kecuali. Lift " + r2(top[0]["lift"]) + " berarti komentar yang memuat kata itu " + r2(top[0]["lift"])
             + " kali lebih mungkin merupakan promosi dibandingkan rata-rata, karena hanya " + persen(D["promosi_akhir"] / D["data_akhir"])
             + " komentar yang berlabel promosi.")
lap.tabel("Tabel 5.1 Sepuluh Aturan Asosiasi dengan Konsekuen JUDOL dan Lift Terbesar",
          ["Anteseden", "Support", "Confidence", "Lift"],
          [["{" + r["antecedents"] + "}", r3(r["support"]), r3(r["confidence"]), r2(r["lift"])] for r in top[:10]],
          [7.2, 2.6, 2.6, 2.6])
lap.gambar(GRAFIK / "g10_aturan_asosiasi.png",
           "Gambar 5.2 Seluruh aturan asosiasi berkonsekuen JUDOL, diurutkan menurut support", 13.5)
lemah = sorted([r for r in A["top_aturan"] if r["confidence"] < 0.999], key=lambda r: -r["confidence"])[:4]
lap.paragraf("Aturan berpasangan seperti {alexis17, gue} → JUDOL tidak menambah confidence karena kata alexis17 saja sudah cukup. "
             "Kata-kata yang confidence-nya di bawah 1 adalah kata umum yang lebih sering dipakai di komentar promosi, yaitu "
             + ", ".join("“" + r["antecedents"] + "” (" + r3(r["confidence"]) + ")" for r in lemah)
             + ". Kata-kata itu tidak bisa dipakai sendirian, tetapi berguna sebagai penguat. Tidak ada aturan antarkata yang lolos "
             "saringan confidence 60%, sehingga seluruh aturan berarah ke JUDOL. Aturan-aturan ini sudah berbentuk JIKA–MAKA dan siap "
             "dipakai sebagai pengetahuan awal knowledge base pada Tugas 4.")

# ============================ 6. Model Terbaik dan Kesimpulan ============================
lap.bab("Model Terbaik dan Kesimpulan")
tb = SEMUA[TERBAIK]
klasik = NAMA_ID[TERBAIK_KLASIK]  # model klasik dengan F1-macro tertinggi
# Model yang dibawa ke Tugas 4: model klasik terbaik, kecuali transformer unggul dengan selisih yang berarti
PILIHAN = TERBAIK if (TERBAIK != klasik and tb["f1_macro"] - SEMUA[klasik]["f1_macro"] >= 0.005) else klasik
if PILIHAN == TERBAIK:
    kalimat_pilih = ("Model terbaik pada data uji adalah " + PILIHAN + " dengan F1-macro " + r4(tb["f1_macro"])
                     + ", F1 kelas promosi " + r4(tb["f1_judol"]) + ", dan AUC " + r4(tb["auc"]) + ". ")
else:
    kalimat_pilih = ("F1-macro tertinggi pada data uji diperoleh " + TERBAIK + " (" + r4(tb["f1_macro"])
                     + "), tetapi selisihnya dengan " + klasik + " (" + r4(SEMUA[klasik]["f1_macro"]) + ") hanya "
                     + r3(tb["f1_macro"] - SEMUA[klasik]["f1_macro"]) + ", sedangkan waktu latih dan ukuran modelnya jauh lebih besar. "
                     "Karena itu " + klasik + " yang dipilih. ")
if PILIHAN == klasik:
    kalimat_pilih += klasik + " hanya membutuhkan waktu latih beberapa detik dan mudah dijelaskan lewat fitur karakternya. "
lap.paragraf("Semua model yang dicoba dirangkum pada Tabel 6.1. " + kalimat_pilih
             + "Model terpilih inilah yang akan dikembangkan menjadi knowledge-based system pada Tugas 4, bersama daftar fitur menonjol "
             "dan aturan asosiasi sebagai kandidat pengetahuannya.")
lap.tabel("Tabel 6.1 Peringkat Semua Model pada Data Uji",
          ["Peringkat", "Model", "Akurasi", "F1-macro", "F1 promosi", "AUC"],
          [[str(i), k, r4(SEMUA[k]["akurasi"]), r4(SEMUA[k]["f1_macro"]), r4(SEMUA[k]["f1_judol"]), r4(SEMUA[k]["auc"])] for i, k in enumerate(terurut, 1)],
          [2.4, 5.6, 1.8, 1.8, 1.8, 1.6])
lap.paragraf("Beberapa kesimpulan dapat ditarik dari penerapan metode di atas.")
lap.butir("1. Karena targetnya berupa kelas, klasifikasi merupakan metode yang paling sesuai untuk kasus ini. Dari " + str(len(SEMUA))
          + " model yang dicoba, " + TERBAIK + " memberi hasil terbaik dengan F1-macro " + r4(tb["f1_macro"]) + "."
          + ("" if PILIHAN == TERBAIK else " Meski begitu, " + PILIHAN + " dipilih untuk dikembangkan lebih lanjut karena jauh lebih ringan."))
lap.butir("2. Fitur karakter TF-IDF (2–5 gram) lebih cocok daripada fitur kata karena tidak terpengaruh penulisan bergaya Unicode, "
          "dengan kenaikan F1-macro sekitar " + angka(selisih_kata * 100, 1) + " poin.")
lap.butir("3. Bobot kelas balanced menaikkan recall kelas promosi dari " + r4(K["tanpa penanganan"]["recall_judol"]) + " menjadi "
          + r4(K["class_weight balanced"]["recall_judol"]) + " tanpa membuat presisi turun jauh.")
lap.butir("4. Untuk target berupa kelas, regresi logistik lebih tepat daripada regresi linear. MAE dan RMSE-nya lebih kecil, R²-nya "
          "lebih besar (" + angka(RG["r2"], 3) + " berbanding " + angka(RL["r2"], 3) + "), dan tidak ada prediksi yang jatuh di luar 0–1.")
lap.butir("5. Klastering tidak cocok dipakai untuk memisahkan kelas pada data ini. Klaster yang terbentuk tidak mengikuti label asli "
          "(ARI mendekati nol) dan silhouette-nya di bawah 0,07.")
lap.butir("6. Asosiasi menghasilkan " + str(A["jumlah_aturan_judol"]) + " aturan berkonsekuen JUDOL. Aturan dengan lift terbesar adalah {"
          + top[0]["antecedents"] + "} → JUDOL (confidence " + r3(top[0]["confidence"]) + ", lift " + r2(top[0]["lift"])
          + "). Aturan semacam ini dapat langsung dipakai sebagai aturan JIKA–MAKA pada knowledge base.", sesudah=8)
lap.paragraf("Ada beberapa keterbatasan yang perlu disampaikan. Pertama, dataset hanya memuat komentar 10 sampai 70 karakter, "
             "sehingga promosi yang panjang tidak tercakup. Kedua, skor yang sangat tinggi sebagian disebabkan oleh pola promosi yang "
             "sangat khas pada dataset ini, misalnya nama situs yang berulang. Pada komentar nyata yang lebih beragam, kinerjanya bisa "
             "turun. Ketiga, beberapa kesalahan model ternyata berasal dari label yang meragukan, seperti yang diperlihatkan Tabel 2.3. "
             "Keempat, penulisan sengaja diubah seperti “jud1 onl1ne” belum diuji secara khusus. Label bawaan dataset juga dipakai apa "
             "adanya tanpa pemeriksaan ulang.")

from tempfile import TemporaryDirectory
from laporan_model_b import revisi
with TemporaryDirectory() as direktori:
    awal = Path(direktori) / "tahap_awal.docx"
    lap.simpan(awal, "Tugas 3 - Penerapan Metode Pengolahan Dataset - Kelompok 13")
    revisi(awal, KELUARAN)
print("Laporan tersimpan:", KELUARAN)
print("Model terbaik:", TERBAIK, "F1-macro", tb["f1_macro"])
