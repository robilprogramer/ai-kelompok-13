# -*- coding: utf-8 -*-
"""
buat_grafik.py - Membuat seluruh grafik laporan Tugas 3 dari berkas di folder bukti/.
Jalankan setelah tugas3_pipeline.py (dan bila ada indobert_pipeline.py) selesai.
Jalankan:  python buat_grafik.py
Keluaran : grafik/g01 ... g11 (PNG)
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import roc_curve

from praolahan import BASE, SEED

BUKTI, GRAFIK = BASE / "bukti", BASE / "grafik"
GRAFIK.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.dpi": 150,
    # cadangan font untuk huruf/digit bergaya Unicode (contoh: 𝟖𝟖, 𝘼𝙇𝙀𝙓𝙄𝙎17)
    "font.family": ["DejaVu Sans", "Segoe UI Symbol", "Cambria Math"],
})
WARNA = {"utama": "#4C2A85", "promosi": "#C0392B", "normal": "#2E86C1", "abu": "#AEB6BF"}
H = json.loads((BUKTI / "hasil_semua.json").read_text(encoding="utf-8"))
SKOR = np.load(BUKTI / "skor_uji.npz")
df = pd.read_csv(BASE / "dataset" / "hasil_preprocessing_tugas2.csv")

INDO = {"finetune": "IndoBERT fine-tuning", "embedding_lr": "IndoBERT embedding + regresi logistik"}
# Nama model klasik samakan dengan tabel di laporan
NAMA_ID = {"Naive Bayes": "Naive Bayes", "Regresi Logistik": "Regresi logistik", "SVM": "SVM (LinearSVC)",
           "Decision Tree": "Decision tree", "K-NN": "K-NN", "Random Forest": "Random forest", "JST (MLP)": "JST (MLP)"}
ID_NAMA = {v: k for k, v in NAMA_ID.items()}
KLAS = {NAMA_ID[k]: v for k, v in H["klasifikasi"].items()}  # grafik bab 2 memakai model klasik saja
URUTAN = sorted(KLAS, key=lambda k: KLAS[k]["f1_macro"])
ADA_INDO = (BUKTI / "skor_indobert.npz").exists()
if ADA_INDO:
    I = json.loads((BUKTI / "08_indobert.json").read_text(encoding="utf-8"))
    SEMUA = dict(KLAS)
    SEMUA.update({nama: I[jenis] for jenis, nama in INDO.items()})
else:
    SEMUA = dict(KLAS)


def simpan(nama):
    plt.tight_layout()
    plt.savefig(GRAFIK / nama, bbox_inches="tight")
    plt.close()


def kunci(nama):
    return re.sub(r"\W+", "_", nama.lower())


def prediksi_dan_skor(nama):
    """Ambil prediksi dan skor model klasik dari berkas hasil."""
    k = kunci(ID_NAMA[nama])
    return SKOR[f"{k}_pred"], SKOR[f"{k}_skor"]


# ---------------- g01 distribusi label ----------------
d, fig, ax = H["data"], plt.figure(figsize=(6.3, 2.7)), plt.gca()
posisi, lebar = np.arange(3), 0.36
normal = [d["normal_mentah"], d["normal_akhir"], d["latih_normal"]]
promosi = [d["promosi_mentah"], d["promosi_akhir"], d["latih_promosi"]]
ax.bar(posisi - lebar / 2, normal, lebar, label="Normal (0)", color=WARNA["normal"])
ax.bar(posisi + lebar / 2, promosi, lebar, label="Promosi judi online (1)", color=WARNA["promosi"])
for i, (a, b) in enumerate(zip(normal, promosi)):
    ax.text(i - lebar / 2, a + 70, f"{a:,}".replace(",", "."), ha="center", fontsize=9)
    ax.text(i + lebar / 2, b + 70, f"{b:,}".replace(",", "."), ha="center", fontsize=9)
ax.set_xticks(posisi, ["Data mentah", "Setelah pra-pemrosesan", "Data latih (80%)"])
ax.set_ylabel("Jumlah komentar")
ax.set_ylim(0, 6900)
ax.legend(frameon=False)
simpan("g01_distribusi_label.png")

# ---------------- g02 fitur & ketidakseimbangan ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
F, pilih = H["fitur"]["perbandingan"], H["fitur"]["dipilih"]
label_id = {"kata": "Kata\n(1-2 gram)", "karakter": "Karakter\n(2-5 gram)", "gabungan": "Gabungan\nkata + karakter"}
nilai = [F[k]["f1_macro_cv"] for k in ("kata", "karakter", "gabungan")]
warna = [WARNA["utama"] if k == pilih else WARNA["abu"] for k in ("kata", "karakter", "gabungan")]
a1.bar(range(3), nilai, color=warna, width=0.6)
for i, v in enumerate(nilai):
    a1.text(i, v + 0.0012, f"{v:.4f}".replace(".", ","), ha="center", fontsize=9)
a1.set_xticks(range(3), [label_id[k] for k in ("kata", "karakter", "gabungan")], fontsize=9)
a1.set_ylim(0.94, 0.99)
a1.set_ylabel("F1-macro (validasi silang)")
a1.set_title("Susunan fitur TF-IDF")
K = H["ketidakseimbangan"]
a2.bar(np.arange(3) - 0.19, [K[k]["f1_macro"] for k in K], 0.38, label="F1-macro", color=WARNA["utama"])
a2.bar(np.arange(3) + 0.19, [K[k]["recall_judol"] for k in K], 0.38, label="Recall kelas promosi", color=WARNA["promosi"])
for i, k in enumerate(K):
    a2.text(i - 0.19, K[k]["f1_macro"] + 0.0012, f"{K[k]['f1_macro']:.3f}".replace(".", ","), ha="center", fontsize=8.5)
    a2.text(i + 0.19, K[k]["recall_judol"] + 0.0012, f"{K[k]['recall_judol']:.3f}".replace(".", ","), ha="center", fontsize=8.5)
a2.set_xticks(range(3), ["Tanpa\npenanganan", "class_weight\nbalanced", "SMOTE"], fontsize=9)
a2.set_title("Penanganan ketidakseimbangan kelas")
a2.set_ylim(0.9, 1.075)  # ruang di atas untuk legenda supaya tidak menimpa batang
a2.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
simpan("g02_fitur_dan_kelas.png")

# ---------------- g03 perbandingan model ----------------
fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(URUTAN) + 1.6))
y = np.arange(len(URUTAN))
ax.barh(y + 0.19, [KLAS[k]["f1_macro"] for k in URUTAN], 0.38, label="F1-macro", color=WARNA["utama"])
ax.barh(y - 0.19, [KLAS[k]["f1_judol"] for k in URUTAN], 0.38, label="F1 kelas promosi", color=WARNA["promosi"])
for i, k in enumerate(URUTAN):
    ax.text(KLAS[k]["f1_macro"] + 0.001, i + 0.19, f"{KLAS[k]['f1_macro']:.3f}".replace(".", ","), va="center", fontsize=8.5)
    ax.text(KLAS[k]["f1_judol"] + 0.001, i - 0.19, f"{KLAS[k]['f1_judol']:.3f}".replace(".", ","), va="center", fontsize=8.5)
ax.set_yticks(y, URUTAN, fontsize=9)
ax.set_xlim(0.6, 1.03)
ax.set_ylim(-0.6, len(URUTAN) - 0.4 + 0.75)  # ruang di atas untuk legenda supaya tidak menimpa batang
ax.set_xlabel("Skor pada data uji")
ax.legend(frameon=False, loc="upper center", ncol=2)
simpan("g03_perbandingan_model.png")

# ---------------- g04 confusion matrix (4 model terbaik, susunan 2x2 agar terbaca saat dicetak) ----------------
y_uji = SKOR["y_uji"]
teratas = URUTAN[::-1][:4]
fig, sumbu = plt.subplots(2, 2, figsize=(7.4, 5.3))
for ax, nama in zip(sumbu.ravel(), teratas):
    pred, _ = prediksi_dan_skor(nama)
    cm = np.array([[((pred == 0) & (y_uji == 0)).sum(), ((pred == 1) & (y_uji == 0)).sum()],
                   [((pred == 0) & (y_uji == 1)).sum(), ((pred == 1) & (y_uji == 1)).sum()]])
    ax.imshow(cm, cmap="Purples", vmin=0, vmax=cm.max() * 1.25)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}".replace(",", "."), ha="center", va="center", fontsize=13,
                color="white" if v > cm.max() * 0.6 else "black")
    ax.set_xticks([0, 1], ["Normal", "Promosi"], fontsize=9)
    ax.set_yticks([0, 1], ["Normal", "Promosi"], fontsize=9)
    ax.set_xlabel("Prediksi", fontsize=9)
    ax.set_ylabel("Aktual", fontsize=9)
    ax.set_title(f"{nama}\nakurasi {(pred == y_uji).mean():.3f}".replace(".", ","), fontsize=10)
    ax.grid(False)
simpan("g04_confusion_matrix.png")

# ---------------- g05 ROC ----------------
fig, ax = plt.subplots(figsize=(5.8, 4.8))
for nama in sorted(KLAS, key=lambda k: KLAS[k]["auc"], reverse=True):
    _, s = prediksi_dan_skor(nama)
    fpr, tpr, _ = roc_curve(y_uji, s)
    ax.plot(fpr, tpr, lw=1.5, label=f"{nama} (AUC={KLAS[nama]['auc']:.3f})".replace(".", ","))
ax.plot([0, 1], [0, 1], "--", color=WARNA["abu"], lw=1, label="Tebakan acak")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(frameon=False, fontsize=7, loc="lower right")
simpan("g05_kurva_roc.png")

# ---------------- g06 regresi ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
for ax, kol, judul in ((a1, "regresi_linear_skor", "Regresi linear (Ridge)"), (a2, "regresi_logistik_skor", "Regresi logistik")):
    s = SKOR[kol]
    bins = np.linspace(-0.3, 1.5, 37)
    ax.hist(s[y_uji == 0], bins=bins, alpha=0.65, label="Aktual normal", color=WARNA["normal"])
    ax.hist(s[y_uji == 1], bins=bins, alpha=0.65, label="Aktual promosi", color=WARNA["promosi"])
    ax.axvline(0.5, color="black", ls="--", lw=1)
    ax.set_title(judul)
    ax.set_xlabel("Nilai prediksi")
a1.set_ylabel("Jumlah komentar uji")
a2.legend(frameon=False, fontsize=8.5)
simpan("g06_regresi.png")

# ---------------- g07 elbow K-Means ----------------
Kk = pd.read_csv(BUKTI / "06_kmeans_per_k.csv")
k_sil = int(H["klastering"]["k_terbaik_silhouette"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
a1.plot(Kk["k"], Kk["inertia"], "o-", color=WARNA["utama"])
a1.set_xlabel("Jumlah klaster (k)")
a1.set_ylabel("Inertia")
a1.set_title("Metode elbow")
a2.plot(Kk["k"], Kk["silhouette"], "o-", label="Silhouette", color=WARNA["utama"])
a2.plot(Kk["k"], Kk["ari"], "s--", label="ARI terhadap label asli", color=WARNA["promosi"])
a2.axhline(0, color="black", lw=0.8)
a2.set_xlabel("Jumlah klaster (k)")
a2.set_ylabel("Skor")
a2.set_title("Silhouette dan ARI untuk tiap k")
a2.legend(frameon=False, fontsize=9)
simpan("g07_elbow_kmeans.png")

# ---------------- g08 sebaran klaster ----------------
Z = np.load(BUKTI / "06_z_svd.npy")
lab = df["label"].values
k2 = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(Z)
lab_k = np.load(BUKTI / "06_label_klaster.npy")
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9.6, 3.4))
a1.scatter(Z[:, 0], Z[:, 1], c=lab, cmap="coolwarm", s=4, alpha=0.6)
a1.set_title("Label asli\n(biru = normal, merah = promosi)", fontsize=9)
a2.scatter(Z[:, 0], Z[:, 1], c=k2, cmap="viridis", s=4, alpha=0.6)
a2.set_title("Klaster K-Means, k = 2\n(ARI = "
             + f"{H['klastering']['kmeans']['2']['ari']:.3f})".replace(".", ","), fontsize=9)
a3.scatter(Z[:, 0], Z[:, 1], c=lab_k, cmap="tab10", s=4, alpha=0.6)
a3.set_title(f"Klaster K-Means, k = {k_sil}\n(ARI = " + f"{H['klastering']['kmeans'][str(k_sil)]['ari']:.3f})".replace(".", ","), fontsize=9)
for ax in (a1, a2, a3):
    ax.set_xlabel("SVD 1")
    ax.set_ylabel("SVD 2")
    ax.grid(False)
simpan("g08_sebaran_klaster.png")

# ---------------- g09 kata sering ----------------
kata = H["asosiasi"]["kata_sering"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 4.0))
for ax, kls, judul, warna in ((a1, "promosi", "Komentar promosi judi online", WARNA["promosi"]),
                              (a2, "normal", "Komentar normal", WARNA["normal"])):
    daftar = kata[kls][:12][::-1]
    ax.barh([f"“{t}”" for t, _, _ in daftar], [s * 100 for _, _, s in daftar], color=warna)
    for i, (_, _, s) in enumerate(daftar):
        ax.text(s * 100 + 0.3, i, f"{s * 100:.1f}".replace(".", ",") + "%", va="center", fontsize=8)
    ax.set_xlim(0, max(s for _, _, s in daftar) * 125)
    ax.set_xlabel("% komentar kelas yang memuat kata")
    ax.set_title(judul)
simpan("g09_kata_sering.png")

# ---------------- g10 aturan asosiasi ----------------
aturan = pd.read_csv(BUKTI / "07_aturan_asosiasi.csv").sort_values("support", ascending=False).head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.4, 3.5))
ax.barh([f"{{{a}}} → JUDOL" for a in aturan["antecedents"]], aturan["support"] * 100, color=WARNA["utama"])
for i, (_, r) in enumerate(aturan.iterrows()):
    ax.text(r["support"] * 100 + 0.06, i, f"conf {r['confidence']:.2f}, lift {r['lift']:.2f}".replace(".", ","), va="center", fontsize=8)
ax.set_xlabel("Support aturan (% dari seluruh komentar)")
ax.set_xlim(0, max(aturan["support"] * 100) * 1.45)
simpan("g10_aturan_asosiasi.png")

# ---------------- g11 fitur menonjol ----------------
FP = json.loads((BUKTI / "04_fitur_menonjol.json").read_text(encoding="utf-8"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 4.4))
for ax, kls, judul, warna in ((a1, "mendorong_promosi", "Mendorong ke kelas promosi", WARNA["promosi"]),
                              (a2, "mendorong_normal", "Mendorong ke kelas normal", WARNA["normal"])):
    daftar = FP[kls][:15][::-1]
    ax.barh([f"“{t.strip()}”" for t, _ in daftar], [abs(c) for _, c in daftar], color=warna)
    ax.set_title(judul)
    ax.set_xlabel("Besar koefisien regresi logistik")
simpan("g11_fitur_menonjol.png")

print("Grafik tersimpan:", len(list(GRAFIK.glob("g*.png"))), "berkas di", GRAFIK)
print("Model diurutkan menurut F1-macro data uji:")
for k in sorted(SEMUA, key=lambda k: -SEMUA[k]["f1_macro"]):
    m = SEMUA[k]
    print(f"  {k:40s} akurasi={m['akurasi']:.4f} F1-macro={m['f1_macro']:.4f} F1 promosi={m['f1_judol']:.4f} AUC={m['auc']:.4f}")
