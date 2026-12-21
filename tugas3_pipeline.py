# -*- coding: utf-8 -*-
"""
tugas3_pipeline.py - Tugas 3 Advanced Artificial Intelligence (Kelompok 13)
Penerapan metode pada data hasil pra-pemrosesan Tugas 2 (8.270 komentar YouTube):
  1) Klasifikasi : Naive Bayes, Regresi Logistik, SVM, Decision Tree, K-NN, Random Forest, JST (MLP)
  2) Regresi     : regresi linear (Ridge) dibandingkan regresi logistik pada target biner
  3) Klastering  : K-Means, Hierarki (Ward), DBSCAN
  4) Asosiasi    : Apriori (support, confidence, lift)
Metrik evaluasi mengikuti materi kuliah:
  klasifikasi : akurasi, precision, recall, F1, AUC, ROC
  regresi     : MAE, MSE, RMSE, R2
  klastering  : silhouette, Davies-Bouldin, Calinski-Harabasz
Jalankan:  python tugas3_pipeline.py --ulang   (simpan terpisah di hasil_ulang/)
Keluaran : bukti/hasil_semua.json, bukti/skor_uji.npz, bukti/*.csv, model/
"""
import json
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as PipelineSeimbang
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from praolahan import BASE, SEED, bagi_data, muat_data

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
KELUARAN = BASE / "hasil_ulang" if "--ulang" in sys.argv else BASE
BUKTI, MODEL = KELUARAN / "bukti", KELUARAN / "model"
KELUARAN.mkdir(exist_ok=True)
(KELUARAN / "dataset").mkdir(exist_ok=True)
BUKTI.mkdir(exist_ok=True)
MODEL.mkdir(exist_ok=True)
K_FOLD = 5
CV = StratifiedKFold(n_splits=K_FOLD, shuffle=True, random_state=SEED)
hasil = {}


def log(pesan):
    print(f"[{time.strftime('%H:%M:%S')}] {pesan}", flush=True)


def catat(nama, obj):
    (BUKTI / nama).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def metrik_klasifikasi(y_true, y_pred, y_skor=None):
    """Metrik klasifikasi sesuai materi: akurasi, precision, recall, F1 (macro dan kelas promosi), AUC."""
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_1, r_1, f_1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    out = {
        "akurasi": float(accuracy_score(y_true, y_pred)),
        "presisi_macro": float(p_m), "recall_macro": float(r_m), "f1_macro": float(f_m),
        "presisi_judol": float(p_1[0]), "recall_judol": float(r_1[0]), "f1_judol": float(f_1[0]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_skor is not None:
        out["auc"] = float(roc_auc_score(y_true, y_skor))
    return out


def skor_model(model, X):
    """Skor kelas promosi (1): probabilitas bila ada, jika tidak pakai decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def bulatkan(d, n=4):
    return {k: (round(v, n) if isinstance(v, float) else v) for k, v in d.items()}


# =====================================================================
# 0) LINGKUNGAN
# =====================================================================
catat("00_lingkungan.json", {
    "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
    "scikit-learn": sklearn.__version__, "seed": SEED, "k_fold": K_FOLD,
})

# =====================================================================
# 1) DATA: ulangi pra-pemrosesan Tugas 2, lalu bagi 80:20
# =====================================================================
log("1) Menyiapkan data (pra-pemrosesan Tugas 2)...")
df, log_pra = muat_data()
df.to_csv(KELUARAN / "dataset" / "hasil_preprocessing_tugas2.csv", index=False)
X_tr_teks, X_te_teks, y_tr, y_te = bagi_data(df)
y_tr, y_te = y_tr.values, y_te.values
log_pra.update({
    "latih": int(len(y_tr)), "latih_normal": int((y_tr == 0).sum()), "latih_promosi": int((y_tr == 1).sum()),
    "uji": int(len(y_te)), "uji_normal": int((y_te == 0).sum()), "uji_promosi": int((y_te == 1).sum()),
    "panjang_rerata": float(df.panjang.mean()), "panjang_min": int(df.panjang.min()), "panjang_maks": int(df.panjang.max()),
    "kata_unik": len(set(k for t in df.bersih for k in t.split())),
})
catat("01_data.json", log_pra)
hasil["data"] = log_pra
log(f"   {log_pra['data_akhir']} komentar | latih {len(y_tr)} | uji {len(y_te)}")

# =====================================================================
# 2) EKSTRAKSI FITUR: bandingkan tiga susunan TF-IDF
# =====================================================================
log("2) Membandingkan susunan fitur TF-IDF (regresi logistik, 5-fold)...")


def vektor_kata():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)


def vektor_karakter():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=50000, sublinear_tf=True)


def buat_vektor(nama):
    """Susunan fitur TF-IDF: 'kata' (unigram+bigram), 'karakter' (2-5 gram), atau 'gabungan' keduanya."""
    if nama == "kata":
        return [vektor_kata()]
    if nama == "karakter":
        return [vektor_karakter()]
    return [vektor_kata(), vektor_karakter()]


def latih_fitur(vektor, teks):
    for v in vektor:
        v.fit(teks)


def ubah_fitur(vektor, teks):
    return hstack([v.transform(teks) for v in vektor]).tocsr()


def dalam_lipatan(nama, model):
    """Pelajari kamus dan bobot IDF hanya dari bagian latih setiap lipatan."""
    fitur = FeatureUnion([(f"v{i}", v) for i, v in enumerate(buat_vektor(nama))])
    return Pipeline([("tfidf", fitur), ("model", model)])


banding_fitur = {}
for nama in ("kata", "karakter", "gabungan"):
    vektor = buat_vektor(nama)
    latih_fitur(vektor, X_tr_teks)
    X = ubah_fitur(vektor, X_tr_teks)
    lr = LogisticRegression(C=2, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=SEED)
    skor = cross_val_score(dalam_lipatan(nama, lr), X_tr_teks, y_tr, cv=CV,
                           scoring="f1_macro", n_jobs=2, error_score="raise")
    banding_fitur[nama] = {"jumlah_fitur": int(X.shape[1]), "f1_macro_cv": float(skor.mean()), "sd_cv": float(skor.std())}
    log(f"   {nama:10s} fitur={X.shape[1]:6d}  F1-macro CV={skor.mean():.4f}")
FITUR_TERBAIK = max(banding_fitur, key=lambda k: banding_fitur[k]["f1_macro_cv"])
catat("02_fitur.json", {"perbandingan": banding_fitur, "dipilih": FITUR_TERBAIK})
hasil["fitur"] = {"perbandingan": banding_fitur, "dipilih": FITUR_TERBAIK}
log(f"   dipilih: {FITUR_TERBAIK}")

# vektor hanya dilatih pada data latih agar data uji tidak ikut membentuk kamus
VEKTOR = buat_vektor(FITUR_TERBAIK)
latih_fitur(VEKTOR, X_tr_teks)
X_tr, X_te = ubah_fitur(VEKTOR, X_tr_teks), ubah_fitur(VEKTOR, X_te_teks)

# =====================================================================
# 3) KETIDAKSEIMBANGAN KELAS: tanpa penanganan vs class_weight vs SMOTE
# =====================================================================
log("3) Membandingkan penanganan ketidakseimbangan kelas (regresi logistik)...")
LR = dict(C=2, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=SEED)
strategi = {
    "tanpa penanganan": LogisticRegression(**{**LR, "class_weight": None}),
    "class_weight balanced": LogisticRegression(**LR),
    "SMOTE": PipelineSeimbang([("smote", SMOTE(random_state=SEED)), ("clf", LogisticRegression(**{**LR, "class_weight": None}))]),
}
banding_seimbang = {}
for nama, model in strategi.items():
    m = metrik_klasifikasi(y_te, model.fit(X_tr, y_tr).predict(X_te), skor_model(model, X_te))
    banding_seimbang[nama] = bulatkan(m)
    log(f"   {nama:24s} F1-macro={m['f1_macro']:.4f} recall judol={m['recall_judol']:.4f} presisi judol={m['presisi_judol']:.4f}")
catat("03_ketidakseimbangan.json", banding_seimbang)
hasil["ketidakseimbangan"] = banding_seimbang

# =====================================================================
# 4) KLASIFIKASI: tujuh model + GridSearchCV 5-fold
# =====================================================================
log("4) Klasifikasi: tujuh model dengan GridSearchCV 5-fold...")
DAFTAR_MODEL = {
    "Naive Bayes": (MultinomialNB(), {"clf__alpha": [0.1, 0.5, 1.0]}, True),
    "Regresi Logistik": (LogisticRegression(**LR), {"C": [0.5, 1, 2, 5]}, False),
    "SVM": (LinearSVC(class_weight="balanced", random_state=SEED), {"C": [0.1, 0.5, 1, 2]}, False),
    "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                      {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5]}, False),
    "K-NN": (KNeighborsClassifier(weights="distance", metric="cosine", n_jobs=2), {"n_neighbors": [3, 5, 9, 15]}, False),
    "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=2),
                      {"max_features": ["sqrt", 0.1]}, False),
    "JST (MLP)": (MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, n_iter_no_change=5, max_iter=60, random_state=SEED),
                  {"clf__alpha": [1e-4, 1e-3]}, True),
}
klasifikasi, skor_uji, model_terlatih, skor_cv = {}, {"y_uji": y_te}, {}, {}
for nama, (model, grid, pakai_smote) in DAFTAR_MODEL.items():
    t0 = time.time()
    estim = PipelineSeimbang([("smote", SMOTE(random_state=SEED)), ("clf", model)]) if pakai_smote else model
    gs = GridSearchCV(dalam_lipatan(FITUR_TERBAIK, estim), {"model__"+k: v for k, v in grid.items()},
                      cv=CV, scoring="f1_macro", n_jobs=2, refit=True, error_score="raise")
    gs.fit(X_tr_teks, y_tr)
    skor_cv[nama] = gs.best_score_
    m = metrik_klasifikasi(y_te, gs.predict(X_te_teks), skor_model(gs, X_te_teks))
    i = gs.best_index_
    klasifikasi[nama] = bulatkan({
        **m,
        "parameter_terbaik": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},
        "f1_macro_cv": float(gs.cv_results_["mean_test_score"][i]),
        "sd_cv": float(gs.cv_results_["std_test_score"][i]),
        "waktu_latih_detik": time.time() - t0,
        "penanganan_kelas": "SMOTE" if pakai_smote else "class_weight balanced" if nama != "K-NN" else "tidak ada",
    })
    model_terlatih[nama] = gs.best_estimator_.named_steps["model"]
    kunci = re.sub(r"\W+", "_", nama.lower())
    skor_uji[f"{kunci}_pred"] = gs.predict(X_te_teks)
    skor_uji[f"{kunci}_skor"] = skor_model(gs, X_te_teks)
    log(f"   {nama:18s} CV={klasifikasi[nama]['f1_macro_cv']:.4f}  uji: akurasi={m['akurasi']:.4f} F1-macro={m['f1_macro']:.4f} "
        f"F1 judol={m['f1_judol']:.4f} AUC={m['auc']:.4f}  ({time.time() - t0:.0f}s) {klasifikasi[nama]['parameter_terbaik']}")
catat("04_klasifikasi.json", klasifikasi)
hasil["klasifikasi"] = klasifikasi
np.savez_compressed(BUKTI / "skor_uji.npz", **skor_uji)

# fitur paling menonjol menurut regresi logistik (bahan knowledge base Tugas 4)
log("   mengambil fitur paling menonjol (koefisien regresi logistik)...")
koef = np.asarray(model_terlatih["Regresi Logistik"].coef_).ravel()
nama_fitur = np.concatenate([v.get_feature_names_out() for v in VEKTOR])
urut = np.argsort(koef)


def bermakna(i):
    """Buang fitur yang hanya berisi tanda baca, spasi, atau satu huruf/angka."""
    return sum(ch.isalnum() for ch in nama_fitur[i]) >= 2


fitur_penting = {
    "mendorong_promosi": [(str(nama_fitur[i]), float(koef[i])) for i in urut[::-1] if bermakna(i)][:20],
    "mendorong_normal": [(str(nama_fitur[i]), float(koef[i])) for i in urut if bermakna(i)][:20],
}
catat("04_fitur_menonjol.json", fitur_penting)

# =====================================================================
# 5) REGRESI: regresi linear (Ridge) vs regresi logistik pada target biner
# =====================================================================
log("5) Regresi: regresi linear (Ridge) vs regresi logistik...")


def metrik_regresi(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"mae": float(mean_absolute_error(y_true, y_pred)), "mse": float(mse),
            "rmse": float(np.sqrt(mse)), "r2": float(r2_score(y_true, y_pred))}


gs_ridge = GridSearchCV(dalam_lipatan(FITUR_TERBAIK, Ridge()), {"model__alpha": [0.01, 0.1, 1, 10, 100]},
                        cv=CV, scoring="neg_root_mean_squared_error", n_jobs=2, error_score="raise")
gs_ridge.fit(X_tr_teks, y_tr)
pred_lin = gs_ridge.predict(X_te_teks)
gs_lr = model_terlatih["Regresi Logistik"]
pred_log = gs_lr.predict_proba(X_te)[:, 1]
regresi = {
    "baseline_rerata": {**metrik_regresi(y_te, np.full(len(y_te), y_tr.mean()))},
    "regresi_linear": {**metrik_regresi(y_te, pred_lin), "alpha": gs_ridge.best_params_["model__alpha"],
                       "prediksi_min": float(pred_lin.min()), "prediksi_maks": float(pred_lin.max()),
                       "di_luar_0_1": float(((pred_lin < 0) | (pred_lin > 1)).mean())},
    "regresi_logistik": {**metrik_regresi(y_te, pred_log), "C": gs_lr.C,
                         "prediksi_min": float(pred_log.min()), "prediksi_maks": float(pred_log.max()),
                         "di_luar_0_1": float(((pred_log < 0) | (pred_log > 1)).mean())},
}
for k, p in (("regresi_linear", (pred_lin >= 0.5).astype(int)), ("regresi_logistik", (pred_log >= 0.5).astype(int))):
    regresi[k].update({k2: v for k2, v in bulatkan(metrik_klasifikasi(y_te, p)).items()
                       if k2 in ("akurasi", "f1_macro", "f1_judol", "presisi_judol", "recall_judol")})
    regresi[k] = bulatkan(regresi[k])
regresi["baseline_rerata"] = bulatkan(regresi["baseline_rerata"])
skor_uji["regresi_linear_skor"], skor_uji["regresi_logistik_skor"] = pred_lin, pred_log
np.savez_compressed(BUKTI / "skor_uji.npz", **skor_uji)
catat("05_regresi.json", regresi)
hasil["regresi"] = regresi
for k in ("baseline_rerata", "regresi_linear", "regresi_logistik"):
    r = regresi[k]
    log(f"   {k:18s} MAE={r['mae']:.4f} MSE={r['mse']:.4f} RMSE={r['rmse']:.4f} R2={r['r2']:.4f}"
        + (f"  F1-macro={r['f1_macro']:.4f}" if "f1_macro" in r else ""))

# =====================================================================
# 6) KLASTERING: K-Means, Hierarki (Ward), DBSCAN (tanpa label)
# =====================================================================
log("6) Klastering pada seluruh 8.270 komentar (TF-IDF kata + SVD 100)...")
vektor_klaster = vektor_kata()
X_semua = vektor_klaster.fit_transform(df["bersih"])
svd = TruncatedSVD(n_components=100, random_state=SEED)
Z = Normalizer().fit_transform(svd.fit_transform(Normalizer().fit_transform(X_semua)))
y_semua = df["label"].values
log(f"   dimensi SVD={Z.shape}, variansi terjelaskan={svd.explained_variance_ratio_.sum():.3f}")


def metrik_klaster(label_klaster):
    n = len(label_klaster)
    m = {  # kemurnian: bagian terbesar tiap klaster dihitung dari label asli
        "jumlah_klaster": len(set(label_klaster)) - (1 if -1 in label_klaster else 0),
        "ari": float(adjusted_rand_score(y_semua, label_klaster)),
        "nmi": float(normalized_mutual_info_score(y_semua, label_klaster)),
        "kemurnian": float(sum(np.bincount(y_semua[label_klaster == k]).max() for k in set(label_klaster) if k != -1) / n),
    }
    pakai = label_klaster != -1
    if 2 <= m["jumlah_klaster"] <= int(pakai.sum()) - 1:  # silhouette butuh 2 klaster atau lebih
        m["silhouette"] = float(silhouette_score(Z[pakai], label_klaster[pakai]))
        m["davies_bouldin"] = float(davies_bouldin_score(Z[pakai], label_klaster[pakai]))
        m["calinski_harabasz"] = float(calinski_harabasz_score(Z[pakai], label_klaster[pakai]))
    m["bagian_noise"] = float((~pakai).mean())
    return m


kmeans = {}
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    m = metrik_klaster(km.labels_)
    m["inertia"] = float(km.inertia_)
    kmeans[k] = bulatkan(m)
    log(f"   K-Means k={k}: silhouette={m['silhouette']:.4f} DB={m['davies_bouldin']:.4f} CH={m['calinski_harabasz']:.1f} ARI={m['ari']:.4f}")
k_terbaik = max(kmeans, key=lambda k: kmeans[k]["silhouette"])
kmeans[k_terbaik]["is_terbaik"] = True

konek = kneighbors_graph(Z, n_neighbors=10, include_self=False)
hierarki = {}
for k in sorted({2, k_terbaik}):
    label_h = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=konek).fit_predict(Z)
    hierarki[k] = bulatkan(metrik_klaster(label_h))
    log(f"   Ward k={k}: silhouette={hierarki[k]['silhouette']:.4f} DB={hierarki[k]['davies_bouldin']:.4f}")

dbscan = {}
for eps in [round(e, 2) for e in np.arange(0.05, 0.65, 0.05)]:
    label_d = DBSCAN(eps=eps, min_samples=5).fit_predict(Z)
    dbscan[eps] = bulatkan(metrik_klaster(label_d))
kandidat = [e for e, m in dbscan.items() if m["jumlah_klaster"] >= 2 and m.get("silhouette") is not None and m["bagian_noise"] <= 0.5]
cadangan = [e for e, m in dbscan.items() if m["jumlah_klaster"] >= 2 and m.get("silhouette") is not None]
# pilih epsilon dengan silhouette tertinggi, utamakan yang bagian noise-nya tidak lebih dari 50%
eps_terbaik = (max(kandidat or cadangan, key=lambda e: dbscan[e]["silhouette"]) if (kandidat or cadangan)
               else min(dbscan, key=lambda e: dbscan[e]["bagian_noise"]))
dbscan[eps_terbaik]["is_terbaik"] = True
log(f"   DBSCAN eps={eps_terbaik}: {dbscan[eps_terbaik]}")

label_km_terbaik = KMeans(n_clusters=k_terbaik, n_init=10, random_state=SEED).fit_predict(Z)
matriks_klaster = pd.crosstab(pd.Series(label_km_terbaik, name="klaster"), pd.Series(y_semua, name="label")).to_dict()
klastering = {
    "svd_variansi": float(svd.explained_variance_ratio_.sum()),
    "kmeans": kmeans, "k_terbaik_silhouette": int(k_terbaik),
    "hierarki": hierarki, "dbscan": dbscan, "eps_terbaik": float(eps_terbaik),
    "silhouette_k2": kmeans[2]["silhouette"],
    "komposisi_klaster_vs_label": {str(k): {str(c): int(v) for c, v in d.items()} for k, d in matriks_klaster.items()},
}
catat("06_klastering.json", klastering)
hasil["klastering"] = klastering
pd.DataFrame([{"k": k, **v} for k, v in kmeans.items()]).to_csv(BUKTI / "06_kmeans_per_k.csv", index=False)
np.save(BUKTI / "06_z_svd.npy", Z.astype(np.float32))
np.save(BUKTI / "06_label_klaster.npy", label_km_terbaik)

# =====================================================================
# 7) ASOSIASI: Apriori atas kata-kata (support, confidence, lift)
# =====================================================================
log("7) Asosiasi: Apriori (min support 1%, min confidence 60%, lift >= 1.2)...")
RE_TOKEN = re.compile(r"[a-z0-9]")


def keranjang(teks):
    return [t for t in teks.split() if len(t) >= 2 and RE_TOKEN.search(t)]


daftar_token = df["bersih"].map(keranjang)
frekuensi = {}
for toks in daftar_token:
    for t in set(toks):
        frekuensi[t] = frekuensi.get(t, 0) + 1
kosakata = {t for t, n in frekuensi.items() if n >= 0.01 * len(df)}
transaksi = [[t for t in toks if t in kosakata] + (["JUDOL"] if y == 1 else []) for toks, y in zip(daftar_token, df["label"])]
encoder = TransactionEncoder()
onehot = pd.DataFrame(encoder.fit(transaksi).transform(transaksi), columns=encoder.columns_)
MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT = 0.01, 0.6, 1.2
sering = apriori(onehot, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)
aturan = association_rules(sering, metric="confidence", min_threshold=MIN_CONFIDENCE)
aturan = aturan[aturan["lift"] >= MIN_LIFT].copy()
aturan["antecedents"] = aturan["antecedents"].map(lambda s: ", ".join(sorted(s)))
aturan["consequents"] = aturan["consequents"].map(lambda s: ", ".join(sorted(s)))
aturan = aturan.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
aturan.to_csv(BUKTI / "07_aturan_asosiasi.csv", index=False)
sering_out = sering.copy()
sering_out["itemsets"] = sering_out["itemsets"].map(lambda s: ", ".join(sorted(s)))
sering_out.assign(panjang=sering_out["itemsets"].str.count(",") + 1).to_csv(BUKTI / "07_itemset_sering.csv", index=False)
aturan_judol = aturan[aturan["consequents"] == "JUDOL"].head(15)
# 12 kata yang paling sering muncul di tiap kelas (minimal muncul di 2% dokumen kelas)
teratas = {}
df_p, df_n = daftar_token[df.label == 1], daftar_token[df.label == 0]
for kelas, daftar, ambang in (("promosi", df_p, 0.02 * len(df_p)), ("normal", df_n, 0.02 * len(df_n))):
    hit = {}
    for toks in daftar:
        for t in set(toks):
            hit[t] = hit.get(t, 0) + 1
    teratas[kelas] = [(t, n, n / len(daftar)) for t, n in sorted(((t, n) for t, n in hit.items() if n >= ambang), key=lambda x: -x[1])[:12]]
asosiasi = {
    "jumlah_transaksi": len(transaksi), "jumlah_item": int(onehot.shape[1]),
    "min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE, "min_lift": MIN_LIFT,
    "jumlah_itemset": int(len(sering)), "jumlah_aturan": int(len(aturan)),
    "jumlah_aturan_judol": int((aturan["consequents"] == "JUDOL").sum()),
    "top_aturan": aturan.head(15)[["antecedents", "consequents", "support", "confidence", "lift"]].round(4).to_dict("records"),
    "top_aturan_judol": aturan_judol[["antecedents", "consequents", "support", "confidence", "lift"]].round(4).to_dict("records"),
    "kata_sering": {k: [(t, int(n), round(s, 4)) for t, n, s in v] for k, v in teratas.items()},
}
catat("07_asosiasi.json", asosiasi)
hasil["asosiasi"] = asosiasi
log(f"   {len(sering)} itemset, {len(aturan)} aturan ({asosiasi['jumlah_aturan_judol']} berkonsekuen JUDOL)")
for r in asosiasi["top_aturan_judol"][:6]:
    log(f"   {{{r['antecedents']}}} -> JUDOL  support={r['support']:.3f} confidence={r['confidence']:.3f} lift={r['lift']:.2f}")

# =====================================================================
# 8) SIMPAN HASIL & MODEL TERBAIK (model klasik)
# =====================================================================
terbaik = max(skor_cv, key=skor_cv.get)
joblib.dump({"nama": terbaik, "vektor": VEKTOR, "model": model_terlatih[terbaik]},
            MODEL / "model_klasifikasi_terbaik.joblib")
# regresi logistik selalu disimpan karena koefisiennya dipakai sebagai bahan knowledge base
joblib.dump({"vektor": VEKTOR, "model": model_terlatih["Regresi Logistik"], "nama_fitur": nama_fitur.tolist()},
            MODEL / "model_regresi_logistik.joblib")
hasil["model_klasik_terbaik"] = terbaik
np.savez_compressed(BUKTI / "skor_uji.npz", **skor_uji)
(BUKTI / "hasil_semua.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
log(f"   model klasik terbaik (F1-macro CV): {terbaik}")
log(f"Selesai. Hasil tersimpan di {BUKTI / 'hasil_semua.json'}")
