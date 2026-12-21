"""Periksa ulang angka arsip tanpa membuka model joblib lama."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, f1_score)
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent
BARU = BASE / "hasil_ulang"


def baca(folder, nama):
    return json.loads((folder / nama).read_text(encoding="utf8"))


def periksa_skor(folder, y, indo=False):
    """Hitung semua metrik klasifikasi dari label, prediksi, dan skor individual."""
    catatan = baca(folder, "08_indobert.json" if indo else "04_klasifikasi.json")
    baris = {}
    with np.load(folder / ("skor_indobert.npz" if indo else "skor_uji.npz")) as data:
        np.testing.assert_array_equal(y, data["y_uji"])
        for nama in (["embedding_lr", "finetune"] if indo else catatan):
            k = re.sub(r"\W+", "_", nama.lower())
            pred, skor = data[k+"_pred"], data[k+"_skor"]
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            m = dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                     akurasi=accuracy_score(y, pred), auc=roc_auc_score(y, skor))
            for akhiran, avg in [("macro", "macro"), ("judol", "binary")]:
                p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg)
                m.update({f"presisi_{akhiran}": p, f"recall_{akhiran}": r, f"f1_{akhiran}": f})
            for metrik, nilai in m.items():
                if round(float(nilai), 4) != catatan[nama][metrik]:
                    raise ValueError(f"{nama} {metrik} berbeda dari arsip {folder}")
            baris[nama] = {key: round(v, 4) for key, v in m.items()}
    return baris


def uji_video(df):
    """Uji tambahan dengan video terpisah dan SVM tetap, tanpa pencarian parameter."""
    mentah = pd.read_csv(BASE / "dataset/judionline_v3_mentah.csv")
    # Ambil sumber dari kemunculan pertama, sesuai drop_duplicates(keep='first').
    sumber = mentah.drop_duplicates(["komentar", "label"])
    gabung = df.merge(sumber[["komentar", "label", "video_id"]], how="left",
                      on=["komentar", "label"], validate="one_to_one")
    grup = gabung.video_id
    if grup.isna().any():
        raise ValueError("Ada video tanpa ID.")
    X, y = gabung.bersih, gabung.label
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    hasil = []
    for latih, uji in cv.split(X, y, groups=grup):
        if set(grup.iloc[latih]) & set(grup.iloc[uji]):
            raise ValueError("Video latih dan uji tumpang tindih")
        model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                               min_df=3, max_features=50000, sublinear_tf=True),
                              LinearSVC(C=2, class_weight="balanced", random_state=42))
        pred = model.fit(X.iloc[latih], y.iloc[latih]).predict(X.iloc[uji])
        hasil.append(dict(n=len(uji), video=int(grup.iloc[uji].nunique()),
                          promosi=int(y.iloc[uji].sum()),
                          f1_macro=round(f1_score(y.iloc[uji], pred, average="macro"), 6)))
    return dict(lipatan=hasil, rerata=round(float(np.mean([h["f1_macro"] for h in hasil])), 4))


def main():
    file = "dataset/hasil_preprocessing_tugas2.csv"
    df = pd.read_csv(BARU / file)
    pd.testing.assert_frame_equal(df, pd.read_csv(BASE / file))
    if df.isna().any().any() or not df.bersih.is_unique or not df.bersih.str.len().between(10, 70).all():
        raise ValueError("Periksa nilai kosong, duplikat atau panjang teks")
    latih, uji = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
    if set(latih.bersih) & set(uji.bersih):
        raise ValueError("Teks latih dan uji tumpang tindih")
    hasil = {"baris_cocok": len(df), "latih": len(latih), "uji": len(uji),
             "arsip": {**periksa_skor(BASE/"bukti", uji.label),
                       **periksa_skor(BASE/"bukti", uji.label, indo=True)}}
    print("Metrik arsip cocok untuk", len(hasil["arsip"]), "model.")
    if (BARU / "bukti/04_klasifikasi.json").exists():
        hasil["pelatihan_ulang"] = periksa_skor(BARU/"bukti", uji.label)
        print("Metrik pelatihan ulang cocok untuk", len(hasil["pelatihan_ulang"]), "model.")
    hasil["uji_terpisah_per_video"] = uji_video(df)
    print(hasil["uji_terpisah_per_video"])
    (BARU / "audit.json").write_text(json.dumps(hasil, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
