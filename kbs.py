"""Demo Kelompok 13. Jalankan python kbs.py --demo atau python kbs.py --interaktif."""
import argparse
import json
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import confusion_matrix, f1_score
from praolahan import BASE, bagi_data, bersihkan_teks
from normalisasi import normalisasi

HASIL = BASE / "hasil_ulang"
MODEL = HASIL / "model/model_klasifikasi_terbaik.joblib"
BASIS = HASIL / "basis_pengetahuan.json"
PAKAR = BASE / "demo_web/aturan_pakar.json"
CONTOH = [
    "Terima kasih sudah membahas dampak judi online",
    "Main di alexis17 gacir banget, langsung jepe",
    "Situs slot terpercaya depo kecil langsung jackpot",
    "Semoga tim Indonesia menang di final besok",
    "Semoga rezeki keluarga kita lancar",
    "👍👍",
]


def simpan(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def data():
    df = pd.read_csv(HASIL / "dataset/hasil_preprocessing_tugas2.csv")
    return bagi_data(df)


def buat_basis(latih, label, *, min_support=0.01):
    """Apriori hanya melihat transaksi latih. JUDOL adalah penanda label, bukan kata masukan."""
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    import re

    if not latih.index.equals(label.index):
        raise ValueError("Urutan label berbeda dari urutan teks.")
    token = [{k for k in t.split() if len(k) >= 2 and re.search("[a-z0-9]", k)} for t in latih]
    frek = Counter(k for baris in token for k in baris)
    kamus = {k for k, n in frek.items() if n / len(latih) >= min_support}
    transaksi = [sorted(kata & kamus) + (["JUDOL"] if y == 1 else [])
                 for kata, y in zip(token, label)]
    encoder = TransactionEncoder().fit(transaksi)
    tabel = pd.DataFrame(encoder.transform(transaksi), columns=encoder.columns_)
    sering = apriori(tabel, min_support=min_support, max_len=3, use_colnames=True)
    kandidat = association_rules(sering, metric="confidence", min_threshold=0.60)
    aturan = []
    for _, a in kandidat.iterrows():
        if a["consequents"] == {"JUDOL"} and a["lift"] >= 1.2:
            aturan.append({"jika": sorted(a["antecedents"]), "maka": "indikasi promosi",
                           "support": float(a["support"]), "confidence": float(a["confidence"]),
                           "lift": float(a["lift"]), "jumlah": round(a["antecedent support"] * len(latih))})
    aturan.sort(key=lambda a: (-a["confidence"], -a["support"], a["jika"]))
    for i, a in enumerate(aturan, 1):
        a["id"] = f"A{i:02d}"
    return {"transaksi_latih": len(latih), "promosi_latih": int(label.sum()),
            "ambang_kuat": 0.90, "aturan": aturan}


def putuskan(promosi, kuat):
    """Kebijakan antrean moderator. Aturan tidak mengubah label biner model."""
    if promosi and kuat:
        return "R1", "Prioritas tinggi", "Model dan aturan kuat sama-sama mengindikasikan promosi."
    if promosi:
        return "R2", "Tinjau manual", "Model mendeteksi promosi tanpa dukungan aturan kuat."
    if kuat:
        return "R3", "Tinjau manual", "Model menilai normal, tetapi aturan kuat cocok. Periksa konteks."
    return "R4", "Tidak diprioritaskan", "Model menilai normal dan tidak ada aturan kuat."


class Moderator:
    def __init__(self, paket=None, basis=None):
        if paket is None:
            if not MODEL.exists():
                raise FileNotFoundError("Jalankan tugas3_pipeline.py --ulang lalu kbs.py --siapkan.")
            # Hanya muat model tepercaya yang dihasilkan oleh pipeline proyek ini.
            paket = joblib.load(MODEL)
        self.model, self.vektor = paket["model"], paket["vektor"]
        self.nama = paket["nama"]
        self.basis = basis if basis is not None else json.loads(BASIS.read_text(encoding="utf8"))
        self.fitur = np.concatenate([v.get_feature_names_out() for v in self.vektor])

    def periksa(self, komentar, *, norm=False, pakar=()):
        masukan = normalisasi(komentar) if norm else komentar
        bersih = bersihkan_teks(masukan)
        if not 10 <= len(bersih) <= 70:
            return dict(bersih=bersih, kode="R0", tindakan="Di luar cakupan", prediksi=None,
                        alasan="Panjang setelah dibersihkan harus 10–70 karakter. Periksa manual.")
        x = hstack([v.transform([bersih]) for v in self.vektor], format="csr")
        if x.nnz == 0:
            return dict(bersih=bersih, kode="R0", tindakan="Di luar cakupan", prediksi=None,
                        alasan="Tidak ada fitur yang dikenal model. Periksa manual.")
        pred = int(self.model.predict(x)[0])
        token = set(bersih.split())
        cocok = [a for a in self.basis["aturan"] if token.issuperset(a["jika"])]
        kuat = any(a["confidence"] >= self.basis["ambang_kuat"] for a in cocok)
        kode, tindakan, alasan = putuskan(pred, kuat)
        manual = [a for a in pakar if a["aktif"] and
                  (token.issuperset(a["jika"]) if a["operator"] == "DAN"
                   else token.intersection(a["jika"]))]
        if manual and kode == "R4":
            kode, tindakan = "R3", "Tinjau manual"
            alasan = "SVM menilai normal, tetapi aturan pakar meminta tinjauan."
        hasil = dict(bersih=bersih, prediksi=pred, kode=kode, tindakan=tindakan,
                     alasan=alasan, cocok=cocok, pakar=manual)
        if self.nama == "SVM":
            # Setiap kontribusi lokal adalah TF-IDF dikalikan bobot SVM untuk fitur itu.
            nilai = x.data * self.model.coef_[0, x.indices]
            urut = np.argsort(-np.abs(nilai))
            hasil["margin"] = float(self.model.decision_function(x)[0])
            hasil["bias"] = float(self.model.intercept_[0])
            hasil["total_fitur"] = float(nilai.sum())
            hasil["fitur"] = [(str(self.fitur[x.indices[i]]), float(nilai[i])) for i in urut[:4]]
        return hasil


def tampilkan(moderator, teks, norm=False, pakar=()):
    h = moderator.periksa(teks, norm=norm, pakar=pakar)
    print(f"\nKomentar    {teks}\nTeks bersih {h['bersih'] or '(kosong)'}")
    if norm:
        print("Normalisasi", normalisasi(teks))
    if h["prediksi"] is not None:
        print(f"{moderator.nama}         {'Indikasi promosi' if h['prediksi'] else 'Normal'}")
        if "margin" in h:
            print(f"Margin      {h['margin']:+.3f} = bias {h['bias']:+.3f} + total fitur ({h['total_fitur']:+.3f})")
            print("Fitur utama " + ", ".join(f"{k!r} {v:+.3f}" for k, v in h["fitur"]))
        if not h["cocok"]:
            print("Apriori     Tidak ada aturan yang cocok.")
        for a in h["cocok"]:
            print(f"{a['id']}         {' + '.join(a['jika'])} → {a['maka']} | support {a['support']:.2%}"
                  f" | confidence {a['confidence']:.2%} | lift {a['lift']:.2f}")
        for a in h["pakar"]:
            print(a["id"], a["alasan"])
    print(f"{h['kode']}          {h['tindakan']}\nAlasan      {h['alasan']}")


def evaluasi(moderator):
    """Uji komentar mentah lewat jalur yang sama dengan demo, termasuk pembersihan."""
    _, uji, _, y = data()
    mentah = pd.read_csv(HASIL / "dataset/hasil_preprocessing_tugas2.csv").loc[uji.index, "komentar"]
    hasil = [moderator.periksa(teks) for teks in mentah]
    if [h["bersih"] for h in hasil] != uji.tolist():
        raise ValueError("Pembersihan demo berbeda dari pelatihan.")
    if any(h["prediksi"] is None for h in hasil):
        raise ValueError("Ada komentar uji di luar cakupan, laporkan terpisah.")
    pred = np.array([h["prediksi"] for h in hasil])
    with np.load(HASIL / "bukti/skor_uji.npz") as arsip:
        np.testing.assert_array_equal(y, arsip["y_uji"])
        if moderator.nama == "SVM":
            np.testing.assert_array_equal(pred, arsip["svm_pred"])
    antre = np.array([int(h["kode"] in {"R1", "R2", "R3"}) for h in hasil])
    ringkasan = {"model": moderator.nama, "aturan_latih": len(moderator.basis["aturan"]),
                 "uji": len(y), "per_aturan_keputusan": {}}
    for nama, p in [("prediksi_model", pred), ("masuk_antrean", antre)]:
        tn, fp, fn, tp = map(int, confusion_matrix(y, p, labels=[0, 1]).ravel())
        ringkasan[nama] = dict(tn=tn, fp=fp, fn=fn, tp=tp, akurasi=(tn+tp)/len(y),
                               presisi=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                               f1_macro=f1_score(y, p, average="macro"))
    for kode in ("R0", "R1", "R2", "R3", "R4"):
        kelas = y[[h["kode"] == kode for h in hasil]]
        ringkasan["per_aturan_keputusan"][kode] = {"normal": int((kelas==0).sum()),
                                                    "promosi": int((kelas==1).sum())}
    simpan(HASIL / "evaluasi_kbs.json", ringkasan)
    return ringkasan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opsi = parser.add_mutually_exclusive_group()
    opsi.add_argument("--siapkan", action="store_true", help="Bentuk basis pengetahuan dari data latih")
    opsi.add_argument("--evaluasi", action="store_true", help="Uji seluruh sistem pada data uji")
    opsi.add_argument("--interaktif", action="store_true", help="Ketik komentar sendiri")
    opsi.add_argument("--demo", action="store_true", help="Tampilkan contoh keputusan dan kegagalan")
    opsi.add_argument("--teks", help="Periksa satu komentar")
    parser.add_argument("--normalisasi", action="store_true", help="Uji variasi ejaan saat inferensi")
    parser.add_argument("--pakar", action="store_true", help="Pakai aturan pakar bawaan web")
    args = parser.parse_args()
    if (args.siapkan or args.evaluasi) and (args.normalisasi or args.pakar):
        parser.error("Gunakan uji_ketahanan.py untuk evaluasi eksperimen.")
    pakar = json.loads(PAKAR.read_text(encoding="utf8")) if args.pakar else ()
    if args.siapkan:
        latih, _, y, _ = data()
        basis = buat_basis(latih, y)
        simpan(BASIS, basis)
        print(len(basis["aturan"]), "aturan dari", len(latih), "komentar latih.")
        return
    moderator = Moderator()
    if args.evaluasi:
        print(json.dumps(evaluasi(moderator), indent=2))
    elif args.teks is not None:
        tampilkan(moderator, args.teks, args.normalisasi, pakar)
    else:
        print("Kelompok 13 | Asisten moderator YouTube | Tidak menghapus komentar")
        for teks in CONTOH:
            tampilkan(moderator, teks, args.normalisasi, pakar)
        if args.interaktif:
            while True:
                try:
                    teks = input("\nMasukkan komentar (Enter untuk selesai) > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not teks:
                    break
                tampilkan(moderator, teks, args.normalisasi, pakar)


if __name__ == "__main__":
    main()
