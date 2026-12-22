"""Eksperimen lokal SVM. Tidak menulis ke direktori model, web atau bukti lama."""
import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from kbs import BASE, HASIL, MODEL, PAKAR, BASIS, Moderator, data
from normalisasi import normalisasi
from praolahan import SEED, MENTAH, bersihkan_teks
from uji_ketahanan import semua_kasus, skor, ubah

OUT = BASE / "eksperimen_svm"
ZIP = OUT / "kyyyy8_v2.zip"
SUMBER = "https://www.kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube/versions/2"
SIDIK_ZIP = "d727ba301075a889ff7ff99fd7d9c6447d038eb1a732b5c5531e31410f8eae6b"
TES_NAMA = re.compile("pstoto|surya88|timo4d")
BERSIH = lru_cache(maxsize=110000)(bersihkan_teks)
DATA = HASIL / "dataset/hasil_preprocessing_tugas2.csv"
SIMPAN = ["id", "asal", "jenis", "bersih", "label"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rapat(s):
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKC", s).lower())


def kunci(s):
    return re.sub(r"(.)\1+", r"\1", rapat(normalisasi(s)))


def siapkan(d):
    d = d.copy()
    d["bersih"] = d.teks.map(BERSIH)
    d["bersih_norm"] = d.teks.map(normalisasi).map(BERSIH)
    d["kunci"] = d.bersih_norm.map(kunci)
    d["nama_uji"] = d.teks.map(rapat).str.contains(TES_NAMA)
    return d


def pisah_baru(lama, tes, log):
    if sha(ZIP) != SIDIK_ZIP:
        raise ValueError("Periksa versi dan isi arsip kyyyy8 v2.")
    with ZipFile(ZIP) as z:
        d = pd.read_csv(z.open("dataset_komentar_all.csv")).rename(columns={"text":"teks"})
    assert set(d.label.unique()) == {0, 1} and d.teks.notna().all()
    log["mentah"] = len(d)
    d = siapkan(d.drop_duplicates(["teks","label"]))
    log["unik_teks_label"] = len(d)
    # Pembagian lama tidak diubah. Buang data tambahan yang bertabrakan dengan arsip lama.
    d = d[d.bersih.str.len().between(10,70) & d.kunci.str.len().ge(5)]
    log["lolos_panjang_dan_kunci"] = len(d)
    raw = pd.read_csv(MENTAH, usecols=["komentar"]).komentar.dropna()
    terlarang = set(raw.map(kunci)) | set(lama.kunci) | set(tes.kunci)
    literal = set(lama.bersih) | set(tes.bersih) | set(tes.bersih_norm)
    d = d[~d.kunci.isin(terlarang) & ~d.bersih.isin(literal) & ~d.bersih_norm.isin(literal)]
    log["setelah_saring_arsip"] = len(d)
    d = d[d.groupby("kunci").label.transform("nunique") == 1]
    log["tanpa_konflik"] = len(d)
    # Simpan satu per kelompok. Jika ada pola cadangan, seluruh kelompok masuk uji.
    d = d.sort_values("nama_uji", ascending=False, kind="stable").drop_duplicates("kunci").copy()
    d["id"] = "K" + d.index.astype(str)
    d["asal"], d["jenis"] = "kyyyy8", "asli"
    log["unik_baru"] = len(d)
    cadangan = d[d.nama_uji].copy()
    pool = d[~d.nama_uji]
    latih, uji = train_test_split(pool, test_size=.20, stratify=pool.label, random_state=SEED)
    uji = uji.copy()
    uji["set"], cadangan["set"] = "Baru", "Nama disisihkan"
    assert not lama.nama_uji.any() and not latih.nama_uji.any() and len(cadangan)
    return latih.copy(), pd.concat([uji, cadangan], ignore_index=True)


def augmentasi(latih, tes):
    """Maksimal satu versi tambahan per induk terpilih. Kelas diwarisi dari induknya."""
    rng = np.random.default_rng(SEED)
    terpakai = set(latih.bersih) | set(tes.bersih) | set(tes.bersih_norm)
    kunci_tes = set(tes.kunci)
    tambahan = []
    for r in latih.itertuples():
        if rng.random() >= .5:
            continue
        kata = r.bersih.split()
        calon = [i for i, w in enumerate(kata) if re.fullmatch("[a-z][a-z0-9]{3,}", w)
                 and re.search("[aeio]", w)]
        if not calon:
            continue
        i = int(rng.choice(calon))
        gaya = str(rng.choice(["angka","titik","unicode","ulang","sisip"]))
        kata[i] = ("\u200b".join(kata[i]) if gaya == "sisip" else ubah(kata[i], gaya))
        s = " ".join(kata)
        if not 10 <= len(s) <= 70 or s in terpakai or kunci(s) in kunci_tes or TES_NAMA.search(rapat(s)):
            continue
        terpakai.add(s)
        tambahan.append((r.id, r.asal, gaya, s, r.label))
    return pd.DataFrame(tambahan, columns=SIMPAN)


def latih_svm(awal, tabel, nama):
    v = clone(awal["vektor"][0])
    clf = clone(awal["model"])
    x = v.fit_transform(tabel.bersih)
    clf.fit(x, tabel.label)
    assert clf.n_iter_ < clf.max_iter
    paket = dict(model=clf, nama="SVM", vektor=[v])
    path = OUT / (nama+".joblib")
    joblib.dump(paket, path, compress=3)
    print(nama, len(tabel), "baris", x.shape[1], "fitur")
    return joblib.load(path)


def prediksi(paket, teks):
    x = paket["vektor"][0].transform(teks)
    p = paket["model"].predict(x).astype(int)
    p[~teks.str.len().between(10,70).to_numpy() | (x.getnnz(axis=1)==0)] = -1
    return p


def kelompok_ketat(tes, latih):
    """Keluarkan sekeluarga jika satu variannya mirip dengan masukan latih."""
    sidik = set(latih.bersih.map(kunci)) | set(latih.bersih_norm.dropna().map(kunci))
    mirip = tes.kunci.isin(sidik) | tes.bersih.map(kunci).isin(sidik)
    mirip |= tes.bersih.isin(latih.bersih) | tes.bersih_norm.isin(latih.bersih)
    sumber = tes["set"].replace({"Variasi":"Asli"})
    return ~mirip.groupby([sumber,tes.id]).transform("any")


def evaluasi(tes, paket):
    hasil = tes[["set","id","jenis","label","ketat"]].copy()
    statistik = []
    for mode, teks in [("dasar",tes.bersih), ("normalisasi",tes.bersih_norm)]:
        kolom = []
        for nama, model in paket.items():
            kol = mode+"_"+nama
            hasil[kol] = prediksi(model, teks)
            kolom.append(kol)
        for kumpulan, d in hasil.groupby("set",sort=False):
            bersama = d[(d[kolom]>=0).all(axis=1)]
            for bagian, grup in [("semua", d), ("bersama", bersama), ("ketat", bersama[bersama.ketat])]:
                for nama, kol in zip(paket,kolom):
                    m = skor(grup, kol)
                    m.pop("skenario")
                    statistik.append(dict(data=kumpulan, mode=mode, populasi=bagian, model=nama, **m))
    with np.load(HASIL/"bukti/skor_uji.npz") as bukti:
        asli = hasil[hasil["set"]=="Asli"]
        np.testing.assert_array_equal(asli.label, bukti["y_uji"])
        np.testing.assert_array_equal(asli.dasar_lama, bukti["svm_pred"])
    catatan = pd.read_csv(HASIL/"ketahanan/keputusan.csv")
    np.testing.assert_array_equal(hasil.normalisasi_lama.iloc[:len(catatan)],catatan.pred_norm)
    np.testing.assert_array_equal(hasil.dasar_lama.iloc[:len(catatan)],catatan.pred_awal)
    # Verifikasi jalur demo pada sampel setiap set dengan kedua mode.
    contoh = tes.groupby("set").sample(n=12, random_state=SEED)
    for nama, model in paket.items():
        demo = Moderator(paket=model)
        for i,r in contoh.iterrows():
            for mode in ("dasar","normalisasi"):
                h = demo.periksa(r.teks, norm=mode=="normalisasi")
                p = h["prediksi"] if h["prediksi"] is not None else -1
                assert p == hasil.at[i,mode+"_"+nama]
    hasil.to_csv(OUT/"prediksi.csv", index=False)
    metrik = pd.DataFrame(statistik)
    metrik.to_csv(OUT/"metrik.csv", index=False, float_format="%.9f")
    print(metrik[metrik.populasi=="bersama"].drop(columns=["populasi","r0","r0_promosi","dinilai"])
          .round(4).to_string(index=False))


def main():
    lindungi = [MODEL, DATA, BASIS, PAKAR, BASE/"demo_web/index.html", BASE/"publik/index.html"]
    sidik = {str(p.relative_to(BASE)):sha(p) for p in lindungi if p.exists()}
    log = dict(sumber=SUMBER, sha256_zip=SIDIK_ZIP, sklearn=sklearn.__version__, seed=SEED,
               arsip_awal=sidik)
    x, _, y, _ = data()
    raw = pd.read_csv(DATA)
    asli = siapkan(pd.DataFrame({"teks":raw.loc[x.index,"komentar"], "label":y,
                                  "id":"L"+x.index.astype(str), "asal":"lama", "jenis":"asli"}))
    assert asli.bersih.equals(x)
    tes_lama = siapkan(semua_kasus())
    print("Menyaring data baru ...", flush=True)
    baru, tes_baru = pisah_baru(asli, tes_lama, log)
    tes = pd.concat([tes_lama,tes_baru], ignore_index=True)
    log["tumpang_tindih_kunci_lama"] = len(set(asli.kunci) & set(tes_lama.kunci))
    assert not (set(baru.kunci) & set(tes.kunci))
    latih = pd.concat([asli, baru], ignore_index=True)
    aug = augmentasi(latih,tes)
    gabung = pd.concat([latih[SIMPAN],aug], ignore_index=True)
    tes["ketat"] = kelompok_ketat(tes,pd.concat([latih,aug],ignore_index=True))
    # Uji diagnostik pascapelatihan. Hilangkan gaya huruf tanpa mengubah nama.
    polos = tes[tes["set"]=="Nama disisihkan"].copy()
    polos["set"] = "Nama huruf biasa"
    polos["teks"] = polos.teks.map(lambda s: unicodedata.normalize("NFKC",s))
    polos = siapkan(polos)
    polos["ketat"] &= kelompok_ketat(polos,pd.concat([latih,aug],ignore_index=True))
    tes = pd.concat([tes,polos],ignore_index=True)
    assert gabung.bersih.is_unique and aug.id.is_unique
    assert not set(gabung.bersih).intersection(tes.loc[tes["set"].isin(["Asli","Baru","Nama disisihkan"]),"bersih"])
    for label, d in [("lama",asli),("baru",baru),("augmentasi",aug),("gabungan",gabung)]:
        log[label] = {"n":len(d),"promosi":int(d.label.sum()),"normal":int((d.label==0).sum())}
    log["jenis_augmentasi"] = aug.jenis.value_counts().to_dict()
    print(log,flush=True)
    baru[SIMPAN].to_csv(OUT/"latih_baru.csv",index=False)
    aug.to_csv(OUT/"augmentasi.csv",index=False)
    tes_baru[["id","set","label","bersih"]].to_csv(OUT/"uji_baru.csv",index=False)
    awal = joblib.load(MODEL)
    model = {"lama":awal, "tambahan":latih_svm(awal,latih,"tambahan"),
             "augmentasi":latih_svm(awal,gabung,"augmentasi")}
    evaluasi(tes, model)
    assert all(sha(BASE/p)==h for p,h in sidik.items())
    log["model_baru"] = {nama:sha(OUT/(nama+".joblib")) for nama in model if nama!="lama"}
    (OUT/"audit.json").write_text(json.dumps(log, indent=2),encoding="utf8")


if __name__=="__main__":
    main()
