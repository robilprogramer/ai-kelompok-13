"""Bandingkan model tersimpan dan antrean moderator pada masukan berpasangan."""
import hashlib
import json
import re
import shutil
import subprocess
from functools import lru_cache

import numpy as np
import pandas as pd

from kbs import BASE, HASIL, MODEL, PAKAR, Moderator, data
from normalisasi import normalisasi

KELUAR = HASIL / "ketahanan"
SKENARIO = ["SVM", "SVM + norm", "Antrean KB", "Antrean KB + norm"]
JENIS = ["angka", "titik", "unicode", "ulang"]
LEET = str.maketrans("aeiosAEIOS", "4310543105")
CALON = re.compile(r"https?://\S+|www\.\S+|[@#]\w+|:[a-z0-9+_-]+:|"
                   r"\b([a-zA-Z][a-zA-Z0-9]{3,})\b", re.I)


def ubah(kata, jenis):
    if jenis == "angka":
        return kata.translate(LEET)
    if jenis == "titik":
        return ".".join(kata)
    if jenis == "unicode":
        return "".join(chr(0x1D41A + ord(c)-97) if "a" <= c <= "z" else c for c in kata.lower())
    if jenis == "ulang":
        return re.sub("[aiueo]", lambda m: m[0]*3, kata, count=1, flags=re.I)
    raise ValueError(jenis)


def variasi(teks, bersih):
    # Pilih kata terpanjang, pertama jika seri. Tidak melihat label, bobot atau kamus.
    token = set(bersih.split())
    calon = [m for m in CALON.finditer(teks) if m[1] and m[0].lower() in token
             and re.search("[aeio]", m[0], re.I)]
    if calon:
        m = max(calon, key=lambda c: len(c[0]))
        for jenis in JENIS:
            yield jenis, teks[:m.start()] + ubah(m[0], jenis) + teks[m.end():]


def simulasi():
    # Label berdasarkan tujuan kalimat buatan. Varian berbagi ID sumber.
    target = re.compile(r"\b(login|gacor|depo|deposit|slot|bonus|spin|daftar|taruhan|poker|"
                        r"togel|kasino|jackpot|scatter|maxwin|judi|situs|online|main)\b", re.I)
    for baris in (BASE/"kasus_ketahanan.txt").read_text(encoding="utf8").splitlines():
        if baris.startswith("["):
            grup, i = baris.strip("[]"), 0
        elif baris.strip():
            i += 1
            identitas = grup + str(i).zfill(2)
            yield identitas, grup, baris, int(grup == "promosi")
            if grup == "promosi":
                gaya = ["titik", "unicode", "ulang"][(i-1) % 3]
                for jenis in ["angka", gaya]:
                    baru = target.sub(lambda m: ubah(m[0], jenis), baris)
                    assert baru != baris
                    yield identitas, jenis, baru, 1


def semua_kasus():
    _, uji, _, label = data()
    mentah = pd.read_csv(HASIL/"dataset/hasil_preprocessing_tugas2.csv")["komentar"]
    hasil = []
    for i in uji.index:
        s = mentah[i]
        hasil.append(("Asli", i, "asli", s, label[i]))
        for jenis, baru in variasi(s, uji[i]):
            hasil.append(("Variasi", i, jenis, baru, label[i]))
    hasil.extend(("Simulasi", *r) for r in simulasi())
    return pd.DataFrame(hasil, columns=["set", "id", "jenis", "teks", "label"])


def uji(df):
    mesin = Moderator()
    pakar = json.loads(PAKAR.read_text(encoding="utf8"))

    @lru_cache(maxsize=None)
    def cek(s):
        h = mesin.periksa(s, pakar=pakar)
        return h["bersih"], h["prediksi"], h["kode"], h.get("margin")

    df["normalisasi"] = df.teks.map(normalisasi)
    # Diagnostik setelah eksperimen. Simpan hanya penanda, tanpa komentar pengguna.
    df["nama_dikenal"] = df.normalisasi.str.contains(r"\b(?:alexis17|mandalika77)\b", case=False)
    for nama, kol in [("awal", "teks"), ("norm", "normalisasi")]:
        cols = [k+"_"+nama for k in ("bersih", "pred", "kode", "margin")]
        df[cols] = pd.DataFrame([cek(s) for s in df[kol]])
        df["pred_"+nama] = df["pred_"+nama].fillna(-1).astype(int)
    with np.load(HASIL/"bukti/skor_uji.npz") as bukti:
        asli = df[df["set"] == "Asli"]
        np.testing.assert_array_equal(asli.label, bukti["y_uji"])
        np.testing.assert_array_equal(asli.pred_awal, bukti["svm_pred"])

    # Cek normalisasi, label dan keputusan pada berkas demo hasil ekspor.
    skrip = """
const fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync('demo_web/index.html','utf8');
const kode=html.split('<script>')[1].split('const $=id=>')[0];
const api={};
vm.runInNewContext(kode+'\\nObject.assign(api,{awal,periksa})',{api});
const conf=api.awal();
const hasil=JSON.parse(fs.readFileSync(0,'utf8')).map(t=>[false,true].map(n=>{
  const h=api.periksa(t,conf,n);
  return [h.masukan,h.prediksi??-1,h.kode,h.margin];
}));
console.log(JSON.stringify(hasil));
"""
    js = json.loads(subprocess.run([shutil.which("node"), "-e", skrip], input=json.dumps(df.teks.tolist()),
                    text=True, encoding="utf8", stdout=subprocess.PIPE, cwd=BASE, check=True).stdout)
    assert len(js) == len(df)
    for j, kol in enumerate(["awal","norm"]):
        web = pd.DataFrame([p[j] for p in js], columns=["teks","pred","kode","margin"])
        assert web.teks.equals(df["teks" if j == 0 else "normalisasi"]), "Normalisasi JS berbeda"
        df["beda_web_"+kol] = (web.pred != df["pred_"+kol]) | (web.kode != df["kode_"+kol])
        print("Perbedaan keputusan web", kol, df["beda_web_"+kol].sum(), "/", len(df))
        assert not df["beda_web_"+kol].any(), "Periksa perbedaan keputusan web dan Python"
    for mode, svm, kb in [("awal", *SKENARIO[::2]), ("norm", *SKENARIO[1::2])]:
        df[svm] = df["pred_"+mode]
        df[kb] = df["kode_"+mode].map({"R0":-1, "R1":1, "R2":1, "R3":1, "R4":0})


def skor(d, nama):
    p, y = d[nama], d.label
    tn = int(((p == 0) & (y == 0)).sum())
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    n = tn + tp + fp + fn
    return dict(skenario=nama, n=len(d), dinilai=n, r0=len(d)-n,
                r0_promosi=int(((p == -1) & (y == 1)).sum()), tn=tn, fp=fp, fn=fn, tp=tp,
                akurasi=(tn+tp)/n if n else None,
                f1_macro=(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)) if tp+fn and tn+fp else None,
                presisi=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None)


def ringkas(df):
    rows = []
    def tambah(nama, d):
        for populasi, bagian in [("semua", d), ("bersama", d[(d.pred_awal >= 0) & (d.pred_norm >= 0)])]:
            for sk in SKENARIO:
                rows.append(dict(kumpulan=nama, populasi=populasi, **skor(bagian, sk)))
    for nama, d in df.groupby("set", sort=False):
        tambah(nama, d)
        if nama != "Asli":
            for jenis, grup in d.groupby("jenis"):
                tambah(nama+" "+jenis, grup)
    sumber = df[(df["set"] == "Asli") & df.id.isin(df.loc[df["set"] == "Variasi","id"])]
    tambah("Sumber variasi", sumber)
    tambah("Asli tanpa dua nama", df[(df["set"] == "Asli") & ~df.nama_dikenal])
    tambah("Asli dengan dua nama", df[(df["set"] == "Asli") & df.nama_dikenal])
    return pd.DataFrame(rows)


def main():
    sidik = lambda: hashlib.sha256(MODEL.read_bytes()).hexdigest()
    sebelum = sidik()
    df = semua_kasus()
    uji(df)
    assert sebelum == sidik()
    hasil = ringkas(df)
    KELUAR.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(KELUAR/"metrik.csv", index=False, float_format="%.8f")
    # Jangan salin komentar asli ke berkas yang akan dibagikan.
    df.drop(columns=["teks","normalisasi","bersih_awal","bersih_norm"]).to_csv(
        KELUAR/"keputusan.csv", index=False)
    df[df["set"]=="Simulasi"].to_csv(KELUAR/"simulasi_200.csv", index=False, encoding="utf-8-sig")
    (KELUAR/"model.sha256").write_text(sebelum+"  "+MODEL.name+"\n", encoding="ascii")
    print(hasil[(hasil.populasi=="semua") & hasil.kumpulan.isin(
          ["Asli","Variasi","Simulasi","Sumber variasi"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
