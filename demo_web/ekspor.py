"""Jalankan dengan .venv dari proyek. Node digunakan untuk menguji JS saat ekspor saja."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT))
from praolahan import STOPWORD
from normalisasi import POLA
from kbs import CONTOH, HASIL, Moderator, data
import pandas as pd

def ringkas(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")

def ekspor():
    sistem = Moderator()
    v, = sistem.vektor
    assert sistem.nama == "SVM" and v.analyzer == "char_wb" and v.ngram_range == (2,5)
    assert v.sublinear_tf and v.norm == "l2" and list(sistem.model.classes_) == [0,1]
    isi = dict(bias=float(sistem.model.intercept_[0]), stop=sorted(STOPWORD), pola=POLA,
               fitur=list(zip(v.get_feature_names_out().tolist(), v.idf_.tolist(), sistem.model.coef_[0].tolist())),
               basis=sistem.basis, contoh=CONTOH,
               pakar=json.loads((WEB/"aturan_pakar.json").read_text(encoding="utf8")))
    kode = "const paket=" + ringkas(isi) + ";\n" + (WEB/"inferensi.js").read_text(encoding="utf8")
    html = (WEB/"template.html").read_text(encoding="utf8").replace("/*MODEL*/",kode)
    for key, name in [("/*KB*/","pengetahuan.js"),("/*APP*/","aplikasi.js"),("/*CSS*/","kelola.css")]:
        html = html.replace(key,(WEB/name).read_text(encoding="utf8"))
    # Data pengujian hanya dikirim melalui stdin lokal, tidak disertakan dalam situs.
    _, uji, _, _ = data()
    raw = pd.read_csv(HASIL/"dataset/hasil_preprocessing_tugas2.csv").loc[uji.index,"komentar"].tolist()
    teks = raw + CONTOH + ["","@akun https://example.org","x"*71,"字"*25]
    cek = [sistem.periksa(s) for s in teks]
    tes = kode + "\n" + (WEB/"pengetahuan.js").read_text(encoding="utf8") + """
const t=JSON.parse(require("fs").readFileSync(0,"utf8"));
const config=cekKonfigurasi(awal());
console.log(JSON.stringify(t.map(s=>{
    const asli=periksa(s), baru=periksa(s,config);
    if (baru.prediksi!==asli.prediksi || baru.margin!==asli.margin)
        throw new Error("Aturan tidak boleh mengubah SVM");
    return {...asli,tindakanBaru:baru.kode};
})));
"""
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as folder:
        skrip = Path(folder)/"uji.cjs"
        skrip.write_text(tes,encoding="utf8")
        output = subprocess.run([shutil.which("node"),str(skrip)],input=ringkas(teks),
                                text=True,capture_output=True,encoding="utf8",check=True)
    js = json.loads(output.stdout)
    assert len(js)==len(cek)
    for k in ("bersih","prediksi","kode"):
        beda = [i for i,(a,b) in enumerate(zip(cek,js)) if a[k]!=b[k]]
        print(k, "berbeda pada",len(beda),"dari",len(teks))
        for i in beda[:6]:
            print(i,repr(cek[i]["bersih"]),repr(js[i]["bersih"]))
    assert all(a["kode"]==b["kode"] and a["prediksi"]==b["prediksi"] for a,b in zip(cek,js))
    assert all(abs(a["margin"]-b["margin"])<1e-9 for a,b in zip(cek,js) if "margin" in a and a["bersih"]==b["bersih"])
    print("Perubahan rekomendasi akibat aturan pakar bawaan pada data uji:",
          sum(r["kode"]!=r["tindakanBaru"] for r in js[:len(uji)]), "dari",len(uji))
    (WEB/"index.html").write_text(html,encoding="utf8")
    with ZipFile(ROOT/"Demo_Web_Kelompok_13.zip","w",ZIP_DEFLATED) as arsip:
        arsip.write(WEB/"index.html","index.html")

if __name__=="__main__":
    ekspor()
