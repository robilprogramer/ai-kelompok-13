"""Bangun dan uji laporan HTML lokal dari tiga artefak SVM."""
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import pandas as pd

from demo_web.ekspor import WEB, ringkas
from normalisasi import POLA
from praolahan import STOPWORD
from retraining_svm import OUT, MODEL, sha
from kbs import HASIL, Moderator


def kemas(path):
    p = joblib.load(path)
    v, = p["vektor"]
    assert v.analyzer == "char_wb" and v.ngram_range == (2,5) and v.norm == "l2" and v.sublinear_tf
    return dict(bias=float(p["model"].intercept_[0]),
                fitur=list(zip(v.get_feature_names_out().tolist(), v.idf_.tolist(),
                               p["model"].coef_[0].tolist())))


def main():
    log = json.loads((OUT/"audit.json").read_text(encoding="utf8"))
    paths = {"lama":MODEL, "tambahan":OUT/"tambahan.joblib", "augmentasi":OUT/"augmentasi.joblib"}
    assert sha(MODEL) in log["arsip_awal"].values()
    assert all(sha(paths[n]) == h for n,h in log["model_baru"].items())
    m = pd.read_csv(OUT/"metrik.csv")
    data = m.to_json(orient="records")
    shared = dict(stop=sorted(STOPWORD), pola=POLA, basis=dict(aturan=[],ambang_kuat=0.9))
    js = ("const metrik="+data+";\nconst config="+ringkas(shared)+";\nconst model="+
          ringkas({k:kemas(p) for k,p in paths.items()})+";\nfunction siapkan(paket){\n"+
          (WEB/"inferensi.js").read_text(encoding="utf8")+"\nreturn periksa;}\n"+
          "const uji=Object.fromEntries(Object.entries(model).map(([n,p])=>[n,siapkan({...p,...config})]));")
    # Verifikasi keputusan dan margin pada contoh yang juga tersedia di tampilan.
    template = (OUT/"template.html").read_text(encoding="utf8")
    contoh = json.loads(template.split("const contoh=")[1].split(";")[0])
    contoh += pd.read_csv(HASIL/"ketahanan/simulasi_200.csv").teks.to_list()
    with TemporaryDirectory() as folder:
        cek = Path(folder)/"uji.cjs"
        cek.write_text(js+"\nconst tes="+ringkas(contoh)+"""
console.log(JSON.stringify(Object.values(uji).map(f=>[false,true].map(n=>
 tes.map(t=>{const h=f(t,undefined,n);return [h.prediksi,h.margin]})))));
""",encoding="utf8")
        hasil = json.loads(subprocess.check_output([shutil.which("node"),str(cek)]))
    for p, daftar in zip(paths.values(),hasil,strict=True):
        mesin = Moderator(paket=joblib.load(p))
        for norm, grup in enumerate(daftar):
            for t,(label,margin) in zip(contoh,grup,strict=True):
                h = mesin.periksa(t,norm=norm)
                assert label==h["prediksi"] and (margin is None or abs(margin-h["margin"])<1e-8)
    (OUT/"perbandingan.html").write_text(template.replace("/*MESIN*/",js),encoding="utf8")
    print("Keputusan dan margin JS sesuai dengan Python pada",len(contoh)*6,"pengujian.")


if __name__=="__main__":
    main()
