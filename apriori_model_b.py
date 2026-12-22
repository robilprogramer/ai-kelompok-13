"""Jalankan eksperimen Apriori Model B secara lokal dengan pembagian data tetap."""
import json
import math
import subprocess
import shutil
import unicodedata
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd

from kbs import BASIS, PAKAR, MODEL, BASE, Moderator, buat_basis, data, simpan
from retraining_svm import OUT, ZIP, SIDIK_ZIP, sha, prediksi, siapkan
from uji_ketahanan import semua_kasus, skor
from demo_web.ekspor import WEB, ringkas
from bandingkan_svm import kemas
from praolahan import STOPWORD
from normalisasi import POLA

FOLDER = OUT/"kb_b"
MODEL_B = OUT/"tambahan.joblib"


def baca(p):
    return json.loads(p.read_text(encoding="utf8"))


def latih():
    x, _, y, _ = data()
    tambahan = pd.read_csv(OUT/"latih_baru.csv")
    uji = pd.read_csv(OUT/"uji_baru.csv")
    assert len(tambahan)==19190 and tambahan.id.is_unique and not set(tambahan.id) & set(uji.id)
    assert (tambahan.jenis=="asli").all() and (tambahan.asal=="kyyyy8").all()
    teks = pd.concat([x,tambahan.bersih],ignore_index=True)
    label = pd.concat([y,tambahan.label],ignore_index=True)
    assert teks.is_unique and len(teks)==25806 and label.sum()==3906
    return tambahan, teks, label


def bentuk():
    lama = baca(BASIS)
    tambahan, teks, label = latih()
    minimum = math.ceil(.01*lama["transaksi_latih"])
    audit = {}
    for nama,x,y in [("tambahan",tambahan.bersih,tambahan.label), ("B",teks,label)]:
        for sufiks,ambang in [("1persen",.01),("67",minimum/len(x))]:
            basis = buat_basis(x,y,min_support=ambang)
            basis.update(min_support=ambang, min_confidence=0.60, min_lift=1.2)
            audit[nama+"_"+sufiks] = basis
            print(nama,sufiks,len(basis["aturan"]),"aturan",flush=True)
    simpan(FOLDER/"hasil_apriori.json",audit)
    # Ukur kembali setiap kondisi dalam satu populasi, tanpa mencampur confidence.
    pool = {tuple(a["jika"]): a for a in lama["aturan"]}
    ditemukan = {tuple(a["jika"]): a for a in audit["B_67"]["aturan"]}
    eksternal = {tuple(a["jika"]) for a in audit["tambahan_67"]["aturan"]}
    assert eksternal.issubset(ditemukan)
    baru = {k:f"B{i:02d}" for i,k in enumerate(sorted(set(ditemukan)-set(pool)),1)}
    token = [set(s.split()) for s in teks]
    katalog = []
    for k in [*pool,*baru]:
        awal = pool.get(k)
        cocok = np.array([set(k).issubset(t) for t in token])
        n = int(cocok.sum())
        positif = int(label[cocok].sum())
        conf = positif/n
        rule = dict(id=awal["id"] if awal else baru[k], jika=list(k), maka="indikasi promosi",
                    jumlah=n, positif=positif, confidence=conf, support=positif/len(teks),
                    lift=conf/label.mean(), sumber="Lama" if awal else "Baru",
                    confidence_lama=awal["confidence"] if awal else None,
                    dari_tambahan=k in eksternal, lolos=k in ditemukan)
        if k in ditemukan:
            for field in ("confidence","support","lift","jumlah"):
                assert np.isclose(rule[field],ditemukan[k][field])
        assert rule["lolos"] == (positif>=minimum and conf>=.6 and rule["lift"]>=1.2)
        katalog.append(rule)
    tabel = pd.DataFrame(katalog)
    tabel["jika"] = tabel.jika.str.join(" DAN ")
    tabel.to_csv(FOLDER/"katalog.csv",index=False,encoding="utf-8-sig",float_format="%.8f")
    aktif = [a for a in katalog if a["lolos"]]
    assert len({a["id"] for a in aktif})==len(aktif)
    gabung = {**audit["B_67"],"aturan":aktif}
    simpan(FOLDER/"basis_gabungan.json",gabung)
    # Bandingkan juga penggabungan langsung yang tetap memakai confidence lama.
    langsung = {**lama, "aturan":lama["aturan"]+[a for a in aktif if a["sumber"]=="Baru"]}
    return {"lama":lama,"tambahan":audit["tambahan_67"],"standar":audit["B_1persen"],
            "langsung":langsung,"gabungan":gabung}


def data_uji():
    assert sha(ZIP)==SIDIK_ZIP
    tes = pd.read_csv(OUT/"uji_baru.csv")
    with ZipFile(ZIP) as z:
        raw = pd.read_csv(z.open("dataset_komentar_all.csv"))
    asal = raw.loc[tes.id.str[1:].astype(int)]
    np.testing.assert_array_equal(asal.label,tes.label)
    tes["teks"] = asal.text.to_numpy()
    tes["jenis"] = "asli"
    polos = tes[tes["set"]=="Nama disisihkan"].copy()
    polos["set"] = "Nama huruf biasa"
    polos["teks"] = polos.teks.map(lambda s: unicodedata.normalize("NFKC",s))
    semua = siapkan(pd.concat([semua_kasus(),tes,polos],ignore_index=True))
    arsip = pd.read_csv(OUT/"prediksi.csv")
    semua.id = semua.id.astype(str)
    for k in ("id","set","jenis","label"):
        np.testing.assert_array_equal(semua[k],arsip[k])
    return semua, arsip


def antre(p,teks,basis,pakar):
    kuat = [set(a["jika"]) for a in basis["aturan"] if a["confidence"]>=basis["ambang_kuat"]]
    def cari(t):
        return any(k<=t for k in kuat)
    def manual(t):
        return any(a["aktif"] and (set(a["jika"])<=t if a["operator"]=="DAN"
                   else bool(set(a["jika"]) & t)) for a in pakar)
    hit = teks.map(cari)
    m = teks.map(manual)
    kode = np.select([p<0,(p==1)&hit,p==1,hit|m],["R0","R1","R2","R3"],default="R4")
    return kode


def evaluasi(bases):
    tes, arsip = data_uji()
    model = {"A":joblib.load(MODEL),"B":joblib.load(MODEL_B)}
    pakar = baca(PAKAR)
    kosong = {"aturan":[],"ambang_kuat":.9}
    configs = {"A_lama":("A",bases["lama"],pakar), "B_saja":("B",kosong,[]),
               "B_pakar":("B",kosong,pakar), "B_lama":("B",bases["lama"],pakar),
               "B_1persen":("B",bases["standar"],pakar),
               "B_tambahan":("B",bases["tambahan"],pakar),
               "B_langsung":("B",bases["langsung"],pakar),
               "B_apriori":("B",bases["gabungan"],[]),
               "B_gabungan":("B",bases["gabungan"],pakar)}
    hasil = arsip[["set","id","jenis","label","ketat"]].copy()
    contoh = tes.groupby("set").sample(n=10,random_state=42)
    metrik = []
    for mode,teks in [("dasar",tes.bersih),("normalisasi",tes.bersih_norm)]:
        token = teks.map(lambda t:set(t.split()))
        pred = {k:prediksi(m,teks) for k,m in model.items()}
        np.testing.assert_array_equal(pred["A"],arsip[mode+"_lama"])
        np.testing.assert_array_equal(pred["B"],arsip[mode+"_tambahan"])
        bersama = (pred["A"]>=0) & (pred["B"]>=0)
        for nama,(m,kb,manual) in configs.items():
            kode = antre(pred[m],token,kb,manual)
            hasil[mode+"_"+nama] = kode
            demo = Moderator(paket=model[m],basis=kb)
            for i,r in contoh.iterrows():
                h = demo.periksa(r.teks,norm=mode=="normalisasi",pakar=manual)
                assert h["kode"]==kode[i]
            d = hasil[["set","label","ketat"]].copy()
            d[nama] = np.where(kode=="R0",-1,(kode!="R4").astype(int))
            d["kode"] = kode
            d["bersama"] = bersama
            for grup,g in d.groupby("set",sort=False):
                for bagian,h in [("semua",g),("bersama",g[g.bersama]),("ketat",g[g.bersama & g.ketat])]:
                    stat = skor(h,nama)
                    counts = h.kode.value_counts()
                    stat.update({k:int(counts.get(k,0)) for k in ["R1","R2","R3","R4"]})
                    stat["r3_promosi"] = int(h.loc[h.kode=="R3","label"].sum())
                    stat["r1_normal"] = int((h.loc[h.kode=="R1","label"]==0).sum())
                    assert stat["tp"]+stat["fp"]==stat["R1"]+stat["R2"]+stat["R3"]
                    metrik.append(dict(data=grup,mode=mode,populasi=bagian,**stat))
    hasil.to_csv(FOLDER/"keputusan.csv",index=False)
    df = pd.DataFrame(metrik)
    df.to_csv(FOLDER/"metrik.csv",index=False,float_format="%.9f")
    print(df.query("populasi=='bersama' and mode=='normalisasi' and skenario in "
                   "['A_lama','B_saja','B_lama','B_langsung','B_gabungan']")[
          ["data","skenario","dinilai","fp","fn","tp","f1_macro","R1","R3","r3_promosi"]].round(4).to_string(index=False))
    return tes,hasil


def ekspor():
    audit = baca(OUT/"audit.json")
    assert sha(MODEL_B)==audit["model_baru"]["tambahan"]
    basis = baca(FOLDER/"basis_gabungan.json")
    from kbs import CONTOH
    paket = dict(**kemas(MODEL_B), stop=sorted(STOPWORD), pola=POLA, basis=basis,
                 contoh=CONTOH, pakar=baca(PAKAR))
    m = pd.read_csv(FOLDER/"metrik.csv")
    metrik = m[m.populasi!="semua"].to_json(orient="records")
    def file(nama):
        return (WEB/nama).read_text(encoding="utf8")
    mesin = "const paket="+ringkas(paket)+";\n"+file("inferensi.js")
    app = file("aplikasi.js")
    app = app.replace('const statistik=a=>"Confidence "', 'const statistik=a=>a.sumber+" · Confidence "')
    panel = (OUT/"panel_kb.js").read_text(encoding="utf8")
    html = file("template.html")
    perubahan = [
        ("Saring Komentar · Kelompok 13","Saring Komentar · Model B · Kelompok 13"),
        ("Asisten moderator YouTube","Asisten moderator YouTube · Model B"),
        ("<small>Eksperimen</small>", "<small>Model B</small>"),
        ("<footer>",'<footer><p><a class="link" href="https://github.com/robilprogramer/ai-kelompok-13#materi-kelompok-13">Laporan dan presentasi Kelompok 13</a></p>'),
        ('id="norm"', 'id="norm" checked'),
        ("6.616","25.806"),
        ("Akurasi model Python mencapai 98,55% pada 1.654 komentar uji.",
         "Dengan normalisasi aktif, akurasi Model B mencapai 98,91% pada 1.654 komentar uji lama."),
        ("19 aturan",str(len(basis["aturan"]))+" aturan"),
        ("Sumber dari 25.806 komentar latih.",
         "Dari 25.806 komentar latih, 11 aturan lama lolos kembali dan 10 aturan baru ditemukan. "
         "Delapan aturan lama diarsipkan. Syarat minimal 67 kemunculan bersama label promosi, confidence 60% dan lift 1,2."),
        ("</nav>",'</nav><details class="card" id="eksperimen"><summary>Bandingkan hasil uji Model B dan aturan moderator</summary></details>'),
        ("/*CSS*/",file("kelola.css")+"\n#eksperimen table{white-space:nowrap;border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}#eksperimen td,#eksperimen th{padding:9px;text-align:right;border-bottom:1px solid #d5e1d8}#eksperimen tr:last-child td{background:#e2f4ec;font-weight:700}#eksperimen tr>:first-child{text-align:left}#eksperimen select{max-width:100%}"),
        ("/*MODEL*/",mesin),("/*KB*/",file("pengetahuan.js").replace(
            "const nonaktif=[...new Set(obj.nonaktif)];",
            'const nonaktif=[...new Set(obj.nonaktif)].filter(id=>typeof id!=="string" || !/^A1[13456789]$/.test(id));')),
        ("/*APP*/",app+"\nconst pengukuran="+metrik+";\n"+panel)]
    for k,v in perubahan:
        assert k in html,k
        html = html.replace(k,v)
    (FOLDER/"demo_model_b.html").write_text(html,encoding="utf8")


def periksa_web(tes,hasil):
    # Evaluasi skrip dari berkas akhir, dengan data yang dikirim ke Node lokal saja.
    skrip = r"""
const vm=require("node:vm"),fs=require("node:fs"),api={};
const kode=fs.readFileSync("demo_model_b.html","utf8").split("<script>")[1].split("</script>")[0];
new vm.Script(kode);
vm.runInNewContext(kode.split("const $=id=>")[0]+"\nObject.assign(api,{periksa,awal,cekKonfigurasi})",{api});
const cfg=api.cekKonfigurasi(api.awal());
const teks=JSON.parse(fs.readFileSync(0,"utf8"));
console.log(JSON.stringify(teks.map(s=>[false,true].map(n=>{
  const h=api.periksa(s,cfg,n);
  return [h.kode,h.prediksi??-1];
}))));
"""
    arsip = pd.read_csv(OUT/"prediksi.csv")
    assert len(tes)==len(arsip)==len(hasil)
    web = json.loads(subprocess.check_output([shutil.which("node"),"-e",skrip],cwd=FOLDER,
                     input=json.dumps(tes.teks.tolist()).encode()))
    cek = {}
    for i,mode in enumerate(["dasar","normalisasi"]):
        tepat = np.array([p[i][0] for p in web])==hasil[mode+"_B_gabungan"]
        svm = np.array([p[i][1] for p in web])==arsip[mode+"_tambahan"]
        cek[mode] = dict(jumlah=len(tes),beda_svm=int((~svm).sum()),beda_kode=int((~tepat).sum()))
        print(mode,cek[mode])
        if not (tepat & svm).all():
            print(tes.loc[~(tepat & svm),["set","id","jenis"]].head(10))
    simpan(FOLDER/"verifikasi_web.json",cek)
    assert all(not (v["beda_svm"] or v["beda_kode"]) for v in cek.values())


def main():
    FOLDER.mkdir(exist_ok=True)
    audit = baca(OUT/"audit.json")
    assert sha(MODEL_B)==audit["model_baru"]["tambahan"]
    arsip = [MODEL,MODEL_B,BASIS,PAKAR,WEB/"index.html",BASE/"publik/index.html",OUT/"perbandingan.html"]
    sidik = {p:sha(p) for p in arsip if p.exists()}
    bases = bentuk()
    tes,hasil = evaluasi(bases)
    ekspor()
    periksa_web(tes,hasil)
    assert all(sha(p)==s for p,s in sidik.items())
    print("Arsip dan web awal tetap utuh.")


if __name__=="__main__":
    main()
