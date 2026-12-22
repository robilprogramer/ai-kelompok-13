"""Pemeriksaan setelah menjalankan apriori_model_b.py."""
import unittest

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from apriori_model_b import FOLDER, MODEL_B, BASIS, PAKAR, baca, latih, Moderator


class UjiAprioriB(unittest.TestCase):
    def test_statistik(self):
        _, x, y = latih()
        transaksi = x.str.split().map(set)
        kb = baca(FOLDER/"basis_gabungan.json")
        self.assertEqual(len(kb["aturan"]),21)
        self.assertEqual(len(set(a["id"] for a in kb["aturan"])),21)
        self.assertEqual(len(set(tuple(a["jika"]) for a in kb["aturan"])),21)
        for a in kb["aturan"]:
            mask = transaksi.map(set(a["jika"]).issubset)
            self.assertEqual(int(mask.sum()),a["jumlah"])
            self.assertAlmostEqual(y[mask].mean(),a["confidence"])
            self.assertAlmostEqual(y[mask].sum()/len(x),a["support"])
            self.assertAlmostEqual(y[mask].mean()/y.mean(),a["lift"])
            self.assertGreaterEqual(y[mask].sum(),67)

    def test_prioritas_dan_pakar(self):
        b = joblib.load(MODEL_B)
        lama = Moderator(b,baca(BASIS))
        baru = Moderator(b,baca(FOLDER/"basis_gabungan.json"))
        for teks,dulu,kini in [("Semoga tim Indonesia menang di final besok","R3","R4"),
                               ("silahkan l0g1n dijamin pasti g.a.c.o.r","R3","R3"),
                               ("👍","R0","R0")]:
            def periksa(m):
                return m.periksa(teks,norm=True,pakar=baca(PAKAR))
            a,h = periksa(lama),periksa(baru)
            self.assertEqual((a["kode"],h["kode"]),(dulu,kini))
            self.assertEqual(a.get("margin"),h.get("margin"))
        self.assertEqual(baru.periksa("silahkan l0g1n dijamin pasti g.a.c.o.r",norm=True)["kode"],"R4")

    def test_metrik(self):
        d = pd.read_csv(FOLDER/"keputusan.csv")
        m = pd.read_csv(FOLDER/"metrik.csv")
        self.assertEqual(len(m),324)
        for r in m.itertuples():
            a = d[d["set"]==r.data]
            if r.populasi != "semua":
                a = a[(a[r.mode+"_A_lama"]!="R0") & (a[r.mode+"_B_saja"]!="R0")]
            if r.populasi=="ketat":
                a = a[a.ketat]
            self.assertEqual(len(a),r.n)
            k = a[r.mode+"_"+r.skenario]
            p = k[k!="R0"].isin(["R1","R2","R3"])
            y = a.label[k!="R0"]
            self.assertEqual(len(p),r.dinilai)
            self.assertEqual(int(((y==0)&p).sum()),r.fp)
            self.assertEqual(int(((y==1)&~p).sum()),r.fn)
            self.assertAlmostEqual(float((y==p).mean()),r.akurasi)
            if y.nunique()==2:
                self.assertAlmostEqual(f1_score(y,p,average="macro"),r.f1_macro)
