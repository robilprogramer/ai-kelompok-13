import json
import unittest

from kbs import Moderator, PAKAR
from normalisasi import normalisasi
import pandas as pd
from uji_ketahanan import semua_kasus, skor


class UjiKetahanan(unittest.TestCase):
    def test_berbagai_ejaan(self):
        for kata in ["g4c0r", "g.a.c.o.r", "gacooorrr", "𝐠𝐚𝐜𝐨𝐫", "ga\u200bcor", "g-4_c*o.r"]:
            self.assertEqual(normalisasi(kata), "gacor")
        self.assertEqual(normalisasi("l0g1n di 𝐬𝐥𝟎𝐭"), "login di slot")

    def test_batas_token(self):
        teks = "2026 45.100 4051 @l0g1n #g4cor https://x.id/g4cor gacor123 alexis17000 g4cornya"
        self.assertEqual(normalisasi(teks), teks)

    def test_pakar_opsional(self):
        m = Moderator()
        s = "silahkan l0g1n dijamin pasti g.a.c.o.r"
        aturan = json.loads(PAKAR.read_text(encoding="utf8"))
        self.assertEqual(m.periksa(s, pakar=aturan)["pakar"], [])
        h = m.periksa(s, norm=True, pakar=aturan)
        self.assertEqual(h["kode"], "R3")
        self.assertEqual(h["margin"], m.periksa(normalisasi(s))["margin"])
        self.assertEqual(m.periksa("g4cor", norm=True, pakar=aturan)["kode"], "R0")

    def test_integritas_kasus(self):
        df = semua_kasus()
        contoh = df[df["set"]=="Simulasi"]
        self.assertEqual((len(contoh), contoh.teks.nunique(), contoh.label.sum()), (200,200,120))
        var = df[df["set"]=="Variasi"]
        self.assertTrue((var.groupby("id").size()==4).all())
        asli = df[df["set"]=="Asli"].set_index("id")
        self.assertTrue((asli.loc[var.id,"label"].to_numpy() == var.label.to_numpy()).all())
        self.assertTrue((asli.loc[var.id,"teks"].to_numpy() != var.teks.to_numpy()).all())
        for s in df.teks.unique():
            self.assertEqual(normalisasi(normalisasi(s)), normalisasi(s))

    def test_r0_terpisah(self):
        d = pd.DataFrame({"label":[1,0,1,0,1], "p":[-1,0,1,1,0]})
        r = skor(d, "p")
        self.assertEqual((r["dinilai"],r["r0_promosi"],r["fn"],r["fp"]), (4,1,1,1))
        self.assertEqual(r["f1_macro"], 0.5)
