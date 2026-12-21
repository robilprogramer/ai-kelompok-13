"""Uji perilaku demo. Jalankan python -m unittest -v test_kbs."""
import unittest

from kbs import CONTOH, Moderator, buat_basis, data, putuskan


class UjiModerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sistem = Moderator()

    def test_empat_kombinasi(self):
        for pred, kuat, kode in [(1, True, "R1"), (1, False, "R2"),
                                  (0, True, "R3"), (0, False, "R4")]:
            self.assertEqual(putuskan(pred, kuat)[0], kode)

    def test_di_luar_cakupan(self):
        for teks in ["", "👍", "123456789", "x"*71, "字"*25, "@akun https://contoh.id"]:
            h = self.sistem.periksa(teks)
            self.assertEqual(h["kode"], "R0")
            self.assertIsNone(h["prediksi"])

    def test_batas_inklusif(self):
        for teks in ["kelas pagi", "a"*69+"n"]:
            self.assertIn(len(teks), (10, 70))
            self.assertIsNotNone(self.sistem.periksa(teks)["prediksi"])

    def test_semua_jalur_demo(self):
        hasil = [self.sistem.periksa(a) for a in CONTOH]
        self.assertEqual({h["kode"] for h in hasil}, {"R0", "R1", "R2", "R3", "R4"})
        for h in hasil:
            if "margin" in h:
                self.assertAlmostEqual(h["margin"], h["bias"] + h["total_fitur"])
                self.assertEqual(h["prediksi"], int(h["margin"] > 0))

    def test_token_utuh_dan_konjungsi(self):
        h = self.sistem.periksa("alexis17000 komentar bola")
        self.assertFalse(any("alexis17" in a["jika"] for a in h["cocok"]))
        h = self.sistem.periksa("alexis17 komentar bola")
        self.assertFalse(any("gue" in a["jika"] for a in h["cocok"]))
        h = self.sistem.periksa("alexis17 komentar gue")
        self.assertTrue(any(a["jika"] == ["alexis17", "gue"] for a in h["cocok"]))

    def test_aturan_hanya_dari_data_latih(self):
        x, t, y, _ = data()
        self.assertFalse(set(x).intersection(t))
        basis = buat_basis(x, y)
        self.assertEqual(len(basis["aturan"]), len(self.sistem.basis["aturan"]))
        self.assertEqual(self.sistem.basis["transaksi_latih"], len(x))
        for a, b in zip(self.sistem.basis["aturan"], basis["aturan"]):
            self.assertEqual(a["jika"], b["jika"])
            for k in ["support", "confidence", "lift", "jumlah"]:
                self.assertAlmostEqual(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
