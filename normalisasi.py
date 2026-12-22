"""Normalisasi eksperimental sebelum praolahan. Tidak mengubah data latih."""
import re
import unicodedata

# Bentuk baku untuk ejaan saja. Kecocokan di sini tidak memberi label promosi.
KATA = """
login gacor gacir slot depo deposit jackpot jepe judol judi online situs
daftar bonus scatter maxwin spin taruhan taruhanbola togel poker kasino
menang rezeki main alexis17 mandalika77
""".split()
ANGKA = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"}


def pola(kata):
    # Digit asli pada nama tetap wajib ada, tanpa pemendekan atau penggantian.
    return "".join(f"[{c}{ANGKA.get(c, '')}]+" if c.isalpha() else c for c in kata)


POLA = {k: pola(k) for k in KATA}
PENCARI = [(k, re.compile(p)) for k, p in POLA.items()]
# Lewati URL, akun, tagar dan emoji YouTube. Tangani satu token utuh setiap kali.
TOKEN = re.compile(r"https?://\S+|www\.\S+|[@#]\w+|:[a-z0-9+_-]+:|"
                   r"([^\W_]+(?:[._*\-\u200b\u200c\u200d\ufeff]+[^\W_]+)*)", re.I)
PEMISAH = re.compile(r"[._*\-\u200b\u200c\u200d\ufeff]")


def normalisasi(teks):
    def ganti(m):
        asal = m[0]
        if not m[1]:
            return asal
        kata = PEMISAH.sub("", unicodedata.normalize("NFKC", asal)).lower()
        if not kata.isascii() or not any(c.isalpha() for c in kata):
            return asal
        for baku, regex in PENCARI:
            if regex.fullmatch(kata):
                return baku if baku != asal.lower() else asal
        return asal
    return TOKEN.sub(ganti, str(teks))
