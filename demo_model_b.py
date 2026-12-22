"""Demo Model B dengan normalisasi, 21 aturan Apriori dan aturan pakar."""
import argparse
import json
from pathlib import Path
import joblib
from kbs import BASE, CONTOH, PAKAR, Moderator, tampilkan


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--teks")
    arg.add_argument("--interaktif",action="store_true")
    opsi = arg.parse_args()
    folder = BASE / "eksperimen_svm"
    def baca(p: Path):
        return json.loads(p.read_text(encoding="utf8"))
    m = Moderator(paket=joblib.load(folder / "tambahan.joblib"),
                  basis=baca(folder / "kb_b/basis_gabungan.json"))
    pakar = baca(PAKAR)
    contoh = [opsi.teks] if opsi.teks is not None else ["silahkan l0g1n dijamin pasti g.a.c.o.r",*CONTOH]
    for t in contoh:
        tampilkan(m,t,True,pakar)
    if opsi.interaktif:
        while True:
            try:
                teks = input("Komentar (Enter untuk selesai) > ").strip()
            except (EOFError,KeyboardInterrupt):
                return
            if not teks:
                return
            tampilkan(m,teks,True,pakar)


if __name__=="__main__":
    main()
