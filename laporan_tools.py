# -*- coding: utf-8 -*-
"""
laporan_tools.py - Alat bantu menyusun laporan DOCX dengan format laporan Tugas 2 Kelompok 13
(Times New Roman 12 pt, spasi 1,5, paragraf rata kanan-kiri dengan indentasi 1,25 cm,
tabel bergaris 10 pt dengan kepala berwarna, sampul diambil dari laporan Tugas 2).
"""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FONT = "Times New Roman"
LEBAR_CM = 14.0  # lebar area teks bagian isi: 21 cm - margin kiri 4 cm - margin kanan 3 cm (sama seperti laporan Tugas 2)
LEBAR_TW = int(round(LEBAR_CM / 2.54 * 1440))


def angka(x, n=4):
    """Desimal dengan koma (gaya Indonesia)."""
    return f"{x:.{n}f}".replace(".", ",")


def ribu(n):
    """Bilangan bulat dengan titik ribuan."""
    return f"{int(n):,}".replace(",", ".")


def persen(x, n=1):
    return f"{x * 100:.{n}f}".replace(".", ",") + "%"


class Laporan:
    def __init__(self, template):
        self.doc = Document(str(template))
        anak = list(self.doc.element.body)
        idx = next(i for i, el in enumerate(anak) if el.tag == qn("w:p")
                   and "".join(t.text or "" for t in el.iter(qn("w:t"))).strip() == "2026")
        # paragraf "2026" (indeks idx) memuat page break ke halaman isi; semua isi lama setelahnya dibuang
        for el in anak[idx + 1:]:
            if el.tag != qn("w:sectPr"):
                self.doc.element.body.remove(el)

    # ---------------- sampul ----------------
    def ubah_sampul(self, pasangan):
        """Ganti teks sampul, mis. {"TUGAS 2": "TUGAS 3"}."""
        for p in self.doc.paragraphs:
            for r in p.runs:
                if r.text in pasangan:
                    r.text = pasangan[r.text]

    # ---------------- dasar ----------------
    def _run(self, run, size=12, bold=False, italic=False):
        run.font.name = FONT
        run.font.size = Pt(size)
        rpr = run._element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.insert(0, rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), FONT)
        run.bold, run.italic = bold, italic

    def _par(self, teks, size=12, bold=False, italic=False, rata="justify", indent=True,
             sebelum=0, sesudah=7, spasi=1.5, keep=False):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before, pf.space_after, pf.line_spacing = Pt(sebelum), Pt(sesudah), spasi
        pf.keep_with_next = keep
        p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "left": WD_ALIGN_PARAGRAPH.LEFT,
                       "center": WD_ALIGN_PARAGRAPH.CENTER}[rata]
        if indent:
            pf.first_line_indent = Cm(1.25)
        self._run(p.add_run(teks), size, bold, italic)
        return p

    def judul(self, teks):
        """Judul isi (14 pt tebal, tengah)."""
        return self._par(teks, 14, bold=True, rata="center", indent=False, sebelum=13, sesudah=16, keep=True)

    def bab(self, teks):
        """Judul bab dengan penomoran otomatis 1., 2., ... (numId 1 dari laporan Tugas 2)."""
        p = self._par(teks, bold=True, rata="left", indent=False, sebelum=13, sesudah=6, keep=True)
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        num = p._p.get_or_add_pPr().get_or_add_numPr()  # disisipkan pada posisi yang benar di pPr
        num.get_or_add_ilvl().val = 0
        num.get_or_add_numId().val = 1
        return p

    def subbab(self, teks):
        return self._par(teks, bold=True, rata="left", indent=False, sebelum=13, sesudah=6, keep=True)

    def paragraf(self, teks, **kw):
        return self._par(teks, **kw)

    def butir(self, teks, **kw):
        """Butir daftar bernomor/manual tanpa indentasi baris pertama."""
        kw.setdefault("sesudah", 2)
        return self._par(teks, rata="left", indent=False, **kw)

    def keterangan(self, teks):
        """Keterangan kecil di bawah tabel."""
        return self._par(teks, size=10, rata="left", indent=False, sebelum=3, sesudah=10, spasi=1.0)

    # ---------------- tabel ----------------
    def tabel(self, judul, kepala, baris, lebar_cm, rata_kolom=None, keterangan=None, padat=False):
        """lebar_cm menyatakan proporsi kolom; skalanya otomatis disesuaikan menjadi LEBAR_CM.
        keterangan = catatan kecil di bawah tabel yang dijaga tetap menempel pada tabel.
        padat = jarak atas-bawah sel diperkecil (untuk tabel panjang yang ingin muat satu halaman)."""
        faktor = LEBAR_CM / sum(lebar_cm)
        lebar_cm = [round(w * faktor, 2) for w in lebar_cm]
        lebar_cm[lebar_cm.index(max(lebar_cm))] = round(max(lebar_cm) + (LEBAR_CM - sum(lebar_cm)), 2)  # pembulatan
        self._par(judul, bold=True, rata="center", indent=False, sebelum=8, sesudah=5, keep=True)
        t = self.doc.add_table(rows=len(baris) + 1, cols=len(kepala))
        t.style = self.doc.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblPr = t._tbl.tblPr
        for tag, attr in (("w:tblW", {"w:w": str(LEBAR_TW), "w:type": "dxa"}),
                          ("w:tblLayout", {"w:type": "fixed"})):
            e = tblPr.find(qn(tag))
            if e is None:
                e = OxmlElement(tag)
                tblPr.append(e)
            for k, v in attr.items():
                e.set(qn(k), v)
        # margin kiri-kanan sel dipersempit (0,12 cm) supaya angka dan judul kolom tidak terpotong di tengah
        mar = tblPr.find(qn("w:tblCellMar"))
        if mar is None:
            mar = OxmlElement("w:tblCellMar")
            look = tblPr.find(qn("w:tblLook"))
            if look is not None:  # urutan elemen tblPr: ... tblLayout, tblCellMar, tblLook
                look.addprevious(mar)
            else:
                tblPr.append(mar)
        for sisi in ("w:left", "w:right"):
            e = mar.find(qn(sisi))
            if e is None:
                e = OxmlElement(sisi)
                mar.append(e)
            e.set(qn("w:w"), "70")
            e.set(qn("w:type"), "dxa")
        for j, w in enumerate(lebar_cm):  # lebar kolom pada grid tabel (dipakai Word maupun LibreOffice)
            t.columns[j].width = Cm(w)
        rata_kolom = rata_kolom or (["left"] + ["center"] * (len(kepala) - 1))

        def isi(sel, lebar, teks, bold=False, center=False, kepala=False):
            sel.width = Cm(lebar)
            tcPr = sel._tc.get_or_add_tcPr()
            if kepala:  # urutan elemen tcPr: tcW, shd, vAlign
                shd = OxmlElement("w:shd")
                for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", "EDE7F3")):
                    shd.set(qn(k), v)
                tcPr.append(shd)
            va = OxmlElement("w:vAlign")
            va.set(qn("w:val"), "center")
            tcPr.append(va)
            p = sel.paragraphs[0]
            p.paragraph_format.space_before = Pt(1 if padat else 2)
            p.paragraph_format.space_after = Pt(1 if padat else 2)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
            self._run(p.add_run(str(teks)), 10, bold=bold)

        for j, h in enumerate(kepala):
            isi(t.rows[0].cells[j], lebar_cm[j], h, bold=True, center=True, kepala=True)
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for i, bar in enumerate(baris, 1):
            for j, v in enumerate(bar):
                isi(t.rows[i].cells[j], lebar_cm[j], v, center=rata_kolom[j] == "center")
        if len(baris) <= 12 or keterangan:  # tabel pendek dijaga tetap satu halaman, bersama keterangan bila ada
            for baris_t in (t.rows if keterangan else t.rows[:-1]):
                for sel in baris_t.cells:
                    for p in sel.paragraphs:
                        p.paragraph_format.keep_with_next = True
        if keterangan:
            self.keterangan(keterangan)
        else:
            spasi = self.doc.add_paragraph()  # pemisah agar tabel berurutan tidak menyatu
            spasi.paragraph_format.space_after = Pt(0)
            spasi.paragraph_format.space_before = Pt(0)
            spasi.paragraph_format.line_spacing = 1.0
        return t

    # ---------------- gambar ----------------
    def gambar(self, jalur, judul, lebar_cm=13.8):
        assert lebar_cm <= LEBAR_CM, "gambar melebihi lebar area teks"
        p = self.doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(jalur), width=Cm(lebar_cm))
        self._par(judul, bold=True, rata="center", indent=False, sesudah=10)

    def simpan(self, jalur, judul_dokumen=""):
        self.doc.core_properties.title = judul_dokumen
        # font Asia pada sampul (MS Mincho/MS Gothic dari laporan Tugas 2) diseragamkan agar tidak ada peringatan font
        for rf in self.doc.element.body.iter(qn("w:rFonts")):
            if rf.get(qn("w:eastAsia")) in ("MS Mincho", "MS Gothic"):
                rf.set(qn("w:eastAsia"), FONT)
        self.doc.save(str(jalur))
