"""Perbarui laporan awal kelompok sambil mempertahankan sampul dan analisis awal."""
from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import RGBColor, Pt, Cm
from laporan_tools import Laporan

NAMA = Path("Tugas 3 Penerapan Metode - Kelompok 13.docx")
DEMO = "https://robilprogramer.github.io/saring-komentar/"


def revisi(asal=NAMA, tujuan=NAMA):
    lap = Laporan.__new__(Laporan)
    d = lap.doc = Document(asal)
    ps = d.paragraphs
    if any(p.text.startswith("Pelatihan ulang dan pemilihan Model B") for p in ps):
        raise ValueError("Gunakan laporan awal atau jalankan buat_laporan.py.")
    assert ps[89].text=="Asosiasi" and ps[101].text.startswith("Model Terbaik")
    def ganti(i,s):
        ps[i].runs[0].text=s
        for r in ps[i].runs[1:]:
            r.text=""
    def tautan(p,nama,url):
        a=OxmlElement("w:hyperlink")
        a.set(qn("r:id"),p.part.relate_to(url, RT.HYPERLINK, is_external=True))
        run=p.add_run(nama)
        lap._run(run,11)
        run.font.color.rgb=RGBColor.from_string("244878")
        run.underline=True
        a.append(run._r)
        p._p.append(a)
    ganti(20,"KLASIFIKASI KOMENTAR DAN PRIORITAS MODERASI")
    ganti(21,"Latar Belakang dan Rancangan Pemodelan")
    ganti(22,"Moderator YouTube perlu membedakan ajakan berjudi dari kritik, edukasi dan percakapan biasa. Kata “menang” juga muncul dalam komentar olahraga, sedangkan promosi dapat menyamarkan nama dengan angka atau simbol. Kami membangun asisten yang menjelaskan alasan sebuah komentar masuk antrean. Moderator tetap memutuskan tindak lanjut.")
    ganti(23,"Pada tahap awal, kami membersihkan 10.230 komentar dari dataset yaemico versi 3. Kami menghapus emoji, tautan, tagar, sebutan akun dan kata umum, lalu menyaring panjang 10–70 karakter, konflik label dan duplikat. Kami membagi 8.270 komentar secara terstratifikasi dengan seed 42 dan memilih parameter lewat validasi silang lima lipatan. Bab 2–6 membahas eksperimen awal. Bab 7–9 membahas Model B dan evaluasi sistem yang digunakan dalam demo.")
    ganti(32,ps[32].text.split("Mulai bagian ini")[0]+"Model klasik tahap awal memakai 19.162 fitur karakter. Perubahan gaya huruf tetap dapat memengaruhi hasil.")
    ganti(65,"Koefisien regresi logistik pada Gambar 2.4 menunjukkan potongan karakter yang mendorong prediksi pada model tersebut. Dalam demo, kami menjelaskan SVM dengan mengalikan bobot fiturnya sendiri dengan nilai TF-IDF komentar. Potongan karakter memberi petunjuk tentang prediksi, sedangkan aturan moderasi memakai kata utuh.")
    ganti(89,"Asosiasi pada Dataset Awal")
    ganti(100,"Pola pada Tabel 5.1 berasal dari eksplorasi seluruh 8.270 komentar. Aturan {alexis17, gue} tidak menambah confidence dibanding {alexis17} saja. Untuk evaluasi sistem, kami menambang ulang aturan hanya dari transaksi latih. Karena populasi perhitungannya berbeda, nilai pada bagian ini tidak digunakan untuk menentukan antrean moderator.")
    ganti(101,"Pemilihan Model pada Eksperimen Awal")
    ganti(102,"Pada 1.654 komentar uji awal, SVM memperoleh F1-macro 0,9830, F1 promosi 0,9764 dan AUC 0,9973. Kami menyebutnya Model A. Tabel 6.1 membandingkan sembilan model pada tahap ini, sebelum penambahan data dan normalisasi ejaan.")
    ganti(105,"Temuan tahap awal menjadi dasar pengujian berikutnya.")
    ganti(107,"2. Fitur karakter 2–5 gram meningkatkan F1-macro validasi sekitar 2,0 poin persentase dibanding fitur kata. Kami menguji pengaruh variasi ejaan secara terpisah.")
    ganti(111,"6. Apriori menghasilkan 19 aturan pada eksplorasi awal. Pemakaian aturan pada data yang lebih beragam memerlukan penghitungan ulang support, confidence dan lift.")
    ganti(112,"Komentar dari video yang sama dapat memiliki pola serupa. Saat video dipisahkan per lipatan, rata-rata F1-macro SVM awal turun menjadi 96,85%. Kami menambahkan sumber data kedua untuk menguji apakah pola dari data awal masih membantu moderator.")

    ganti(58,"Kurva ROC pada Gambar 2.3 memperlihatkan perubahan tingkat deteksi dan tingkat salah tanda pada berbagai ambang. Regresi logistik memiliki AUC tertinggi (0,9976) dan decision tree terendah (0,9371). AUC mengukur kemampuan mengurutkan skor. Untuk membandingkan keputusan akhir per kelas, kami memakai F1-macro. LinearSVC memakai batas margin nol, sedangkan regresi logistik memakai ambang probabilitas 0,5.")
    for col,w in zip(d.tables[7].columns,[2.9,1.25,1.25,1.48,1.28,2.5,1.55,1.79]):
        col.width=Cm(w)
        for cell in col.cells:
            cell.width=Cm(w)
    def bab(teks):
        p=lap.bab(teks)
        p.paragraph_format.page_break_before=True
        p.paragraph_format.space_before=Pt(0)
    par=lap.paragraf
    ps[112]._p.addprevious(bab_awal:=lap.bab("Pelatihan ulang dan pemilihan Model B")._p)
    bab_awal.get_or_add_pPr().get_or_add_pageBreakBefore().val=True
    p=par("Kami menambahkan komentar YouTube dari ")
    tautan(p,"dataset kyyyy8 versi 2 di Kaggle","https://www.kaggle.com/datasets/kyyyy8/dataset-komentar-judi-online-di-youtube/versions/2")
    lap._run(p.add_run(". Dua berkas dalam arsip memuat teks dan label yang sama. Kami memakai satu salinan dan mengikuti label penyedia. Dari 45.592 baris, 24.184 kelompok lolos penyaringan panjang, konflik, duplikasi dan kemiripan dengan arsip awal."))
    par("Kami menyisihkan 196 promosi dengan tiga pola nama untuk menguji kemampuan mengenali nama yang tidak muncul dalam bentuk tersebut saat pelatihan. Dari sisanya, 19.190 komentar masuk data latih dan 4.798 masuk data uji baru. Satu komentar tidak dapat dinilai Model A. Perbandingan menggunakan 4.797 komentar yang sama.")
    lap.tabel("Tabel 7.1 Perbandingan SVM pada Data Uji Baru",
        ["Model","Baris latih","Akurasi","F1-macro","Recall","Terlewat"],
        [["A, awal","6.616","95,68%","86,12%","65,10%","163"],["B, data tambahan","25.806","99,62%","98,93%","97,86%","10"],["C, augmentasi","38.351","99,60%","98,87%","97,86%","10"]],
        [3.8,2.2,2,2.2,1.9,1.9],keterangan="Normalisasi aktif untuk ketiga SVM. Ada 467 promosi dan 4.330 komentar normal. Angka pada tabel ini mengukur prediksi SVM sebelum penerapan aturan moderator.")
    par("Model B dan C melatih ulang TF-IDF karakter dan LinearSVC dengan C = 2 serta bobot kelas seimbang. Model B memakai 3.906 promosi dan 21.900 komentar normal. Model C menambahkan 12.545 variasi dari data latih berupa angka, titik, Unicode tebal, pengulangan vokal atau karakter tak terlihat.")
    par("Kedua model mendeteksi 457 promosi. B salah menandai delapan komentar normal dan C sembilan. Selisih satu komentar belum cukup untuk menyimpulkan keunggulan umum. Kami memilih B untuk demo karena juga mengenali 164 dari 196 promosi dengan pola nama yang disisihkan, dibanding 161 pada C. Pada 6.502 variasi ejaan, F1-macro C lebih tinggi, yaitu 98,52% dibanding 98,36% pada B.")
    bab("Pembaruan basis pengetahuan dan inferensi")
    par("Pada tahap awal, Apriori menghasilkan 19 aturan dari 6.616 transaksi latih. Kami menghitung ulang statistik setiap kondisi pada 25.806 transaksi latih Model B. Data uji dan variasi sintetis tidak ikut membentuk aturan.")
    par("Support minimum 1% memerlukan 259 transaksi positif dan hanya menghasilkan satu aturan pada data B. Kami menguji ambang alternatif 67 transaksi positif, setara dengan jumlah minimum pada pelatihan awal atau sekitar 0,26% data B. Confidence minimum tetap 60% dan lift minimum 1,2.")
    lap.tabel("Tabel 8.1 Contoh Perubahan Aturan Apriori",
        ["Kondisi","Confidence awal","Confidence B","Promosi / cocok","Keputusan"],
        [["menang","93,51%","53,17%","109 / 205","Diarsipkan"],["rezeki","100%","94,02%","173 / 184","Kuat"],["cuan","—","92,00%","115 / 125","Kuat"],["ketik","—","96,70%","88 / 91","Kuat"],["google dan ketik","—","100%","88 / 88","Kuat"]],
        [3.1,2.8,2.6,2.9,2.6],keterangan="Tanda pisah menunjukkan kondisi baru. Sebanyak 11 aturan lama tetap memenuhi syarat dan 10 aturan baru ditemukan. Delapan aturan lama diarsipkan. Dari 21 aturan aktif, 14 mencapai confidence sedikitnya 90%.")
    par("Sistem memulihkan ejaan yang cocok dengan kamus terbatas sebelum membersihkan teks. Untuk “silahkan l0g1n dijamin pasti g.a.c.o.r”, SVM memberi label normal. Aturan manual P001 mengenali dua kata utuh, login dan gacor, lalu meminta tinjauan R3. Contoh ini menunjukkan mengapa moderator perlu melihat label dan alasan secara terpisah.")
    par("R1 memberi prioritas tinggi ketika SVM dan Apriori kuat sepakat. R2 menampung prediksi promosi tanpa aturan kuat. R3 meminta pemeriksaan saat SVM menilai normal tetapi aturan kuat atau P001 cocok. R4 tidak diprioritaskan. R0 menandai masukan di luar cakupan dan diperiksa terpisah.")
    par("Moderator dapat menguji dan menyimpan aturan pakar, menonaktifkan aturan, serta mencatat kesalahan. Perubahan tersimpan di browser. Menyimpan koreksi tidak melatih ulang SVM.")
    bab("Evaluasi antrean moderator dan kesimpulan")
    par("Kami mengukur keputusan masuk antrean R1–R3 terhadap label sumber. Aturan dapat menambah permintaan tinjauan tanpa mengubah prediksi SVM. Perbandingan berikut memakai komentar yang sama dan normalisasi aktif.")
    lap.tabel("Tabel 9.1 Antrean pada 4.797 Komentar YouTube Baru",
        ["Konfigurasi","F1-macro","Recall","Promosi terlewat","Normal ditandai"],
        [["A dan KB lama","85,09%","65,31%","162","66"],["B tanpa aturan","98,93%","97,86%","10","8"],["B dan KB lama","97,23%","97,86%","10","38"],["B dan gabungan langsung","97,18%","98,07%","9","40"],["B dan KB terbarui","98,82%","98,07%","9","11"]],
        [5,2.2,2,2.4,2.4],keterangan="Gabungan langsung mempertahankan statistik lama. KB terbarui memakai 21 aturan hasil penghitungan ulang dan aturan pakar P001. R0 dikeluarkan dari perbandingan.")
    par("Antrean terbarui memuat 469 komentar. Dari 84 kasus R1, 381 kasus R2 dan empat kasus R3, total 458 berlabel promosi. Dibanding B saja, aturan menjaring satu promosi tambahan dengan biaya tiga pemeriksaan tambahan atas komentar normal. Dibanding B dengan KB lama, salah tanda turun dari 38 menjadi 11.")
    par("Pada 1.654 komentar awal, F1-macro antrean terbarui mencapai 98,79%. Pada 6.502 variasi ejaan, hasilnya 98,46%. Pada 199 simulasi konteks yang dapat dinilai, hasilnya hanya 64,62%. Simulasi belum diverifikasi manusia dan variasi dari sumber yang sama saling terkait. Ketika gaya huruf pada 196 promosi yang disisihkan diseragamkan, jumlah yang masuk antrean turun dari 165 menjadi 122.")
    par("Kami menggunakan Model B dan KB terbarui untuk membantu moderator meninjau lebih banyak promosi. B tanpa aturan menghasilkan F1-macro sedikit lebih tinggi pada data baru. Evaluasi berikutnya perlu memisahkan kampanye, mengaudit label, serta mencakup lebih banyak komentar edukasi dan larangan.")
    p=lap._par("",indent=False,rata="left",spasi=1.1)
    tautan(p,"Demo Saring Komentar",DEMO)
    lap._run(p.add_run("   /   "),10)
    tautan(p,"Kode dan hasil pengujian","https://github.com/robilprogramer/ai-kelompok-13")
    lap._run(p.add_run("   /   "),10)
    tautan(p,"Dataset awal yaemico","https://www.kaggle.com/datasets/yaemico/judionline/versions/3")
    d.core_properties.author="Kelompok 13"
    d.core_properties.last_modified_by="Kelompok 13"
    lap.simpan(tujuan,"Klasifikasi Komentar YouTube untuk Identifikasi Promosi Judi Online")

if __name__=="__main__":
    revisi()
