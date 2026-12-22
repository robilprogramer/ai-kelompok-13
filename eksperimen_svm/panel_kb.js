// Panel eksperimen membaca hasil evaluasi tetap. Konfigurasi lokal berlaku untuk demo.
{
  const panel=$("eksperimen"), opsi=el("div",undefined,"tools");
  const sumber=el("select"), saring=el("input"), ketat=el("label"," Saring kemiripan");
  sumber.setAttribute("aria-label","Data uji");
  for(const [id,nama] of [["Baru","YouTube baru"],["Asli","YouTube lama"],["Variasi","Variasi tulisan"],
      ["Simulasi","Simulasi konteks"],["Nama disisihkan","Tiga pola nama"],["Nama huruf biasa","Tiga pola tanpa gaya Unicode"]]){
    const opt=el("option",nama);opt.value=id;sumber.append(opt);
  }
  saring.type="checkbox";
  ketat.prepend(saring);
  opsi.append(sumber,ketat);
  const judulData=el("p","","note"), pembungkus=el("div"), tabel=el("table"), isi=el("tbody");
  pembungkus.style.overflowX="auto";
  const kepala=el("thead"), barisJudul=el("tr");
  for(const nama of ["Konfigurasi","F1-macro","Recall","Terlewat","Salah tanda","R1","R3"])barisJudul.append(el("th",nama));
  kepala.append(barisJudul);tabel.append(kepala,isi);pembungkus.append(tabel);
  const keterangan=el("p");
  const namaTes={A_lama:"A + KB lama",B_saja:"B tanpa aturan",B_pakar:"B + P001",B_lama:"B + KB lama",
    B_1persen:"B + Apriori 1% + P001",B_tambahan:"B + Apriori tambahan + P001",
    B_langsung:"B + gabungan langsung",B_apriori:"B + Apriori terbarui",B_gabungan:"B + KB terbarui + P001"};
  panel.append(el("p","Perbandingan memakai aturan bawaan. Perubahan aturan di browser hanya memengaruhi percobaan langsung.","note"),
    opsi,judulData,pembungkus,keterangan,
    el("p","Antrean mencakup R1–R3. R1 mendapat prioritas tinggi. R3 meminta peninjauan meski SVM menilai normal. R0 dikeluarkan dari perbandingan. Pada kelompok khusus promosi hanya recall yang bermakna.","note"),
    el("p","Gabungan langsung mempertahankan confidence 19 aturan lama. KB terbarui memakai 11 aturan lama yang masih lolos, 10 aturan baru dan P001. Syarat 67 kemunculan setara jumlah minimum pada eksperimen awal. Ambang 1% pada seluruh data B hanya menghasilkan satu aturan.","note"),
    el("p","Gunakan pilihan Normalisasi ejaan di halaman Periksa komentar untuk mengganti mode. Saring kemiripan mengeluarkan keluarga contoh yang mirip dengan data latih. Simulasi belum diverifikasi manusia.","note"));
  const persen=n=>n==null?"—":angka(n*100)+"%";
  function gambar(){
    const mode=$("norm").checked?"normalisasi":"dasar";
    const rows=pengukuran.filter(r=>r.data===sumber.value && r.mode===mode && r.populasi===(saring.checked?"ketat":"bersama"));
    judulData.textContent=angka(rows[0].dinilai,0)+" komentar dalam cakupan bersama · Normalisasi "+(mode==="dasar"?"nonaktif":"aktif");
    isi.replaceChildren();
    for(const r of rows){
      const tr=el("tr");
      for(const v of [namaTes[r.skenario],persen(r.f1_macro),persen(r.recall),r.fn,r.fp,r.R1,r.R3])tr.append(el("td",v));
      isi.append(tr);
    }
    const b=rows.find(r=>r.skenario==="B_gabungan");
    keterangan.textContent="KB terbarui menjaring "+b.tp+" dari "+(b.tp+b.fn)+" promosi. Dari "+b.R3+
      " komentar R3, sebanyak "+b.r3_promosi+" berlabel promosi dan "+(b.R3-b.r3_promosi)+" berlabel normal.";
  }
  sumber.onchange=saring.onchange=gambar;
  $("norm").addEventListener("change",gambar);
  gambar();
}
