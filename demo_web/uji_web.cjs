/* Jalankan dengan Node.js setelah ekspor.py. Muat mesin dari HTML yang benar-benar akan dipublikasi. */
const fs=require("node:fs"), path=require("node:path"),vm=require("node:vm");
const assert=require("node:assert/strict"),test=require("node:test");
const html=fs.readFileSync(path.join(__dirname,"index.html"),"utf8");
const kode=html.split("<script>")[1].split("</script>")[0];
new vm.Script(kode);
const core=kode.slice(0,kode.indexOf("const $=id=>"));
const ui={};
vm.runInNewContext(core+"\nObject.assign(api,{awal,contohPakar,periksa,cekKonfigurasi,denganAturan,alihkan,hapusAturan,kasusBaru,bacaKasus,kataBersih})",{api:ui});
const {awal,contohPakar,periksa,cekKonfigurasi,denganAturan,alihkan,hapusAturan,kasusBaru,bacaKasus,kataBersih}=ui;
const aturan={jika:["daftar","gacor"],operator:"DAN",aktif:true,alasan:"Uji"};
test("Ejaan tersamar dipulihkan hanya saat diminta, lalu P001 cocok",()=>{
 const s="silahkan l0g1n dijamin pasti g.a.c.o.r";
 assert.equal(periksa(s,awal()).pakar.length,0);
 const r=periksa(s,awal(),true);
 assert.equal(r.masukan,contohPakar);
 assert.equal(r.kode,"R3");
 assert.equal(r.margin,periksa(contohPakar).margin);
 assert.equal(kasusBaru(s,r,"uji").norm,true);
});
test("Normalisasi terbatas pada kata utuh, tanpa menimpa angka dan alamat",()=>{
 for(const k of ["g4c0r","𝐠𝐚𝐜𝐨𝐫","gacooorrr","g.a.c.o.r","ga\u200bcor"]){
   assert.equal(periksa(k,awal(),true).masukan,"gacor");
 }
 const s="2026 @l0g1n #g4cor https://x.id/g4cor gacor123 alexis17000";
 assert.equal(periksa(s,awal(),true).masukan,s);
});
test("Masukan pengguna berubah R4 ke R3, label dan margin SVM tetap",()=>{
 const lama=periksa(contohPakar),baru=periksa(contohPakar,awal());
 assert.equal(lama.kode,"R4");assert.equal(baru.kode,"R3");
 assert.equal(baru.pakar[0].id,"P001");
 assert.equal(baru.prediksi,0);assert.equal(baru.margin,lama.margin);
 assert.equal(baru.margin.toFixed(4),"-0.3001");
 assert.equal(baru.cocok.length,0);
});
test("Pencocokan kata utuh, urutan bebas, aturan DAN tidak cukup satu kata",()=>{
 for(const s of ["LOGIN GACOR sekarang", "gacor silahkan login"])assert.equal(periksa(s,awal()).pakar.length,1);
 for(const s of ["silahkan login sekarang", "main login gacor123","semoga burung gacor"])
   assert.equal(periksa(s,awal()).pakar.length,0);
 assert.equal(periksa("login gacor "+"k".repeat(75),awal()).kode,"R0");
});
test("Tambah, edit, aktifkan, nonaktifkan dan hapus tanpa mengubah konfigurasi asal",()=>{
 const a=awal(),b=denganAturan(a,aturan,null);
 assert.equal(a.pakar.length,1);
 assert.equal(b.pakar[1].id,"P002");
 const c=denganAturan(b,{...aturan,operator:"ATAU"},"P002");
 assert.equal(periksa("silahkan daftar ke sekolah",c).pakar.length,1);
 const d=alihkan(c,"P002"); assert.equal(periksa("silahkan daftar ke sekolah",d).pakar.length,0);
 assert.equal(alihkan(d,"P002").pakar[1].aktif,true);
 const e=hapusAturan(d,"P002");assert.equal(e.pakar.length,1);
 assert.equal(alihkan(e,"P001").pakar[0].aktif,false);
 assert.equal(periksa(contohPakar,alihkan(e,"P001")).kode,"R4");
 assert.equal(denganAturan(e,aturan,null).pakar[1].id,"P003");
});
test("Apriori dapat dimatikan dan diaktifkan tanpa mengubah basis latih",()=>{
 const s="Semoga tim Indonesia menang di final besok",a=awal();
 assert.equal(periksa(s,a).kode,"R3");
 const b=alihkan(a,"A11");
 assert.equal(periksa(s,b).kode,"R4");
 assert.equal(periksa(s,alihkan(b,"A11")).kode,"R3");
 assert.equal(periksa(s).kode,"R3");
});
test("Prioritas tinggi dan prediksi positif tidak diturunkan oleh aturan pakar",()=>{
 const a=denganAturan(awal(),{...aturan,jika:["rezeki"]});
 assert.equal(periksa("Semoga rezeki keluarga kita lancar",a).kode,"R1");
 const b=denganAturan(a,{...aturan,jika:["jackpot"]});
 assert.equal(periksa("Situs slot terpercaya depo kecil langsung jackpot",b).kode,"R2");
});
test("Tolak kondisi kosong, stopword, duplikat, operator asing, dan berkas tidak valid",()=>{
 for(const t of ["","di","login login","login pasti","<script>"])assert.throws(()=>kataBersih(t));
 assert.throws(()=>denganAturan(awal(),{...aturan,jika:["gacor","login"]}));
 assert.throws(()=>denganAturan(awal(),{...aturan,operator:"LAIN"}));
 assert.throws(()=>cekKonfigurasi({}));
 assert.throws(()=>alihkan(awal(),"A99"));
});
test("Ekspor dan impor mempertahankan status serta memisahkan catatan evaluasi",()=>{
 const a=alihkan(denganAturan(awal(),aturan),"A11");
 const b=cekKonfigurasi(JSON.parse(JSON.stringify(a)));
 assert.equal(JSON.stringify(a),JSON.stringify(b));
 const k=kasusBaru(contohPakar,periksa(contohPakar,b),"contoh");
 assert.equal(k.koreksi,1);assert.equal(k.prediksi,0);assert.equal(k.keputusan,"R3");
 assert.equal(bacaKasus([k])[0].pakar[0].id,"P001");
 assert.equal("kasus" in cekKonfigurasi({...a,kasus:[k]}),false);
 assert.throws(()=>kasusBaru("",periksa(""),""));
});
