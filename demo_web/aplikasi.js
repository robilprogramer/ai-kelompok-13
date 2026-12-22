"use strict";
const $=id=>document.getElementById(id);
const angka=(n,d=2)=>n.toLocaleString("id-ID",{minimumFractionDigits:d,maximumFractionDigits:d});
const pesan={
 R0:["Di luar cakupan",""],
 R1:["Prioritas tinggi","SVM dan aturan Apriori kuat mendeteksi indikasi promosi. Periksa konteks sebelum bertindak."],
 R2:["Tinjau manual","SVM mendeteksi indikasi promosi tanpa dukungan aturan Apriori kuat."],
 R3:["Tinjau manual","SVM menilai komentar normal, tetapi ada aturan Apriori kuat yang cocok."],
 R4:["Tidak diprioritaskan","SVM menilai komentar normal dan tidak ada aturan kuat atau aturan pakar yang cocok."]
};
const kelas=n=>n===1?"Promosi":n===0?"Normal":"Di luar cakupan";
const judul=r=>r.kode+" · "+pesan[r.kode][0];
const kondisi=a=>a.jika.join(" "+(a.operator||"DAN")+" ");
const kuat=a=>a.confidence>=paket.basis.ambang_kuat;
const statistik=a=>"Confidence "+angka(a.confidence*100)+"% · Support "+angka(a.support*100)+"% · Lift "+angka(a.lift);
function el(tag,teks,cls){
  const node=document.createElement(tag);
  if(teks!==undefined) node.textContent=teks;
  if(cls) node.className=cls;
  return node;
}
function tombol(nama,aksi,cls,id){
  const b=el("button",nama,cls);
  b.type="button";
  b.onclick=aksi;
  if(id) b.setAttribute("aria-label",nama+" "+id);
  return b;
}
let jeda;
function info(msg){
  clearTimeout(jeda);
  $("toast").textContent=msg;
  $("toast").hidden=false;
  jeda=setTimeout(()=>$("toast").hidden=true,4200);
}
function peringatan(msg){
  $("kendala").textContent=msg;
  $("kendala").hidden=false;
}

// Hanya perubahan yang diminta pengguna ditulis. Tidak ada riwayat pencarian otomatis.
const KUNCI="saring-komentar.v1.", ATURAN=KUNCI+"aturan", KASUS=KUNCI+"kasus";
const terakhir=new Map();
function baca(key,fallback,validasi){
  try{
    const raw=localStorage.getItem(key);
    terakhir.set(key,raw);
    return raw===null?fallback:validasi(JSON.parse(raw));
  }catch{
    peringatan("Data lokal tidak terbaca. Sesi ini memakai nilai awal. Ekspor perubahan sebelum menutup halaman.");
    terakhir.delete(key);
    return fallback;
  }
}
let config=baca(ATURAN,awal(),cekKonfigurasi);
let kasus=baca(KASUS,[],bacaKasus);
function tulis(key,data){
  try{
    if(!terakhir.has(key)) return true;
    if(localStorage.getItem(key)!==terakhir.get(key)){
      peringatan("Data di tab lain berubah. Muat ulang halaman sebelum menyimpan.");
      return false;
    }
    const raw=JSON.stringify(data);
    localStorage.setItem(key,raw);
    terakhir.set(key,raw);
  }catch{
    peringatan("Penyimpanan browser tidak tersedia atau penuh. Perubahan hanya berlaku di sesi ini. Ekspor sebelum menutup halaman.");
    terakhir.delete(key);
  }
  return true;
}
function unduh(nama,obj){
  const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:"application/json"}));
  const a=el("a");
  a.href=url;
  a.download=nama;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),3000);
}
function pindah(nama){
  if(location.hash==="#"+nama) halaman(); else location.hash=nama;
}
function halaman(){
  const tujuan=["kelola","kasus"].includes(location.hash.slice(1))?location.hash.slice(1):"periksa";
  for(const s of document.querySelectorAll("[data-page]")) s.hidden=s.dataset.page!==tujuan;
  for(const a of document.querySelectorAll("nav a")){
    if(a.hash==="#"+tujuan)a.setAttribute("aria-current","page"); else a.removeAttribute("aria-current");
  }
  if(tujuan==="kelola") bandingkan();
  if(tujuan==="kelola" && fokusUji){
    $("simulator").scrollIntoView({block:"center"});
    $("teksUji").focus({preventScroll:true});
  }else window.scrollTo(0,0);
  fokusUji=false;
}
window.addEventListener("hashchange",halaman);
let hasilTerakhir=null, fokusUji=false;
const uji=(s,aturan)=>periksa(s,aturan,$("norm").checked);
function tampil(kode,judulTeks,alasan){
  $("summary").dataset.code=kode;
  $("code").textContent=kode==="wait"?"…":kode;
  $("decision").textContent=judulTeks;
  $("why").textContent=alasan;
  $("details").hidden=kode==="wait";
}
function tunggu(){
  hasilTerakhir=null;
  tampil("wait","Siap memeriksa","Pilih contoh atau masukkan komentar, lalu tekan Periksa komentar.");
  for(const b of $("examples").children) b.classList.remove("chosen");
}
function analisis(){
  const teks=$("text").value;
  const r=uji(teks,config);
  hasilTerakhir={teks,r};
  let alasan=r.alasan||pesan[r.kode][1];
  if(r.pakar.length){
    if(r.kode==="R3" && !r.cocok.some(kuat)) alasan="SVM menilai komentar normal.";
    alasan+=" Aturan pakar "+r.pakar.map(a=>a.id).join(", ")+" meminta tinjauan manual.";
  }
  tampil(r.kode,pesan[r.kode][0],alasan);
  $("bedaNorm").hidden=!r.norm;
  if(r.norm){
    const lama=periksa(teks,config);
    $("sesudah").textContent=r.masukan===teks?"Ejaan tidak berubah.":r.masukan;
    $("tanpa").textContent="Tanpa normalisasi · "+kelas(lama.prediksi)+" · "+judul(lama);
  }
  $("clean").textContent=r.bersih||"Kosong setelah pembersihan";
  $("model").hidden=r.prediksi===null;
  if(r.prediksi===null)return;
  $("label").textContent=r.prediksi?"Indikasi promosi":"Normal";
  $("rules").replaceChildren();
  if(!r.cocok.length && !r.pakar.length)$("rules").textContent="Tidak ada aturan yang cocok.";
  for(const a of [...r.pakar,...r.cocok]){
    const manual=Boolean(a.operator);
    const row=el("div",undefined,"rule");
    row.append(el("span",manual?"Pakar":"Apriori","pill "+(manual?"manual":"on")),
               el("span",a.id+(!manual && kuat(a)?" · Kuat":"")),
               el("strong",kondisi(a)),
               el("small",manual?(a.alasan||"Tinjau manual sesuai aturan pakar."):statistik(a)));
    $("rules").append(row);
  }
  $("margin").textContent="Margin SVM "+angka(r.margin,4);
  $("features").textContent=r.fitur.map(([k,n])=>"“"+k+"”  "+(n>=0?"+":"")+angka(n,4)).join("\n");
}
function masukan(teks){
  tunggu();
  $("text").value=teks;
  analisis();
}
["Diskusi edukatif","Promosi","Tanpa aturan","Sepak bola","Salah deteksi","Emoji","Login + gacor"].forEach((nama,i)=>{
  const b=tombol(nama,()=>{masukan(paket.contoh[i]??contohPakar);b.classList.add("chosen")});
  $("examples").append(b);
});
$("text").oninput=tunggu;
$("examples").append(tombol("Ejaan diubah",()=>{
  masukan("silahkan l0g1n dijamin pasti g.a.c.o.r");
  $("examples").lastElementChild.classList.add("chosen");
}));
$("norm").onchange=()=>{if($("text").value.trim())analisis();bandingkan()};
$("text").onkeydown=e=>{if(e.key==="Enter"&&(e.ctrlKey||e.metaKey))analisis()};
$("go").onclick=analisis;
$("reset").onclick=()=>{$("text").value="";tunggu();$("text").focus()};
$("ujiDariHasil").onclick=()=>{
  $("teksUji").value=$("text").value;
  fokusUji=true;
  pindah("kelola");
};

function bandingkan(){
  const s=$("teksUji").value;
  const tempat=$("banding");
  tempat.replaceChildren();
  if(!s.trim()){tempat.textContent="Masukkan komentar untuk diuji.";return}
  const awal=uji(s), kini=uji(s,config);
  if(kini.norm) tempat.append(el("p","Normalisasi aktif untuk kedua hasil · "+kini.masukan,"note"));
  const grid=el("div",undefined,"compare");
  for(const [nama,r] of [["Sebelum pengaturan",awal],["Dengan aturan aktif",kini]]){
    const kolom=el("div");
    const kode=[...r.pakar,...r.cocok].map(a=>a.id);
    kolom.append(el("small",nama),el("strong",judul(r)),el("small",r.alasan||
      (kode.length?"Cocok dengan "+kode.join(", "):"Tidak ada aturan cocok")));
    grid.append(kolom);
  }
  tempat.append(grid);
  if(kini.prediksi!==null)tempat.append(el("p","SVM tetap "+kelas(kini.prediksi).toLowerCase()+
    " dengan margin "+angka(kini.margin,4)+". Teks bersih “"+kini.bersih+"”.","note"));
  tempat.append(tombol("Buka hasil lengkap →",()=>{masukan(s);pindah("periksa")}));
}
$("teksUji").value=contohPakar;
$("teksUji").oninput=()=>$("banding").replaceChildren();
$("teksUji").onkeydown=e=>{if(e.key==="Enter")bandingkan()};
$("tes").onclick=bandingkan;

function terapkan(data,msg){
  if(!tulis(ATURAN,data))return false;
  config=data;
  daftar();
  if(hasilTerakhir)analisis();
  bandingkan();
  info(msg);
  return true;
}
function tab(apriori){
  $("tabApriori").setAttribute("aria-pressed",String(apriori));
  $("tabPakar").setAttribute("aria-pressed",String(!apriori));
  $("pakarPanel").hidden=apriori;
  $("aprioriPanel").hidden=!apriori;
}
$("tabPakar").onclick=()=>tab(false);
$("tabApriori").onclick=()=>tab(true);
function baris(a,manual){
  const aktif=manual?a.aktif:!config.nonaktif.includes(a.id);
  const row=el("div",undefined,"entry");
  const detail=el("div",undefined,"info");
  const top=el("div",undefined,"tools");
  top.append(el("span",a.id+" · "+(manual?"Pakar":"Apriori"),"pill "+(manual?"manual":"")),
    el("span",aktif?"Aktif":"Nonaktif","pill "+(aktif?"on":"off")));
  if(!manual && kuat(a))top.append(el("span","Kuat","pill"));
  detail.append(top,el("strong",kondisi(a)),el("small",manual?(a.alasan||"Tinjau manual"):statistik(a)));
  const tombolAksi=el("div",undefined,"tools");
  tombolAksi.append(tombol(aktif?"Nonaktifkan":"Aktifkan",()=>{
    terapkan(alihkan(config,a.id),a.id+(aktif?" dinonaktifkan.":" diaktifkan."));
  },"outline",a.id));
  if(manual){
    tombolAksi.append(tombol("Edit",()=>editor(a),"",a.id),
      tombol("Hapus",()=>{
        if(confirm("Hapus aturan "+a.id+" (“"+kondisi(a)+"”) dari browser ini?"))
          terapkan(hapusAturan(config,a.id),"Aturan dihapus.");
      },"danger",a.id));
  }
  row.append(detail,tombolAksi);
  return row;
}
function daftarApriori(){
  const q=$("cari").value.toLowerCase().trim();
  const items=paket.basis.aturan.filter(a=>(a.id+" "+kondisi(a)).toLowerCase().includes(q));
  $("daftarApriori").replaceChildren(...items.map(a=>baris(a,false)));
  if(!items.length)$("daftarApriori").append(el("p","Tidak ada aturan yang cocok dengan pencarian.","empty"));
}
function daftar(){
  const n=config.pakar.filter(a=>a.aktif).length,m=paket.basis.aturan.length-config.nonaktif.length;
  $("aktifRingkas").textContent=n+" aturan pakar dan "+m+" aturan Apriori aktif →";
  $("ringkas").textContent="Aktif di browser ini · "+n+" dari "+config.pakar.length+" aturan pakar dan "+m+" dari "+paket.basis.aturan.length+" aturan Apriori.";
  $("daftarPakar").replaceChildren(...config.pakar.map(a=>baris(a,true)));
  if(!config.pakar.length)$("daftarPakar").append(el("p","Belum ada aturan pakar. Pilih Tambah aturan untuk memulai.","empty"));
  daftarApriori();
}
$("cari").oninput=daftarApriori;

let idEdit=null;
function editor(a){
  idEdit=a?.id||null;
  $("judulEditor").textContent=a?"Edit aturan "+a.id:"Tambah aturan pakar";
  $("kata").value=a?a.jika.join(", "):"";
  $("operator").value=a?.operator||"DAN";
  $("aktif").checked=a?.aktif??true;
  $("alasan").value=a?.alasan||"";
  $("drafUji").value=$("teksUji").value;
  $("hasilDraf").replaceChildren();
  $("galat").textContent="";
  $("editor").showModal();
  $("kata").focus();
}
$("tambah").onclick=()=>editor();
for(const b of document.querySelectorAll("dialog .close"))b.onclick=()=>b.closest("dialog").close();
function bacaDraf(){
  const a={jika:kataBersih($("kata").value),operator:$("operator").value,
           alasan:$("alasan").value.trim(),aktif:$("aktif").checked};
  return denganAturan(config,a,idEdit);
}
$("formAturan").oninput=()=>{
  $("galat").textContent="";
  $("hasilDraf").replaceChildren();
};
$("cobaDraf").onclick=()=>{
  try{
    const draf=bacaDraf();
    const s=$("drafUji").value;
    pastikan(s.trim(),"Isi komentar uji terlebih dahulu.");
    const baru=uji(s,draf), lama=uji(s,config);
    const id=idEdit||draf.pakar.at(-1).id;
    const hasil=baru.alasan||(!$("aktif").checked?"Draf nonaktif.":baru.pakar.some(a=>a.id===id)?"Draf cocok.":"Draf tidak cocok.");
    $("hasilDraf").replaceChildren(el("strong",hasil),el("p",judul(lama)+" → "+judul(baru)),
       el("small","Teks bersih “"+(baru.bersih||"kosong")+"” · Belum disimpan."));
  }catch(e){$("galat").textContent=e.message}
};
$("formAturan").onsubmit=e=>{
  e.preventDefault();
  try{
    const data=bacaDraf();
    if(terapkan(data,idEdit?"Perubahan diterapkan.":"Aturan ditambahkan.")){
      $("editor").close();
      $("teksUji").value=$("drafUji").value;
      bandingkan();
    }else $("galat").textContent="Data telah berubah di tab lain. Muat ulang halaman.";
  }catch(e){$("galat").textContent=e.message}
};
$("ekspor").onclick=()=>unduh("aturan-saring-komentar.json",config);
$("impor").onclick=()=>$("berkas").click();
$("berkas").onchange=async()=>{
  const file=$("berkas").files[0];
  if(!file)return;
  try{
    pastikan(file.size<=500000,"Ukuran berkas aturan maksimal 500 KB.");
    const baru=cekKonfigurasi(JSON.parse(await file.text()));
    if(confirm("Ganti seluruh aturan lokal dengan "+baru.pakar.length+" aturan pakar dan "+
      baru.nonaktif.length+" aturan Apriori nonaktif? Catatan kasus tetap ada."))
        terapkan(baru,"Pengaturan aturan berhasil diimpor.");
  }catch(e){info(e instanceof SyntaxError?"Berkas JSON tidak valid.":e.message)}
  finally{$("berkas").value=""}
};

$("catat").onclick=()=>{
  const {teks,r}=hasilTerakhir;
  $("komentarKasus").textContent=teks;
  $("perbandinganLabel").textContent="Prediksi SVM “"+kelas(r.prediksi)+"” · Koreksi Anda “"+kelas(1-r.prediksi)+"”";
  $("catatan").value="";
  $("koreksi").showModal();
};
$("formKasus").onsubmit=e=>{
  e.preventDefault();
  const {teks,r}=hasilTerakhir;
  if(kasus.length>=MAX_KASUS){alert("Catatan penuh. Ekspor lalu hapus kasus yang sudah diarsipkan.");return}
  const baru=kasusBaru(teks,r,$("catatan").value.trim());
  const daftarBaru=[baru,...kasus];
  if(tulis(KASUS,daftarBaru)){
    kasus=daftarBaru;
    $("koreksi").close();
    daftarKasus();
    info("Kasus ditambahkan ke Catatan evaluasi.");
  }else alert("Data telah berubah di tab lain. Muat ulang halaman.");
};
function daftarKasus(){
  $("jumlahKasus").textContent=kasus.length;
  $("total").textContent=kasus.length+" kasus tercatat";
  $("unduhKasus").disabled=!kasus.length;
  $("daftarKasus").replaceChildren();
  if(!kasus.length){
    $("daftarKasus").append(el("p","Buka Periksa komentar, jalankan prediksi, lalu pilih Catat salah prediksi.","empty"));
  }
  for(const k of kasus){
    const row=el("div",undefined,"entry"), isi=el("div",undefined,"info");
    const rules=[...k.apriori,...k.pakar.map(a=>a.id)].join(", ")||"tanpa aturan";
    isi.append(el("small",new Date(k.waktu).toLocaleString("id-ID")+" · "+k.keputusan+" · "+rules+(k.norm?" · Normalisasi aktif":"")),
      el("strong",k.komentar),el("p","SVM “"+kelas(k.prediksi)+"” → Koreksi “"+kelas(k.koreksi)+"”"));
    if(k.catatan)isi.append(el("small",k.catatan));
    const aksi=el("div",undefined,"tools");
    aksi.append(tombol("Uji ulang",()=>{masukan(k.komentar);pindah("periksa")},"outline"),
      tombol("Hapus",()=>{
        if(!confirm("Hapus catatan kasus ini dari browser?"))return;
        const sisa=kasus.filter(a=>a!==k);
        if(tulis(KASUS,sisa)){kasus=sisa;daftarKasus();info("Kasus dihapus.")}
      },"danger"));
    row.append(isi,aksi);
    $("daftarKasus").append(row);
  }
}
$("unduhKasus").onclick=()=>unduh("kasus-evaluasi.json",{versi:VERSI,kasus});
daftar();
daftarKasus();
$("examples").children[6].click();
halaman();
