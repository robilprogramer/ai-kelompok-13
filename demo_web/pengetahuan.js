"use strict";

const MAX_ATURAN=250, MAX_KASUS=500;
const VERSI="saring-komentar/1";
const awal=()=>({versi:VERSI, pakar:paket.pakar.map(a=>({...a,jika:[...a.jika]})),nonaktif:[],nomor:2});
const contohPakar="silahkan login dijamin pasti gacor";

function pastikan(ok,pesan){
  if(!ok) throw new Error(pesan);
}
function kataBersih(input){
  const daftar=input.toLowerCase().trim().split(/[,\s+]+/u).filter(Boolean);
  pastikan(daftar.length>0 && daftar.length<=12,"Masukkan 1 hingga 12 kata kunci.");
  for(const kata of daftar){
    pastikan(kata.length<=70 && /^[\p{L}\p{M}\p{N}_-]+$/u.test(kata) && /[\p{L}\p{N}]/u.test(kata),
             "Gunakan huruf atau angka, tanpa tanda baca selain tanda hubung dan garis bawah.");
    pastikan(bersihkan(kata)===kata,"Kata “"+kata+"” dibuang atau diubah saat pembersihan. Pilih kata lain.");
  }
  pastikan(new Set(daftar).size===daftar.length,"Gunakan setiap kata kunci satu kali.");
  return daftar;
}
function cekKonfigurasi(obj){
  pastikan(obj && obj.versi===VERSI && Array.isArray(obj.pakar) && Array.isArray(obj.nonaktif),
           "Gunakan berkas JSON dari tombol Ekspor aturan.");
  pastikan(obj.pakar.length<=MAX_ATURAN,"Maksimal 250 aturan pakar.");
  const ids=new Set(), unik=new Set();
  let berikut=1;
  const pakar=obj.pakar.map(a=>{
    pastikan(a && typeof a.id==="string" && /^P\d{3,8}$/.test(a.id) && !ids.has(a.id) &&
      typeof a.aktif==="boolean" && ["DAN","ATAU"].includes(a.operator) && Array.isArray(a.jika) &&
      a.jika.every(t=>typeof t==="string") && typeof a.alasan==="string" && a.alasan.length<=180,
      "Format, ID, atau isi aturan pakar tidak valid.");
    const jika=kataBersih(a.jika.join(","));
    pastikan(jika.length===a.jika.length && jika.join(", ").length<=200,"Periksa panjang dan pemisah kata kunci.");
    if(a.operator==="DAN") pastikan([...jika.join(" ")].length<=70,"Gabungan kata melebihi 70 karakter.");
    const identitas=(jika.length===1?"":a.operator)+":"+[...jika].sort().join(",");
    pastikan(!unik.has(identitas),"Kondisi tersebut sudah ada. Edit aturan yang ada.");
    ids.add(a.id);
    unik.add(identitas);
    berikut=Math.max(berikut,Number(a.id.slice(1))+1);
    return {id:a.id,jika,operator:a.operator,alasan:a.alasan.trim(),aktif:a.aktif};
  });
  const nonaktif=[...new Set(obj.nonaktif)];
  pastikan(nonaktif.every(id=>paket.basis.aturan.some(a=>a.id===id)),"ID Apriori tidak dikenal.");
  const nomor=Math.max(berikut,obj.nomor??1);
  pastikan(Number.isSafeInteger(nomor) && nomor<=99999999,"Nomor urut tidak valid.");
  return {versi:VERSI,pakar,nonaktif,nomor};
}
function denganAturan(config,a,idEdit){
  const id=idEdit||"P"+String(config.nomor).padStart(3,"0");
  const draf={...a,id};
  if(idEdit) pastikan(config.pakar.some(rule=>rule.id===idEdit),"Aturan ini sudah dihapus.");
  const pakar=idEdit?config.pakar.map(r=>r.id===idEdit?draf:r):[...config.pakar,draf];
  return cekKonfigurasi({...config,pakar});
}
function alihkan(config,id){
  if(config.pakar.some(r=>r.id===id))
    return cekKonfigurasi({...config,pakar:config.pakar.map(a=>a.id===id?{...a,aktif:!a.aktif}:a)});
  const nonaktif=new Set(config.nonaktif);
  if(nonaktif.has(id)) nonaktif.delete(id); else nonaktif.add(id);
  return cekKonfigurasi({...config,nonaktif:[...nonaktif]});
}
function hapusAturan(config,id){
  return cekKonfigurasi({...config,pakar:config.pakar.filter(a=>a.id!==id)});
}
function kasusBaru(teks,r,catatan){
  pastikan(r.prediksi===0 || r.prediksi===1,"Di luar cakupan model.");
  return {waktu:new Date().toISOString(),komentar:teks,bersih:r.bersih,norm:r.norm,
    prediksi:r.prediksi,koreksi:1-r.prediksi,margin:r.margin,keputusan:r.kode,
    apriori:r.cocok.map(a=>a.id),pakar:r.pakar.map(a=>({...a})),catatan};
}
function bacaKasus(data){
  pastikan(Array.isArray(data) && data.length<=MAX_KASUS && data.every(k=>k &&
    typeof k.komentar==="string" && typeof k.catatan==="string" && typeof k.waktu==="string" &&
    [0,1].includes(k.prediksi) && k.koreksi===1-k.prediksi && Array.isArray(k.apriori) &&
    Array.isArray(k.pakar) && k.pakar.every(r=>r && typeof r.id==="string")
  ),"Format catatan tidak sesuai.");
  return data;
}
