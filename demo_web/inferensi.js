"use strict";
const kamus = new Map(paket.fitur.map(([k,idf,w])=>[k,[idf,w]]));
const stopword = new Set(paket.stop);
const ejaan=Object.entries(paket.pola).map(([kata,re])=>[kata,new RegExp("^"+re+"$")]);
function normalisasi(teks){
  const token=/https?:\/\/\S+|www\.\S+|[@#][\p{L}\p{N}_]+|:[a-z0-9+_-]+:|([\p{L}\p{N}]+(?:[._*\-\u200b\u200c\u200d\ufeff]+[\p{L}\p{N}]+)*)/giu;
  return teks.replace(token,(asal,kandidat)=>{
    if(!kandidat)return asal;
    const kata=asal.normalize("NFKC").replace(/[._*\-\u200b\u200c\u200d\ufeff]/gu,"").toLowerCase();
    if(!/[a-z]/.test(kata))return asal;
    const baku=ejaan.find(([,p])=>p.test(kata))?.[0];
    return baku && baku!==asal.toLowerCase()?baku:asal;
  });
}

// Pendekatan tokenisasi bahasa Indonesia untuk browser, tanpa layanan eksternal.
function bersihkan(s) {
  // Sebagian versi Unicode memasukkan ★ ke Extended_Pictographic. Python mempertahankannya.
  let t=s.replace(/[#*0-9]\uFE0F?\u20E3|\p{Regional_Indicator}|(?!★)\p{Extended_Pictographic}(?:\uFE0F|\p{Emoji_Modifier})?(?:\u200D\p{Extended_Pictographic}(?:\uFE0F|\p{Emoji_Modifier})?)*|\p{Emoji_Modifier}/gu,"")
    .replace(/:[a-z0-9+_-]+:/g," ").toLowerCase()
    .replace(/https?:\/\/\S+|www\.\S+/gu," ").replace(/[@#][\p{L}\p{N}_]+/gu," ")
    .replace(/[\r\n]/g," ").trim()
    .replace(/[«“‘„\u0060]+/g," $& ").replace(/(^|[ (\[{<])("|'')/g,"$1 \u0060\u0060 ")
    .replace(/(?<![\p{L}\p{N}_])'(?!(?:re|ve|ll|m|t|s|d|n)\b)(?=[\p{L}\p{N}_])/gu,"' ")
    .replace(/(?<!\.)\.(?=[\])}>"'»”’]*$)|(?<![\d.])\.(?=\s)/gu," . ")
    .replace(/([:,])([^\p{Nd}])/gu," $1 $2").replace(/[:,]$/gu," $& ")
    .replace(/\bwanna(?=\s)/g,"wan na").replace(/\.{2,}|--|[;@#$%&?!*\u2012-\u2015()[\]{}<>»”’]/g," $& ")
    .replace(/''|"/g," '' ").replace(/([^\s'])('s|'m|'d|'ll|'re|'ve|n't|')(?=\s|$)/g,"$1 $2 ");
  return t.split(/\s+/u).filter(k=>k && !stopword.has(k)).join(" ");
}

// Tanpa konfigurasi, reproduksi keputusan eksperimen asli SVM + Apriori.
function periksa(s, konfigurasi = {pakar:[], nonaktif:[]}, norm=false) {
  const masukan=norm?normalisasi(s):s;
  const bersih=bersihkan(masukan), panjang=Array.from(bersih).length;
  const tolak={masukan,norm,bersih,prediksi:null,kode:"R0",cocok:[],pakar:[],fitur:[],margin:null};
  if(panjang<10 || panjang>70) return {...tolak,alasan:"Panjang teks bersih harus 10–70 karakter."};
  const frek=new Map(), token=bersih.split(" ");
  for(const kata of token){
    const w=Array.from(" "+kata+" ");
    for(let n=2;n<=Math.min(5,w.length);n++){
      for(let i=0;i+n<=w.length;i++){
        const gram=w.slice(i,i+n).join("");
        if(kamus.has(gram)) frek.set(gram,(frek.get(gram)||0)+1);
      }
    }
  }
  if(!frek.size) return {...tolak,alasan:"Tidak ada potongan teks yang dikenal model."};
  let kuadrat=0;
  const fitur=Array.from(frek,([gram,n])=>{
    const [idf,w]=kamus.get(gram), nilai=(1+Math.log(n))*idf;
    kuadrat+=nilai*nilai;
    return [gram,nilai*w];
  });
  const panjangVektor=Math.sqrt(kuadrat);
  let margin=paket.bias;
  for(const pasangan of fitur) margin+=(pasangan[1]/=panjangVektor);
  fitur.sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
  const prediksi=Number(margin>0);
  const cocok=paket.basis.aturan.filter(a=>!konfigurasi.nonaktif.includes(a.id) && a.jika.every(k=>token.includes(k)));
  const kuat=cocok.some(a=>a.confidence>=paket.basis.ambang_kuat);
  const pakar=konfigurasi.pakar.filter(a=>a.aktif && (a.operator==="DAN"
    ? a.jika.every(k=>token.includes(k)) : a.jika.some(k=>token.includes(k))));
  // Pakar meminta tinjauan, tanpa mengubah label, margin atau statistik Apriori.
  const kode=prediksi?(kuat?"R1":"R2"):((kuat || pakar.length)?"R3":"R4");
  return {masukan,norm,bersih,prediksi,kode,cocok,pakar,margin,fitur:fitur.slice(0,4)};
}
