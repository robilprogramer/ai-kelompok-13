# -*- coding: utf-8 -*-
"""
praolahan.py - Tahap 0 Tugas 3: menyiapkan data hasil pra-pemrosesan Tugas 2.

Pembersihan teks mengikuti laporan Tugas 2 Kelompok 13 (fungsi clean_text, 6 langkah),
lalu dilanjutkan filter panjang 10-70 karakter, penghapusan konflik label, dan
penghapusan duplikat. Hasil akhirnya 8.270 komentar unik
(5.720 normal, 2.550 promosi judi online), sama dengan laporan Tugas 2.
"""
import re
from pathlib import Path

import emoji
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
MENTAH = BASE / "dataset" / "judionline_v3_mentah.csv"
SEED = 42

RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_MENTION = re.compile(r"@\w+")
RE_TAGAR = re.compile(r"#\w+")
RE_EMOJI_YT = re.compile(r":[a-z0-9+\-_]+:")
RE_BENDERA = re.compile("[" + "".join(chr(c) for c in range(0x1F1E6, 0x1F200)) + "]")


def _siapkan_nltk():
    """Gunakan data lokal agar demo berikutnya bisa berjalan tanpa internet."""
    lokal = BASE / ".nltk_data"
    nltk.data.path.insert(0, str(lokal))
    cek = {"punkt_tab": "tokenizers/punkt_tab/english/", "stopwords": "corpora/stopwords/indonesian"}
    for nama, jalur in cek.items():
        try:
            nltk.data.find(jalur)
        except LookupError:
            nltk.download(nama, download_dir=str(lokal), quiet=True, raise_on_error=True)


_siapkan_nltk()
STOPWORD = set(stopwords.words("indonesian"))


def bersihkan_teks(teks):
    """Enam langkah pembersihan teks, sama dengan laporan Tugas 2."""
    # 1. hapus emoji: Unicode standar, huruf penyusun emoji bendera, emoji khusus YouTube (:name:)
    t = emoji.replace_emoji(str(teks), "")
    t = RE_BENDERA.sub("", t)
    t = RE_EMOJI_YT.sub(" ", t)
    # 2. huruf kecil
    t = t.lower()
    # 3. hapus URL, mention, tagar
    t = RE_URL.sub(" ", t)
    t = RE_MENTION.sub(" ", t)
    t = RE_TAGAR.sub(" ", t)
    # 4. baris baru menjadi spasi
    t = t.replace("\r", " ").replace("\n", " ")
    # 5. tokenisasi + 6. hapus stopword
    token = [k for k in word_tokenize(t) if k.strip() and k not in STOPWORD]
    return " ".join(token)


def proses(df_mentah):
    """Jalankan seluruh tahap pra-pemrosesan dan catat jumlah baris tiap tahap."""
    df = df_mentah[["komentar", "label"]].copy()
    df["label"] = df["label"].astype(int)
    df["bersih"] = df["komentar"].map(bersihkan_teks)
    df["panjang"] = df["bersih"].str.len()
    log = {"data_mentah": int(len(df)),
           "normal_mentah": int((df.label == 0).sum()),
           "promosi_mentah": int((df.label == 1).sum())}

    # filter panjang teks 10-70 karakter
    pendek, panjang = df[df.panjang < 10], df[df.panjang > 70]
    log["hapus_kurang_10"] = {"normal": int((pendek.label == 0).sum()), "promosi": int((pendek.label == 1).sum())}
    log["hapus_lebih_70"] = {"normal": int((panjang.label == 0).sum()), "promosi": int((panjang.label == 1).sum())}
    df = df[(df.panjang >= 10) & (df.panjang <= 70)].copy()
    log["setelah_filter_panjang"] = int(len(df))

    # konflik label: teks bersih sama tetapi label berbeda
    jumlah_label = df.groupby("bersih")["label"].nunique()
    konflik = set(jumlah_label[jumlah_label > 1].index)
    log["konflik_teks_unik"] = len(konflik)
    log["konflik_baris"] = int(df["bersih"].isin(konflik).sum())
    df = df[~df["bersih"].isin(konflik)].copy()
    log["setelah_hapus_konflik"] = int(len(df))

    # duplikat: teks bersih sama hanya disimpan satu kali
    dup = df[df.duplicated("bersih", keep="first")]
    log["duplikat_promosi"] = int((dup.label == 1).sum())
    log["duplikat_normal"] = int((dup.label == 0).sum())
    df = df.drop_duplicates("bersih").reset_index(drop=True)
    log["data_akhir"] = int(len(df))
    log["normal_akhir"] = int((df.label == 0).sum())
    log["promosi_akhir"] = int((df.label == 1).sum())
    return df, log


def muat_data():
    """Baca dataset mentah lalu jalankan pra-pemrosesan."""
    return proses(pd.read_csv(MENTAH))


def bagi_data(df, uji=0.2, seed=SEED):
    """Pembagian data latih:uji = 80:20 secara stratified."""
    return train_test_split(df["bersih"], df["label"], test_size=uji, stratify=df["label"], random_state=seed)
