# -*- coding: utf-8 -*-
"""
indobert_pipeline.py - Tugas 3 Advanced Artificial Intelligence (Kelompok 13)
Model jaringan saraf: IndoBERT (indolem/indobert-base-uncased) pada data hasil pra-pemrosesan Tugas 2.
  Lapis A: embedding IndoBERT (encoder dibekukan, mean pooling) + Regresi Logistik
  Lapis B: fine-tuning IndoBERT (lr 2e-5, warmup 10%, gradien dipotong 1,0, batch 16, 3 epoch;
           epoch terbaik dipilih memakai 10% data latih sebagai data validasi)
Pembagian data latih:uji IDENTIK dengan tugas3_pipeline.py (stratified 80:20, seed 42)
supaya hasilnya bisa dibandingkan langsung dengan model klasik.
Jalankan : python indobert_pipeline.py                   (kedua lapis, sekitar 30 menit di CPU)
           python indobert_pipeline.py --hanya-embedding  (Lapis A saja, sekitar 3 menit; hasil Lapis B yang sudah ada dipertahankan)
Keluaran : bukti/08_indobert.json, bukti/skor_indobert.npz, model/indobert_ft/
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from praolahan import BASE, SEED, bagi_data, muat_data

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BUKTI, MODEL = BASE / "bukti", BASE / "model"
BUKTI.mkdir(exist_ok=True)
MODEL.mkdir(exist_ok=True)
BERKAS_JSON, BERKAS_SKOR = BUKTI / "08_indobert.json", BUKTI / "skor_indobert.npz"
NAMA_MODEL = "indolem/indobert-base-uncased"
MAX_LEN = 64  # komentar hasil filter hanya 10-70 karakter
EPOCHS = 3
LR_INDO = 2e-5  # dengan warmup dan pemotongan gradien agar pelatihan stabil
HANYA_EMBEDDING = "--hanya-embedding" in sys.argv  # lewati fine-tuning, hasil Lapis B yang sudah ada dipertahankan

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(pesan):
    print(f"[{time.strftime('%H:%M:%S')}] {pesan}", flush=True)


def evaluasi(y_true, y_pred, y_prob, detik):
    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_1, r_1, f_1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "akurasi": round(float(accuracy_score(y_true, y_pred)), 4),
        "presisi_macro": round(float(p_m), 4), "recall_macro": round(float(r_m), 4), "f1_macro": round(float(f_m), 4),
        "presisi_judol": round(float(p_1[0]), 4), "recall_judol": round(float(r_1[0]), 4), "f1_judol": round(float(f_1[0]), 4),
        "auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "parameter_terbaik": {}, "penanganan_kelas": "tidak ada", "waktu_latih_detik": round(detik, 1),
    }


# ================= DATA: sama persis dengan tugas3_pipeline.py =================
log("Menyiapkan data (pra-pemrosesan Tugas 2, split stratified 80:20)...")
df, _ = muat_data()
X_tr_teks, X_te_teks, y_tr, y_te = bagi_data(df)
y_tr, y_te = y_tr.values, y_te.values
log(f"Latih {len(y_tr)} | Uji {len(y_te)} | device={DEVICE}")
TOKENIZER = AutoTokenizer.from_pretrained(NAMA_MODEL)


class TeksDataset(Dataset):
    def __init__(self, teks, label):
        self.teks, self.label = list(teks), list(label)

    def __len__(self):
        return len(self.teks)

    def __getitem__(self, i):
        return self.teks[i], int(self.label[i])


def kolasi(batch):
    enc = TOKENIZER([b[0] for b in batch], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return {**enc, "labels": torch.tensor([b[1] for b in batch])}


def loader(teks, label, shuffle=False, batch=16):
    return DataLoader(TeksDataset(teks, label), batch_size=batch, shuffle=shuffle, collate_fn=kolasi)


def tokenisasi(teks, batch=64):
    """Tokenisasi tanpa label, untuk inference."""
    for i in range(0, len(teks), batch):
        enc = TOKENIZER(list(teks[i:i + batch]), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        yield {k: v.to(DEVICE) for k, v in enc.items()}, len(enc["input_ids"])


def lapis_b(X_latih, y_latih, X_uji):
    """Fine-tuning seluruh parameter IndoBERT. Epoch terbaik dipilih memakai 10% data latih sebagai data validasi,
    sehingga data uji tidak disentuh selama pelatihan."""
    X_sub, X_val, y_sub, y_val = train_test_split(X_latih, y_latih, test_size=0.1, stratify=y_latih, random_state=SEED)
    log(f"LAPIS B: fine-tuning IndoBERT (lr {LR_INDO}, warmup 10%, gradien dipotong 1,0, batch 16, epoch {EPOCHS}) | "
        f"latih {len(X_sub)} | validasi {len(X_val)}")
    model = AutoModelForSequenceClassification.from_pretrained(NAMA_MODEL, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_INDO, weight_decay=0.01)
    dl_tr = loader(X_sub, y_sub, shuffle=True)
    langkah_total = len(dl_tr) * EPOCHS
    penjadwal = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * langkah_total), num_training_steps=langkah_total)

    def probabilitas(teks):
        """Peluang kelas promosi untuk sekumpulan teks (mode evaluasi)."""
        model.eval()
        keluar = []
        with torch.no_grad():
            for enc, _ in tokenisasi(teks):
                keluar.append(torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(keluar)

    t0 = time.time()
    langkah = 0
    terbaik = {"f1": -1.0, "epoch": 0}
    for epoch in range(EPOCHS):
        model.train()
        jumlah_loss = 0.0
        for batch in dl_tr:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # mencegah gradien meledak
            opt.step()
            penjadwal.step()
            langkah += 1
            jumlah_loss += out.loss.item()
            if langkah % 50 == 0:
                log(f"  epoch {epoch + 1}/{EPOCHS} langkah {langkah}/{langkah_total} loss rata-rata {jumlah_loss / 50:.4f} "
                    f"(lewat {(time.time() - t0) / 60:.1f} menit)")
                jumlah_loss = 0.0
        f1_val = float(f1_score(y_val, (probabilitas(X_val.values) >= 0.5).astype(int), average="macro"))
        log(f"  epoch {epoch + 1}: F1-macro validasi {f1_val:.4f}")
        if f1_val > terbaik["f1"]:
            terbaik = {"f1": f1_val, "epoch": epoch + 1}
            model.save_pretrained(MODEL / "indobert_ft")  # simpan ke disk, bukan disalin di memori (RAM terbatas)
    detik_latih = time.time() - t0
    if terbaik["epoch"] < EPOCHS:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL / "indobert_ft").to(DEVICE)
    model.eval()
    prob = probabilitas(X_uji.values)
    pred = (prob >= 0.5).astype(int)
    hasil = {"finetune": evaluasi(y_te, pred, prob, detik_latih),
             "epoch_finetune": EPOCHS, "epoch_terbaik": terbaik["epoch"],
             "f1_validasi_epoch_terbaik": round(terbaik["f1"], 4)}
    hasil["finetune"]["parameter_terbaik"] = {"lr": LR_INDO, "batch": 16, "epoch": EPOCHS, "max_len": MAX_LEN,
                                              "warmup": "10%", "potong_gradien": 1.0}
    TOKENIZER.save_pretrained(MODEL / "indobert_ft")
    log(f"LAPIS B akurasi={hasil['finetune']['akurasi']} F1-macro={hasil['finetune']['f1_macro']} AUC={hasil['finetune']['auc']} "
        f"(epoch terbaik {terbaik['epoch']}, {detik_latih / 60:.1f} menit)")
    return hasil, prob, pred


hasil = {"model": NAMA_MODEL, "device": DEVICE, "latih": len(y_tr), "uji": len(y_te)}
lama = {}
if HANYA_EMBEDDING and BERKAS_JSON.exists():
    hasil.update(json.loads(BERKAS_JSON.read_text(encoding="utf-8")))  # hasil fine-tuning yang sudah ada dipertahankan
    lama = dict(np.load(BERKAS_SKOR)) if BERKAS_SKOR.exists() else {}

# ================= LAPIS A: embedding beku + Regresi Logistik =================
log("LAPIS A: ekstraksi embedding IndoBERT (mean pooling, encoder dibekukan)...")
t0 = time.time()
encoder = AutoModel.from_pretrained(NAMA_MODEL).to(DEVICE).eval()


@torch.no_grad()
def embedding(teks):
    keluaran = []
    for enc, _ in tokenisasi(teks):
        out = encoder(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        keluaran.append(((out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).cpu().numpy())
    return np.vstack(keluaran)


E_tr, E_te = embedding(X_tr_teks.values), embedding(X_te_teks.values)
detik_embedding = time.time() - t0
log(f"Embedding selesai {E_tr.shape} / {E_te.shape} dalam {detik_embedding:.0f} detik")
del encoder

t0 = time.time()
clf = LogisticRegression(C=2, class_weight="balanced", max_iter=3000, random_state=SEED)
clf.fit(E_tr, y_tr)
hasil["embedding_lr"] = evaluasi(y_te, clf.predict(E_te), clf.predict_proba(E_te)[:, 1], time.time() - t0)
hasil["embedding_lr"]["parameter_terbaik"] = {"encoder": "dibekukan", "klasifier": "regresi logistik C = 2"}
hasil["embedding_lr"]["penanganan_kelas"] = "class_weight balanced"
hasil["embedding_lr"]["waktu_embedding_detik"] = round(detik_embedding, 1)
joblib.dump(clf, MODEL / "indobert_embedding_lr.joblib")
log(f"LAPIS A akurasi={hasil['embedding_lr']['akurasi']} F1-macro={hasil['embedding_lr']['f1_macro']} AUC={hasil['embedding_lr']['auc']}")

# ================= LAPIS B: fine-tuning IndoBERT =================
prob, pred = None, None
if not HANYA_EMBEDDING:
    hasil_lapis_b, prob, pred = lapis_b(X_tr_teks, y_tr, X_te_teks)
    hasil.update(hasil_lapis_b)

# ================= SIMPAN =================
BERKAS_JSON.write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")
skor = {**lama, "y_uji": y_te, "embedding_lr_skor": clf.predict_proba(E_te)[:, 1], "embedding_lr_pred": clf.predict(E_te)}
if prob is not None:
    skor.update(finetune_skor=prob, finetune_pred=pred)
np.savez_compressed(BERKAS_SKOR, **skor)
log(f"Selesai. Hasil tersimpan di {BERKAS_JSON.name}")
