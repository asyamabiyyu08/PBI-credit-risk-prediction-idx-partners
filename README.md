# Credit Risk Prediction — ID/X Partners Data Scientist Project-Based Internship

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asyamabiyyu08/PBI-credit-risk-prediction-idx-partners/blob/main/notebooks/credit_risk_prediction.ipynb)

Model *machine learning* untuk memprediksi **risiko kredit** (pinjaman *good* vs *bad*) pada data pinjaman
LendingClub 2007–2014, dikerjakan sebagai *Final Task* program **Project-Based Internship — ID/X Partners × Rakamin Academy**.

## Masalah bisnis
Perusahaan multifinance ingin menilai risiko kredit lebih akurat agar keputusan persetujuan pinjaman lebih baik dan
kerugian akibat gagal bayar berkurang. Tugasnya: membangun model klasifikasi yang memberi **skor risiko** pada tiap pemohon,
melalui tahapan *Data Understanding → EDA → Data Preparation → Data Modelling → Evaluation*.

## Status
| Komponen | Status |
|---|---|
| Pipeline lengkap (`.py` + `.ipynb`) | ✅ selesai, diuji end-to-end pada sampel 343 baris |
| Hasil pada dataset penuh (angka, grafik) | ⏳ dibuat setelah pipeline dijalankan pada `loan_data_2007_2014.csv` — lihat [cara menjalankan](#cara-menjalankan) |

> Folder `reports/` berisi hasil **hanya** setelah pipeline dijalankan pada data lengkap. Angka dari sampel uji sengaja tidak dimasukkan ke repo.

## Struktur repo
```
├── notebooks/credit_risk_prediction.ipynb   # notebook end-to-end (dihasilkan dari script)
├── src/credit_risk_pipeline.py              # script yang sama, bisa dijalankan dari terminal
├── src/build_notebook.py                    # membuat .ipynb dari script (logika identik)
├── data/sample/loan_sample_343rows.csv      # 343 baris pertama, HANYA untuk uji kode
├── reports/                                 # keluaran: RESULTS.md, CV_BULLETS.md, metrics.json, figures/
└── requirements.txt
```

## Cara menjalankan
**Google Colab (disarankan):** klik badge *Open In Colab* di atas → *Runtime → Run all*. Dataset diunduh otomatis dari server Rakamin,
jadi tidak perlu diunduh ke komputer. Di akhir, folder `reports/` terunduh sebagai zip. Simpan notebook dengan *File → Download .ipynb*
agar grafik dan angka ikut tersimpan.

**Lokal:**
```bash
pip install -r requirements.txt
# taruh loan_data_2007_2014.csv di folder data/
python src/credit_risk_pipeline.py
```
Perkiraan waktu pada data penuh: belasan hingga puluhan menit (terutama tuning Random Forest dan Gradient Boosting). Angka ini perkiraan, belum diukur.

## Metodologi

**Label.** Dari kolom `loan_status`:
| Kelas | Status |
|---|---|
| **BAD (1)** | Charged Off, Default, Late (31-120 days), Late (16-30 days), *Does not meet the credit policy. Status:Charged Off* |
| **GOOD (0)** | Fully Paid, *Does not meet the credit policy. Status:Fully Paid* |
| **GOOD (0)** — asumsi | Current, In Grace Period (diuji ulang dengan dibuang pada *sensitivity analysis*) |

**Mencegah data leakage.** 13 kolom yang baru terisi *setelah* pinjaman berjalan dibuang (`total_pymnt`, `recoveries`, `out_prncp`,
`last_pymnt_d`, dst.), begitu juga kolom ID/teks bebas dan kolom dengan missing > 50%.

**Data preparation** (semua di dalam `Pipeline`, di-*fit* hanya pada data latih):
imputasi median/modus · missing `mths_since_*` → flag biner · log1p untuk `annual_inc`/`revol_bal` · winsorizing outlier ·
one-hot encoding · standard scaling · split stratified 80/20.

**Model.** Logistic Regression (wajib, baseline yang mudah dijelaskan), Random Forest, dan Histogram Gradient Boosting.
Ketidakseimbangan kelas ditangani dengan `class_weight`; tuning dengan 3-fold stratified CV (metrik ROC-AUC).
Model terbaik dipilih dari **skor CV** pada data latih — bukan dari data uji.

**Evaluasi** pada data uji terpisah: ROC-AUC, Gini, KS, PR-AUC, precision/recall/F1 kelas BAD, confusion matrix, tabel lift per decile,
simulasi kebijakan "tolak X% pemohon berisiko tertinggi", pengecekan overfitting (AUC train vs CV vs test),
*permutation importance*, dan odds ratio Logistic Regression.

## Keputusan penting & keterbatasan (dibahas terbuka)
- **`grade` dan `int_rate` adalah keluaran penilaian risiko LendingClub sendiri.** Model dijalankan juga tanpa keduanya untuk melihat
  seberapa banyak kekuatan prediksi berasal dari profil peminjam sendiri.
- **"Current" dianggap GOOD** (konvensi umum) padahal hasil akhirnya belum diketahui; sensitivitasnya diuji.
- **Split acak, bukan berbasis waktu.** Untuk produksi, validasi *out-of-time* (latih pada pinjaman lama, uji pada yang lebih baru) lebih realistis.
- **Data dictionary resmi memuat beberapa label yang salah/bergeser** (mis. `Femp` = `dti`, `is_inc_v` = `verification_status`); koreksinya dicatat di notebook bagian 1.2.
- **Fitur geografis (`addr_state`)** dapat menjadi *proxy* bagi atribut sensitif; pada penggunaan nyata perlu ditinjau dari sisi kepatuhan dan *fairness*.
- Data historis AS 2007–2014; tidak otomatis berlaku untuk portofolio multifinance lain.

## Sumber data
- Dataset: `loan_data_2007_2014.csv` (data pinjaman LendingClub) yang disediakan program Rakamin × ID/X Partners.
- Data dictionary: `LCDataDictionary.xlsx` (sheet *LoanStats*).
- Dataset penuh **tidak** disertakan di repo (ukuran besar); `data/sample/` hanya berisi 343 baris untuk uji kode.
