# %% [markdown]
# # Credit Risk Prediction — ID/X Partners (Project-Based Internship)
#
# **Tujuan bisnis:** perusahaan multifinance ingin menilai risiko kredit lebih akurat sehingga keputusan
# persetujuan pinjaman lebih baik dan potensi kerugian (gagal bayar) berkurang.
#
# **Tugas:** membangun model *supervised classification* yang memprediksi apakah sebuah pinjaman
# akan **GOOD** (lancar) atau **BAD** (gagal bayar / menunggak berat), berdasarkan data pinjaman
# LendingClub 2007–2014.
#
# **Alur:** Data Understanding → EDA → Data Preparation → Data Modelling → Evaluation.
#
# **Cara menjalankan**
# - **Google Colab:** buka notebook dari GitHub, lalu *Runtime → Run all*. Data diunduh otomatis dari server Rakamin.
# - **Lokal:** `pip install -r requirements.txt`, letakkan `loan_data_2007_2014.csv` di folder `data/`, lalu
#   `python src/credit_risk_pipeline.py` dari root repo.
#
# Semua angka di notebook ini dihitung ulang setiap kali dijalankan — tidak ada angka yang ditulis manual.

# %%
# ---------------------------------------------------------------
# 0. SETUP & KONFIGURASI
# ---------------------------------------------------------------
import os, sys, json, time, warnings, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

IN_NB = "ipykernel" in sys.modules
if not IN_NB:
    matplotlib.use("Agg")          # mode script: simpan gambar tanpa membuka jendela
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     RandomizedSearchCV, cross_val_predict)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve, roc_curve,
                             precision_score, recall_score, f1_score, accuracy_score, confusion_matrix)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook", rc={"axes.grid.axis": "y"})
GOOD_C, BAD_C, ACCENT = "#2a9d8f", "#e76f51", "#264653"
RANDOM_STATE = 42

DATA_URL = ("https://rakamin-lms.s3.ap-southeast-1.amazonaws.com/vix-assets/"
            "idx-partners/loan_data_2007_2014.csv")
DATA_CANDIDATES = [os.environ.get("LOAN_CSV"), "loan_data_2007_2014.csv",
                   "data/loan_data_2007_2014.csv", "../data/loan_data_2007_2014.csv"]

REPORT_DIR = Path(os.environ.get("REPORT_DIR", "reports"))
FIG_DIR = REPORT_DIR / "figures"
MODEL_DIR = Path("models")
for _d in (REPORT_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Kebijakan label untuk status "Current" dan "In Grace Period" (hasil akhirnya belum diketahui).
#   "good"    -> dianggap GOOD (konvensi umum; dipakai sebagai analisis utama)
#   "exclude" -> dibuang dari data (dipakai sebagai analisis sensitivitas)
AMBIGUOUS_POLICY = "good"


def show(obj):
    """Tampilkan tabel: rapi di notebook, teks biasa di mode script."""
    if IN_NB:
        from IPython.display import display
        display(obj)
    else:
        print(obj.to_string() if hasattr(obj, "to_string") else obj)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    if IN_NB:
        plt.show()
    plt.close()


def locate_data():
    for c in DATA_CANDIDATES:
        if c and Path(c).exists():
            return Path(c)
    dest = Path("data") / "loan_data_2007_2014.csv"
    dest.parent.mkdir(exist_ok=True)
    print(f"Dataset tidak ditemukan secara lokal, mengunduh dari:\n  {DATA_URL}")
    try:
        urllib.request.urlretrieve(DATA_URL, dest)
    except Exception as e:                                   # noqa: BLE001
        raise FileNotFoundError(
            "Gagal mengunduh dataset. Unduh manual loan_data_2007_2014.csv lalu simpan di "
            "data/loan_data_2007_2014.csv (atau set variabel lingkungan LOAN_CSV)."
        ) from e
    return dest


# %% [markdown]
# ---
# ## 1. Data Understanding
#
# ### 1.1 Memuat data

# %%
DATA_PATH = locate_data()
raw = pd.read_csv(DATA_PATH, low_memory=False)
if str(raw.columns[0]).startswith("Unnamed"):
    raw = raw.drop(columns=raw.columns[0])          # kolom indeks bawaan file

N_ROWS, N_COLS = raw.shape
SMALL_RUN = N_ROWS < 5000          # mode uji cepat (mis. sampel kecil) — hasil TIDAK untuk dikutip
print(f"File   : {DATA_PATH}")
print(f"Ukuran : {N_ROWS:,} baris x {N_COLS} kolom  |  memori ≈ {raw.memory_usage(deep=True).sum()/1e6:,.0f} MB")
if SMALL_RUN:
    print("\n⚠️  Data < 5.000 baris: pipeline berjalan dalam MODE UJI. Jangan kutip angka hasilnya.")
show(raw.drop(columns=["desc", "url"], errors="ignore").head(3).T.head(25))

# %% [markdown]
# ### 1.2 Memahami setiap kolom
#
# Data dictionary resmi (`LCDataDictionary.xlsx`) adalah panduan utama, tetapi beberapa barisnya
# **bergeser/salah label** sehingga saya cocokkan manual dengan isi data:
#
# | Nama di dictionary | Seharusnya | Catatan |
# |---|---|---|
# | `_rec` | `funded_amnt_inv` | jumlah yang didanai investor |
# | `Femp` | `dti` | rasio cicilan utang bulanan / pendapatan bulanan |
# | `int_rate` (deskripsi) | `int_rate` = suku bunga | deskripsinya tertukar dengan `verification_status` |
# | `is_inc_v` | `verification_status` | status verifikasi pendapatan |
# | `id` (baris ke-2) | `last_credit_pull_d` | bulan terakhir LC menarik data kredit |
# | `loan_amnt` (deskripsi) | `loan_amnt` = jumlah pinjaman | deskripsinya tertukar dengan `last_pymnt_d` |
# | (nama kosong) | `pymnt_plan` | apakah ada rencana pembayaran |
# | `recoveries` (deskripsi) | `recoveries` = pemulihan pasca charge-off | deskripsinya tertukar dengan `pymnt_plan` |
# | `open_il_12m` / `open_il_6m` | cicilan dibuka 12 bln / 6 bln | deskripsi keduanya bergeser |
#
# Kolom-kolom dibagi ke dalam kelompok berikut:
# - **Informasi pinjaman (saat pengajuan):** `loan_amnt`, `term`, `int_rate`, `installment`, `grade`, `sub_grade`, `purpose`, `issue_d`
# - **Profil peminjam:** `emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `addr_state`, `dti`
# - **Riwayat kredit:** `delinq_2yrs`, `earliest_cr_line`, `inq_last_6mths`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, `mths_since_last_*`
# - **Performa setelah pinjaman cair (⚠️ berisiko *leakage*):** `out_prncp*`, `total_pymnt*`, `total_rec_*`, `recoveries`, `collection_recovery_fee`, `last_pymnt_*`, `next_pymnt_d`, `last_credit_pull_d`
# - **Label:** `loan_status`
# - **Identitas/teks bebas:** `id`, `member_id`, `url`, `desc`, `title`, `emp_title`, `zip_code`

# %%
profile = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "missing_%": (raw.isna().mean() * 100).round(1),
    "n_unique": raw.nunique(),
    "contoh_nilai": raw.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else None),
})
print(f"Kolom numerik: {raw.select_dtypes('number').shape[1]}  |  non-numerik: {N_COLS - raw.select_dtypes('number').shape[1]}")
print(f"Kolom kosong 100%: {(profile['missing_%'] == 100).sum()}  |  kolom missing > 50%: {(profile['missing_%'] > 50).sum()}")
print(f"Baris duplikat (berdasarkan id): {raw.duplicated(subset='id').sum():,}")
show(profile)

# %%
# Statistik deskriptif — numerik & kategorikal
num_desc = raw.select_dtypes("number").describe().T
show(num_desc[["count", "mean", "std", "min", "50%", "max"]].round(2))
for c in ["term", "grade", "emp_length", "home_ownership", "verification_status", "purpose", "initial_list_status", "application_type"]:
    print(f"\n{c}:")
    print(raw[c].value_counts(dropna=False).head(8).to_string())

# %% [markdown]
# ### 1.3 Mendefinisikan target (GOOD vs BAD)
#
# Kolom performa kredit adalah **`loan_status`**. Isinya sudah menggambarkan kondisi pembayaran, sehingga label
# dapat ditetapkan langsung:
#
# | Kelompok | Status | Alasan |
# |---|---|---|
# | **BAD (1)** | Charged Off, Default, Late (31-120 days), Late (16-30 days), *Does not meet the credit policy. Status:Charged Off* | sudah dihapuskan, gagal bayar, atau menunggak > 15 hari |
# | **GOOD (0)** | Fully Paid, *Does not meet the credit policy. Status:Fully Paid* | lunas |
# | **GOOD (0)** — asumsi | Current, In Grace Period | belum ada keterlambatan berarti (grace period = telat ≤ 15 hari). Hasil akhirnya belum diketahui, jadi diuji ulang di bagian *sensitivity analysis* |
#
# Keputusan memasukkan *Current* ke GOOD bersifat asumsi. Di bagian akhir saya menjalankan ulang model
# dengan *Current* dibuang untuk melihat seberapa sensitif hasilnya.

# %%
BAD_STATUS = ["Charged Off", "Default", "Late (31-120 days)", "Late (16-30 days)",
              "Does not meet the credit policy. Status:Charged Off"]
GOOD_STATUS = ["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"]
AMBIGUOUS_STATUS = ["Current", "In Grace Period"]


def make_target(status, ambiguous="good"):
    """1 = BAD, 0 = GOOD, NaN = dikeluarkan dari data."""
    y = pd.Series(np.nan, index=status.index, dtype=float)
    y.loc[status.isin(BAD_STATUS)] = 1.0
    y.loc[status.isin(GOOD_STATUS)] = 0.0
    if ambiguous == "good":
        y.loc[status.isin(AMBIGUOUS_STATUS)] = 0.0
    return y


unmapped = sorted(set(raw["loan_status"].dropna().unique()) - set(BAD_STATUS + GOOD_STATUS + AMBIGUOUS_STATUS))
print("Status yang belum terpetakan:", unmapped if unmapped else "tidak ada")

status_counts = raw["loan_status"].value_counts()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
colors = [BAD_C if s in BAD_STATUS else (GOOD_C if s in GOOD_STATUS else "#8d99ae") for s in status_counts.index]
ax[0].barh(status_counts.index[::-1], status_counts.values[::-1], color=colors[::-1])
ax[0].set_title("Distribusi loan_status (merah=BAD, hijau=GOOD, abu=ambigu)")
ax[0].set_xlabel("Jumlah pinjaman")

y_all = make_target(raw["loan_status"], AMBIGUOUS_POLICY)
tgt = y_all.value_counts().sort_index()
ax[1].bar(["GOOD (0)", "BAD (1)"], tgt.values, color=[GOOD_C, BAD_C])
for i, v in enumerate(tgt.values):
    ax[1].text(i, v, f"{v:,}\n({v / tgt.sum():.1%})", ha="center", va="bottom")
ax[1].set_title("Distribusi target setelah pelabelan")
ax[1].set_ylim(0, tgt.max() * 1.18)
save_fig("01_target_distribution")
print(f"Rasio kelas GOOD : BAD = {tgt.get(0.0, 0) / max(tgt.get(1.0, 1), 1):.1f} : 1  → data tidak seimbang, ditangani dengan class_weight")

# %% [markdown]
# ---
# ## 2. Exploratory Data Analysis (EDA)
#
# Sebelum EDA, kolom mentah dirapikan ke bentuk yang bisa dianalisis (misalnya `" 36 months"` → `36`,
# `"10+ years"` → `10`, tanggal → tahun). Perubahan ini murni parsing, bukan seleksi fitur.

# %%
EMP_MAP = {"< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4, "5 years": 5,
           "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9, "10+ years": 10}


def engineer(df):
    d = df.copy()
    d["term_months"] = d["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    d["emp_length_yrs"] = d["emp_length"].map(EMP_MAP)                     # "n/a" -> NaN
    d["issue_dt"] = pd.to_datetime(d["issue_d"], format="%b-%y")
    d["issue_year"] = d["issue_dt"].dt.year
    ec = pd.to_datetime(d["earliest_cr_line"], format="%b-%y", errors="coerce")
    hist = (d["issue_dt"] - ec).dt.days / 365.25
    d["credit_hist_years"] = hist.where(hist >= 0, hist + 100)             # koreksi 'Oct-67' yg terbaca 2067
    # Missing pada kolom 'mths_since_*' berarti "tidak pernah" → jadikan flag biner
    d["had_delinq"] = d["mths_since_last_delinq"].notna().astype(int)
    d["had_pub_record"] = d["mths_since_last_record"].notna().astype(int)
    d["had_major_derog"] = d["mths_since_last_major_derog"].notna().astype(int)
    inc = d["annual_inc"].where(d["annual_inc"] > 0)
    d["loan_to_income"] = d["loan_amnt"] / inc
    d["payment_to_income"] = d["installment"] * 12 / inc
    d["log_annual_inc"] = np.log1p(d["annual_inc"])
    d["log_revol_bal"] = np.log1p(d["revol_bal"])
    return d


dfc = engineer(raw)
dfc["bad"] = make_target(dfc["loan_status"], AMBIGUOUS_POLICY)
dfc = dfc[dfc["bad"].notna()].copy()
dfc["bad"] = dfc["bad"].astype(int)
BASE_RATE = dfc["bad"].mean()
print(f"Data setelah pelabelan: {len(dfc):,} baris | bad rate = {BASE_RATE:.2%} | "
      f"periode pinjaman {dfc['issue_year'].min()}–{dfc['issue_year'].max()}")

# %% [markdown]
# ### 2.1 Kualitas data: missing value

# %%
miss = (raw.isna().mean() * 100).sort_values(ascending=False)
miss_plot = miss[miss > 0].head(35)
fig, ax = plt.subplots(figsize=(9, max(4, 0.26 * len(miss_plot))))
ax.barh(miss_plot.index[::-1], miss_plot.values[::-1], color=[BAD_C if v > 50 else ACCENT for v in miss_plot.values[::-1]])
ax.axvline(50, color="grey", ls="--", lw=1)
ax.set_xlabel("% missing")
ax.set_title("Missing value per kolom (merah = > 50%, akan dibuang / diubah jadi flag)")
save_fig("02_missing_values")
print(f"{(miss > 50).sum()} dari {len(miss)} kolom punya missing > 50%.")

# %% [markdown]
# ### 2.2 Analisis univariat — distribusi variabel numerik

# %%
uni_cols = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "revol_util", "revol_bal", "open_acc", "credit_hist_years"]
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, c in zip(axes.ravel(), uni_cols):
    s = dfc[c].dropna()
    sns.histplot(s.clip(upper=s.quantile(0.995)), bins=40, color=ACCENT, ax=ax)
    ax.set_title(f"{c}  (skew={s.skew():.1f})")
    ax.set_xlabel("")
fig.suptitle("Distribusi variabel numerik (dipotong di persentil 99,5 agar terbaca)", y=1.01)
save_fig("03_numeric_distributions")

# %% [markdown]
# ### 2.3 Analisis bivariat — hubungan fitur dengan risiko gagal bayar
#
# Ukuran yang dipakai adalah **bad rate** = persentase pinjaman BAD pada tiap kelompok. Garis putus-putus = bad rate keseluruhan.

# %%
def bad_rate_plot(ax, col, order=None, min_n=30, title=None, rotate=0):
    g = dfc.groupby(col)["bad"].agg(["mean", "count"])
    g = g[g["count"] >= min_n]
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    labels = [str(int(i)) if isinstance(i, (float, np.floating)) and float(i).is_integer() else str(i) for i in g.index]
    ax.bar(labels, g["mean"] * 100, color=ACCENT)
    ax.axhline(BASE_RATE * 100, color=BAD_C, ls="--", lw=1.2)
    ax.set_title(title or col)
    ax.set_ylabel("bad rate (%)")
    ax.tick_params(axis="x", rotation=rotate)
    return g


fig, axes = plt.subplots(2, 3, figsize=(16, 9))
g_grade = bad_rate_plot(axes[0, 0], "grade", order=list("ABCDEFG"), title="Bad rate per grade (LC)")
bad_rate_plot(axes[0, 1], "term_months", title="Bad rate per tenor (bulan)")
bad_rate_plot(axes[0, 2], "home_ownership", title="Bad rate per status rumah", rotate=20)
bad_rate_plot(axes[1, 0], "verification_status", title="Bad rate per verifikasi pendapatan", rotate=15)
bad_rate_plot(axes[1, 1], "purpose", title="Bad rate per tujuan pinjaman", rotate=60)
bad_rate_plot(axes[1, 2], "emp_length_yrs", title="Bad rate per lama kerja (tahun)")
save_fig("04_bad_rate_categorical")

g_term = dfc.groupby("term_months")["bad"].mean()
print(f"Grade A bad rate = {g_grade['mean'].iloc[0]:.1%}  →  grade {g_grade.index[-1]} = {g_grade['mean'].iloc[-1]:.1%}")
if len(g_term) > 1:
    print("Bad rate per tenor: " + ", ".join(f"{int(k)} bln = {v:.1%}" for k, v in g_term.items()))

# %%
cmp_cols = ["int_rate", "dti", "log_annual_inc", "revol_util", "loan_amnt", "credit_hist_years"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
dfc["kelas"] = np.where(dfc["bad"] == 1, "BAD", "GOOD")
for ax, c in zip(axes.ravel(), cmp_cols):
    sns.boxplot(data=dfc, x="kelas", y=c, hue="kelas", order=["GOOD", "BAD"], hue_order=["GOOD", "BAD"],
                palette={"GOOD": GOOD_C, "BAD": BAD_C}, showfliers=False, legend=False, ax=ax)
    ax.set_xlabel("")
    ax.set_title(c)
fig.suptitle("Perbandingan fitur numerik antara peminjam GOOD vs BAD", y=1.01)
save_fig("05_numeric_by_target")

fig, ax = plt.subplots(figsize=(9, 4))
yr = dfc.groupby("issue_year")["bad"].agg(["mean", "count"])
ax.bar(yr.index.astype(str), yr["mean"] * 100, color=ACCENT)
for i, (m, n) in enumerate(zip(yr["mean"], yr["count"])):
    ax.text(i, m * 100, f"n={n:,}", ha="center", va="bottom", fontsize=8)
ax.set_title("Bad rate per tahun pinjaman cair (pinjaman baru belum sempat 'matang')")
ax.set_ylabel("bad rate (%)")
save_fig("06_bad_rate_by_issue_year")

# %% [markdown]
# ### 2.4 Korelasi antar fitur

# %%
corr_cols = ["loan_amnt", "term_months", "int_rate", "installment", "emp_length_yrs", "log_annual_inc", "dti",
             "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "log_revol_bal", "revol_util", "total_acc",
             "credit_hist_years", "loan_to_income", "payment_to_income"]
corr = dfc[corr_cols + ["bad"]].corr()
fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 7}, cbar_kws={"shrink": 0.7}, ax=ax)
ax.set_title("Matriks korelasi (Pearson) — fitur numerik & target")
save_fig("07_correlation_heatmap")

tc = corr["bad"].drop("bad").sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(tc.index, tc.values, color=[BAD_C if v > 0 else GOOD_C for v in tc.values])
ax.set_title("Korelasi tiap fitur dengan target BAD (merah = menaikkan risiko)")
save_fig("08_corr_with_target")

hi_pairs = (corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool)).stack()
            .loc[lambda s: s.abs() > 0.7].sort_values(key=abs, ascending=False))
print("Pasangan fitur berkorelasi tinggi (|r| > 0,7) — risiko multikolinearitas pada Logistic Regression:")
print(hi_pairs.round(2).to_string() if len(hi_pairs) else "tidak ada")

# %% [markdown]
# **Ringkasan temuan EDA** — dihitung otomatis dari data (bukan ditulis manual) sehingga selalu sesuai dengan dataset yang dipakai.

# %%
g_ = dfc.groupby("grade")["bad"].mean().sort_index()
t_ = dfc.groupby("term_months")["bad"].mean()
c_ = corr["bad"].drop("bad").sort_values()
print(f"1. Kelas tidak seimbang: BAD = {BASE_RATE:.1%} → accuracy menyesatkan; gunakan ROC-AUC, PR-AUC, KS, recall/precision.")
print(f"2. Bad rate per grade LC: " + ", ".join(f"{k}={v:.0%}" for k, v in g_.items()))
print("3. Bad rate per tenor: " + ", ".join(f"{int(k)} bln={v:.1%}" for k, v in t_.items()))
print(f"4. Korelasi terkuat dengan BAD — naik: " + ", ".join(f"{k} ({v:+.2f})" for k, v in c_.tail(3)[::-1].items())
      + " | turun: " + ", ".join(f"{k} ({v:+.2f})" for k, v in c_.head(3).items()))
print(f"5. {(miss > 50).sum()} dari {len(miss)} kolom punya missing > 50% → dibuang atau diubah jadi flag.")
print(f"6. Skewness annual_inc = {dfc['annual_inc'].skew():.1f}, revol_bal = {dfc['revol_bal'].skew():.1f} → outlier berat; ditangani log + winsorizing.")
print(f"7. {len(hi_pairs)} pasangan fitur dengan |r| > 0,7 (lihat daftar di atas) → perhatikan multikolinearitas pada Logistic Regression.")

# %% [markdown]
# ---
# ## 3. Data Preparation
#
# ### 3.1 Membuang kolom: leakage, identitas, dan terlalu banyak missing
#
# **Data leakage** adalah musuh utama di kasus ini. Kolom seperti `total_pymnt`, `recoveries`, `out_prncp`, atau
# `last_pymnt_d` baru terisi **setelah** pinjaman berjalan — pada saat keputusan persetujuan dibuat, nilainya belum ada.
# Memasukkannya akan membuat AUC tampak hampir sempurna, tetapi model tak berguna di dunia nyata.

# %%
LEAKAGE_COLS = ["out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
                "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt",
                "next_pymnt_d", "last_credit_pull_d"]
ID_TEXT_COLS = ["id", "member_id", "url", "desc", "title", "emp_title", "zip_code", "policy_code", "pymnt_plan",
                "application_type", "funded_amnt", "funded_amnt_inv", "sub_grade"]
# sub_grade: turunan grade (35 level, redundan). funded_*: mendekati loan_amnt dan baru pasti setelah pendanaan.

CAND_NUM = ["loan_amnt", "term_months", "int_rate", "installment", "emp_length_yrs", "log_annual_inc", "dti",
            "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec", "log_revol_bal", "revol_util", "total_acc",
            "credit_hist_years", "collections_12_mths_ex_med", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
            "total_rev_hi_lim", "loan_to_income", "payment_to_income", "had_delinq", "had_pub_record", "had_major_derog"]
CAND_CAT = ["grade", "home_ownership", "verification_status", "purpose", "addr_state", "initial_list_status"]

MISSING_THRESHOLD = 0.50
miss_rate = dfc[CAND_NUM + CAND_CAT].isna().mean()
dropped_missing = miss_rate[miss_rate > MISSING_THRESHOLD].index.tolist()
NUM_FEATS = [c for c in CAND_NUM if c not in dropped_missing]
CAT_FEATS = [c for c in CAND_CAT if c not in dropped_missing]

print(f"Dibuang karena leakage ({len(LEAKAGE_COLS)}): {LEAKAGE_COLS}")
print(f"\nDibuang karena ID / teks bebas / redundan ({len(ID_TEXT_COLS)}): {ID_TEXT_COLS}")
print(f"\nDibuang karena missing > {MISSING_THRESHOLD:.0%}: {dropped_missing if dropped_missing else 'tidak ada'}")
print(f"\nFitur akhir: {len(NUM_FEATS)} numerik + {len(CAT_FEATS)} kategorikal")

# %% [markdown]
# ### 3.2 Menangani missing value, outlier, encoding, dan scaling
#
# Semua langkah ini dibungkus dalam `Pipeline` scikit-learn dan **di-*fit* hanya pada data latih** (termasuk di dalam tiap
# fold cross-validation), sehingga tidak ada informasi dari data uji yang bocor.
#
# | Masalah | Teknik | Alasan |
# |---|---|---|
# | Missing numerik | imputasi **median** | robust terhadap outlier |
# | Missing kategorikal | imputasi **modus** | |
# | Missing pada `mths_since_last_*` | diubah jadi **flag biner** (`had_delinq`, dst.) | missing berarti "tidak pernah", itu sendiri informatif |
# | Skewness `annual_inc`, `revol_bal` | transformasi **log1p** | meredam ekor panjang |
# | Outlier | **winsorizing** pada persentil 1–99 (kontinu) atau 0–99,5 (hitungan) | dipotong, bukan dihapus, supaya tidak ada pinjaman hilang |
# | Kategorikal | **One-Hot Encoding**, kategori langka (<0,5%) digabung | |
# | Skala berbeda | **StandardScaler** | wajib bagi Logistic Regression |

# %%
# Ilustrasi efek log + winsorizing pada annual_inc
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
inc = dfc["annual_inc"].dropna()
sns.histplot(inc, bins=50, color=BAD_C, ax=ax[0]); ax[0].set_title(f"annual_inc mentah (skew={inc.skew():.0f}, max={inc.max():,.0f})")
lg = np.log1p(inc)
sns.histplot(lg, bins=50, color=ACCENT, ax=ax[1]); ax[1].set_title(f"setelah log1p (skew={lg.skew():.2f})")
lo, hi = lg.quantile([0.01, 0.99])
sns.histplot(lg.clip(lo, hi), bins=50, color=GOOD_C, ax=ax[2]); ax[2].set_title("setelah log1p + winsorizing 1–99%")
save_fig("09_outlier_handling")


class Winsorizer(BaseEstimator, TransformerMixin):
    """Memotong nilai ke [persentil_bawah, persentil_atas] yang dihitung dari data LATIH."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


CONT_WINSOR = ["dti", "log_annual_inc", "log_revol_bal", "revol_util", "open_acc", "total_acc",
               "credit_hist_years", "loan_to_income", "payment_to_income", "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim"]
COUNT_WINSOR = ["delinq_2yrs", "inq_last_6mths", "pub_rec"]


def build_preprocessor(num_feats, cat_feats):
    cont = [c for c in CONT_WINSOR if c in num_feats]
    cnt = [c for c in COUNT_WINSOR if c in num_feats]
    other = [c for c in num_feats if c not in cont + cnt]
    num_steps = lambda w: [("imp", SimpleImputer(strategy="median")), *w, ("sc", StandardScaler())]  # noqa: E731
    transformers = [
        ("cont", Pipeline(num_steps([("win", Winsorizer(0.01, 0.99))])), cont),
        ("cnt", Pipeline(num_steps([("win", Winsorizer(0.0, 0.995))])), cnt),
        ("oth", Pipeline(num_steps([])), other),
    ]
    if cat_feats:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005, sparse_output=False)),
        ]), cat_feats))
    return ColumnTransformer([t for t in transformers if t[2]], remainder="drop")


def get_xy(df, num_feats, cat_feats):
    X = df[num_feats + cat_feats].copy()
    if cat_feats:
        X[cat_feats] = X[cat_feats].astype(object)
    return X, df["bad"].values


# %% [markdown]
# ### 3.3 Membagi data latih dan uji
#
# Split **80% latih / 20% uji**, *stratified* agar proporsi BAD sama di kedua bagian. `random_state` dikunci supaya hasil dapat direproduksi.

# %%
X, y = get_xy(dfc, NUM_FEATS, CAT_FEATS)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(X_train):,} baris (bad rate {y_train.mean():.2%})")
print(f"Test : {len(X_test):,} baris (bad rate {y_test.mean():.2%})")

# %% [markdown]
# ---
# ## 4. Data Modelling
#
# **Pemilihan algoritma** (masalah = klasifikasi biner, data tabular, kelas tidak seimbang):
#
# | Model | Peran |
# |---|---|
# | **Logistic Regression** *(wajib)* | baseline yang **mudah dijelaskan** (odds ratio) — standar industri untuk credit scoring |
# | **Random Forest** | ensemble *bagging*, menangkap non-linearitas & interaksi |
# | **Histogram Gradient Boosting** | ensemble *boosting*, umumnya paling akurat pada data tabular |
#
# **Ketidakseimbangan kelas** ditangani dengan `class_weight="balanced"` (bobot kelas BAD lebih besar), bukan oversampling,
# sehingga data uji tetap mencerminkan distribusi asli.
#
# **Tuning:** `GridSearchCV` / `RandomizedSearchCV` dengan **3-fold stratified cross-validation**, metrik **ROC-AUC**.
# Untuk menghemat waktu, pencarian hyperparameter memakai sampel latih (maks. 60 ribu baris); model terbaik
# lalu **dilatih ulang pada seluruh data latih**.

# %%
QUICK = SMALL_RUN
TUNE_N = 60_000
rng = np.random.RandomState(RANDOM_STATE)
if len(X_train) > TUNE_N:
    tune_idx, _ = train_test_split(np.arange(len(X_train)), train_size=TUNE_N, stratify=y_train, random_state=RANDOM_STATE)
else:
    tune_idx = np.arange(len(X_train))
X_tune, y_tune = X_train.iloc[tune_idx], y_train[tune_idx]
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

MODEL_SPECS = {
    "Logistic Regression": dict(
        est=LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
        grid={"clf__C": [0.01, 0.1, 1, 10]}, kind="grid"),
    "Random Forest": dict(
        est=RandomForestClassifier(n_estimators=100 if QUICK else 200, class_weight="balanced_subsample",
                                   max_samples=0.5, n_jobs=-1, random_state=RANDOM_STATE),
        grid={"clf__max_depth": [8, 12, 16],
              "clf__min_samples_leaf": [2, 5, 10] if QUICK else [20, 50, 100],
              "clf__max_features": ["sqrt", 0.3]}, kind="random", n_iter=3 if QUICK else 6),
    "Hist Gradient Boosting": dict(
        est=HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, random_state=RANDOM_STATE),
        grid={"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31],
              "clf__min_samples_leaf": [5, 20] if QUICK else [20, 100],
              "clf__l2_regularization": [0.0, 1.0]}, kind="random", n_iter=3 if QUICK else 6),
}


def make_pipe(est, num_feats=None, cat_feats=None):
    return Pipeline([("prep", build_preprocessor(num_feats or NUM_FEATS, CAT_FEATS if cat_feats is None else cat_feats)),
                     ("clf", clone(est))])


tuned, best_params, cv_info = {}, {}, {}
for name, spec in MODEL_SPECS.items():
    t0 = time.time()
    pipe = make_pipe(spec["est"])
    if spec["kind"] == "grid":
        search = GridSearchCV(pipe, spec["grid"], scoring="roc_auc", cv=cv3, n_jobs=1, return_train_score=True)
    else:
        search = RandomizedSearchCV(pipe, spec["grid"], n_iter=spec["n_iter"], scoring="roc_auc", cv=cv3,
                                    n_jobs=1, random_state=RANDOM_STATE, return_train_score=True)
    search.fit(X_tune, y_tune)
    i = search.best_index_
    r = search.cv_results_
    best_params[name] = search.best_params_
    cv_info[name] = dict(cv_auc=r["mean_test_score"][i], cv_auc_std=r["std_test_score"][i], cv_train_auc=r["mean_train_score"][i])
    # latih ulang pada SELURUH data latih dengan hyperparameter terbaik
    tuned[name] = clone(pipe).set_params(**search.best_params_).fit(X_train, y_train)
    print(f"[{name}] best params: { {k.replace('clf__', ''): v for k, v in search.best_params_.items()} }")
    print(f"    CV ROC-AUC = {cv_info[name]['cv_auc']:.4f} ± {cv_info[name]['cv_auc_std']:.4f} | selesai dalam {time.time() - t0:.0f} dtk")

# %% [markdown]
# ---
# ## 5. Evaluation
#
# ### 5.1 Metrik pada data uji (data yang tidak pernah dipakai saat latih/tuning)
#
# Karena BAD adalah kelas minoritas, **accuracy tidak cukup**. Metrik utama:
# - **ROC-AUC / Gini** — kemampuan membedakan BAD dari GOOD, tidak bergantung ambang
# - **KS statistic** — jarak maksimum antara distribusi skor GOOD dan BAD (standar *credit scoring*)
# - **PR-AUC** — lebih jujur untuk kelas tidak seimbang
# - **Recall (BAD)** — berapa persen peminjam bermasalah yang berhasil terdeteksi
# - **Precision (BAD)** — dari yang diprediksi bermasalah, berapa yang benar

# %%
def ks_stat(y_true, p):
    y_true = np.asarray(y_true)
    return stats.ks_2samp(p[y_true == 1], p[y_true == 0]).statistic


def metrics_at(y_true, p, thr):
    pred = (p >= thr).astype(int)
    return dict(threshold=thr, accuracy=accuracy_score(y_true, pred), precision=precision_score(y_true, pred, zero_division=0),
                recall=recall_score(y_true, pred), f1=f1_score(y_true, pred))


proba_test = {n: m.predict_proba(X_test)[:, 1] for n, m in tuned.items()}
tr_idx = (np.random.RandomState(0).choice(len(X_train), min(100_000, len(X_train)), replace=False))
rows = []
for n, m in tuned.items():
    p = proba_test[n]
    train_auc = roc_auc_score(y_train[tr_idx], m.predict_proba(X_train.iloc[tr_idx])[:, 1])
    test_auc = roc_auc_score(y_test, p)
    rows.append({"Model": n, "ROC-AUC (test)": test_auc, "Gini": 2 * test_auc - 1, "KS": ks_stat(y_test, p),
                 "PR-AUC": average_precision_score(y_test, p),
                 "Recall BAD @0.5": metrics_at(y_test, p, 0.5)["recall"],
                 "Precision BAD @0.5": metrics_at(y_test, p, 0.5)["precision"],
                 "F1 BAD @0.5": metrics_at(y_test, p, 0.5)["f1"],
                 "Accuracy @0.5": metrics_at(y_test, p, 0.5)["accuracy"],
                 "AUC train": train_auc, "CV AUC": cv_info[n]["cv_auc"], "CV std": cv_info[n]["cv_auc_std"],
                 "Gap train−test": train_auc - test_auc})
comparison = pd.DataFrame(rows).set_index("Model")
show(comparison.round(4))

BEST_NAME = comparison["CV AUC"].idxmax()        # dipilih dari CV (data latih), BUKAN dari data uji
best_model, p_best = tuned[BEST_NAME], proba_test[BEST_NAME]
print(f"\nModel terbaik berdasarkan CV ROC-AUC: {BEST_NAME}")

# %% [markdown]
# ### 5.2 Overfitting / underfitting
#
# Bandingkan AUC latih, AUC cross-validation, dan AUC uji. Selisih latih–uji yang besar = *overfitting*;
# semua rendah = *underfitting*.

# %%
fig, ax = plt.subplots(figsize=(9, 4.5))
w = 0.26
xs = np.arange(len(comparison))
ax.bar(xs - w, comparison["AUC train"], w, label="Train", color=ACCENT)
ax.bar(xs, comparison["CV AUC"], w, label="CV (3-fold)", color="#8d99ae")
ax.bar(xs + w, comparison["ROC-AUC (test)"], w, label="Test", color=GOOD_C)
ax.set_xticks(xs)
ax.set_xticklabels(comparison.index)
lo_y = max(0.4, comparison[["AUC train", "CV AUC", "ROC-AUC (test)"]].min().min() - 0.05)
ax.set_ylim(lo_y, 1.0)
ax.set_ylabel("ROC-AUC")
ax.set_title("Cek overfitting: AUC train vs CV vs test")
ax.legend()
save_fig("10_overfitting_check")
for n, r_ in comparison.iterrows():
    gap_ = r_["Gap train−test"]
    verdict = ("OVERFIT signifikan (selisih > 0,10)" if gap_ > 0.10 else
               "overfit ringan (selisih 0,05–0,10)" if gap_ > 0.05 else "generalisasi baik (selisih ≤ 0,05)")
    print(f"{n:<24} train={r_['AUC train']:.3f}  cv={r_['CV AUC']:.3f}  test={r_['ROC-AUC (test)']:.3f}  → {verdict}")

# %% [markdown]
# ### 5.3 Kurva ROC dan Precision–Recall

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
pal = [ACCENT, BAD_C, GOOD_C]
for (n, p), c in zip(proba_test.items(), pal):
    fpr, tpr, _ = roc_curve(y_test, p)
    ax[0].plot(fpr, tpr, color=c, lw=2, label=f"{n} (AUC={roc_auc_score(y_test, p):.3f})")
    pr, rc, _ = precision_recall_curve(y_test, p)
    ax[1].plot(rc, pr, color=c, lw=2, label=f"{n} (AP={average_precision_score(y_test, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curve (data uji)")
ax[1].axhline(y_test.mean(), color="k", ls="--", lw=1, label=f"baseline (bad rate={y_test.mean():.1%})")
ax[1].set(xlabel="Recall (BAD)", ylabel="Precision (BAD)", title="Precision–Recall curve (data uji)")
ax[0].legend(loc="lower right"); ax[1].legend(loc="upper right")
save_fig("11_roc_pr_curves")

# %% [markdown]
# ### 5.4 Memilih ambang keputusan (threshold)
#
# Ambang 0,5 jarang optimal pada data tidak seimbang. Ambang dipilih dari **prediksi out-of-fold pada data latih**
# (3-fold) yang memaksimalkan F1 kelas BAD — data uji tidak dipakai untuk memilih ambang.
# Dalam praktik, ambang akhir ditentukan bisnis (trade-off antara kerugian gagal bayar vs. peluang pendapatan yang hilang).

# %%
oof = cross_val_predict(clone(best_model), X_train, y_train, cv=cv3, method="predict_proba", n_jobs=1)[:, 1]
pr_, rc_, th_ = precision_recall_curve(y_train, oof)
f1_ = 2 * pr_[:-1] * rc_[:-1] / np.clip(pr_[:-1] + rc_[:-1], 1e-9, None)
THR = float(th_[np.argmax(f1_)])
op_f1 = metrics_at(y_test, p_best, THR)
op_05 = metrics_at(y_test, p_best, 0.5)
op = pd.DataFrame({"Ambang 0,5": op_05, f"Ambang optimal F1 ({THR:.2f})": op_f1}).T.drop(columns="threshold")
print(f"Model: {BEST_NAME}")
show(op.round(4))

cm = confusion_matrix(y_test, (p_best >= THR).astype(int))
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.8, 4.8))
sns.heatmap(cmn, annot=np.array([[f"{cmn[i, j]:.1%}\n(n={cm[i, j]:,})" for j in range(2)] for i in range(2)]), fmt="",
            cmap="Blues", cbar=False, xticklabels=["Prediksi GOOD", "Prediksi BAD"], yticklabels=["Aktual GOOD", "Aktual BAD"], ax=ax)
ax.set_title(f"Confusion matrix — {BEST_NAME}\n(ambang {THR:.2f}, dinormalisasi per baris)")
save_fig("12_confusion_matrix")

# %% [markdown]
# ### 5.5 Kemampuan memisahkan GOOD vs BAD (KS) dan nilai bisnisnya (lift/decile)
#
# Peminjam diurutkan dari skor risiko tertinggi ke terendah lalu dibagi 10 kelompok sama besar (decile).
# Model yang baik menaruh sebagian besar peminjam BAD di decile-decile teratas.

# %%
order = np.argsort(-p_best)
d = pd.DataFrame({"y": y_test[order], "p": p_best[order]}).reset_index(drop=True)
d["decile"] = pd.qcut(d.index, 10, labels=False) + 1
dec = d.groupby("decile").agg(n=("y", "size"), n_bad=("y", "sum"), bad_rate=("y", "mean"), skor_rata2=("p", "mean"))
dec["pct_dari_semua_BAD"] = dec["n_bad"] / dec["n_bad"].sum()
dec["kumulatif_BAD_tertangkap"] = dec["pct_dari_semua_BAD"].cumsum()
dec["lift"] = dec["bad_rate"] / y_test.mean()
show(dec.round(3))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].bar(dec.index, dec["bad_rate"] * 100, color=ACCENT)
ax[0].axhline(y_test.mean() * 100, color=BAD_C, ls="--", label="bad rate rata-rata")
ax[0].set(xlabel="Decile risiko (1 = paling berisiko)", ylabel="bad rate (%)", title="Bad rate per decile skor"); ax[0].legend()
ax[1].plot([0] + list(dec.index), [0] + list(dec["kumulatif_BAD_tertangkap"] * 100), marker="o", color=GOOD_C, label="model")
ax[1].plot([0, 10], [0, 100], "k--", lw=1, label="acak")
ax[1].set(xlabel="Decile (kumulatif)", ylabel="% peminjam BAD tertangkap", title="Cumulative gain"); ax[1].legend()
sg, sb = np.sort(p_best[y_test == 0]), np.sort(p_best[y_test == 1])
grid = np.linspace(0, 1, 400)
cg, cb = np.searchsorted(sg, grid, side="right") / len(sg), np.searchsorted(sb, grid, side="right") / len(sb)
k = np.argmax(np.abs(cg - cb))
ax[2].plot(grid, cg, color=GOOD_C, label="GOOD"); ax[2].plot(grid, cb, color=BAD_C, label="BAD")
ax[2].vlines(grid[k], cb[k], cg[k], color="k", ls="--"); ax[2].set(xlabel="Skor risiko", ylabel="CDF kumulatif", title=f"KS = {ks_stat(y_test, p_best):.3f}"); ax[2].legend()
save_fig("13_decile_gain_ks")

# Simulasi kebijakan: tolak X% pemohon dengan skor risiko tertinggi
policy = []
for rej in (10, 20, 30):
    keep = d.iloc[int(len(d) * rej / 100):]
    policy.append({"Tolak % pemohon berisiko tertinggi": rej,
                   "Bad rate sebelum": y_test.mean(), "Bad rate pinjaman yang disetujui": keep["y"].mean(),
                   "BAD yang dihindari (%)": 1 - keep["y"].sum() / d["y"].sum(),
                   "GOOD yang ikut ditolak (%)": (d.iloc[:int(len(d) * rej / 100)]["y"] == 0).sum() / (d["y"] == 0).sum()})
policy = pd.DataFrame(policy).set_index("Tolak % pemohon berisiko tertinggi")
print("Simulasi kebijakan persetujuan (data uji):")
show(policy.round(3))

# %% [markdown]
# ### 5.6 Fitur apa yang paling berpengaruh?
#
# - **Logistic Regression:** *odds ratio* per kenaikan 1 simpangan baku (fitur numerik) atau keberadaan kategori (one-hot). OR > 1 → menaikkan peluang BAD.
# - **Permutation importance** (model terbaik): penurunan ROC-AUC pada data uji bila fitur diacak — berlaku untuk model apa pun.

# %%
lr = tuned["Logistic Regression"]
names = [n.split("__", 1)[1] for n in lr.named_steps["prep"].get_feature_names_out()]
coef = pd.Series(lr.named_steps["clf"].coef_.ravel(), index=names)
orr = pd.DataFrame({"koefisien": coef, "odds_ratio": np.exp(coef)}).sort_values("koefisien")
top_or = pd.concat([orr.head(10), orr.tail(10)])
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top_or.index, top_or["odds_ratio"] - 1, color=[GOOD_C if v < 0 else BAD_C for v in top_or["odds_ratio"] - 1])
ax.axvline(0, color="k", lw=1)
ax.set_title("Logistic Regression — 10 fitur penurun & 10 fitur penaik risiko\n(odds ratio − 1; > 0 menaikkan peluang BAD)")
save_fig("14_logreg_odds_ratios")
show(orr.sort_values("koefisien", ascending=False).head(10).round(3))

n_perm = min(20_000, len(X_test))
pi_idx = np.random.RandomState(1).choice(len(X_test), n_perm, replace=False)
pi = permutation_importance(best_model, X_test.iloc[pi_idx], y_test[pi_idx], scoring="roc_auc",
                            n_repeats=3 if not QUICK else 5, random_state=RANDOM_STATE, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=X_test.columns).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 6))
imp.head(15)[::-1].plot.barh(color=ACCENT, ax=ax)
ax.set_title(f"Permutation importance — {BEST_NAME}\n(penurunan ROC-AUC bila fitur diacak)")
save_fig("15_permutation_importance")
show(imp.head(10).round(4).to_frame("penurunan AUC"))

# %% [markdown]
# ### 5.7 Analisis sensitivitas — seberapa kuat kesimpulan ini?
#
# Dua asumsi penting diuji ulang:
# 1. **Status "Current"/"In Grace Period" dibuang** (bukan dianggap GOOD), karena hasil akhirnya belum diketahui.
# 2. **Tanpa `grade` dan `int_rate`.** Keduanya adalah keluaran penilaian risiko LendingClub sendiri. Jika AUC turun
#    sedikit saja, model benar-benar belajar dari profil peminjam; jika turun banyak, sebagian kekuatan prediksi
#    sebenarnya "meminjam" skor internal LC.

# %%
def variant_auc(df_v, num_f, cat_f, model_name):
    Xv, yv = get_xy(df_v, num_f, cat_f)
    Xtr, Xte, ytr, yte = train_test_split(Xv, yv, test_size=0.20, stratify=yv, random_state=RANDOM_STATE)
    m = make_pipe(MODEL_SPECS[model_name]["est"], num_f, cat_f).set_params(**best_params[model_name]).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, p), ks_stat(yte, p), len(Xv), yv.mean()


df_excl = engineer(raw)
df_excl["bad"] = make_target(df_excl["loan_status"], "exclude")
df_excl = df_excl[df_excl["bad"].notna()].copy()
df_excl["bad"] = df_excl["bad"].astype(int)

variants = {
    "Utama (Current dianggap GOOD, semua fitur)": (dfc, NUM_FEATS, CAT_FEATS),
    "Tanpa pinjaman Current/Grace Period": (df_excl, NUM_FEATS, CAT_FEATS),
    "Tanpa grade & int_rate": (dfc, [c for c in NUM_FEATS if c != "int_rate"], [c for c in CAT_FEATS if c != "grade"]),
}
sens_models = list(dict.fromkeys(["Logistic Regression", BEST_NAME]))
srows = []
for vname, (dv, nf, cf) in variants.items():
    for mn in sens_models:
        auc_v, ks_v, n_v, br_v = variant_auc(dv, nf, cf, mn)
        srows.append({"Skenario": vname, "Model": mn, "n baris": n_v, "bad rate": br_v, "ROC-AUC": auc_v, "KS": ks_v})
sens = pd.DataFrame(srows)
show(sens.round(4))

# %% [markdown]
# ---
# ## 6. Ekspor hasil
# Menyimpan semua angka ke `reports/` (JSON, CSV, `RESULTS.md`, dan draft poin CV) supaya hasil tidak perlu disalin manual.

# %%
import joblib
try:
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib", compress=3)
except Exception as e:                     # penyimpanan model tidak boleh menggagalkan ekspor laporan
    print(f"Model tidak disimpan ({type(e).__name__}); laporan tetap diekspor.")


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.3f}"
    return str(v)


def md_table(df, index=True):
    d_ = df.reset_index() if index else df
    cols = [str(c) for c in d_.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d_.iterrows():
        out.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(out)


b = comparison.loc[BEST_NAME]
top3_gain = dec["kumulatif_BAD_tertangkap"].iloc[2]
lift1 = dec["lift"].iloc[0]
pol30 = policy.loc[30]
sens_nograde = sens[(sens["Skenario"] == "Tanpa grade & int_rate") & (sens["Model"] == BEST_NAME)]["ROC-AUC"].iloc[0]
sens_noncurrent = sens[(sens["Skenario"] == "Tanpa pinjaman Current/Grace Period") & (sens["Model"] == BEST_NAME)]["ROC-AUC"].iloc[0]

summary = {
    "run_mode": "SMOKE_TEST (sampel kecil, jangan dikutip)" if SMALL_RUN else "FULL",
    "n_rows_raw": int(N_ROWS), "n_rows_labelled": int(len(dfc)), "bad_rate": float(BASE_RATE),
    "issue_year_range": [int(dfc["issue_year"].min()), int(dfc["issue_year"].max())],
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "n_features": int(len(NUM_FEATS) + len(CAT_FEATS)), "n_leakage_cols_dropped": len(LEAKAGE_COLS),
    "best_model": BEST_NAME, "threshold": THR,
    "best_params": {k: {a.replace("clf__", ""): (b_ if not isinstance(b_, np.generic) else b_.item()) for a, b_ in v.items()} for k, v in best_params.items()},
    "test_metrics_best": {"roc_auc": float(b["ROC-AUC (test)"]), "gini": float(b["Gini"]), "ks": float(b["KS"]),
                          "pr_auc": float(b["PR-AUC"]), **{k: float(v) for k, v in op_f1.items()}},
    "top3_deciles_capture_bad": float(top3_gain), "decile1_lift": float(lift1),
    "auc_without_grade_intrate": float(sens_nograde), "auc_excluding_current": float(sens_noncurrent),
}
(REPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
comparison.round(4).to_csv(REPORT_DIR / "model_comparison.csv")
dec.round(4).to_csv(REPORT_DIR / "decile_table.csv")
imp.round(5).to_csv(REPORT_DIR / "permutation_importance.csv", header=["penurunan_auc"])
sens.round(4).to_csv(REPORT_DIR / "sensitivity.csv", index=False)

warn = ("> ⚠️ **MODE UJI:** laporan ini dibuat dari sampel kecil hanya untuk menguji kode. **Jangan dikutip.** "
        "Jalankan ulang pada dataset lengkap.\n\n") if SMALL_RUN else ""
figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
results_md = f"""# Hasil — Credit Risk Prediction (ID/X Partners)

{warn}_Dibuat otomatis oleh `src/credit_risk_pipeline.py`. Semua angka dihitung dari data, bukan ditulis manual._

## Ringkasan data
- Data: **{N_ROWS:,}** baris × {N_COLS} kolom; **{len(dfc):,}** pinjaman berlabel (periode {summary['issue_year_range'][0]}–{summary['issue_year_range'][1]}).
- Target: BAD = {BASE_RATE:.2%}, GOOD = {1 - BASE_RATE:.2%} (kebijakan *Current/Grace Period* = `{AMBIGUOUS_POLICY}`).
- Split stratified 80/20: train **{len(X_train):,}**, test **{len(X_test):,}**.
- Fitur akhir: **{len(NUM_FEATS)}** numerik + **{len(CAT_FEATS)}** kategorikal; **{len(LEAKAGE_COLS)}** kolom leakage dibuang.

## Perbandingan model (data uji)
{md_table(comparison.round(3))}

Model terbaik (dipilih dari CV ROC-AUC): **{BEST_NAME}**.

## Metrik model terbaik pada ambang {THR:.2f} (dipilih dari out-of-fold data latih)
{md_table(op.round(3))}

## Lift per decile (data uji)
{md_table(dec.round(3))}

## Simulasi kebijakan persetujuan
{md_table(policy.round(3))}

## Fitur paling berpengaruh (permutation importance)
{md_table(imp.head(10).round(4).to_frame('penurunan AUC'))}

## Analisis sensitivitas
{md_table(sens.round(3), index=False)}

## Grafik
""" + "\n".join(f"![{f}](figures/{f})" for f in figs) + "\n"
(REPORT_DIR / "RESULTS.md").write_text(results_md)

cv_bullets = f"""# Draft poin CV (diisi otomatis dari hasil model)

{warn}## English
**Data Scientist Intern (Project-Based) — ID/X Partners × Rakamin Academy** · Nov–Dec 2026
- Built an end-to-end credit risk model on **{len(dfc):,} LendingClub loans ({summary['issue_year_range'][0]}–{summary['issue_year_range'][1]})** to classify good vs. bad loans ({BASE_RATE:.1%} bad); defined the target from `loan_status` and removed **{len(LEAKAGE_COLS)} post-origination columns** to prevent data leakage.
- Compared Logistic Regression, Random Forest and Gradient Boosting using stratified cross-validation; the best model (**{BEST_NAME}**) reached **ROC-AUC {b['ROC-AUC (test)']:.3f}**, **KS {b['KS']:.3f}** and **PR-AUC {b['PR-AUC']:.3f}** on a held-out 20% test set (train–test AUC gap {b['Gap train−test']:.3f}).
- At a tuned threshold the model detected **{op_f1['recall']:.0%} of bad loans** at {op_f1['precision']:.0%} precision; the riskiest 30% of applicants (by score) contained **{top3_gain:.0%} of all bad loans**, and rejecting them lowers the bad rate of approved loans from {y_test.mean():.1%} to {pol30['Bad rate pinjaman yang disetujui']:.1%}.
- Stress-tested the result: AUC is {sens_nograde:.3f} without LendingClub's own grade/interest rate and {sens_noncurrent:.3f} when excluding unresolved "Current" loans.

## Bahasa Indonesia
- Membangun model credit risk end-to-end pada **{len(dfc):,} pinjaman LendingClub** (bad rate {BASE_RATE:.1%}); membuang **{len(LEAKAGE_COLS)} kolom** yang berisiko data leakage; membandingkan Logistic Regression, Random Forest, dan Gradient Boosting dengan cross-validation.
- Model terbaik (**{BEST_NAME}**) mencapai **ROC-AUC {b['ROC-AUC (test)']:.3f}**, KS {b['KS']:.3f}, recall kelas BAD {op_f1['recall']:.0%} (precision {op_f1['precision']:.0%}) pada data uji.
- 30% pemohon dengan skor risiko tertinggi memuat **{top3_gain:.0%}** dari seluruh pinjaman bermasalah.

> Hanya kutip angka yang bisa Anda jelaskan: cara label dibuat, kenapa kolom tertentu dibuang, dan arti AUC/KS/recall.
"""
(REPORT_DIR / "CV_BULLETS.md").write_text(cv_bullets)

print(f"Selesai. Output tersimpan di: {REPORT_DIR.resolve()}")
print(f"  - RESULTS.md, CV_BULLETS.md, metrics.json, *.csv, figures/ ({len(figs)} gambar)")
if SMALL_RUN:
    print("  ⚠️  MODE UJI — jalankan pada dataset lengkap sebelum mengutip hasil.")

# %%
# (Hanya di Google Colab) bungkus folder reports menjadi satu zip agar mudah diunduh.
try:
    import shutil
    from google.colab import files          # type: ignore
    shutil.make_archive("reports_output", "zip", str(REPORT_DIR))
    files.download("reports_output.zip")
except Exception:                          # bukan di Colab → abaikan
    pass
