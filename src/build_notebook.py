"""Membuat notebooks/credit_risk_prediction.ipynb dari src/credit_risk_pipeline.py.

Script dan notebook memakai logika yang SAMA persis: sel dipisahkan oleh penanda `# %%` (kode)
dan `# %% [markdown]` (teks). Jalankan dari root repo:  python src/build_notebook.py
"""
import json
from pathlib import Path

SRC = Path("src/credit_risk_pipeline.py")
OUT = Path("notebooks/credit_risk_prediction.ipynb")
COLAB = ("https://colab.research.google.com/github/asyamabiyyu08/"
         "PBI-credit-risk-prediction-idx-partners/blob/main/notebooks/credit_risk_prediction.ipynb")


def split_cells(text):
    cells, kind, buf = [], None, []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    cells.append((kind, buf))
    return cells


def to_cell(kind, lines):
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if kind == "markdown":
        lines = [l[2:] if l.startswith("# ") else ("" if l.strip() == "#" else l) for l in lines]
    src = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else [])
    base = {"metadata": {}, "source": src}
    if kind == "markdown":
        return {"cell_type": "markdown", **base}
    return {"cell_type": "code", "execution_count": None, "outputs": [], **base}


cells = [to_cell(k, b) for k, b in split_cells(SRC.read_text(encoding="utf-8")) if k]
badge = {"cell_type": "markdown", "metadata": {}, "source": [
    f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})\n",
    "\n",
    "> **Catatan:** notebook ini dihasilkan dari `src/credit_risk_pipeline.py`. Setelah *Run all* di Colab, "
    "simpan dengan *File → Download .ipynb* agar grafik dan angka ikut tersimpan.",
]}
nb = {"cells": [badge] + cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Ditulis {OUT}: {len(nb['cells'])} sel")
