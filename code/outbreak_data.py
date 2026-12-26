"""Download and read the three public case lists. Nothing here is stored in this repository: files go to data/ (ignored by git).

Each loader returns (date each case became known, indexed by case id; array of [infector id, infectee id]).
"""
import hashlib
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = "https://raw.githubusercontent.com/"
FILES = {  # name: (address, SHA-256 of the file used in the paper)
    "karnataka.csv": ("CovidToday/covid19-karnataka/9515eba9b9498f288088e11d819426cfaa57bc47/contact-tracing-and-clusters_MG/ann2.csv", "d65e86293e8588a2e5d7a7675ff1e8308d7bfba9fae8ea0f5172e12dfcd19ba0"),
    "hongkong_cases.csv": ("dcadam/covid-19-sse/50ca1236e1400cd2616f2ac37c9e1ae56a400a93/data/case_data.csv", "90969aba07a1312b0fc0dd1b3a75452880b308b7543866ca46280235c3fec0c9"),
    "hongkong_pairs.csv": ("dcadam/covid-19-sse/50ca1236e1400cd2616f2ac37c9e1ae56a400a93/data/hypothetical_pairs.csv", "0aa9980222f45aa18ae869bb056aa60746e9faeff9c9c322c9cdc52f74729059"),
    "india_1.csv": ("covid19india/api/gh-pages/csv/latest/raw_data1.csv", "35247229688511ab262992cdccb636f83a86597ca4a3039dd6f1b3cec59f1be5"),
    "india_2.csv": ("covid19india/api/gh-pages/csv/latest/raw_data2.csv", "f1e4709bdb95d86057887d975851b5099294c5bf859e2c76f0e93296da95a017"),
}


def get(name):
    address, digest = FILES[name]
    path = DATA / name
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(RAW + address, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        print(f"warning: {name} differs from the file used in the paper, so results may differ")
    return path


def karnataka():
    k = pd.read_csv(get("karnataka.csv"), encoding="utf-8-sig", low_memory=False)
    k["t"] = pd.to_datetime(k.dt_conf.astype(str) + "-2020", format="%d-%b-%Y")
    return k.set_index("ID").t, k[k.parentid > 0][["parentid", "ID"]].to_numpy()


def hong_kong():
    h = pd.read_csv(get("hongkong_cases.csv"))
    p = pd.read_csv(get("hongkong_pairs.csv"), encoding="utf-8-sig")
    return pd.to_datetime(h.set_index("case.no")["confirm.date"], format="%d/%m/%y"), p[["infector.case", "infectee.case"]].to_numpy()


def india_without_karnataka():
    d = pd.concat([pd.read_csv(get(f"india_{i}.csv"), low_memory=False) for i in (1, 2)])
    d["t"] = pd.to_datetime(d["Date Announced"], format="%d/%m/%Y")
    d["id"] = pd.to_numeric(d["Patient Number"], errors="coerce")
    d = d.dropna(subset=["id"]).drop_duplicates("id")
    source = d["Contracted from which Patient (Suspected)"].astype(str).str.extract(r"^\s*P(\d+)")[0].astype(float)
    d = d.assign(source=source)
    d = d[d["Detected State"] != "Karnataka"]
    return d.set_index("id").t, d.dropna(subset=["source"])[["source", "id"]].to_numpy()
