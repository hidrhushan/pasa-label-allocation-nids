"""Chronological loaders. No dataset is bundled; download from the official sources listed in
DATASET_AND_SOURCE_CODE_LINKS.txt and keep the originals unchanged.

Every loader returns flows sorted by their own timestamp. To keep runs tractable we use
time-uniform thinning (every k-th flow after sorting), which preserves chronology and the
local class mix; we never shuffle.
"""
from __future__ import annotations
import glob, re
import numpy as np
import pandas as pd

ID_COLS = {"srcip", "sport", "dstip", "dsport", "src ip", "src port", "dst ip", "dst port", "flow id",
           "id", "stime", "ltime", "timestamp", "source ip", "destination ip", "source port",
           "destination port", "attempted category"}


def _encode(df, label_col, drop=()):
    y_raw = df[label_col].astype(str).str.strip().to_numpy()
    X = df.drop(columns=[c for c in df.columns if c.lower() in ID_COLS or c in drop or c == label_col])
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = X[c].astype("category").cat.codes
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.to_numpy(np.float32), y_raw, list(X.columns)


def thin(df, time_col, target):
    df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    if target and len(df) > target:
        k = len(df) / target
        df = df.iloc[np.floor(np.arange(target) * k).astype(int)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------- Kyoto 2006+ (AnoShift)
KYOTO_TIME = r"^(\d{8} \d{2}:\d{2}:\d{2}|\d{4}_\d{2}_)"   # e.g. "20061212 19:10:22"
def load_kyoto(folder, years=range(2006, 2016), per_year=100_000, label_col="18",
               drop_cols=("14", "15", "16", "17")):
    """AnoShift 'subset' parquet files. Rows are ordered by the per-flow start time in column 14
    (detected by its YYYY_MM_ pattern); detector-output columns 15-17 and the time column are
    excluded from the features."""
    frames, years_out = [], []
    for yr in years:
        f = sorted(glob.glob(f"{folder}/{yr}_subset.parquet"))
        if not f: continue
        d = pd.read_parquet(f[0]); d.columns = [str(c) for c in d.columns]
        tcol = next(c for c in d.columns if d[c].astype(str).head(2000).str.match(KYOTO_TIME).mean() > 0.9)
        d["_t"] = d[tcol].astype(str)
        d = thin(d, "_t", per_year)
        frames.append(d); years_out.append(np.full(len(d), yr))
    d = pd.concat(frames, ignore_index=True)
    meta = dict(time_key=d["_t"].to_numpy(), period=np.concatenate(years_out))
    X, y, cols = _encode(d.drop(columns=["_t"]), label_col, drop=set(drop_cols))
    return X, y, cols, meta


# ---------------------------------------------------------------- UNSW-NB15 full records
UNSW_NAMES = ["srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl",
              "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb",
              "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "sjit", "djit", "stime", "ltime", "sintpkt",
              "dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
              "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
              "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label"]


def load_unsw(folder, target=1_000_000):
    """UNSW-NB15_1..4.csv (no header; 49 columns as documented in NUSW-NB15_features.csv),
    ordered by stime. 'label' is dropped (it is attack_cat != Normal)."""
    files = sorted(glob.glob(f"{folder}/UNSW-NB15_[1-4].csv"))
    if len(files) != 4:
        raise FileNotFoundError(f"expected UNSW-NB15_1..4.csv in {folder}, found {files}")
    d = pd.concat([pd.read_csv(f, header=None, names=UNSW_NAMES, low_memory=False) for f in files], ignore_index=True)
    d["attack_cat"] = d["attack_cat"].fillna("").astype(str).str.strip()
    d.loc[d["label"] == 0, "attack_cat"] = "Normal"
    d["attack_cat"] = d["attack_cat"].replace({"": "Normal", "Backdoors": "Backdoor"})
    d = thin(d, "stime", target)
    meta = dict(time_key=d["stime"].to_numpy(), period=pd.to_datetime(d["stime"], unit="s").dt.strftime("%m-%d").to_numpy())
    X, y, cols = _encode(d.drop(columns=["label"]), "attack_cat")
    return X, y, cols, meta


# ---------------------------------------------------------------- CIC-IDS2017 (corrected) / CSE-CIC-IDS2018
def load_cic(folder, target=1_000_000, label_candidates=("Label", "label"),
             time_candidates=("Timestamp", "timestamp")):
    """Per-day CSV files with a per-flow timestamp (label-corrected CIC-IDS2017 release by
    Engelen et al., or CSE-CIC-IDS2018 'Processed Traffic Data for ML Algorithms')."""
    files = sorted(glob.glob(f"{folder}/**/*.csv", recursive=True))
    if not files:
        raise FileNotFoundError(folder)
    parts = []
    per_file = max(1, target // len(files))
    for f in files:
        with open(f, "rb") as fh:                         # cheap row count -> keep-every-k rate
            n_rows = sum(1 for _ in fh) - 1
        k = max(1, n_rows // (3 * per_file))              # keep ~3x what is needed, thin exactly after sorting
        kept = []
        for i, ch in enumerate(pd.read_csv(f, low_memory=False, chunksize=500_000)):
            ch.columns = [c.strip() for c in ch.columns]
            kept.append(ch.iloc[::k])
        d = pd.concat(kept, ignore_index=True)
        lc = next(c for c in label_candidates if c in d.columns)
        tc = next(c for c in time_candidates if c in d.columns)
        d = d[d[lc].astype(str).str.strip() != lc]           # repeated header rows (CSE-CIC-IDS2018)
        d["_t"] = pd.to_datetime(d[tc], errors="coerce", dayfirst=True)
        d = d.dropna(subset=["_t"]).rename(columns={lc: "Label"})
        d = thin(d, "_t", per_file)                       # chronological, evenly spaced
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["Label"] = d["Label"].astype(str).str.strip().str.replace(" - Attempted", "", regex=False)
    d = thin(d, "_t", target)
    meta = dict(time_key=d["_t"].astype("int64").to_numpy(), period=d["_t"].dt.strftime("%m-%d").to_numpy())
    X, y, cols = _encode(d.drop(columns=["_t"]), "Label")
    return X, y, cols, meta


def to_windows(X, y_raw, n_windows, benign_names=("normal", "benign", "1")):
    classes, y = np.unique(y_raw, return_inverse=True)
    names = [str(c).lower() for c in classes]
    benign = next((i for i, c in enumerate(names) if c in benign_names), 0)
    size = int(np.ceil(len(y) / n_windows))
    W = [(X[i:i + size], y[i:i + size]) for i in range(0, len(y), size)]
    return W, classes, benign
