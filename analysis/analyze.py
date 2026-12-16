"""Tables, statistics and figures for the PASA study.
usage: python analyze.py <results_dir> <out_dir>

Statistics. Seeds only change sampling on one data stream, so they are averaged first.
Methods are then compared on non-overlapping blocks of 5 consecutive windows (10 blocks per
50-window stream): two-sided Wilcoxon signed-rank on block means, Holm correction across the
comparisons of a family. 95% confidence intervals for mean differences use a moving-block
bootstrap (block length 5, 5,000 resamples) over the seed-averaged per-window differences.
"""
import sys, glob, os, json, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

REF = "PASA (proposed)"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def block_bootstrap_ci(d, L=5, B=5000, seed=0):
    d = np.asarray(d, float); n = len(d); rng = np.random.default_rng(seed)
    starts = np.arange(n - L + 1); k = int(np.ceil(n / L)); means = np.empty(B)
    for b in range(B):
        idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, k)])[:n]
        means[b] = d[idx].mean()
    return np.percentile(means, [2.5, 97.5])


def load(res):
    out = {}
    for f in glob.glob(f"{res}/per_window_*.csv"):
        tag = os.path.basename(f)[len("per_window_"):-4]
        out[tag] = pd.read_csv(f)
    return out


def summary_table(df):
    g = df.groupby(["method", "seed"]).agg(macro_f1=("macro_f1", "mean"), pooled=("pooled_macro_f1", "first"),
                                           binary_f1=("binary_f1", "mean"), far=("far", "mean"),
                                           dr=("detection_rate", "mean"), pr_auc=("pr_auc", "mean"),
                                           bal_acc=("bal_acc", "mean"), labels=("labels_used", "last"),
                                           runtime=("runtime_s", "first")).reset_index()
    m = g.groupby("method").agg(["mean", "std"])
    t = pd.DataFrame({k: m[k]["mean"] for k in ["macro_f1", "pooled", "binary_f1", "far", "dr", "pr_auc", "bal_acc", "labels", "runtime"]})
    t["macro_f1_sd"] = m["macro_f1"]["std"]; t["n_seeds"] = g.groupby("method").size()
    return t.sort_values("macro_f1", ascending=False)


def compare(df, ref=REF, metric="macro_f1", block=5):
    piv = df.groupby(["method", "window"])[metric].mean().unstack(0).sort_index()
    rows = []
    if ref not in piv: return pd.DataFrame()
    for m in piv.columns:
        if m == ref or m.startswith("Full labels"): continue
        d = (piv[ref] - piv[m]).dropna().to_numpy()
        if len(d) < 2 * block: continue
        nb = len(d) // block; bm = d[: nb * block].reshape(nb, block).mean(1)
        p = wilcoxon(bm).pvalue if np.any(bm != 0) else 1.0
        lo, hi = block_bootstrap_ci(d, block)
        rows.append(dict(comparison=f"{ref} - {m}", mean_diff=d.mean(), ci_low=lo, ci_high=hi,
                         blocks_better=int((bm > 0).sum()), blocks=nb, p=p))
    t = pd.DataFrame(rows)
    if len(t): t["p_holm"] = holm(t.p)
    return t


def main(res, out):
    os.makedirs(out, exist_ok=True)
    data = load(res)
    with pd.ExcelWriter(f"{out}/Results_PASA.xlsx") as xw:
        for tag, df in sorted(data.items()):
            s = summary_table(df); s.to_excel(xw, sheet_name=f"{tag[:24]} sum")
            c = compare(df)
            if len(c): c.to_excel(xw, sheet_name=f"{tag[:24]} test", index=False)
            s.to_csv(f"{out}/summary_{tag}.csv"); c.to_csv(f"{out}/tests_{tag}.csv", index=False)
            print(f"\n=== {tag}\n", s[["macro_f1", "macro_f1_sd", "pooled", "binary_f1", "far", "labels"]].round(4).to_string())
            if len(c): print(c.round(4).to_string(index=False))
    return data


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
