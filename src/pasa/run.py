"""Experiment runner.

python -m pasa.run --dataset kyoto --path DIR --windows 50 --budget-frac 0.005 --seeds 0 1 2 3 4 --out OUT
Writes per_window_<tag>.csv (one row per method x seed x window), ledger_<tag>.csv and meta_<tag>.json.
"""
from __future__ import annotations
import argparse, json, os, re, time
import numpy as np
import pandas as pd
from . import data as D
from .methods import MAIN, ABLATIONS, FullLabels, MAIN_V3, ABLATIONS_V3
from .protocol import run_stream, pooled_macro_f1, synthetic_stream


def load(name, path, target):
    if name == "kyoto":
        X, y, cols, meta = D.load_kyoto(path, per_year=target // 10)
    elif name == "unsw":
        X, y, cols, meta = D.load_unsw(path, target)
    elif name in ("cic2017", "cic2018"):
        X, y, cols, meta = D.load_cic(path, target)
    else:
        raise ValueError(name)
    return X, y, cols, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--path", default="")
    ap.add_argument("--target", type=int, default=1_000_000)
    ap.add_argument("--windows", type=int, default=50)
    ap.add_argument("--budget-frac", type=float, default=0.005)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--methods", default="main", help="main | ablation | all | names separated by |")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--synthetic-ls", type=float, default=1.0)
    ap.add_argument("--synthetic-cs", type=float, default=1.0)
    ap.add_argument("--out", default="results"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    if a.dataset == "synthetic":
        W, _ = synthetic_stream(label_shift=a.synthetic_ls, cond_shift=a.synthetic_cs, seed=0)
        classes, benign = np.arange(4), 0; meta = {}
    else:
        X, y_raw, cols, meta = load(a.dataset, a.path, a.target)
        W, classes, benign = D.to_windows(X, y_raw, a.windows)
        print(f"[pasa] {a.dataset}: {len(X)} flows, {X.shape[1]} features, {len(classes)} classes, benign={classes[benign]}", flush=True)
    n_eval = int(sum(len(w[1]) for w in W[1:]))
    B = int(round(a.budget_frac * n_eval)); T = len(W) - 1
    comp = [float(np.mean(w[1] == benign)) for w in W]
    single = float(np.mean([len(np.unique(w[1])) == 1 for w in W]))
    print(f"[pasa] windows={len(W)} eval_flows={n_eval} budget={B} single-class windows={single:.0%}", flush=True)

    ALL = MAIN + ABLATIONS + MAIN_V3 + ABLATIONS_V3
    pool = {"main": MAIN, "ablation": ABLATIONS, "all": ALL, "main_v3": MAIN_V3,
            "ablation_v3": ABLATIONS_V3, "main+v3": MAIN + MAIN_V3,
            "all_main": [m for m in MAIN if m.name not in ("Static + EM prior correction", "Uniform random + EM")] + MAIN_V3}.get(a.methods)
    if pool is None:
        names = set(a.methods.split("|")); pool = [m for m in ALL if m.name in names]
    tag = f"{a.dataset}{a.tag}"
    rows, ledgers, done = [], [], set()
    pw_file = f"{a.out}/per_window_{tag}.csv"
    if os.path.exists(pw_file):                       # resume: keep finished (method, seed) runs
        old = pd.read_csv(pw_file); rows.append(old)
        done = set(zip(old.method, old.seed))
        if os.path.exists(f"{a.out}/ledger_{tag}.csv"):
            ledgers = pd.read_csv(f"{a.out}/ledger_{tag}.csv").to_dict("records")
        print(f"[pasa] resuming: {len(done)} runs already done", flush=True)
    for s in a.seeds:
        if a.dataset == "synthetic":                  # a fresh synthetic stream per seed
            W, _ = synthetic_stream(label_shift=a.synthetic_ls, cond_shift=a.synthetic_cs, seed=s)
        todo = list(pool) + ([FullLabels] if a.oracle and s == a.seeds[0] else [])
        for M in todo:
            if (M.name, s) in done: continue
            m = M(10**12 if M is FullLabels else B, T, seed=s)
            t0 = time.time()
            df = run_stream(m, W, benign, len(classes))
            df["method"], df["seed"] = M.name, s
            df["pooled_macro_f1"] = pooled_macro_f1(df.attrs["pooled_cm"])
            df["runtime_s"] = df.attrs["runtime_s"]
            slug = re.sub(r"[^A-Za-z0-9]+", "_", M.name).strip("_")
            np.savez_compressed(f"{a.out}/cm_{tag}__{slug}__s{s}.npz", window_cms=df.attrs["window_cms"], method=M.name, seed=s)
            df.attrs = {}
            rows.append(df)
            ledgers.append(dict(method=M.name, seed=s, budget=B if M is not FullLabels else np.nan,
                                labels_used=int(df.labels_used.iloc[-1])))
            print(f"seed {s} | {M.name:38s} mF1={df.macro_f1.mean():.4f} pooled={df.pooled_macro_f1.iloc[0]:.4f} "
                  f"labels={int(df.labels_used.iloc[-1])} ({time.time()-t0:.0f}s)", flush=True)
            pd.concat(rows).to_csv(pw_file, index=False)
            pd.DataFrame(ledgers).to_csv(f"{a.out}/ledger_{tag}.csv", index=False)
    json.dump(dict(dataset=a.dataset, n_windows=len(W), eval_flows=n_eval, budget=B, budget_frac=a.budget_frac,
                   seeds=a.seeds, classes=[str(c) for c in classes], benign=str(classes[benign]),
                   benign_share_per_window=comp, single_class_window_frac=single, code_version="pasa-1.0"),
              open(f"{a.out}/meta_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
