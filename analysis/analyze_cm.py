"""Primary analysis for v3 results: pooled macro-F1 computed from per-window confusion matrices.
usage: python analyze_cm.py <results_dir> <out_dir> [tag_prefix]

* Per (dataset, method): pooled-stream macro-F1 per seed (mean, sd) and per 5-window block with
  confusion matrices summed over seeds.
* Paired comparison of a reference method with every other method: Wilcoxon signed-rank on
  the 9-10 block values, Holm correction, and a moving-block bootstrap CI (block length 5) of the
  difference in stream-level pooled macro-F1 (seeds summed).
"""
import sys, glob, os, re, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon


def pooled_f1(C):
    tp = np.diag(C).astype(float); fp = C.sum(0) - tp; fn = C.sum(1) - tp
    present = C.sum(1) > 0
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float(f1[present].mean()) if present.any() else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def load(res, tag):
    """returns {method: array (seeds, windows, C, C)}"""
    out = {}
    for f in glob.glob(f"{res}/cm_{tag}__*__s*.npz"):
        z = np.load(f, allow_pickle=True); m = str(z["method"])
        out.setdefault(m, {})[int(z["seed"])] = z["window_cms"]
    return {m: np.stack([v[s] for s in sorted(v)]) for m, v in out.items()}


def analyse(res, tag, ref, L=5, B=3000, seed=0):
    cms = load(res, tag)
    if not cms: return None, None
    rows = []
    for m, A in cms.items():
        per_seed = [pooled_f1(A[s].sum(0)) for s in range(A.shape[0])]
        rows.append(dict(method=m, seeds=A.shape[0], pooled_mean=np.mean(per_seed), pooled_sd=np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan,
                         pooled_all_seeds=pooled_f1(A.sum((0, 1)))))
    summ = pd.DataFrame(rows).sort_values("pooled_mean", ascending=False)
    tests = []
    if ref in cms:
        R = cms[ref]; nW = R.shape[1]; nb = nW // L; rng = np.random.default_rng(seed)
        for m, A in cms.items():
            if m == ref or m.startswith("Full labels"): continue
            k = min(R.shape[0], A.shape[0]); Rs, As = R[:k].sum(0), A[:k].sum(0)   # sum over common seeds
            bd = np.array([pooled_f1(Rs[b*L:(b+1)*L].sum(0)) - pooled_f1(As[b*L:(b+1)*L].sum(0)) for b in range(nb)])
            p = wilcoxon(bd).pvalue if np.any(bd != 0) else 1.0
            starts = np.arange(nW - L + 1); diffs = np.empty(B)
            for i in range(B):
                idx = np.concatenate([np.arange(s, s + L) for s in rng.choice(starts, int(np.ceil(nW / L)))])[:nW]
                diffs[i] = pooled_f1(Rs[idx].sum(0)) - pooled_f1(As[idx].sum(0))
            d0 = pooled_f1(Rs.sum(0)) - pooled_f1(As.sum(0))
            tests.append(dict(comparison=f"{ref} - {m}", seeds=k, diff=d0, ci_low=np.percentile(diffs, 2.5),
                              ci_high=np.percentile(diffs, 97.5), blocks_better=int((bd > 0).sum()), blocks=nb, p=p))
        tests = pd.DataFrame(tests)
        if len(tests): tests["p_holm"] = holm(tests.p)
    return summ, tests


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    tags = sorted({re.match(r"cm_(.+?)__", os.path.basename(f)).group(1) for f in glob.glob(f"{res}/cm_*__*.npz")})
    with pd.ExcelWriter(f"{out}/Results_pooled.xlsx") as xw:
        for tag in tags:
            for ref in ["PASA-C (calibrated)", "PASA-CI (calibrated, informative strata; post-hoc)"]:
                s, t = analyse(res, tag, ref)
                if s is None: continue
                short = "C" if ref.startswith("PASA-C ") else "CI"
                s.to_excel(xw, sheet_name=f"{tag[:22]} sum", index=False)
                if t is not None and len(t): t.to_excel(xw, sheet_name=f"{tag[:20]} {short}", index=False)
                print(f"\n=== {tag} (ref {short})\n", s.round(4).to_string(index=False))
                if t is not None and len(t): print(t.round(4).to_string(index=False))
