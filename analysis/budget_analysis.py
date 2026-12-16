"""Budget-sensitivity analysis from saved per-window confusion matrices.
usage: python budget_analysis.py <results_dir>
Reads cm_<dataset>_v3_b<budget>__<method>__s<seed>.npz and writes
budget_sensitivity_3datasets_v3.csv and budget_blocktests_3datasets_v3.csv to <results_dir>.
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = sys.argv[1] if len(sys.argv) > 1 else 'results'
SL = {'Uniform_random': 'Uniform random', 'Hybrid_50_random_50_margin': 'Hybrid',
      'Adaptive_Random_Forest': 'ARF', 'LBDA_v2_prior_work': 'LBDA v2',
      'PASA_C_calibrated': 'PASA-C', 'PASA_CI_calibrated_informative_strata_post_hoc': 'PASA-CI'}

def mf1(C):
    tp = np.diag(C).astype(float); fp = C.sum(0) - tp; fn = C.sum(1) - tp
    pres = C.sum(1) > 0
    f = np.where(2*tp+fp+fn > 0, 2*tp/np.maximum(2*tp+fp+fn, 1), 0.0)
    return float(f[pres].mean())

cms = {}
for f in glob.glob(f'{R}/cm_*_v3_b*__*__s*.npz'):
    m = re.match(r'cm_(kyoto|unsw|cic2018)_v3_b(0\.25|0\.5|1)__(.+)__s(\d)\.npz$', os.path.basename(f))
    if not m or m.group(3) not in SL or int(m.group(4)) > 2:
        continue
    ds, b, slug, s = m.groups()
    cms[(ds, b, SL[slug], int(s))] = np.load(f)['window_cms'].astype(np.int64)

rows, tests = [], []
for ds in ['kyoto', 'unsw', 'cic2018']:
    for b in ['0.25', '0.5', '1']:
        blk = {}
        for meth in SL.values():
            W = [cms[(ds, b, meth, s)] for s in range(3) if (ds, b, meth, s) in cms]
            if not W:
                continue
            per = [mf1(w.sum(0)) for w in W]
            rows.append(dict(dataset=ds, budget_pct=float(b), method=meth, n_seeds=len(W),
                             pooled_macro_f1_mean=np.mean(per),
                             pooled_macro_f1_sd=np.std(per, ddof=1) if len(per) > 1 else np.nan))
            if len(W) == 3:
                S = np.sum(W, axis=0)
                blk[meth] = np.array([mf1(S[5*k:5*k+5].sum(0)) for k in range(9)])
        for ref in ['Hybrid', 'PASA-C']:
            if ref not in blk:
                continue
            fam = []
            for meth, v in blk.items():
                if meth == ref:
                    continue
                d = v - blk[ref]
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                fam.append(dict(dataset=ds, budget_pct=float(b), method=meth, reference=ref,
                                mean_block_diff=d.mean(), block_wins=int((d > 0).sum()), p_raw=p))
            ps = np.array([x['p_raw'] for x in fam]); o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0
            for i, j in enumerate(o):
                run = max(run, min(1.0, (k - i) * ps[j])); adj[j] = run
            for x, a in zip(fam, adj):
                x['p_holm'] = a
            tests += fam

pd.DataFrame(rows).to_csv(f'{R}/budget_sensitivity_3datasets_v3.csv', index=False)
pd.DataFrame(tests).to_csv(f'{R}/budget_blocktests_3datasets_v3.csv', index=False)
