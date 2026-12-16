"""Budgeted adaptation strategies for flow-based NIDS under drift.

All memory-based strategies share one base learner, one class-balanced replay memory and one
label ledger, so the only thing that differs between them is how the analyst budget is
allocated over time and which flows are sent to the analyst.

PASA (Prior-Aware, Shift-decomposed Allocation) - the method studied in this paper:
  1. label-free class-prior re-estimation on each incoming window (EM; Saerens et al., 2002)
     and posterior adjustment, which costs no labels;
  2. a residual-shift test: kernel MMD between the window and a labelled reference that is
     resampled to the estimated new class mix, so a pure change of class mix does not count
     as drift;
  3. a full-spend token-bucket controller driven by the residual-shift statistic;
  4. prior-stratified query sampling (square-root allocation over estimated classes), with a
     small novelty share when residual shift is significant.
"""
from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler
from .lbda_core import (mmd_permutation_test, TokenBucket, BalancedMemory, make_learner,
                        select_queries, _sq_dists)


# ------------------------------------------------------------------ ledger
class Ledger:
    """Single source of truth for label consumption. Every strategy must call spend()."""
    def __init__(self, budget):
        self.budget, self.used, self.per_window = int(budget), 0, []

    def spend(self, n):
        n = int(max(0, min(n, self.budget - self.used)))
        self.used += n
        return n

    def close_window(self, n):
        self.per_window.append(int(n))


# ------------------------------------------------------------------ label shift estimation
def em_prior(P, src_prior, init=None, iters=200, tol=1e-6, floor=1e-4):
    """Saerens-Latinne-Decaestecker EM for the target class prior.
    P: (n, C) source-model posteriors; src_prior: (C,) class prior of the training memory."""
    src = np.clip(src_prior, floor, None); src = src / src.sum()
    pi = src.copy() if init is None else np.clip(init, floor, None) / np.clip(init, floor, None).sum()
    for _ in range(iters):
        W = P * (pi / src)[None, :]
        W /= W.sum(1, keepdims=True) + 1e-12
        new = np.clip(W.mean(0), floor, None); new /= new.sum()
        if np.abs(new - pi).max() < tol:
            pi = new; break
        pi = new
    return pi


def fit_bcts(P, y_idx, C, floor=1e-6):
    """Bias-corrected temperature scaling (Alexandari et al., 2020): softmax(log P / T + b),
    fitted by minimising NLL on out-of-fold posteriors."""
    from scipy.optimize import minimize
    L = np.log(np.clip(P, floor, 1.0))
    def nll(theta):
        T = np.exp(theta[0]); b = np.r_[0.0, theta[1:]]
        Z = L / T + b[None, :]; Z -= Z.max(1, keepdims=True)
        lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
        return -lp[np.arange(len(y_idx)), y_idx].mean()
    r = minimize(nll, np.zeros(C), method="L-BFGS-B")
    return np.exp(r.x[0]), np.r_[0.0, r.x[1:]]


def apply_bcts(P, T, b, floor=1e-6):
    Z = np.log(np.clip(P, floor, 1.0)) / T + b[None, :]; Z -= Z.max(1, keepdims=True)
    E = np.exp(Z); return E / E.sum(1, keepdims=True)


def adjust(P, src_prior, tgt_prior, floor=1e-4):
    src = np.clip(src_prior, floor, None); src = src / src.sum()
    W = P * (tgt_prior / src)[None, :]
    return W / (W.sum(1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ base class
class MemoryStrategy:
    """Shared learner + memory. Subclasses implement choose(Xs, proba) -> indices."""
    name = "base"
    prior_correction = False
    calibrate = False          # BCTS on out-of-fold memory posteriors before EM

    def __init__(self, budget, n_windows, seed=0, per_class=2000, all_classes=None):
        self.ledger = Ledger(budget)
        self.n_windows = n_windows
        self.seed, self.rng = seed, np.random.default_rng(seed)
        self.mem = BalancedMemory(per_class)
        self.all_classes = all_classes
        self.pi_t = None
        self.log = []

    # --- learner
    def fit_initial(self, X, y):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.mem.add(Xs, y)
        self.ref = Xs[self.rng.choice(len(Xs), min(len(Xs), 2000), replace=False)]
        self._refit()

    def _refit(self):
        Xm, ym = self.mem.data()
        self.classes_ = np.unique(ym)
        cnt = np.array([(ym == c).sum() for c in self.classes_], float)
        self.src_prior = cnt / cnt.sum()
        if len(self.classes_) < 2:
            self.model = None; return
        self.model = make_learner(self.seed).fit(Xm, ym)
        self.cal = None
        if self.calibrate and self.prior_correction:
            self._fit_calibration(Xm, ym)

    def _fit_calibration(self, Xm, ym, k=3):
        """Out-of-fold posteriors on the labelled memory -> BCTS parameters. The calibrated
        out-of-fold prior is the source prior that EM must use."""
        from sklearn.model_selection import StratifiedKFold
        from sklearn.ensemble import HistGradientBoostingClassifier
        cls = self.classes_; idx = np.searchsorted(cls, ym)
        if np.bincount(idx).min() < k: return
        P = np.zeros((len(ym), len(cls)))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=self.seed).split(Xm, idx):
            m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=self.seed).fit(Xm[tr], ym[tr])
            pp = m.predict_proba(Xm[te]); Pf = np.zeros((len(te), len(cls)))
            Pf[:, np.searchsorted(cls, m.classes_)] = pp; P[te] = Pf
        T, b = fit_bcts(P, idx, len(cls))
        self.cal = (T, b)
        self.src_prior = apply_bcts(P, T, b).mean(0)

    def _proba_src(self, Xs):
        if self.model is None:
            return np.ones((len(Xs), 1))
        return self.model.predict_proba(Xs)

    def predict_proba(self, X):
        """Returns (classes, posterior) used for the window's predictions (before any label)."""
        Xs = self.scaler.transform(X)
        P = self._proba_src(Xs)
        if self.prior_correction and getattr(self, "cal", None) is not None:
            P = apply_bcts(P, *self.cal)
        if self.prior_correction and P.shape[1] > 1:
            self.pi_t = em_prior(P, self.src_prior)
            P = adjust(P, self.src_prior, self.pi_t)
        else:
            self.pi_t = P.mean(0)
        self._last = (Xs, P)
        return self.classes_, P

    def predict(self, X):
        cls, P = self.predict_proba(X)
        return cls[P.argmax(1)]

    # --- update (after the window has been scored)
    def update(self, X, oracle):
        Xs, P = self._last
        b = self.allocate(Xs, P)
        b = self.ledger.spend(b)
        idx = self.choose(Xs, P, b) if b > 0 else np.array([], int)
        idx = np.asarray(idx, int)[:b]
        if len(idx):
            self.mem.add(Xs[idx], oracle(idx))
            self._refit()
        self.after_update(Xs)
        self.ledger.close_window(len(idx))
        return len(idx)

    # defaults: uniform allocation
    def allocate(self, Xs, P):
        remaining_w = self.n_windows - len(self.ledger.per_window)
        return int(np.floor((self.ledger.budget - self.ledger.used) / max(remaining_w, 1)))

    def after_update(self, Xs):
        pass


# ------------------------------------------------------------------ baselines
class Static(MemoryStrategy):
    name = "Static"
    def allocate(self, Xs, P): return 0
    def choose(self, Xs, P, b): return []


class StaticEM(Static):
    name = "Static + EM prior correction"
    prior_correction = True


class StaticEMCal(StaticEM):
    name = "Static + calibrated EM"
    calibrate = True


class RandomRetrain(MemoryStrategy):
    name = "Uniform random"
    def choose(self, Xs, P, b):
        return self.rng.choice(len(Xs), min(b, len(Xs)), replace=False)


class RandomRetrainEM(RandomRetrain):
    name = "Uniform random + EM"
    prior_correction = True


class RandomRetrainEMCal(RandomRetrainEM):
    name = "Uniform random + calibrated EM"
    calibrate = True


class UncertaintyAL(MemoryStrategy):
    name = "Margin uncertainty"
    def choose(self, Xs, P, b):
        s = np.sort(P, 1); unc = 1 - (s[:, -1] - (s[:, -2] if P.shape[1] > 1 else 0))
        return np.argsort(-unc)[:b]


class HybridAL(MemoryStrategy):
    """Half random, half margin uncertainty (a standard robust AL default)."""
    name = "Hybrid (50% random + 50% margin)"
    def choose(self, Xs, P, b):
        r = self.rng.choice(len(Xs), b // 2, replace=False)
        s = np.sort(P, 1); unc = 1 - (s[:, -1] - (s[:, -2] if P.shape[1] > 1 else 0))
        rest = [i for i in np.argsort(-unc) if i not in set(r)][: b - len(r)]
        return np.concatenate([r, np.array(rest, int)])


class DriftRateUniform(MemoryStrategy):
    """Raw (unconditional) MMD shift sets HOW MANY labels; uniform sampling sets WHICH
    (the design recommended by Azizi et al. for IoT device identification)."""
    name = "Raw-drift rate + uniform"
    alpha, n_perm, quiet_frac, kappa = 0.01, 200, 0.25, 4.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.bucket = TokenBucket(self.ledger.budget, self.n_windows, kappa=self.kappa, quiet_frac=self.quiet_frac)

    def shift_ratio(self, Xs, P):
        stat, thr, p = mmd_permutation_test(self.ref, Xs, self.n_perm, self.alpha, self.rng)
        self._p = p
        return stat / max(thr, 1e-12), p

    def allocate(self, Xs, P):
        ratio, p = self.shift_ratio(Xs, P)
        self.log.append(dict(ratio=ratio, p=p))
        return self.bucket.allocate(ratio)

    def choose(self, Xs, P, b):
        return self.rng.choice(len(Xs), min(b, len(Xs)), replace=False)

    def after_update(self, Xs):
        if self._p <= self.alpha:
            self.ref = Xs[self.rng.choice(len(Xs), min(len(Xs), 2000), replace=False)]


class LBDAv2(DriftRateUniform):
    """Original LBDA (repaired v2 controller): raw MMD trigger, uncertainty+novelty+diversity
    selection with a random share eta = 0.25."""
    name = "LBDA (v2, prior work)"
    quiet_frac = 0.5

    def choose(self, Xs, P, b):
        Xm, _ = self.mem.data()
        return select_queries(P, Xs, Xm, b, lam=0.6, rng=self.rng, eta=0.25)


# ------------------------------------------------------------------ proposed
class PASA(DriftRateUniform):
    """Prior-Aware, Shift-decomposed Allocation."""
    name = "PASA (proposed)"
    prior_correction = True
    novelty_share = 0.2
    strat_power = 0.5
    use_residual = True
    use_strat = True
    use_novelty = True

    def residual_shift(self, Xs):
        """MMD between the window and a labelled memory sample drawn with the estimated target
        class mix: if the window differs from the source only by its class mix, the two samples
        have the same distribution and the test stays quiet."""
        Xm, ym = self.mem.data()
        cls = self.classes_
        pi = self.pi_t if self.pi_t is not None and len(self.pi_t) == len(cls) else np.ones(len(cls)) / len(cls)
        n = min(400, len(Xs))
        counts = self.rng.multinomial(n, pi / pi.sum())
        parts = []
        for c, k in zip(cls, counts):
            pool = np.where(ym == c)[0]
            if k and len(pool):
                parts.append(Xm[self.rng.choice(pool, k, replace=len(pool) < k)])
        R = np.vstack(parts) if parts else Xm[self.rng.choice(len(Xm), n)]
        return mmd_permutation_test(R, Xs, self.n_perm, self.alpha, self.rng)

    def shift_ratio(self, Xs, P):
        if not self.use_residual:
            return super().shift_ratio(Xs, P)
        stat, thr, p = self.residual_shift(Xs)
        self._p = p
        return stat / max(thr, 1e-12), p

    def choose(self, Xs, P, b):
        b = min(b, len(Xs))
        chosen = []
        if self.use_novelty and self._p <= self.alpha and b > 1:
            k = int(round(self.novelty_share * b))
            Xm, _ = self.mem.data()
            mm = Xm if len(Xm) <= 2000 else Xm[self.rng.choice(len(Xm), 2000, replace=False)]
            d = np.sqrt(_sq_dists(Xs, mm).min(1))
            chosen = list(np.argsort(-d)[:k])
        rest = b - len(chosen)
        avail = np.setdiff1d(np.arange(len(Xs)), chosen)
        if not self.use_strat:
            return np.concatenate([chosen, self.rng.choice(avail, rest, replace=False)]).astype(int)
        yhat = P[avail].argmax(1)
        groups = [avail[yhat == j] for j in range(P.shape[1])]
        w = np.array([self.pi_t[j] ** self.strat_power if len(g) else 0.0 for j, g in enumerate(groups)])
        if w.sum() == 0:
            return np.concatenate([chosen, self.rng.choice(avail, rest, replace=False)]).astype(int)
        alloc = np.floor(rest * w / w.sum()).astype(int)
        alloc = np.minimum(alloc, [len(g) for g in groups])
        # hand out what is left, largest remainder first, respecting group sizes
        left = rest - alloc.sum()
        order = np.argsort(-(rest * w / w.sum() - alloc))
        for j in np.r_[order, order]:
            if left <= 0: break
            if alloc[j] < len(groups[j]): alloc[j] += 1; left -= 1
        pick = [self.rng.choice(g, a, replace=False) for g, a in zip(groups, alloc) if a > 0]
        out = np.concatenate([np.array(chosen, int)] + pick) if pick else np.array(chosen, int)
        if len(out) < b:  # fill with random from what is left
            more = np.setdiff1d(np.arange(len(Xs)), out)
            out = np.concatenate([out, self.rng.choice(more, b - len(out), replace=False)])
        return out.astype(int)


def pasa_variant(name, **flags):
    return type(name.replace(" ", "_").replace("-", "_"), (PASA,), {"name": name, **flags})


ABLATIONS = [
    pasa_variant("PASA w/o prior correction", prior_correction=False),
    pasa_variant("PASA w/o residual test (raw MMD)", use_residual=False),
    pasa_variant("PASA w/o stratification", use_strat=False),
    pasa_variant("PASA w/o novelty share", use_novelty=False),
    pasa_variant("PASA, linear stratification", strat_power=1.0),
]


# ------------------------------------------------------------------ ARF (budgeted, fair init)
class ARFBudget:
    name = "Adaptive Random Forest"

    def __init__(self, budget, n_windows, seed=0, **_):
        from river import forest
        self.ledger = Ledger(budget); self.n_windows = n_windows
        self.rng = np.random.default_rng(seed)
        self.model = forest.ARFClassifier(n_models=10, seed=seed)

    def _d(self, x): return {i: float(v) for i, v in enumerate(x)}

    def fit_initial(self, X, y):          # same labelled W0 as every other method
        self.scaler = StandardScaler().fit(X); Xs = self.scaler.transform(X)
        for i in self.rng.permutation(len(X)):
            self.model.learn_one(self._d(Xs[i]), y[i])
        vals, cnt = np.unique(y, return_counts=True); self.default = vals[cnt.argmax()]

    def predict(self, X):
        Xs = self.scaler.transform(X)
        out = [self.model.predict_one(self._d(x)) for x in Xs]
        return np.array([self.default if o is None else o for o in out])

    def predict_proba(self, X):
        return None, None

    def update(self, X, oracle):
        remaining_w = self.n_windows - len(self.ledger.per_window)
        b = self.ledger.spend(int(np.floor((self.ledger.budget - self.ledger.used) / max(remaining_w, 1))))
        idx = self.rng.choice(len(X), min(b, len(X)), replace=False) if b else np.array([], int)
        if len(idx):
            Xs = self.scaler.transform(X[idx]); y = oracle(idx)
            for x, t in zip(Xs, y): self.model.learn_one(self._d(x), t)
        self.ledger.close_window(len(idx)); return len(idx)


class FullLabels(MemoryStrategy):
    name = "Full labels (reference)"
    def allocate(self, Xs, P): return len(Xs)
    def update(self, X, oracle):
        Xs, P = self._last
        idx = np.arange(len(Xs)); self.mem.add(Xs, oracle(idx)); self._refit()
        self.ledger.close_window(len(idx)); return len(idx)


MAIN = [Static, StaticEM, RandomRetrain, RandomRetrainEM, UncertaintyAL, HybridAL,
        DriftRateUniform, LBDAv2, ARFBudget, PASA]


# ------------------------------------------------------------------ PASA with calibrated EM (revision)
class PASAC(PASA):
    """PASA with bias-corrected temperature scaling before EM (pre-registered design + the
    calibration step that label-shift estimation requires; Alexandari et al., 2020)."""
    name = "PASA-C (calibrated)"
    calibrate = True


class PASACI(PASAC):
    """Post-hoc variant (designed after the interim Kyoto/UNSW runs, evaluated as such):
    prior-stratified allocation, but within each stratum the LBDA informativeness rule
    (uncertainty + novelty + diversity) instead of random choice."""
    name = "PASA-CI (calibrated, informative strata; post-hoc)"

    def choose(self, Xs, P, b):
        b = min(b, len(Xs))
        yhat = P.argmax(1)
        w = np.array([self.pi_t[j] ** self.strat_power if (yhat == j).any() else 0.0 for j in range(P.shape[1])])
        if w.sum() == 0:
            return super().choose(Xs, P, b)
        alloc = np.floor(b * w / w.sum()).astype(int)
        for j in np.argsort(-(b * w / w.sum() - alloc))[: b - alloc.sum()]: alloc[j] += 1
        Xm, _ = self.mem.data(); out = []
        for j, a in enumerate(alloc):
            g = np.where(yhat == j)[0]
            if a <= 0 or len(g) == 0: continue
            sel = select_queries(P[g], Xs[g], Xm, min(a, len(g)), lam=0.6, rng=self.rng, eta=0.25)
            out.extend(g[sel])
        out = np.array(out, int)
        if len(out) < b:
            more = np.setdiff1d(np.arange(len(Xs)), out)
            out = np.r_[out, self.rng.choice(more, b - len(out), replace=False)]
        return out[:b]


MAIN_V3 = [StaticEMCal, RandomRetrainEMCal, PASAC, PASACI]
ABLATIONS_V3 = [type(c.__name__ + "C", (c,), {"name": c.name.replace("PASA", "PASA-C"), "calibrate": c.prior_correction})
                for c in ABLATIONS]
