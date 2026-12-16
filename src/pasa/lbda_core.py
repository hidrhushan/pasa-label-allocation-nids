"""LBDA: Label-Budgeted Drift Adaptation for flow-based NIDS.

Components
  1. Label-free drift score: unbiased MMD^2 (RBF kernel, median heuristic) between the
     reference window R and the incoming window W_t, with a permutation-test threshold.
  2. Drift-proportional budget controller (token bucket): guarantees sum_t b_t <= B.
  3. Query selection: uncertainty (prediction margin) + novelty (distance to labelled
     memory), followed by farthest-first diversity over a candidate pool.
  4. Class-balanced replay memory and refit of the base learner.


"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- drift test
def _sq_dists(A, B):
    a2 = (A * A).sum(1)[:, None]
    b2 = (B * B).sum(1)[None, :]
    return np.maximum(a2 + b2 - 2.0 * A @ B.T, 0.0)


def mmd2_unbiased(K, n):
    """Unbiased MMD^2 from a joint kernel matrix K over [X; Y], |X| = n."""
    m = K.shape[0] - n
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    sxx = (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
    syy = (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
    return sxx + syy - 2.0 * Kxy.mean()


def mmd_permutation_test(X, Y, n_perm=200, alpha=0.01, rng=None, max_n=400):
    """Return (mmd2, threshold, p_value). Subsamples to max_n per side for O(n^2) cost."""
    rng = np.random.default_rng(rng)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    if len(Y) > max_n:
        Y = Y[rng.choice(len(Y), max_n, replace=False)]
    Z = np.vstack([X, Y])
    D = _sq_dists(Z, Z)
    med = np.median(D[np.triu_indices_from(D, 1)])
    gamma = 1.0 / max(med, 1e-12)
    K = np.exp(-gamma * D)
    n = len(X)
    stat = mmd2_unbiased(K, n)
    null = np.empty(n_perm)
    N = len(Z)
    for p in range(n_perm):
        idx = rng.permutation(N)
        null[p] = mmd2_unbiased(K[np.ix_(idx, idx)], n)
    pval = (1 + np.sum(null >= stat)) / (1 + n_perm)
    thr = np.quantile(null, 1 - alpha)
    return float(stat), float(thr), float(pval)


# ---------------------------------------------------------------- budget
@dataclass
class TokenBucket:
    """Drift-proportional label budget (v2, budget-matched).

    Tokens accrue at rho = B/T per window and are never discarded. In each window
        a_t = q*rho + (k_t - q*rho) * sigmoid(kappa * (s_t - 1)),   b_t = min(floor(a_t), floor(k_t), B - S)
    so quiet windows spend a trickle q*rho and a detected shift releases the saved tokens.
    In the final window all remaining tokens are spent, so S_T = B (up to rounding).
    v1 (token cap c*rho, burst cap b_max) is kept via legacy=True for the ablation that
    documents its under-spending.
    """
    total_budget: int
    n_windows: int
    b_min: int = 5
    b_max: int = 200
    kappa: float = 4.0
    cap_factor: float = 6.0
    quiet_frac: float = 0.25
    legacy: bool = False
    tokens: float = 0.0
    spent: int = 0
    t: int = 0

    def __post_init__(self):
        self.rate = self.total_budget / max(self.n_windows, 1)
        self.cap = self.cap_factor * self.rate

    def allocate(self, drift_ratio: float) -> int:
        self.t += 1
        sig = 1 / (1 + np.exp(-self.kappa * (drift_ratio - 1.0)))
        if self.legacy:
            self.tokens = min(self.tokens + self.rate, self.cap)
            want = self.b_min + (self.b_max - self.b_min) * sig
        else:
            self.tokens += self.rate
            q = self.quiet_frac * self.rate
            want = q + max(self.tokens - q, 0.0) * sig
            if self.t >= self.n_windows:        # last window: spend what is left
                want = self.tokens
        b = int(max(min(np.floor(self.tokens + 1e-9), np.floor(want + 1e-9), self.total_budget - self.spent), 0))
        self.tokens -= b
        self.spent += b
        return b


# ---------------------------------------------------------------- query selection
def select_queries(proba, Xs, Ms, b, lam=0.6, pool_factor=5, rng=None, eta=0.0):
    """Pick b indices from window. proba: (n, C) predicted probs; Xs: scaled window;
    Ms: scaled labelled memory. Score = lam*uncertainty + (1-lam)*novelty; then
    farthest-first traversal over the top pool_factor*b candidates for diversity."""
    n = len(Xs)
    if b <= 0 or n == 0:
        return np.array([], dtype=int)
    b = min(b, n)
    rng_ = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
    n_rand = int(round(eta * b))
    rand_idx = rng_.choice(n, n_rand, replace=False) if n_rand else np.array([], dtype=int)
    if n_rand >= b:
        return rand_idx
    keep = np.setdiff1d(np.arange(n), rand_idx)
    sub = select_queries(proba[keep], Xs[keep], Ms, b - n_rand, lam, pool_factor, rng_, eta=0.0) if n_rand else None
    if sub is not None:
        return np.concatenate([rand_idx, keep[sub]])
    srt = np.sort(proba, axis=1)
    margin = srt[:, -1] - (srt[:, -2] if proba.shape[1] > 1 else 0.0)
    unc = 1.0 - margin
    if len(Ms):
        mm = Ms if len(Ms) <= 2000 else Ms[rng_.choice(len(Ms), 2000, replace=False)]
        nov = np.sqrt(_sq_dists(Xs, mm).min(1))
        nov = nov / (nov.max() + 1e-12)
    else:
        nov = np.zeros(n)
    score = lam * unc + (1 - lam) * nov
    pool = np.argsort(-score)[: min(n, pool_factor * b)]
    P = Xs[pool]
    chosen = [int(np.argmax(score[pool]))]
    dmin = np.sqrt(_sq_dists(P, P[chosen]).ravel())
    while len(chosen) < b:
        nxt = int(np.argmax(dmin * (0.5 + score[pool])))  # coverage weighted by informativeness
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.sqrt(_sq_dists(P, P[[nxt]]).ravel()))
    return pool[np.array(chosen)]


# ---------------------------------------------------------------- memory
class BalancedMemory:
    """Class-balanced reservoir with per-class cap; recent samples preferred (FIFO per class)."""
    def __init__(self, per_class=2000):
        self.per_class = per_class
        self.X, self.y = {}, {}

    def add(self, X, y):
        for c in np.unique(y):
            xc = X[y == c]
            if c in self.X:
                self.X[c] = np.vstack([self.X[c], xc])[-self.per_class:]
            else:
                self.X[c] = xc[-self.per_class:]
            self.y[c] = np.full(len(self.X[c]), c)

    def data(self):
        if not self.X:
            return np.empty((0, 0)), np.empty(0)
        return np.vstack(list(self.X.values())), np.concatenate(list(self.y.values()))


def make_learner(seed):
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)


# ---------------------------------------------------------------- method
class LBDA:
    name = "LBDA (proposed)"

    def __init__(self, total_budget, n_windows, seed=0, alpha=0.01, n_perm=200,
                 lam=0.6, b_min=5, b_max=200, kappa=4.0, per_class=2000, use_drift=True,
                 use_novelty=True, use_diversity=True, eta=0.5, quiet_frac=0.25, legacy_budget=False):
        self.seed, self.alpha, self.n_perm, self.lam = seed, alpha, n_perm, lam
        self.bucket = TokenBucket(total_budget, n_windows, b_min, b_max, kappa,
                                  quiet_frac=quiet_frac, legacy=legacy_budget)
        self.eta = 0.0 if legacy_budget else eta
        self.mem = BalancedMemory(per_class)
        self.use_drift, self.use_novelty, self.use_diversity = use_drift, use_novelty, use_diversity
        self.rng = np.random.default_rng(seed)
        self.log = []

    def fit_initial(self, X, y):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.mem.add(Xs, y)
        self.ref = Xs[self.rng.choice(len(Xs), min(len(Xs), 2000), replace=False)]
        self._refit()

    def _refit(self):
        Xm, ym = self.mem.data()
        self.classes_ = np.unique(ym)
        if len(self.classes_) < 2:
            self.const = self.classes_[0]; self.model = None; return
        self.model = make_learner(self.seed).fit(Xm, ym); self.const = None

    def _proba(self, Xs):
        if self.model is None:
            return np.ones((len(Xs), 1))
        return self.model.predict_proba(Xs)

    def predict(self, X):
        Xs = self.scaler.transform(X)
        if self.model is None:
            return np.full(len(X), self.const)
        return self.model.predict(Xs)

    def update(self, X, oracle):
        """After predicting on window X, decide queries; oracle(idx) returns true labels."""
        Xs = self.scaler.transform(X)
        if self.use_drift:
            stat, thr, p = mmd_permutation_test(self.ref, Xs, self.n_perm, self.alpha, self.rng)
            ratio = stat / max(thr, 1e-12)
        else:
            stat = thr = p = np.nan; ratio = 1.0
        b = self.bucket.allocate(ratio)
        proba = self._proba(Xs)
        Xm, _ = self.mem.data()
        lam = self.lam if self.use_novelty else 1.0
        if self.use_diversity:
            idx = select_queries(proba, Xs, Xm if self.use_novelty else np.empty((0, Xs.shape[1])), b, lam,
                                 rng=self.rng, eta=self.eta)
        else:
            srt = np.sort(proba, 1); unc = 1 - (srt[:, -1] - (srt[:, -2] if proba.shape[1] > 1 else 0))
            n_r = int(round(self.eta * b)); r = self.rng.choice(len(Xs), n_r, replace=False) if n_r else np.array([], int)
            order = np.argsort(-unc); order = order[~np.isin(order, r)]
            idx = np.concatenate([r, order[: b - n_r]]).astype(int)
        drift = (not np.isnan(p)) and p <= self.alpha
        if len(idx):
            yq = oracle(idx)
            self.mem.add(Xs[idx], yq)
            self._refit()
        if drift:
            self.ref = Xs[self.rng.choice(len(Xs), min(len(Xs), 2000), replace=False)]
        self.log.append(dict(mmd2=stat, thr=thr, p=p, drift=drift, budget=b))
        return len(idx)
