"""Prequential (test-then-query) protocol, metrics and a controllable synthetic stream."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, balanced_accuracy_score, average_precision_score


def window_metrics(y, yp, benign, attack_score=None):
    labels = np.unique(np.concatenate([y, yp]))
    out = dict(macro_f1=f1_score(y, yp, labels=labels, average="macro", zero_division=0),
               bal_acc=balanced_accuracy_score(y, yp) if len(np.unique(y)) > 1 else np.nan)
    yb, pb = (y != benign).astype(int), (yp != benign).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb, pb, labels=[0, 1]).ravel()
    out.update(binary_f1=f1_score(yb, pb, zero_division=0),
               far=fp / (fp + tn) if (fp + tn) else np.nan,
               detection_rate=tp / (tp + fn) if (tp + fn) else np.nan,
               pr_auc=average_precision_score(yb, attack_score) if (attack_score is not None and 0 < yb.sum() < len(yb)) else np.nan,
               n_classes_true=len(np.unique(y)), benign_share=float(np.mean(y == benign)))
    return out


def run_stream(model, windows, benign, n_classes):
    """windows: list of (X, y) in time order; W0 is the only fully labelled window."""
    X0, y0 = windows[0]
    t0 = time.time(); model.fit_initial(X0, y0)
    rows, used = [], 0
    C = np.zeros((n_classes, n_classes), np.int64)
    cms = []
    for t, (X, y) in enumerate(windows[1:], start=1):
        tp = time.time()
        cls, P = model.predict_proba(X)
        if P is None:
            yp = model.predict(X); score = None
        else:
            yp = cls[P.argmax(1)]
            score = 1 - P[:, list(cls).index(benign)] if benign in list(cls) else np.ones(len(X))
        m = window_metrics(y, yp, benign, score)
        cm_t = confusion_matrix(y, yp, labels=np.arange(n_classes))
        C += cm_t; cms.append(cm_t.astype(np.int32))
        n_q = model.update(X, lambda idx, y=y: y[idx])
        used += n_q
        m.update(window=t, labels_window=n_q, labels_used=used, seconds=time.time() - tp,
                 est_benign_prior=(float(model.pi_t[list(cls).index(benign)]) if (P is not None and getattr(model, "pi_t", None) is not None and benign in list(cls) and len(model.pi_t) == len(cls)) else np.nan))
        rows.append(m)
    df = pd.DataFrame(rows)
    df.attrs["pooled_cm"] = C
    df.attrs["window_cms"] = np.stack(cms)
    df.attrs["runtime_s"] = time.time() - t0
    return df


def pooled_macro_f1(C):
    tp = np.diag(C).astype(float); fp = C.sum(0) - tp; fn = C.sum(1) - tp
    present = C.sum(1) > 0
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return float(f1[present].mean())


def synthetic_stream(n_windows=40, per_window=2000, d=16, label_shift=1.0, cond_shift=1.0,
                     new_class_at=25, seed=0):
    """Four regimes of 10 windows. label_shift scales class-mix swings (0 = none, 1 = Kyoto-like
    0.1-0.8 benign share); cond_shift scales class-conditional feature drift; a new attack class
    appears at new_class_at (set None to disable)."""
    rng = np.random.default_rng(seed)
    base = {c: rng.normal(0, 2.0, d) for c in range(4)}
    benign_share = np.array([0.8, 0.15, 0.6, 0.12])
    benign_share = 0.45 + label_shift * (benign_share - 0.45)
    windows, changes = [], []
    for t in range(n_windows):
        reg = min(t // 10, 3)
        if t and t % 10 == 0: changes.append(t)
        k = 4 if (new_class_at is not None and t >= new_class_at) else 3
        a = 1 - benign_share[reg]
        p = np.array([benign_share[reg], a * 0.6, a * 0.4]) if k == 3 else \
            np.r_[benign_share[reg], a * np.array([0.45, 0.25, 0.30])]
        y = rng.choice(k, per_window, p=p / p.sum())
        mu = {c: base[c] + cond_shift * reg * 0.6 * np.r_[1.0, -1.0, np.zeros(d - 2)] * (1 if c else 0.3) for c in base}
        X = np.vstack([mu[c] + rng.normal(0, 1.6, d) for c in y])
        windows.append((X, y))
    return windows, changes
