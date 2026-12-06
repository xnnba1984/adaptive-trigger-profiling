"""Core engine for adaptive trigger profiling.

Each person rates m sounds. For a new person only K sounds are played. From those K ratings the engine predicts the
remaining ratings and classifies every sound as a personal trigger (rating >= tau) or not. Playing a sound that turns
out to be highly distressing (rating >= tau_hi) counts as a high-distress play.

Population model: a new person's ratings follow N(mu, Sigma), with mu and Sigma estimated from training persons
(shrinkage covariance). Prediction is Gaussian conditioning.

Strategies, all with the same prediction model (differences come only from which sounds are played):
  random        uniformly random order (averaged over draws)
  fixed_aopt    fixed order, greedy A-optimal under the prior (the best fixed design for squared error)
  fixed_emp     fixed order, greedy forward selection that maximizes classification accuracy on the training
                persons (the accuracy-optimized fixed short form)
  adapt_lse     adaptive: the next sound minimizes the expected number of misclassifications after observing it
  adapt_safe    adapt_lse plus a penalty lam * P(rating >= tau_hi) on the candidate

Under a Gaussian model the posterior covariance does not depend on the observed values. An adaptive design therefore
cannot beat the best fixed design for squared-error prediction. Its possible gains lie in value-dependent targets
(trigger classification) and in avoiding high-distress plays.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from sklearn.covariance import LedoitWolf

GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()
NUG = 1e-6


def fit_population(R: np.ndarray, shrink: float | None = None):
    """Mean and shrinkage covariance from training ratings R (n x m, NaN allowed)."""
    mu = np.nanmean(R, axis=0)
    X = np.where(np.isnan(R), mu, R)
    if shrink is None:
        lw = LedoitWolf().fit(X)
        S = lw.covariance_
    else:
        S0 = np.cov(X, rowvar=False)
        S = (1 - shrink) * S0 + shrink * np.diag(np.diag(S0))
    w, V = np.linalg.eigh((S + S.T) / 2)
    w = np.clip(w, 1e-6 * max(w.max(), 1e-12), None)
    return mu, (V * w) @ V.T


class Posterior:
    """Sequential Gaussian conditioning with rank-1 updates (noise-free observations + nugget)."""

    def __init__(self, mu, Sigma):
        self.m = mu.astype(float).copy()
        self.C = Sigma.astype(float).copy()
        self.obs = np.zeros(len(mu), bool)

    def observe(self, j, y):
        c = self.C[:, j].copy()
        k = c / (c[j] + NUG)
        self.m = self.m + k * (y - self.m[j])
        self.C = self.C - np.outer(k, c)
        self.m[j] = y
        self.C[j, :] = 0.0
        self.C[:, j] = 0.0
        self.obs[j] = True

    def sd(self):
        return np.sqrt(np.clip(np.diag(self.C), 0, None))


def misclass_prob(m, sd, tau):
    """Probability that the threshold classification of each sound is wrong (0 if known)."""
    out = np.zeros_like(m)
    pos = sd > 1e-9
    p = ndtr((m[pos] - tau) / sd[pos])
    out[pos] = np.minimum(p, 1 - p)
    return out


def expected_misclass_after(post: Posterior, tau):
    """For every unobserved candidate j: expected total misclassification after observing j."""
    m, C = post.m, post.C
    d = np.clip(np.diag(C), 0, None)
    cand = np.where(~post.obs & (d > 1e-9))[0]
    if len(cand) == 0:
        return cand, np.array([])
    Cj = C[:, cand]                                  # m x J
    dj = d[cand]                                     # J
    K = Cj / (dj + NUG)                              # m x J, gain of each sound when j observed
    var_new = np.clip(d[:, None] - Cj ** 2 / (dj + NUG), 0, None)   # m x J
    var_new[cand, np.arange(len(cand))] = 0.0                      # the candidate itself becomes known
    sd_new = np.sqrt(var_new)
    shift = K * np.sqrt(dj)                           # m x J, mean shift per unit z
    total = np.zeros(len(cand))
    for z, w in zip(GH_Z, GH_W):
        mn = m[:, None] + shift * z
        e = np.zeros_like(mn)
        pos = sd_new > 1e-9
        p = ndtr((mn[pos] - tau) / sd_new[pos])
        e[pos] = np.minimum(p, 1 - p)
        total += w * e.sum(axis=0)
    return cand, total


def greedy_aopt_order(Sigma, K):
    C = Sigma.copy()
    order = []
    for _ in range(K):
        d = np.diag(C).copy()
        d[order] = -np.inf
        gain = np.where(np.isfinite(d), (C ** 2).sum(axis=0) / (np.diag(C) + NUG), -np.inf)
        gain[order] = -np.inf
        j = int(np.argmax(gain))
        order.append(j)
        c = C[:, j].copy()
        C = C - np.outer(c, c) / (c[j] + NUG)
    return order


def predict_fixed(mu, Sigma, Rtr, S):
    """Conditional means for all rows of Rtr given columns S (vectorized)."""
    if len(S) == 0:
        return np.tile(mu, (Rtr.shape[0], 1))
    S = list(S)
    A = Sigma[:, S] @ np.linalg.solve(Sigma[np.ix_(S, S)] + NUG * np.eye(len(S)), np.eye(len(S)))
    M = mu[None, :] + (Rtr[:, S] - mu[S][None, :]) @ A.T
    M[:, S] = Rtr[:, S]
    return M


def greedy_emp_order(mu, Sigma, Rtr, tau, K):
    """Fixed order chosen to maximize training classification accuracy (strong fixed baseline)."""
    Rtr = np.where(np.isnan(Rtr), mu, Rtr)
    truth = Rtr >= tau
    order = []
    m = Rtr.shape[1]
    for _ in range(K):
        best, best_acc = None, -1
        for j in range(m):
            if j in order:
                continue
            M = predict_fixed(mu, Sigma, Rtr, order + [j])
            acc = ((M >= tau) == truth).mean()
            if acc > best_acc + 1e-12:
                best, best_acc = j, acc
        order.append(best)
    return order


def run_person(r, mu, Sigma, strategy, K, tau, tau_hi, order=None, lam=0.0, rng=None):
    """Present up to K sounds to one person with true ratings r; return per-step metrics."""
    post = Posterior(mu, Sigma)
    m = len(r)
    truth = r >= tau
    played = []
    rows = []
    for step in range(K + 1):
        if step > 0:
            if strategy not in ("random", "adapt_lse", "adapt_safe"):
                j = order[step - 1]
            elif strategy == "random":
                rest = np.where(~post.obs)[0]
                j = int(rng.choice(rest))
            elif strategy in ("adapt_lse", "adapt_safe"):
                cand, emc = expected_misclass_after(post, tau)
                if len(cand) == 0:
                    rest = np.where(~post.obs)[0]
                    j = int(rest[0])
                else:
                    score = emc.copy()
                    if strategy == "adapt_safe" and lam > 0:
                        sd = post.sd()[cand]
                        p_hi = ndtr((post.m[cand] - tau_hi) / np.maximum(sd, 1e-9))
                        score = score + lam * p_hi
                    j = int(cand[np.argmin(score)])
            else:
                raise ValueError(strategy)
            post.observe(j, r[j])
            played.append(j)
        pred = post.m
        cls = pred >= tau
        tp = int((cls & truth).sum())
        fp = int((cls & ~truth).sum())
        fn = int((~cls & truth).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
        top_true = set(np.argsort(-r)[:3])
        top_pred = set(np.argsort(-pred)[:3])
        rows.append({
            "K": step,
            "top3": len(top_true & top_pred) / 3.0,
            "acc": float((cls == truth).mean()),
            "f1": f1,
            "n_err": int((cls != truth).sum()),
            "rmse": float(np.sqrt(np.mean((pred - r) ** 2))),
            "exp_hi": int(sum(r[j] >= tau_hi for j in played)),
            "exp_trig": int(sum(r[j] >= tau for j in played)),
            "mean_played": float(np.mean([r[j] for j in played])) if played else np.nan,
        })
    return rows


def simulate_population(n, m, seed=0, scale=10.0):
    """Synthetic person x sound ratings with subtype heterogeneity (for testing the engine only)."""
    rng = np.random.default_rng(seed)
    n_cat = 5
    cat = rng.integers(0, n_cat, m)
    loud = rng.uniform(0, 1, m)
    sub = rng.choice(3, n, p=[0.35, 0.45, 0.20])      # 0 none, 1 misophonia-like, 2 loudness-driven
    R = np.zeros((n, m))
    for i in range(n):
        base = rng.normal(2.0, 0.8)
        cat_eff = rng.normal(0, 0.6, n_cat)
        if sub[i] == 1:
            k = rng.choice(n_cat, size=rng.integers(1, 3), replace=False)
            cat_eff[k] += rng.uniform(3, 6, len(k))
        loud_slope = rng.normal(1.0, 0.5) + (3.5 if sub[i] == 2 else 0.0)
        R[i] = base + cat_eff[cat] + loud_slope * loud + rng.normal(0, 0.8, m)
    return np.clip(R, 0, scale), {"cat": cat, "loud": loud, "sub": sub}
