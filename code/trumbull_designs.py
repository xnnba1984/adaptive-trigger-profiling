"""Fixed short forms for the Trumbull data, in which each participant rated a different subset of the sounds.

outer_folds() gives the outer folds, stratified by group. fixed_orders() builds, for one participant, the fixed orders
on that participant's available sounds from 2,000 clipped draws of the fitted population model, for each penalty
lambda. The orders use incremental rank-1 Gaussian conditioning of the draws' conditional means. lambda = 0 gives the
accuracy-optimized fixed short form.
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

SEED = 20261201
LAMS = [0.0, 1.0, 2.0, 4.0, 8.0]
KS = [8, 12, 16, 24]
KMAX = 24
NDRAW = 2000
NINNER = 60
INNER_K = 5
MIN_AVAIL = 30
SHRINK = 0.3
NBOOT = 2000


def outer_folds(grp):
    rng = np.random.default_rng(SEED)
    folds = [[] for _ in range(10)]
    for g in np.unique(grp):
        ids = rng.permutation(np.where(grp == g)[0])
        for k, i in enumerate(ids):
            folds[k % 10].append(int(i))
    return folds


def fixed_orders(muA, SA, D, tau, tau_hi, lams, K):
    """Greedy fixed order per lam: minimize mean misclassification over the draws + lam * per-sound high-distress rate."""
    truth = D >= tau
    hi = (D >= tau_hi).mean(axis=0)
    a = D.shape[1]
    out = {}
    for lam in lams:
        M = np.tile(muA, (D.shape[0], 1))
        C = SA.copy()
        order = []
        free = np.ones(a, bool)
        for _ in range(K):
            best, bsc = None, np.inf
            for j in np.where(free)[0]:
                g = C[:, j] / (C[j, j] + E.NUG)
                Mj = M + np.outer(D[:, j] - M[:, j], g)
                S = order + [j]
                Mj[:, S] = D[:, S]
                sc = ((Mj >= tau) != truth).sum(axis=1).mean() + lam * hi[j]
                if sc < bsc - 1e-12:
                    best, bsc = int(j), sc
            j = best
            g = C[:, j] / (C[j, j] + E.NUG)
            M = M + np.outer(D[:, j] - M[:, j], g)
            C = C - np.outer(g, C[j, :])
            order.append(j)
            free[j] = False
            M[:, order] = D[:, order]
        out[lam] = order
    return out
