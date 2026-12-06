"""Maximum-likelihood factor-analytic covariance Sigma = L L' + diag(psi), fitted to a covariance matrix S by
EM (Rubin and Thayer, 1982). Deterministic: PCA start, fixed tolerance, no warm starts. Used by factor_model.py.

fa_fit(S, k, n)  -> L (p x k), psi (p,), loglik, n_iter
fa_cov(S, k)     -> L L' + diag(psi)

Run as a script, the module compares fa_fit with scikit-learn's FactorAnalysis on the complete Andermane ratings.
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import numpy as np

PSI_FLOOR = 1e-3          # uniqueness floor, as a fraction of the item variance (Heywood guard)


def _loglik(S, Sig, n):
    sign, logdet = np.linalg.slogdet(Sig)
    p = S.shape[0]
    return -0.5 * n * (logdet + np.trace(np.linalg.solve(Sig, S)) + p * np.log(2 * np.pi))


def fa_fit(S, k, n=1.0, max_iter=20000, tol=1e-10):
    S = (S + S.T) / 2
    p = S.shape[0]
    dS = np.diag(S).copy()
    floor = PSI_FLOOR * dS
    w, V = np.linalg.eigh(S)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    psi = np.clip(dS - (V[:, :k] ** 2 * np.clip(w[:k], 0, None)).sum(1), floor, None)
    psi = np.maximum(psi, 0.5 * dS * (1 - (V[:, :k] ** 2 * np.clip(w[:k], 0, None)).sum(1) / dS).clip(0.05, 1))
    L = V[:, :k] * np.sqrt(np.clip(w[:k] - np.mean(psi), 1e-6, None))
    prev = -np.inf
    it = 0
    for it in range(1, max_iter + 1):
        Sig = L @ L.T + np.diag(psi)
        beta = np.linalg.solve(Sig, L).T                     # k x p  (= L' Sig^-1)
        Ezz = np.eye(k) - beta @ L + beta @ S @ beta.T       # k x k
        L = S @ beta.T @ np.linalg.inv(Ezz)
        psi = np.clip(np.diag(S - L @ beta @ S), floor, None)
        if it % 10 == 0 or it == 1:
            ll = _loglik(S, L @ L.T + np.diag(psi), n)
            if abs(ll - prev) <= tol * max(abs(ll), 1.0):
                break
            prev = ll
    Sig = L @ L.T + np.diag(psi)
    return L, psi, _loglik(S, Sig, n), it


def fa_cov(S, k):
    L, psi, _, _ = fa_fit(S, k)
    Sig = L @ L.T + np.diag(psi)
    return (Sig + Sig.T) / 2


def n_params(p, k):
    return p * k + p - k * (k - 1) / 2


def selftest():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import andermane_checklist as CK
    from sklearn.decomposition import FactorAnalysis
    R, X, group = CK.load(use_cat=True)
    Xc = R - R.mean(0)
    S = np.cov(Xc, rowvar=False, ddof=0)
    for k in [1, 2, 3]:
        L, psi, ll, it = fa_fit(S, k, n=len(R))
        Sig = L @ L.T + np.diag(psi)
        fa = FactorAnalysis(n_components=k, tol=1e-8, max_iter=20000, svd_method="lapack").fit(Xc)
        Sk = fa.get_covariance()
        llk = _loglik(S, Sk, len(R))
        rel = np.abs(Sig - Sk).max() / np.abs(Sk).max()
        print(f"k={k}: EM iters {it}, loglik EM {ll:.3f} vs sklearn {llk:.3f}, max rel diff of Sigma {rel:.2e}")
        assert ll >= llk - 1e-3 * abs(llk) and rel < 2e-2


if __name__ == "__main__":
    selftest()
