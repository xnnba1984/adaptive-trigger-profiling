"""Trade-off between high-distress plays and misclassifications, and the Enzler noise-free contrast.

Usage: python code/frontier.py <fgv|enzler|enzler_nf> <out_dir>
  fgv        Andermane data, noise-free engine, tau 50, tau_hi 75, 32 sounds
  enzler     Enzler data with noisy observations (observation = first rating, reference = mean of ratings 2 and 3),
             tau 75, tau_hi 90
  enzler_nf  Enzler noise-free contrast (observation = reference = mean of the three ratings); the article uses this
             mode with out_dir = results/enzler_noise_free

In each outer fold the script runs the adaptive test with penalty lambda and the fixed design matched to the same
lambda (forward greedy on training persons: mean misclassifications + lambda * per-sound high-distress rate), for
lambda in LAMS. With lambda = 0 these are the adaptive test without penalty and the accuracy-optimized fixed order.
References are the A-optimal fixed order, the category-balanced order, random orders (5 draws) and the full battery.
Only test persons in the misophonia group are evaluated. Outputs: per_person.csv and summary.json (means,
matched-lambda paired bootstrap and the comparison at equal exposure against the lower convex hull of all fixed
designs).

The module also provides the lower-hull helpers used by equal_exposure.py and make_numbers.py.
"""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

SEED = 20261201
LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
KS = [8, 12]
KMAX = max(KS)
NBOOT = 2000
N_RANDOM = 5


def strat_folds(labels, seed, k=10):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for g in np.unique(labels):
        ids = rng.permutation(np.where(labels == g)[0])
        for j, i in enumerate(ids):
            folds[j % k].append(int(i))
    return folds


def cat_balanced_order(var, cat):
    idx = {c: list(np.where(cat == c)[0][np.argsort(-var[cat == c])]) for c in sorted(set(cat))}
    order = []
    while any(idx.values()):
        for c in sorted(idx):
            if idx[c]:
                order.append(int(idx[c].pop(0)))
    return order


class NoiseFree:
    def __init__(self, R, group, mis, cat, tau, tau_hi):
        self.R, self.group, self.mis, self.cat, self.tau, self.tau_hi = R, group, mis, cat, tau, tau_hi
        self.m = R.shape[1]

    def fit(self, tr):
        return E.fit_population(self.R[tr])

    def fixed_order(self, prior, tr, lam, K):
        mu, Sig = prior
        Rtr = self.R[tr]
        truth = Rtr >= self.tau
        hi = (Rtr >= self.tau_hi).mean(axis=0)
        order = []
        for _ in range(K):
            best, bsc = None, np.inf
            for j in range(self.m):
                if j in order:
                    continue
                M = E.predict_fixed(mu, Sig, Rtr, order + [j])
                sc = ((M >= self.tau) != truth).sum(axis=1).mean() + lam * hi[j]
                if sc < bsc - 1e-12:
                    best, bsc = j, sc
            order.append(best)
        return order

    def aopt(self, prior, tr, K):
        return E.greedy_aopt_order(prior[1], K)

    def catbal(self, prior, tr, K):
        return cat_balanced_order(self.R[tr].var(axis=0), self.cat)[:K]

    def run(self, prior, i, strategy, K, order=None, lam=0.0, rng=None):
        mu, Sig = prior
        tr = E.run_person(self.R[i], mu, Sig, strategy, K, self.tau, self.tau_hi, order=order, lam=lam, rng=rng)
        return {t["K"]: (t["n_err"], t["exp_hi"]) for t in tr}

    def full(self, i):
        return 0, int((self.R[i] >= self.tau_hi).sum())


class Noisy:
    """Enzler setting with noisy observations; uses enzler's own NoisyPost and run() (module LAM set per call)."""

    def __init__(self, A2):
        R3, grp, text, mq, sounds, cat = A2.load()
        self.A2, self.R3, self.group, self.mis, self.cat = A2, R3, grp, "yes", cat
        self.OBS, self.TRU = R3[:, :, 0], R3[:, :, 1:].mean(axis=2)
        self.tau, self.tau_hi, self.m = 75.0, 90.0, R3.shape[1]

    def fit(self, tr):
        Rbar = self.R3[tr].mean(axis=2)
        s2 = float(np.mean(np.var(self.R3[tr], axis=2, ddof=1)))
        mu = Rbar.mean(axis=0)
        Sig = self.A2.psd(np.cov(Rbar, rowvar=False) - (s2 / 3) * np.eye(self.m))
        return mu, Sig, s2, Rbar

    def fixed_order(self, prior, tr, lam, K):
        mu, Sig, s2, _ = prior
        OBS, TRU = self.OBS[tr], self.TRU[tr]
        truth = TRU >= self.tau
        hi = (OBS >= self.tau_hi).mean(axis=0)
        order = []
        for _ in range(K):
            best, bsc = None, np.inf
            for j in range(self.m):
                if j in order:
                    continue
                S = order + [j]
                A = Sig[:, S] @ np.linalg.inv(Sig[np.ix_(S, S)] + s2 * np.eye(len(S)))
                M = mu[None, :] + (OBS[:, S] - mu[S][None, :]) @ A.T
                sc = ((M >= self.tau) != truth).sum(axis=1).mean() + lam * hi[j]
                if sc < bsc - 1e-12:
                    best, bsc = j, sc
            order.append(best)
        return order

    def aopt(self, prior, tr, K):
        return self.A2.greedy_aopt(prior[1], prior[2], K)

    def catbal(self, prior, tr, K):
        return self.A2.cat_bal(prior[3].var(axis=0), self.cat, K)

    def run(self, prior, i, strategy, K, order=None, lam=0.0, rng=None):
        mu, Sig, s2, _ = prior
        self.A2.LAM = lam
        tr = self.A2.run(mu, Sig, s2, self.OBS[i], self.TRU[i], self.tau, self.tau_hi, strategy, K, order=order, rng=rng)
        return {t["K"]: (t["n_err"], t["exp_hi"]) for t in tr}

    def full(self, i):
        return (int(((self.OBS[i] >= self.tau) != (self.TRU[i] >= self.tau)).sum()), int((self.OBS[i] >= self.tau_hi).sum()))


def lower_hull(P):
    """Lower convex hull of (exposure, errors) points, kept up to the minimum-error point (achievable by mixing designs)."""
    pts = sorted(set((float(a), float(b)) for a, b in P))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    j = int(np.argmin([q[1] for q in hull]))
    return np.array(hull[: j + 1])


def err_at_exposure(h, H):
    if h < H[0, 0] - 1e-12:
        return np.nan
    if h >= H[-1, 0]:
        return float(H[-1, 1])
    return float(np.interp(h, H[:, 0], H[:, 1]))


def exposure_at_err(e, H):
    if e < H[-1, 1] - 1e-12:
        return np.nan
    if e >= H[0, 1]:
        return float(H[0, 0])
    return float(np.interp(e, H[::-1, 1], H[::-1, 0]))


def main():
    mode, outd = sys.argv[1], sys.argv[2]
    os.makedirs(outd, exist_ok=True)
    if mode == "fgv":
        import andermane as C1
        R, group, sounds, cat = C1.load("NEG")
        D = NoiseFree(R, group, "misophonic", cat, 50.0, 75.0)
    elif mode == "enzler":
        import enzler as A2
        D = Noisy(A2)
    elif mode == "enzler_nf":
        import enzler as A2
        R3, grp, text, mq, sounds, cat = A2.load()
        D = NoiseFree(R3.mean(axis=2), grp, "yes", cat, 75.0, 90.0)
    else:
        raise SystemExit("mode must be fgv, enzler or enzler_nf")
    n = len(D.group)
    folds = strat_folds(D.group, SEED)
    rows, orders_log = [], []
    rng = np.random.default_rng(SEED + 3)
    for f, test in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), test)
        prior = D.fit(tr)
        orders = {lam: D.fixed_order(prior, tr, lam, KMAX) for lam in LAMS}
        o_aopt, o_cat = D.aopt(prior, tr, KMAX), D.catbal(prior, tr, KMAX)
        orders_log.append({"fold": f, **{f"fixed_l{lam:g}": [int(x) for x in orders[lam]] for lam in LAMS},
                           "fixed_aopt": [int(x) for x in o_aopt], "cat_balanced": [int(x) for x in o_cat]})
        for i in test:
            if D.group[i] != D.mis:
                continue
            res = {}
            for lam in LAMS:
                res[("adapt", lam)] = D.run(prior, i, "adapt_safe", KMAX, lam=lam)
                res[("fixed", lam)] = D.run(prior, i, "fixed_safe", KMAX, order=orders[lam])
            res[("fixed_aopt", -1.0)] = D.run(prior, i, "fixed_aopt", KMAX, order=o_aopt)
            res[("cat_balanced", -1.0)] = D.run(prior, i, "cat_balanced", KMAX, order=o_cat)
            rr = [D.run(prior, i, "random", KMAX, rng=rng) for _ in range(N_RANDOM)]
            res[("random", -1.0)] = {K: (float(np.mean([x[K][0] for x in rr])), float(np.mean([x[K][1] for x in rr]))) for K in rr[0]}
            for (s, lam), traj in res.items():
                for K in KS:
                    rows.append({"person": int(i), "fold": f, "strategy": s, "lam": lam, "K": K, "n_err": traj[K][0], "exp_hi": traj[K][1]})
            fe, fh = D.full(i)
            for K in KS:
                rows.append({"person": int(i), "fold": f, "strategy": "full_battery", "lam": -1.0, "K": K, "n_err": fe, "exp_hi": fh})
        print(f"fold {f} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outd, "per_person.csv"), index=False)
    persons = np.array(sorted(df.person.unique()))
    cache = {}

    def vec(s, lam, K, col):
        key = (s, lam, K, col)
        if key not in cache:
            x = df[(df.strategy == s) & (df.lam == lam) & (df.K == K)].set_index("person")[col]
            cache[key] = x.reindex(persons).to_numpy(float)
        return cache[key]

    brng = np.random.default_rng(SEED + 9)
    BI = brng.integers(0, len(persons), size=(NBOOT, len(persons)))
    q = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
    summ = df.groupby(["strategy", "lam", "K"])[["n_err", "exp_hi"]].mean().reset_index()
    out = {"mode": mode, "n_mis": int(len(persons)), "m_sounds": int(D.m), "tau": D.tau, "tau_hi": D.tau_hi, "lams": LAMS,
           "summary": summ.to_dict("records"), "matched": {}, "same_exposure": {}, "layered": {}, "orders": orders_log}
    fixed_designs = [("fixed", lam) for lam in LAMS] + [("fixed_aopt", -1.0), ("cat_balanced", -1.0)]
    for K in KS:
        for lam in LAMS:
            ae, fe_ = vec("adapt", lam, K, "n_err"), vec("fixed", lam, K, "n_err")
            ah, fh_ = vec("adapt", lam, K, "exp_hi"), vec("fixed", lam, K, "exp_hi")
            de, dh = ae - fe_, ah - fh_
            out["matched"][f"K{K}_l{lam:g}"] = {
                "ad_err": float(ae.mean()), "fx_err": float(fe_.mean()), "ad_hi": float(ah.mean()), "fx_hi": float(fh_.mean()),
                "d_err": float(de.mean()), "d_err_ci": q(de[BI].mean(axis=1)), "d_hi": float(dh.mean()), "d_hi_ci": q(dh[BI].mean(axis=1)),
                "rel_err": float(1 - ae.mean() / fe_.mean()) if fe_.mean() > 0 else None,
                "rel_hi": float(1 - ah.mean() / fh_.mean()) if fh_.mean() > 0 else None}

        def hull_and_points(ix):
            P = [(vec(s, l, K, "exp_hi")[ix].mean(), vec(s, l, K, "n_err")[ix].mean()) for s, l in fixed_designs]
            A = [(vec("adapt", l, K, "exp_hi")[ix].mean(), vec("adapt", l, K, "n_err")[ix].mean()) for l in LAMS]
            return lower_hull(P), A

        H0, A0 = hull_and_points(np.arange(len(persons)))
        boot = [hull_and_points(ix) for ix in BI]
        se = {"fixed_hull": H0.tolist()}
        for k, lam in enumerate(LAMS):
            h, e = A0[k]
            de0, dh0 = e - err_at_exposure(h, H0), h - exposure_at_err(e, H0)
            bde = np.array([b[1][k][1] - err_at_exposure(b[1][k][0], b[0]) for b in boot])
            bdh = np.array([b[1][k][0] - exposure_at_err(b[1][k][1], b[0]) for b in boot])
            se[f"l{lam:g}"] = {"ad_hi": float(h), "ad_err": float(e),
                               "d_err_same_exposure": None if np.isnan(de0) else float(de0), "d_err_ci": q(bde) if np.isfinite(bde).mean() > .9 else None,
                               "d_hi_same_err": None if np.isnan(dh0) else float(dh0), "d_hi_ci": q(bdh) if np.isfinite(bdh).mean() > .9 else None,
                               "boot_defined_frac_err": float(np.isfinite(bde).mean()), "boot_defined_frac_hi": float(np.isfinite(bdh).mean())}
        out["same_exposure"][f"K{K}"] = se
        lay = {}
        ae, ah = vec("adapt", 1.0, K, "n_err"), vec("adapt", 1.0, K, "exp_hi")
        for ref in [("full_battery", -1.0), ("cat_balanced", -1.0), ("fixed", 0.0), ("fixed_aopt", -1.0), ("random", -1.0)]:
            re_, rh = vec(ref[0], ref[1], K, "n_err"), vec(ref[0], ref[1], K, "exp_hi")
            de, dh = ae - re_, ah - rh
            lay[f"{ref[0]}_l{ref[1]:g}"] = {"ref_err": float(re_.mean()), "ref_hi": float(rh.mean()), "ad_err": float(ae.mean()), "ad_hi": float(ah.mean()),
                                            "ref_acc": float(1 - re_.mean() / D.m), "ad_acc": float(1 - ae.mean() / D.m),
                                            "d_err_ci": q(de[BI].mean(axis=1)), "d_hi_ci": q(dh[BI].mean(axis=1)),
                                            "rel_err": float(1 - ae.mean() / re_.mean()) if re_.mean() > 0 else None,
                                            "rel_hi": float(1 - ah.mean() / rh.mean()) if rh.mean() > 0 else None}
        fixed3 = {s: float(vec(s, l, K, "n_err").mean()) for s, l in [("fixed", 0.0), ("fixed_aopt", -1.0), ("cat_balanced", -1.0)]}
        lay["best_fixed_by_test_errors"] = min(fixed3, key=fixed3.get)
        out["layered"][f"K{K}"] = lay
    json.dump(out, open(os.path.join(outd, "summary.json"), "w"), indent=1)
    piv = summ[summ.strategy.isin(["adapt", "fixed"])].pivot_table(index=["K", "lam"], columns="strategy", values=["n_err", "exp_hi"])
    print(piv.round(3).to_string())
    print(summ[~summ.strategy.isin(["adapt", "fixed"])].round(3).to_string())


if __name__ == "__main__":
    main()
