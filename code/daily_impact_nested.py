"""Daily-impact validity on the Andermane data.

Tests whether the measured trigger profile adds prediction of daily-life impact (Sussex Misophonia Scale factors) to
the self-report checklist. The analysis keeps the outer folds fully separate. For each outer fold the population model
is fitted on the outer-training participants only. Their profiles come from an inner 10-fold split of the
outer-training set. A test participant's profile comes from the outer-training model and the participant's own eight
adaptively chosen ratings. The base model (checklist) and the incremental model (checklist and profile) are ridge
regressions fitted on the outer-training set and evaluated on the test set, with the same stratified folds for both
and 10 repetitions.

Usage: python code/daily_impact_nested.py results/daily_impact
"""
import json, os, sys
import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import RidgeCV
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import daily_impact as V1

SEED, TAU, TAU_HI, LAM, K, REPS = 20261201, 50.0, 75.0, 1.0, 8, 10


def strat_folds(labels, seed, k=10):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for g in np.unique(labels):
        ids = rng.permutation(np.where(labels == g)[0])
        for j, i in enumerate(ids): folds[j % k].append(int(i))
    return [np.array(f) for f in folds]


def profile(r, mu, Sig, cat):
    post = E.Posterior(mu, Sig)
    for _ in range(K):
        cand, emc = E.expected_misclass_after(post, TAU)
        sd = np.maximum(post.sd()[cand], 1e-9)
        j = int(cand[np.argmin(emc + LAM * (1 - ndtr((TAU_HI - post.m[cand]) / sd)))]); post.observe(j, r[j])
    pm = post.m
    return [(pm >= TAU).sum(), pm[cat == 1].mean(), pm[cat == 2].mean(), pm[cat == 3].mean()]


def fit_pred(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return RidgeCV(alphas=[0.1, 1, 10, 100, 1000]).fit((Xtr - mu) / sd, ytr).predict((Xte - mu) / sd)


def run(R, Xc, Y, g, cat, glab, subset_idx, use_group, seed):
    """Outer CV restricted to subset_idx for the regression; priors use all outer-train persons (both groups)."""
    n = len(R); outer = strat_folds(glab, seed)
    preds = {k: np.full((n, Y.shape[1]), np.nan) for k in ["base", "prof", "group_only"]}
    for te in outer:
        tr = np.setdiff1d(np.arange(n), te)
        mu, Sig = E.fit_population(R[tr])
        Pte = np.array([profile(R[i], mu, Sig, cat) for i in te])
        Ptr = np.zeros((len(tr), 4))
        for inner in strat_folds(glab[tr], seed + 7):
            itr = np.setdiff1d(np.arange(len(tr)), inner)
            mu_i, Sig_i = E.fit_population(R[tr][itr])
            for k in inner: Ptr[k] = profile(R[tr][k], mu_i, Sig_i, cat)
        trs = np.isin(tr, subset_idx); tes = np.isin(te, subset_idx)
        if trs.sum() < 10 or tes.sum() == 0: continue
        base_tr = np.c_[Xc[tr], g[tr]] if use_group else Xc[tr]
        base_te = np.c_[Xc[te], g[te]] if use_group else Xc[te]
        for k in range(Y.shape[1]):
            preds["base"][te[tes], k] = fit_pred(base_tr[trs], Y[tr][trs, k], base_te[tes])
            preds["prof"][te[tes], k] = fit_pred(np.c_[base_tr, Ptr][trs], Y[tr][trs, k], np.c_[base_te, Pte][tes])
            if use_group:
                preds["group_only"][te[tes], k] = fit_pred(g[tr][trs, None], Y[tr][trs, k], g[te][tes, None])
    out = {}
    for k, o in enumerate(V1.OUTCOMES):
        y = Y[subset_idx, k]
        r2 = lambda P: float(1 - np.sum((y - P[subset_idx, k]) ** 2) / np.sum((y - y.mean()) ** 2))
        out[o] = {"base": r2(preds["base"]), "prof": r2(preds["prof"]), "group_only": r2(preds["group_only"]) if use_group else None}
    return out


def main():
    outd = sys.argv[1]; os.makedirs(outd, exist_ok=True)
    R, Xc, Y, g, cat, glab = V1.load_all()
    res = {}
    for name, subset, use_group in [("all", np.arange(len(R)), True), ("misophonic", np.where(glab == "misophonic")[0], False)]:
        reps = [run(R, Xc, Y, g, cat, glab, subset, use_group, SEED + 500 + rep) for rep in range(REPS)]
        res[name] = {}
        for o in V1.OUTCOMES:
            inc = np.array([r[o]["prof"] - r[o]["base"] for r in reps])
            res[name][o] = {"base": float(np.mean([r[o]["base"] for r in reps])), "prof": float(np.mean([r[o]["prof"] for r in reps])),
                            "group_only": (float(np.mean([r[o]["group_only"] for r in reps])) if use_group else None),
                            "inc_mean": float(inc.mean()), "inc_min": float(inc.min()), "inc_max": float(inc.max())}
            print(name, o, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name][o].items()}, flush=True)
    json.dump(res, open(os.path.join(outd, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
