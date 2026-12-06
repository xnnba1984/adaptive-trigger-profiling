"""Comparison at equal exposure with the retraining bootstrap.

The comparison at equal exposure measures how far the adaptive test lies from the lower convex hull of all fixed
designs in the plane of high-distress plays and misclassifications. This script computes it inside the retraining
bootstrap of the primary analysis (main_bootstrap.py: same resampling within groups, fold scheme and seeds, every
model component refit within the training folds of each replicate, results weighted by the number of copies). In
every replicate and fold it rebuilds all fixed designs of the hull: the exposure-penalized forms for every lambda in
LAMS (lambda = 0 is the accuracy-optimized form), the A-optimal order and, where categories exist, the
category-balanced order. It runs the adaptive test for every lambda with eight sounds. The summarize step recomputes
the hull and the adaptive test's distance from it in each replicate.

Designs and engines are those of strategies.py, restricted to K = 8. The first eight sounds of a greedy order do not
depend on the maximum length. Consistency check: on the original sample (b = -1) each design's mean high-distress
plays and misclassifications equal the per-person results of strategies.py.

Usage: python code/equal_exposure.py run <fgv|enzler|iads> results/equal_exposure <b_start> <b_end>   (b = -1: original sample)
       python code/equal_exposure.py summarize results/equal_exposure
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import glob, json, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategies as T2     # imports main_bootstrap as C1 and sets its KS/KMAX; reset below
C1 = T2.C1
E = T2.E
C1.KS = [8]
C1.KMAX = 8
K = 8
LAMS = T2.LAMS
SEED = C1.SEED
from frontier import lower_hull, err_at_exposure, exposure_at_err, cat_balanced_order   # noqa: E402

STRATEGIES_DIR = f"{ROOT}/results/strategies"


def resample(group, b):
    """Rows and fold of each row, exactly as main_bootstrap.replicate."""
    n = len(group)
    if b < 0:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(SEED + 7000 + b)
        idx = np.concatenate([rng.choice(np.where(group == g)[0], size=int((group == g).sum()), replace=True)
                              for g in np.unique(group)])
    frng = np.random.default_rng(SEED + 8000 + max(b, 0))
    uids = np.unique(idx)
    fold_of = {}
    for g in np.unique(group):
        ids = frng.permutation(uids[group[uids] == g])
        for k, u in enumerate(ids):
            fold_of[int(u)] = k % 10
    rf = np.array([fold_of[int(u)] for u in idx])
    return idx, rf


def add(sums, key, tr, c):
    s = sums.setdefault(key, {"exp_hi": 0.0, "n_err": 0.0})
    s["exp_hi"] += c * tr[K]["exp_hi"]
    s["n_err"] += c * tr[K]["n_err"]


def replicate_fgv(b, D):
    R, group, cat, tau, tau_hi = D
    idx, rf = resample(group, b)
    sums, cnt = {}, 0
    for f in range(10):
        te, trr = np.where(rf == f)[0], np.where(rf != f)[0]
        tr = idx[trr]
        mu, Sig = E.fit_population(R[tr])
        orders = {0.0: E.greedy_emp_order(mu, Sig, R[tr], tau, K)}
        for lam in LAMS[1:]:
            orders[lam] = T2.fixed_order_lam_nf(mu, Sig, R[tr], tau, tau_hi, lam, K)
        o_aopt = E.greedy_aopt_order(Sig, K)
        o_cat = cat_balanced_order(R[tr].var(axis=0), cat)[:K]
        uniq, mult = np.unique(idx[te], return_counts=True)
        for i, c in zip(uniq, mult):
            if group[i] != "misophonic":
                continue
            r = R[i]
            for lam in LAMS:
                add(sums, f"adapt_{lam}", C1.trace_engine(r, mu, Sig, "adapt", tau, tau_hi, lam=lam), c)
                add(sums, f"fixed_{lam}", C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=orders[lam]), c)
            add(sums, "fixed_aopt", C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=o_aopt), c)
            add(sums, "cat_balanced", C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=o_cat), c)
            cnt += int(c)
    return sums, cnt


def replicate_enzler(b, D):
    A2, R3, OBS, TRU, grp, cat, tau, tau_hi = D
    m = R3.shape[1]
    idx, rf = resample(grp, b)
    sums, cnt = {}, 0
    for f in range(10):
        te, trr = np.where(rf == f)[0], np.where(rf != f)[0]
        tr = idx[trr]
        Rbar = R3[tr].mean(axis=2)
        s2 = float(np.mean(np.var(R3[tr], axis=2, ddof=1)))
        mu, Sig = Rbar.mean(axis=0), A2.psd(np.cov(Rbar, rowvar=False) - (s2 / 3) * np.eye(m))
        orders = {0.0: A2.greedy_emp(mu, Sig, s2, OBS[tr], TRU[tr], tau, K)}
        for lam in LAMS[1:]:
            orders[lam] = T2.fixed_order_lam_noisy(mu, Sig, s2, OBS[tr], TRU[tr], tau, tau_hi, lam, K)
        o_aopt = A2.greedy_aopt(Sig, s2, K)
        o_cat = A2.cat_bal(Rbar.var(axis=0), cat, K)
        uniq, mult = np.unique(idx[te], return_counts=True)
        for i, c in zip(uniq, mult):
            if grp[i] != "yes":
                continue
            for lam in LAMS:
                A2.LAM = lam
                add(sums, f"adapt_{lam}", C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "adapt"), c)
                add(sums, f"fixed_{lam}", C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=orders[lam]), c)
            add(sums, "fixed_aopt", C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=o_aopt), c)
            add(sums, "cat_balanced", C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=o_cat), c)
            cnt += int(c)
    A2.LAM = 1.0
    return sums, cnt


def replicate_iads(b, D):
    V1, B3, R, grp, tau, tau_hi = D
    idx, rf = resample(grp, b)
    sums, cnt = {}, 0
    for f in range(10):
        te, trr = np.where(rf == f)[0], np.where(rf != f)[0]
        tr = idx[trr]
        mu, Sig = V1.pairwise_cov(R[tr], C1.SHRINK)
        uniq, mult = np.unique(idx[te], return_counts=True)
        for i, c in zip(uniq, mult):
            if grp[i] != 1:
                continue
            A = np.where(~np.isnan(R[i]))[0]
            if len(A) < C1.MIN_AVAIL:
                continue
            r, muA, SA = R[i, A], mu[A], Sig[np.ix_(A, A)]
            prng = np.random.default_rng(SEED + 3_000_000 + 1000 * (b + 1) + int(i))   # = the draws of the primary analysis
            Dr = np.clip(prng.multivariate_normal(muA, SA, size=C1.NDRAW, method="eigh"), 1, 9)
            fo = B3.fixed_orders(muA, SA, Dr, tau, tau_hi, LAMS, K)
            for lam in LAMS:
                add(sums, f"adapt_{lam}", C1.trace_engine(r, muA, SA, "adapt", tau, tau_hi, lam=lam), c)
                add(sums, f"fixed_{lam}", C1.trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=fo[lam]), c)
            add(sums, "fixed_aopt", C1.trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=E.greedy_aopt_order(SA, K)), c)
            cnt += int(c)
    return sums, cnt


def setup(ds):
    if ds == "fgv":
        import andermane_checklist as CK
        import andermane as RC
        R, X, group = CK.load(use_cat=True)
        _, _, sounds, cat = RC.load("NEG")
        return replicate_fgv, (R, group, cat, 50.0, 75.0)
    if ds == "enzler":
        import enzler as A2
        R3, grp, text, mq, sounds, cat = A2.load()
        return replicate_enzler, (A2, R3, R3[:, :, 0], R3[:, :, 1:].mean(axis=2), grp, cat, 75.0, 90.0)
    import trumbull as V1
    import trumbull_designs as B3
    R, grp, tau, tau_hi = V1.load("NEG")
    return replicate_iads, (V1, B3, R, grp, tau, tau_hi)


def load(pattern):
    recs = {}
    for fp in glob.glob(pattern):
        for ln in open(fp):
            r = json.loads(ln)
            recs[r["b"]] = r
    return recs


def run(ds, out_dir, b0, b1):
    os.makedirs(out_dir, exist_ok=True)
    done = set(load(f"{out_dir}/hull_{ds}_*.jsonl"))
    rep, D = setup(ds)
    fp = open(f"{out_dir}/hull_{ds}_{b0}_{b1}.jsonl", "a")
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        sums, cnt = rep(b, D)
        out = {"b": int(b), "dataset": ds, "n_eval": cnt, "sums": sums, "sec": round(time.time() - t0, 2)}
        fp.write(json.dumps(out) + "\n"); fp.flush()
        print(ds, "b", b, "n_eval", cnt, "sec", out["sec"], flush=True)


def designs(rec):
    n = rec["n_eval"]
    return {k: (v["exp_hi"] / n, v["n_err"] / n) for k, v in rec["sums"].items()}


def compare(rec):
    """Adaptive test's distance from the hull of the fixed designs, for every lambda (one replicate)."""
    d = designs(rec)
    fixed = [k for k in d if not k.startswith("adapt_")]
    H = lower_hull([d[k] for k in fixed])
    out = {}
    for lam in LAMS:
        h, e = d[f"adapt_{lam}"]
        base = err_at_exposure(h, H)
        out[str(lam)] = {"d_err": e - base, "err_red": (base - e) / base if np.isfinite(base) else np.nan,
                         "d_hi": h - exposure_at_err(e, H), "beyond_hull": bool(e < H[-1, 1] - 1e-12)}
    out["hull_min_err"] = float(H[-1, 1])
    return out


def self_check(ds, rec):
    """Original sample: every design's means equal Table 2's per-person results at K = 8."""
    t2 = pd.read_csv(f"{STRATEGIES_DIR}/per_person_{ds}.csv.gz")
    t2 = t2[t2.K == K]
    d = designs(rec)
    for key, (h, e) in d.items():
        if key.startswith("adapt_") or key.startswith("fixed_") and key not in ("fixed_aopt",):
            s, lam = key.rsplit("_", 1)
            x = t2[(t2.strategy == s) & np.isclose(t2.lam, float(lam))]
        else:
            x = t2[t2.strategy == key]
        assert len(x) == rec["n_eval"], (ds, key, len(x), rec["n_eval"])
        assert abs(x.exp_hi.mean() - h) < 1e-9 and abs(x.n_err.mean() - e) < 1e-9, (ds, key, x.exp_hi.mean(), h, x.n_err.mean(), e)


def summarize(out_dir):
    res = {}
    for ds in C1.DATASETS:
        recs = load(f"{out_dir}/hull_{ds}_*.jsonl")
        missing = [b for b in range(-1, 400) if b not in recs]
        assert not missing, (ds, missing[:5], len(missing))
        self_check(ds, recs[-1])
        o = compare(recs[-1])
        bs = [compare(recs[b]) for b in range(400)]
        rd = {"n_eval": recs[-1]["n_eval"], "n_boot": 400, "hull_min_err": o["hull_min_err"]}
        for lam in LAMS:
            L = str(lam)
            x = {}
            for k in ["d_err", "err_red", "d_hi"]:
                arr = np.array([b_[L][k] for b_ in bs], float)
                fin = arr[np.isfinite(arr)]
                x[k] = {"est": o[L][k], "lo": float(np.percentile(fin, 2.5)) if len(fin) else None,
                        "hi": float(np.percentile(fin, 97.5)) if len(fin) else None, "n_finite": int(len(fin))}
            x["beyond_hull"] = o[L]["beyond_hull"]
            x["share_beyond"] = float(np.mean([b_[L]["beyond_hull"] for b_ in bs]))
            rd[L] = x
        res[ds] = rd
    json.dump(res, open(f"{out_dir}/summary_hull_boot.json", "w"), indent=1)
    open(f"{out_dir}/DONE_hull_boot", "w").write(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    for ds, rd in res.items():
        for lam in LAMS:
            x = rd[str(lam)]["d_err"]
            print(ds, "lam", lam, "d_err %.3f [%s, %s] n_finite %d" % (x["est"], x["lo"], x["hi"], x["n_finite"]))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        raise SystemExit(__doc__)
