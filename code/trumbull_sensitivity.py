"""Sensitivity analyses for the Trumbull data: pairwise-covariance shrinkage of 0.1 and 0.5 (primary 0.3) and the
similarity-only score (trigger threshold 7, high-distress threshold 9).

The script reruns the comparison of the article (main_bootstrap.py: same folds, seeds, designs, fixed short form built
from 2,000 model draws per person, and evaluation set) on the original sample. Intervals come from a paired
person-level bootstrap with 2,000 replicates that holds the fitted models fixed. The setting "main" must reproduce the
original-sample sums of the primary analysis (results/main).

Usage: python code/trumbull_sensitivity.py run results/trumbull_sensitivity
       python code/trumbull_sensitivity.py summarize results/trumbull_sensitivity
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import glob, json, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_bootstrap as C1
import trumbull as V1
import trumbull_designs as B3

MAIN_DIR = f"{ROOT}/results/main"
SETTINGS = {"main": ("NEG", 0.3), "shr0.1": ("NEG", 0.1), "shr0.5": ("NEG", 0.5), "sim": ("SIM", 0.3)}
NBOOT = 2000


def setup(score, shrink):
    R, grp, tau, tau_hi = V1.load(score)

    def fit(rows):
        return V1.pairwise_cov(R[rows], shrink)

    def order_fn(prior, rows):
        return None

    def evaluate(prior, order, i, b, seed=None):   # as in C1.setup("iads")
        if grp[i] != 1:
            return None
        A = np.where(~np.isnan(R[i]))[0]
        if len(A) < C1.MIN_AVAIL:
            return None
        mu, Sig = prior
        r, muA, SA = R[i, A], mu[A], Sig[np.ix_(A, A)]
        sd = (C1.SEED + 3_000_000 + 1000 * (b + 1) + int(i)) if seed is None else seed
        prng = np.random.default_rng(sd)
        D = np.clip(prng.multivariate_normal(muA, SA, size=C1.NDRAW, method="eigh"), 1, 9)
        fo = B3.fixed_orders(muA, SA, D, tau, tau_hi, [0.0], C1.KMAX)[0.0]
        ad = C1.trace_engine(r, muA, SA, "adapt", tau, tau_hi, lam=1.0)
        fx = C1.trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=fo)
        full = C1.metrics(r >= tau, r >= tau, np.arange(len(r)), r, tau_hi)
        return ad, fx, full

    return grp, fit, order_fn, evaluate


def run(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, (score, shrink) in SETTINGS.items():
        fp = f"{out_dir}/sums_{name}.json"
        if os.path.exists(fp):
            continue
        t0 = time.time()
        out, rows = C1.replicate(-1, setup(score, shrink), keep_rows=True)
        out.update({"setting": name, "score": score, "shrink": shrink, "sec": round(time.time() - t0, 1)})
        pd.DataFrame(rows).to_csv(f"{out_dir}/per_person_{name}.csv", index=False)
        json.dump(out, open(fp, "w"), indent=1)
        print(name, "n_eval", out["n_eval"], "sec", out["sec"], flush=True)


def summarize(out_dir):
    main = {}
    for f in glob.glob(f"{MAIN_DIR}/boot_iads_*.jsonl"):
        for ln in open(f):
            r = json.loads(ln)
            if r["b"] == -1:
                main = r
    assert main, "main original-sample record not found"
    chk = json.load(open(f"{out_dir}/sums_main.json"))
    for K in ["8", "12"]:
        for d in ["ad", "fx"]:
            for fld in ["n_err", "exp_hi"]:
                assert abs(chk["sums"][d][K][fld] - main["sums"][d][K][fld]) < 1e-9, (K, d, fld)
    assert chk["n_eval"] == main["n_eval"]
    res = {"self_check": "main setting reproduces the original-sample sums of the primary analysis (K = 8 and 12)", "n_boot": NBOOT}
    rng = np.random.default_rng(C1.SEED + 9100)
    for name in SETTINGS:
        pp = pd.read_csv(f"{out_dir}/per_person_{name}.csv")
        people = np.sort(pp["person"].unique())
        B = rng.integers(0, len(people), size=(NBOOT, len(people)))
        rd = {"n_eval": int(len(people))}
        for K in [8, 12]:
            a = pp[(pp.design == "ad") & (pp.K == K)].set_index("person").loc[people]
            x = pp[(pp.design == "fx") & (pp.K == K)].set_index("person").loc[people]
            o = {}
            for fld, key in [("n_err", "err"), ("exp_hi", "hi")]:
                av, xv = a[fld].to_numpy(float), x[fld].to_numpy(float)
                est = 1 - av.sum() / xv.sum()
                bs = 1 - av[B].sum(1) / xv[B].sum(1)
                o[key] = {"red": float(est), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                          "ad": float(av.mean()), "fx": float(xv.mean())}
            rd[f"K{K}"] = o
        res[name] = rd
    json.dump(res, open(f"{out_dir}/summary_iads_sens.json", "w"), indent=1)
    open(f"{out_dir}/DONE_iads_sens", "w").write(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    for name in SETTINGS:
        for K in ["8", "12"]:
            o = res[name][f"K{K}"]
            print(name, K, "err_red %.3f [%.3f, %.3f] (%.2f vs %.2f)" % (o["err"]["red"], o["err"]["lo"], o["err"]["hi"], o["err"]["ad"], o["err"]["fx"]),
                  "| hi_red %.3f [%.3f, %.3f] (%.2f vs %.2f)" % (o["hi"]["red"], o["hi"]["lo"], o["hi"]["hi"], o["hi"]["ad"], o["hi"]["fx"]))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    elif sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        raise SystemExit(__doc__)
