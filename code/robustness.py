"""Robustness analyses on the Andermane data.

Modes:
  repcv  repeated cross-validation (20 repetitions of 10 folds) of the adaptive test, the accuracy-optimized fixed
         short form and the self-report checklist at K = 8 and 12
  sens   grid of trigger threshold, high-distress threshold and penalty lambda (threshold_grid.py reruns these
         settings on the folds of the primary analysis)
  logit  ratings modeled on the logit scale

Usage: python code/robustness.py <repcv|sens|logit> results/robustness/<mode>
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import andermane_checklist as CK

SEED = 20261201


def folds_for(group, seed):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(10)]
    for g in np.unique(group):
        ids = rng.permutation(np.where(group == g)[0])
        for k, i in enumerate(ids): folds[k % 10].append(int(i))
    return folds


def one_cv(R, X, group, seed, tau, tau_hi, lam, Ks=(8, 12), with_check=True):
    rows = []
    n = len(R)
    for test in folds_for(group, seed):
        tr = np.setdiff1d(np.arange(n), test)
        mu, Sig = E.fit_population(R[tr])
        order = E.greedy_emp_order(mu, Sig, R[tr], tau, max(Ks))
        if with_check:
            pred_fn, _ = CK.fit_check(X[tr], R[tr])
        for i in test:
            if group[i] != "misophonic":
                continue
            r = R[i]
            ad = E.run_person(r, mu, Sig, "adapt_safe", max(Ks), tau, tau_hi, lam=lam)
            fx = E.run_person(r, mu, Sig, "fixed_emp", max(Ks), tau, tau_hi, order=order)
            row = {"person": i}
            for K in Ks:
                row[f"ad_err{K}"], row[f"ad_hi{K}"] = ad[K]["n_err"], ad[K]["exp_hi"]
                row[f"fx_err{K}"], row[f"fx_hi{K}"] = fx[K]["n_err"], fx[K]["exp_hi"]
            if with_check:
                p = pred_fn(X[i:i + 1])[0]
                row["ck_err"] = int(((p >= tau) != (r >= tau)).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df, Ks=(8, 12), with_check=True):
    out = {}
    for K in Ks:
        out[f"K{K}"] = {"ad_err": df[f"ad_err{K}"].mean(), "fx_err": df[f"fx_err{K}"].mean(), "ad_hi": df[f"ad_hi{K}"].mean(), "fx_hi": df[f"fx_hi{K}"].mean(),
                        "rel_err_vs_fixed": 1 - df[f"ad_err{K}"].mean() / df[f"fx_err{K}"].mean(),
                        "rel_hi_vs_fixed": 1 - df[f"ad_hi{K}"].mean() / max(df[f"fx_hi{K}"].mean(), 1e-9)}
        if with_check:
            out[f"K{K}"]["ck_err"] = df["ck_err"].mean()
            out[f"K{K}"]["rel_err_vs_check"] = 1 - df[f"ad_err{K}"].mean() / df["ck_err"].mean()
    return out


def main():
    mode, outd = sys.argv[1], sys.argv[2]
    os.makedirs(outd, exist_ok=True)
    R, X, group = CK.load(use_cat=True, cat_only=(mode == "repcv_catonly"))
    res = {"mode": mode}
    if mode in ("repcv", "repcv_catonly"):
        reps = []
        for rep in range(20):
            df = one_cv(R, X, group, SEED + 100 + rep, 50.0, 75.0, 1.0)
            reps.append(summarize(df)); print("rep", rep, flush=True)
        for K in ["K8", "K12"]:
            for key in ["rel_err_vs_fixed", "rel_hi_vs_fixed", "rel_err_vs_check", "ad_err", "fx_err", "ck_err", "ad_hi", "fx_hi"]:
                vals = np.array([r[K][key] for r in reps])
                res[f"{K}_{key}"] = {"mean": float(vals.mean()), "q025": float(np.quantile(vals, .025)), "q975": float(np.quantile(vals, .975)),
                                     "min": float(vals.min()), "max": float(vals.max())}
    elif mode == "sens":
        grid = []
        for tau in [40.0, 50.0, 60.0]:
            for tau_hi in [70.0, 75.0, 80.0]:
                for lam in [0.5, 1.0, 2.0]:
                    df = one_cv(R, X, group, SEED, tau, tau_hi, lam, with_check=False)
                    s = summarize(df, with_check=False)
                    grid.append({"tau": tau, "tau_hi": tau_hi, "lam": lam, **{f"{K}_{k}": float(v) for K in s for k, v in s[K].items()}})
                    print(tau, tau_hi, lam, flush=True)
        res["grid"] = grid
    elif mode == "logit":
        Z = np.log(np.clip(R / 100, .01, .99) / (1 - np.clip(R / 100, .01, .99)))
        t = lambda v: float(np.log((v / 100) / (1 - v / 100)))
        df = one_cv(Z, X, group, SEED, t(50.0), t(75.0), 1.0)
        res["summary"] = {K: {k: float(v) for k, v in d.items()} for K, d in summarize(df).items()}
    json.dump(res, open(os.path.join(outd, "result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
