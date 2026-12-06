"""Grid of trigger threshold, high-distress threshold and penalty lambda on the Andermane data, on the fold
assignment of the primary analysis.

Every setting uses the primary fold assignment (original sample, seed 20261201 + 8000), the trace and metric functions
of main_bootstrap.py, and the accuracy-optimized fixed short form (lambda = 0) built at the setting's trigger
threshold. The settings are those of the robustness grid (results/robustness/sens). The nominal setting (tau 50,
tau_hi 75, lambda 1) must equal the primary original-sample means exactly, which the script asserts.

Usage: python code/threshold_grid.py results/threshold_grid
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import json, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E
import main_bootstrap as C1
import andermane_checklist as CK

OLD = f"{ROOT}/results/robustness/sens/result.json"
PRIMARY = f"{ROOT}/results/main/per_person_orig_fgv.csv"


def primary_folds(group):
    """Fold assignment of main_bootstrap.replicate(b = -1)."""
    n = len(group)
    idx = np.arange(n)
    frng = np.random.default_rng(C1.SEED + 8000)
    uids = np.unique(idx)
    fold_of = {}
    for g in np.unique(group):
        ids = frng.permutation(uids[group[uids] == g])
        for k, u in enumerate(ids):
            fold_of[int(u)] = k % 10
    return np.array([fold_of[int(u)] for u in idx])


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    R, X, group = CK.load(use_cat=True)
    settings = sorted({(x["tau"], x["tau_hi"], x["lam"]) for x in json.load(open(OLD))["grid"]})
    taus = sorted({s[0] for s in settings})
    rf = primary_folds(group)
    rows = []
    for f in range(10):
        te, tr = np.where(rf == f)[0], np.where(rf != f)[0]
        prior = E.fit_population(R[tr])
        orders = {tau: E.greedy_emp_order(prior[0], prior[1], R[tr], tau, C1.KMAX) for tau in taus}
        for i in te:
            if group[i] != "misophonic":
                continue
            r = R[i]
            for tau, tau_hi, lam in settings:
                ad = C1.trace_engine(r, prior[0], prior[1], "adapt", tau, tau_hi, lam=lam)
                fx = C1.trace_engine(r, prior[0], prior[1], "fixed", tau, tau_hi, order=orders[tau])
                for K in C1.KS:
                    rows.append({"person": int(i), "fold": f, "tau": tau, "tau_hi": tau_hi, "lam": lam, "K": K,
                                 "ad_err": ad[K]["n_err"], "ad_hi": ad[K]["exp_hi"],
                                 "fx_err": fx[K]["n_err"], "fx_hi": fx[K]["exp_hi"]})
        print(f"fold {f} done, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out_dir}/per_person_grid.csv.gz", index=False)

    # nominal row must reproduce the primary original-sample means exactly
    pp = pd.read_csv(PRIMARY)
    nom = df[(df.tau == 50) & (df.tau_hi == 75) & (df.lam == 1)]
    for K in C1.KS:
        a = nom[nom.K == K]
        p_ad = pp[(pp.design == "ad") & (pp.K == K)]
        p_fx = pp[(pp.design == "fx") & (pp.K == K)]
        assert len(a) == len(p_ad) == len(p_fx), (K, len(a), len(p_ad), len(p_fx))
        for mine, ref in [(a.ad_err.mean(), p_ad.n_err.mean()), (a.ad_hi.mean(), p_ad.exp_hi.mean()),
                          (a.fx_err.mean(), p_fx.n_err.mean()), (a.fx_hi.mean(), p_fx.exp_hi.mean())]:
            assert abs(mine - ref) < 1e-12, (K, mine, ref)
    print("nominal row reproduces the primary analysis exactly", flush=True)

    grid = []
    for (tau, tau_hi, lam), g in df.groupby(["tau", "tau_hi", "lam"]):
        rec = {"tau": tau, "tau_hi": tau_hi, "lam": lam}
        for K in C1.KS:
            s = g[g.K == K]
            for c in ["ad_err", "fx_err", "ad_hi", "fx_hi"]:
                rec[f"K{K}_{c}"] = float(s[c].mean())
            rec[f"K{K}_rel_err_vs_fixed"] = 1 - rec[f"K{K}_ad_err"] / rec[f"K{K}_fx_err"]
            rec[f"K{K}_rel_hi_vs_fixed"] = 1 - rec[f"K{K}_ad_hi"] / max(rec[f"K{K}_fx_hi"], 1e-9)
        grid.append(rec)
    json.dump({"mode": "sens_primary_folds", "n_settings": len(grid), "fold_seed": "SEED + 8000 (primary analysis, b = -1)",
               "grid": grid, "seconds": round(time.time() - t0, 1)}, open(f"{out_dir}/result.json", "w"), indent=1)
    open(f"{out_dir}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
