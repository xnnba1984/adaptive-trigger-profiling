"""Factor-model sensitivity analysis.

Identical to the primary analysis (main_bootstrap.py: samples, folds, bootstrap seeds, selection, fixed short form and
classification rule) except for the population covariance. Here it is a maximum-likelihood factor model
Sigma = L L' + diag(psi) with k factors, fitted on the training folds (factor_cov.py). The article uses k = 1, 3 and 5.

Usage: python code/factor_model.py selftest
       python code/factor_model.py run <fgv|enzler|iads> <k> results/factor_model <b_start> <b_end>
       python code/factor_model.py merge results/factor_model
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import json, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main_bootstrap as C1
import factor_cov as FC

KGRID = [1, 3, 5]
MAIN_DIR = f"{ROOT}/results/main"


def factor_setup(ds, k):
    group, _fit_main, order_fn, evaluate = C1.setup(ds)
    if ds == "fgv":
        import andermane_checklist as CK
        R, X, g = CK.load(use_cat=True)

        def fit(rows):
            Rt = R[rows]
            mu = np.nanmean(Rt, axis=0)
            Xt = np.where(np.isnan(Rt), mu, Rt)
            return mu, FC.fa_cov(np.cov(Xt, rowvar=False), k)
    elif ds == "enzler":
        import enzler as A2
        R3, grp, text, mq, sounds, cat = A2.load()

        def fit(rows):
            Rbar = R3[rows].mean(axis=2)
            s2 = float(np.mean(np.var(R3[rows], axis=2, ddof=1)))
            S = np.cov(Rbar, rowvar=False)
            L, psi, _, _ = FC.fa_fit(S, k)
            psi_lat = np.maximum(psi - s2 / 3.0, FC.PSI_FLOOR * np.diag(S))
            return Rbar.mean(axis=0), A2.psd(L @ L.T + np.diag(psi_lat)), s2
    else:
        import trumbull as V1
        R, grp, tau, tau_hi = V1.load("NEG")

        def fit(rows):
            mu, S = V1.pairwise_cov(R[rows], 0.0)
            return mu, FC.fa_cov(S, k)
    return group, fit, order_fn, evaluate


def run(ds, k, out_root, b0, b1):
    outd = os.path.join(out_root, f"k{k}")
    os.makedirs(outd, exist_ok=True)
    fp = os.path.join(outd, f"boot_{ds}_{b0}_{b1}.jsonl")
    done = C1.done_bs(outd, ds)
    ctx = factor_setup(ds, k)
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        rec, _ = C1.replicate(b, ctx)
        rec["dataset"] = ds
        rec["k"] = k
        rec["sec"] = round(time.time() - t0, 2)
        with open(fp, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if b % 20 == 0 or b < 0:
            print(ds, "k", k, "replicate", b, "n_eval", rec["n_eval"], "sec", rec["sec"], flush=True)


PAIR_KEYS = ["ad_err", "fx_err", "ad_hi", "fx_hi", "ad_sens_all", "fx_sens_all", "ratio_err", "ratio_hi", "d_sens_all"]


def summarize(vals):
    v = np.asarray(vals, float)
    fin = v[np.isfinite(v)]
    if not len(fin):
        return {}
    return {"q025": float(np.quantile(fin, .025)), "q975": float(np.quantile(fin, .975)), "median": float(np.median(fin)),
            "n_finite": int(len(fin)), "p_lt_0": float((fin < 0).mean()), "p_lt_1": float((fin < 1).mean())}


def merge(out_root):
    out = {}
    for k in KGRID:
        outd = os.path.join(out_root, f"k{k}")
        for ds in C1.DATASETS:
            recs = C1.load_recs(outd, ds)
            if not recs:
                continue
            main = C1.load_recs(MAIN_DIR, ds)
            boots = [recs[b] for b in sorted(recs) if b >= 0]
            orig = recs.get(-1)
            res = {"n_boot": len(boots), "n_eval_orig": orig["n_eval"] if orig else None,
                   "n_eval_matches_main": all(r["n_eval"] == main[b]["n_eval"] for b, r in recs.items() if b in main),
                   "sec_per_replicate_median": float(np.median([r["sec"] for r in boots])) if boots else None}
            # the full battery does not depend on the prior: must equal the primary analysis exactly
            maxd = 0.0
            for b, r in recs.items():
                if b in main:
                    for fld in C1.FIELDS:
                        maxd = max(maxd, abs(r["sums"]["full"][fld] - main[b]["sums"]["full"][fld]))
            res["full_battery_max_abs_diff_vs_main"] = maxd
            for K in C1.KS:
                Q = [C1.derive(r, K) for r in boots]
                q0 = C1.derive(orig, K) if orig else {}
                summ = {}
                for key in (Q[0].keys() if Q else q0.keys()):
                    d = {"orig": q0.get(key)}
                    d.update(summarize([x[key] for x in Q]))
                    summ[key] = d
                # paired factor - main, same replicate b
                pairs = {}
                for key in PAIR_KEYS:
                    diffs = [C1.derive(recs[b], K)[key] - C1.derive(main[b], K)[key] for b in sorted(recs) if b >= 0 and b in main]
                    d0 = (q0[key] - C1.derive(main[-1], K)[key]) if (orig and -1 in main) else None
                    pairs[key] = {"orig": d0, **summarize(diffs)}
                summ["factor_minus_main"] = pairs
                res[f"K{K}"] = summ
            out.setdefault(ds, {})[f"k{k}"] = res
    json.dump(out, open(os.path.join(out_root, "summary.json"), "w"), indent=1)
    for ds, byk in out.items():
        for kk, res in byk.items():
            s = res["K8"]
            line = [f"{ds} {kk}: n_boot {res['n_boot']}, n_eval {res['n_eval_orig']}, n_eval ok {res['n_eval_matches_main']}, "
                    f"full diff {res['full_battery_max_abs_diff_vs_main']}"]
            for key in ["ratio_err", "ratio_hi", "d_sens_all", "ad_err", "fx_err"]:
                d = s[key]
                line.append(f"{key} {d['orig']:.3f} [{d.get('q025', float('nan')):.3f}, {d.get('q975', float('nan')):.3f}]")
            pm = s["factor_minus_main"]
            line.append(f"ad_err factor-main {pm['ad_err']['orig']:+.3f} [{pm['ad_err'].get('q025', float('nan')):+.3f}, "
                        f"{pm['ad_err'].get('q975', float('nan')):+.3f}]")
            print("; ".join(line))


def selftest():
    for ds in ["fgv", "enzler"]:
        main = C1.load_recs(MAIN_DIR, ds)
        for k in [1, 3]:
            t0 = time.time()
            rec, _ = C1.replicate(-1, factor_setup(ds, k))
            q, q1 = C1.derive(rec, 8), C1.derive(main[-1], 8)
            assert rec["n_eval"] == main[-1]["n_eval"]
            for fld in C1.FIELDS:
                assert rec["sums"]["full"][fld] == main[-1]["sums"]["full"][fld], fld
            print(f"{ds} k={k} b=-1: n_eval {rec['n_eval']}; K8 ad_err {q['ad_err']:.3f} (main {q1['ad_err']:.3f}), "
                  f"fx_err {q['fx_err']:.3f} (main {q1['fx_err']:.3f}), ratio_err {q['ratio_err']:.3f} (main {q1['ratio_err']:.3f}), "
                  f"ratio_hi {q['ratio_hi']:.3f} (main {q1['ratio_hi']:.3f}); {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif mode == "merge":
        merge(sys.argv[2])
