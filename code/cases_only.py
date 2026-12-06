"""Sensitivity analysis with the population model and the fixed short form trained on misophonia-group training
participants only.

The primary analysis trains the population model and the accuracy-optimized fixed short form on all training
participants and evaluates the misophonia group. This script reruns the primary comparison (main_bootstrap.py: same
designs, folds, seeds, retraining bootstrap and evaluation set) with fit() and order_fn() restricted to the training
rows of the misophonia group. For the Trumbull data the fixed short form is built inside evaluate() from the fitted
model and changes with the model.

Usage: python code/cases_only.py run <fgv|enzler|iads> results/cases_only <b_start> <b_end>   (b = -1: original sample)
       python code/cases_only.py summarize results/cases_only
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

CASE = {"fgv": "misophonic", "enzler": "yes", "iads": 1}
MAIN_DIR = f"{ROOT}/results/main"


def run(ds, out_dir, b0, b1):
    os.makedirs(out_dir, exist_ok=True)
    group, fit, order_fn, evaluate = C1.setup(ds)
    case = np.asarray(group == CASE[ds])
    assert case.sum() > 0

    def fit_c(rows):
        return fit(rows[case[rows]])

    def order_c(prior, rows):
        return order_fn(prior, rows[case[rows]])

    done = set()
    for f in glob.glob(f"{out_dir}/boot_cases_{ds}_*.jsonl"):
        for ln in open(f):
            done.add(json.loads(ln)["b"])
    fp = open(f"{out_dir}/boot_cases_{ds}_{b0}_{b1}.jsonl", "a")
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        out, rows = C1.replicate(b, (group, fit_c, order_c, evaluate), keep_rows=(b < 0))
        out["dataset"] = ds
        out["sec"] = round(time.time() - t0, 2)
        if b < 0:
            pd.DataFrame(rows).to_csv(f"{out_dir}/per_person_cases_{ds}.csv", index=False)
        fp.write(json.dumps(out) + "\n"); fp.flush()
        if b % 20 == 0 or b < 0:
            print(ds, "b", b, "n_eval", out["n_eval"], "sec", out["sec"], flush=True)


def stats(r, K):
    a, x, n = r["sums"]["ad"][K], r["sums"]["fx"][K], r["n_eval"]
    return {"err_red": 1 - a["n_err"] / x["n_err"], "hi_red": 1 - a["exp_hi"] / x["exp_hi"],
            "unpl_red": 1 - a["err_unpl"] / x["err_unpl"],
            "d_err": (a["n_err"] - x["n_err"]) / n, "d_hi": (a["exp_hi"] - x["exp_hi"]) / n,
            "ad_err": a["n_err"] / n, "fx_err": x["n_err"] / n, "ad_hi": a["exp_hi"] / n, "fx_hi": x["exp_hi"] / n,
            "sens_ad": 1 - a["fn_all"] / a["n_trig"], "sens_fx": 1 - x["fn_all"] / x["n_trig"]}


def load(pattern):
    recs = {}
    for f in glob.glob(pattern):
        for ln in open(f):
            r = json.loads(ln)
            recs[r["b"]] = r
    return recs


def summarize(out_dir):
    res = {}
    for ds in C1.DATASETS:
        recs = load(f"{out_dir}/boot_cases_{ds}_*.jsonl")
        main = load(f"{MAIN_DIR}/boot_{ds}_*.jsonl")
        missing = [b for b in range(-1, 400) if b not in recs]
        assert not missing, (ds, missing[:5], len(missing))
        assert recs[-1]["n_eval"] == main[-1]["n_eval"], (ds, recs[-1]["n_eval"], main[-1]["n_eval"])
        rd = {"n_eval": recs[-1]["n_eval"], "n_boot": 400}
        for K in ["8", "12"]:
            o = stats(recs[-1], K)
            bs = [stats(recs[b], K) for b in range(400)]
            mo = stats(main[-1], K)
            out = {}
            for k, v in o.items():
                arr = np.array([s[k] for s in bs])
                out[k] = {"est": v, "lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5)),
                          "med": float(np.median(arr)), "share_ge": float(np.mean(arr >= v)), "main_est": mo[k]}
            out["share_err_favor"] = float(np.mean([s["d_err"] < 0 for s in bs]))
            out["share_hi_favor"] = float(np.mean([s["d_hi"] < 0 for s in bs]))
            rd[f"K{K}"] = out
        res[ds] = rd
    json.dump(res, open(f"{out_dir}/summary_cases_only.json", "w"), indent=1)
    open(f"{out_dir}/DONE_cases_only", "w").write(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    for ds, rd in res.items():
        for K in ["8", "12"]:
            o = rd[f"K{K}"]
            print(ds, K, "err_red %.3f [%.3f, %.3f] main %.3f" % (o["err_red"]["est"], o["err_red"]["lo"], o["err_red"]["hi"], o["err_red"]["main_est"]),
                  "| hi_red %.3f [%.3f, %.3f] main %.3f" % (o["hi_red"]["est"], o["hi_red"]["lo"], o["hi_red"]["hi"], o["hi_red"]["main_est"]))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        raise SystemExit(__doc__)
