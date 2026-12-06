"""Enzler subgroup that meets the original study's misophonia definition (self-report yes and MisoQuest >= 61,
n = 78).

The 174 evaluated participants reported that particular sounds trigger very intense reactions. The original study
labeled only those with a MisoQuest score of at least 61 as misophonic (n = 78). This script reruns the primary
comparison (main_bootstrap.py: same fits, folds, seeds and retraining bootstrap, with models trained on all 253
participants) and evaluates only the 78.

Usage: python code/enzler_strict.py results/sensitivity <b_start> <b_end>     (b = -1 is the original sample)
       python code/enzler_strict.py summarize results/sensitivity
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import glob, json, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_bootstrap as C1
import enzler as A2


def run(out_dir, b0, b1):
    os.makedirs(out_dir, exist_ok=True)
    grp, fit, order_fn, evaluate = C1.setup("enzler")
    _, grp2, _, mq, _, _ = A2.load()
    assert (grp2 == grp).all()
    strict = (grp2 == "yes") & (mq >= 61)
    assert int(strict.sum()) == 78, int(strict.sum())

    def ev_sub(prior, order, i, b, seed=None):
        return evaluate(prior, order, i, b, seed) if strict[i] else None

    fp = open(f"{out_dir}/boot_strict_{b0}_{b1}.jsonl", "a")
    done = set()
    for f in glob.glob(f"{out_dir}/boot_strict_*.jsonl"):
        for ln in open(f):
            done.add(json.loads(ln)["b"])
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        out, _ = C1.replicate(b, (grp, fit, order_fn, ev_sub))
        out["sec"] = round(time.time() - t0, 2)
        fp.write(json.dumps(out) + "\n"); fp.flush()
        print(f"b {b} n_eval {out['n_eval']} sec {out['sec']}", flush=True)


def summarize(out_dir):
    recs = {}
    for f in glob.glob(f"{out_dir}/boot_strict_*.jsonl"):
        for ln in open(f):
            r = json.loads(ln)
            recs[r["b"]] = r
    assert -1 in recs and all(b in recs for b in range(400)), "missing replicates"
    res = {"n_eval_orig": recs[-1]["n_eval"], "n_boot": 400}
    for K in ["8", "12"]:
        def stats(r):
            a, x, n = r["sums"]["ad"][K], r["sums"]["fx"][K], r["n_eval"]
            return {"err_red": 1 - a["n_err"] / x["n_err"], "hi_red": 1 - a["exp_hi"] / x["exp_hi"],
                    "d_err": (a["n_err"] - x["n_err"]) / n, "d_hi": (a["exp_hi"] - x["exp_hi"]) / n,
                    "ad_err": a["n_err"] / n, "fx_err": x["n_err"] / n, "ad_hi": a["exp_hi"] / n, "fx_hi": x["exp_hi"] / n,
                    "sens_ad": 1 - a["fn_all"] / a["n_trig"], "sens_fx": 1 - x["fn_all"] / x["n_trig"]}
        o = stats(recs[-1])
        bs = [stats(recs[b]) for b in range(400)]
        out = {}
        for k, v in o.items():
            arr = np.array([s[k] for s in bs])
            out[k] = {"est": v, "lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5))}
        out["share_err_favor"] = float(np.mean([s["d_err"] < 0 for s in bs]))
        out["share_hi_favor"] = float(np.mean([s["d_hi"] < 0 for s in bs]))
        res[f"K{K}"] = out
    json.dump(res, open(f"{out_dir}/summary_strict.json", "w"), indent=1)
    open(f"{out_dir}/DONE_strict", "w").write(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
