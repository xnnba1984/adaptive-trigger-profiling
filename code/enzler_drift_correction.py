"""Enzler primary comparison with the first rating corrected for order drift.

The first presentation was rated lower on average than the mean of presentations 2 and 3 (enzler_drift.py). Each
training fold estimates delta = mean(first rating - reference) over its training rows. The first ratings of training
and test participants are shifted by -delta before the fixed short form is fitted, both designs are run and the full
set is classified. Everything else follows main_bootstrap.py (designs, folds, seeds and retraining bootstrap).

Usage: python code/enzler_drift_correction.py run results/enzler_drift_correction <b_start> <b_end>
       python code/enzler_drift_correction.py summarize results/enzler_drift_correction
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


def setup_drift():
    R3, grp, text, mq, sounds, cat = A2.load()
    OBS, TRU = R3[:, :, 0], R3[:, :, 1:].mean(axis=2)
    m = R3.shape[1]
    tau, tau_hi = 75.0, 90.0
    A2.LAM = 1.0

    def fit(rows):
        Rbar = R3[rows].mean(axis=2)
        s2 = float(np.mean(np.var(R3[rows], axis=2, ddof=1)))
        delta = float(np.mean(OBS[rows] - TRU[rows]))
        return Rbar.mean(axis=0), A2.psd(np.cov(Rbar, rowvar=False) - (s2 / 3) * np.eye(m)), s2, delta

    def order_fn(prior, rows):
        mu, Sig, s2, delta = prior
        return A2.greedy_emp(mu, Sig, s2, OBS[rows] - delta, TRU[rows], tau, C1.KMAX)

    def evaluate(prior, order, i, b, seed=None):
        if grp[i] != "yes":
            return None
        mu, Sig, s2, delta = prior
        obs = OBS[i] - delta
        ad = C1.trace_noisy(A2, mu, Sig, s2, obs, TRU[i], tau, tau_hi, "adapt")
        fx = C1.trace_noisy(A2, mu, Sig, s2, obs, TRU[i], tau, tau_hi, "fixed", order=order)
        full = C1.metrics(TRU[i] >= tau, obs >= tau, np.arange(m), OBS[i], tau_hi)
        return ad, fx, full
    return grp, fit, order_fn, evaluate


def run(out_dir, b0, b1):
    os.makedirs(out_dir, exist_ok=True)
    ctx = setup_drift()
    done = set()
    for f in glob.glob(f"{out_dir}/boot_drift_*.jsonl"):
        for ln in open(f):
            done.add(json.loads(ln)["b"])
    fp = open(f"{out_dir}/boot_drift_{b0}_{b1}.jsonl", "a")
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        out, _ = C1.replicate(b, ctx)
        out["sec"] = round(time.time() - t0, 2)
        fp.write(json.dumps(out) + "\n"); fp.flush()
        if b % 50 == 0 or b < 0:
            print("b", b, "n_eval", out["n_eval"], "sec", out["sec"], flush=True)


def summarize(out_dir):
    recs = {}
    for f in glob.glob(f"{out_dir}/boot_drift_*.jsonl"):
        for ln in open(f):
            r = json.loads(ln)
            recs[r["b"]] = r
    assert all(b in recs for b in range(-1, 400)), "missing replicates"
    res = {"n_eval": recs[-1]["n_eval"], "n_boot": 400}
    for K in ["8", "12"]:
        q = {b: C1.derive(recs[b], int(K)) for b in range(-1, 400)}
        out = {}
        for k in ["ratio_err", "ratio_hi", "ratio_err_unpl", "d_sens_all", "d_sens_unpl", "ad_err", "fx_err", "full_acc", "ad_acc_all"]:
            arr = np.array([q[b][k] for b in range(400)])
            out[k] = {"orig": q[-1][k], "q025": float(np.nanpercentile(arr, 2.5)), "q975": float(np.nanpercentile(arr, 97.5))}
        res[f"K{K}"] = out
    json.dump(res, open(f"{out_dir}/summary_drift.json", "w"), indent=1)
    open(f"{out_dir}/DONE_drift", "w").write(time.strftime("%Y-%m-%d %H:%M:%S %Z") + "\n")
    for K in ["8", "12"]:
        o = res[f"K{K}"]
        print(K, "err_red %.3f [%.3f, %.3f]" % (1 - o["ratio_err"]["orig"], 1 - o["ratio_err"]["q975"], 1 - o["ratio_err"]["q025"]),
              "hi_red %.3f [%.3f, %.3f]" % (1 - o["ratio_hi"]["orig"], 1 - o["ratio_hi"]["q975"], 1 - o["ratio_hi"]["q025"]))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "summarize":
        summarize(sys.argv[2])
    else:
        raise SystemExit(__doc__)
