"""Primary analysis: the adaptive test versus the accuracy-optimized fixed short form after 8 and 12 sounds,
in the Andermane, Enzler and Trumbull data, with the retraining person-level bootstrap.

Designs: the adaptive test with exposure penalty lambda = 1 (adapt_safe) and the accuracy-optimized fixed short form
(lambda = 0). For the Andermane and Enzler data the fixed order is built greedily on the training raters. For the
Trumbull data it is built for each person on 2,000 clipped draws from the fitted model, restricted to the sounds that
person rated. Outcomes include misclassifications, high-distress plays, missed triggers among unplayed sounds and
trigger sensitivity.

Bootstrap: participants are resampled within groups, and every model component is refit within the training folds
of each replicate. Replicate b = -1 is the original sample.

Usage: python code/main_bootstrap.py run <fgv|enzler|iads> results/main <b_start> <b_end>
           (writes boot_<ds>_<b_start>_<b_end>.jsonl; a rerun skips finished replicates)
       python code/main_bootstrap.py merge results/main
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import glob, json, sys, time
import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

SEED = 20261201
KS = [8, 12]
KMAX = 12
NDRAW = 2000
MIN_AVAIL = 30
SHRINK = 0.3
FIELDS = ["n_err", "exp_hi", "err_unpl", "fn_unpl", "fp_unpl", "fn_all", "n_trig", "n_trig_unpl", "trig_played",
          "any_fn_unpl", "sens_p", "has_trig", "n_items", "n_unpl"]
DATASETS = ["fgv", "enzler", "iads"]


# ---------------------------------------------------------------- per-person metrics and traces
def metrics(truth, cls, played, obs, tau_hi):
    """truth, cls: boolean arrays over the person's sounds; played: indices; obs: observed ratings (exposure)."""
    m = len(truth)
    pm = np.zeros(m, bool)
    pm[np.asarray(played, int)] = True
    un = ~pm
    n_trig = int(truth.sum())
    fn_all = int((truth & ~cls).sum())
    fn_unpl = int((truth & ~cls & un).sum())
    fp_unpl = int((~truth & cls & un).sum())
    return {"n_err": int((cls != truth).sum()), "exp_hi": int((obs[pm] >= tau_hi).sum()),
            "err_unpl": fn_unpl + fp_unpl, "fn_unpl": fn_unpl, "fp_unpl": fp_unpl, "fn_all": fn_all,
            "n_trig": n_trig, "n_trig_unpl": int((truth & un).sum()), "trig_played": int((truth & pm).sum()),
            "any_fn_unpl": int(fn_unpl > 0), "sens_p": (1.0 - fn_all / n_trig) if n_trig > 0 else 0.0,
            "has_trig": int(n_trig > 0), "n_items": m, "n_unpl": int(un.sum())}


def trace_engine(r, mu, Sig, design, tau, tau_hi, order=None, lam=1.0):
    """Mirror of engine.run_person for adapt_safe / fixed orders (noise-free), returning metrics at K in KS."""
    post = E.Posterior(mu, Sig)
    truth = r >= tau
    played, out = [], {}
    for step in range(1, KMAX + 1):
        if design == "fixed":
            j = order[step - 1]
        else:
            cand, emc = E.expected_misclass_after(post, tau)
            if len(cand) == 0:
                j = int(np.where(~post.obs)[0][0])
            else:
                score = emc.copy()
                if lam > 0:
                    sd = post.sd()[cand]
                    score = score + lam * ndtr((post.m[cand] - tau_hi) / np.maximum(sd, 1e-9))
                j = int(cand[np.argmin(score)])
        post.observe(j, r[j])
        played.append(j)
        if step in KS:
            out[step] = metrics(truth, post.m >= tau, played, r, tau_hi)
    return out


def trace_noisy(A2, mu, Sig, s2, obs, truth_val, tau, tau_hi, design, order=None):
    """Mirror of enzler.run for adapt_safe / fixed orders (noisy observations), returning metrics at K in KS."""
    post = A2.NoisyPost(mu, Sig, s2)
    truth = truth_val >= tau
    played, out = [], {}
    for k in range(1, KMAX + 1):
        if design == "fixed":
            j = order[k - 1]
        else:
            cand, emc = post.exp_misclass(tau)
            sd = np.sqrt(np.clip(np.diag(post.C)[cand] + s2, 1e-12, None))
            sc = emc + A2.LAM * (1 - ndtr((tau_hi - post.m[cand]) / sd))
            j = int(cand[np.argmin(sc)])
        post.observe(j, obs[j])
        played.append(j)
        if k in KS:
            out[k] = metrics(truth, post.m >= tau, played, obs, tau_hi)
    return out


# ---------------------------------------------------------------- datasets
def setup(ds):
    if ds == "fgv":
        import andermane_checklist as CK
        R, X, group = CK.load(use_cat=True)
        tau, tau_hi = 50.0, 75.0

        def fit(rows):
            return E.fit_population(R[rows])

        def order_fn(prior, rows):
            return E.greedy_emp_order(prior[0], prior[1], R[rows], tau, KMAX)

        def evaluate(prior, order, i, b, seed=None):
            if group[i] != "misophonic":
                return None
            r = R[i]
            ad = trace_engine(r, prior[0], prior[1], "adapt", tau, tau_hi, lam=1.0)
            fx = trace_engine(r, prior[0], prior[1], "fixed", tau, tau_hi, order=order)
            full = metrics(r >= tau, r >= tau, np.arange(len(r)), r, tau_hi)
            return ad, fx, full
        return group, fit, order_fn, evaluate

    if ds == "enzler":
        import enzler as A2
        R3, grp, text, mq, sounds, cat = A2.load()
        OBS, TRU = R3[:, :, 0], R3[:, :, 1:].mean(axis=2)
        m = R3.shape[1]
        tau, tau_hi = 75.0, 90.0
        A2.LAM = 1.0

        def fit(rows):
            Rbar = R3[rows].mean(axis=2)
            s2 = float(np.mean(np.var(R3[rows], axis=2, ddof=1)))
            return Rbar.mean(axis=0), A2.psd(np.cov(Rbar, rowvar=False) - (s2 / 3) * np.eye(m)), s2

        def order_fn(prior, rows):
            return A2.greedy_emp(prior[0], prior[1], prior[2], OBS[rows], TRU[rows], tau, KMAX)

        def evaluate(prior, order, i, b, seed=None):
            if grp[i] != "yes":
                return None
            mu, Sig, s2 = prior
            ad = trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "adapt")
            fx = trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=order)
            full = metrics(TRU[i] >= tau, OBS[i] >= tau, np.arange(m), OBS[i], tau_hi)
            return ad, fx, full
        return grp, fit, order_fn, evaluate

    import trumbull as V1
    import trumbull_designs as B3
    R, grp, tau, tau_hi = V1.load("NEG")

    def fit(rows):
        return V1.pairwise_cov(R[rows], SHRINK)

    def order_fn(prior, rows):
        return None

    def evaluate(prior, order, i, b, seed=None):
        if grp[i] != 1:
            return None
        A = np.where(~np.isnan(R[i]))[0]
        if len(A) < MIN_AVAIL:
            return None
        mu, Sig = prior
        r, muA, SA = R[i, A], mu[A], Sig[np.ix_(A, A)]
        sd = (SEED + 3_000_000 + 1000 * (b + 1) + int(i)) if seed is None else seed
        prng = np.random.default_rng(sd)
        D = np.clip(prng.multivariate_normal(muA, SA, size=NDRAW, method="eigh"), 1, 9)
        fo = B3.fixed_orders(muA, SA, D, tau, tau_hi, [0.0], KMAX)[0.0]
        ad = trace_engine(r, muA, SA, "adapt", tau, tau_hi, lam=1.0)
        fx = trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=fo)
        full = metrics(r >= tau, r >= tau, np.arange(len(r)), r, tau_hi)
        return ad, fx, full
    return grp, fit, order_fn, evaluate


# ---------------------------------------------------------------- bootstrap replicate
def replicate(b, ctx, keep_rows=False):
    group, fit, order_fn, evaluate = ctx
    n = len(group)
    if b < 0:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(SEED + 7000 + b)
        idx = np.concatenate([rng.choice(np.where(group == g)[0], size=int((group == g).sum()), replace=True) for g in np.unique(group)])
    frng = np.random.default_rng(SEED + 8000 + max(b, 0))
    uids = np.unique(idx)
    fold_of = {}
    for g in np.unique(group):
        ids = frng.permutation(uids[group[uids] == g])
        for k, u in enumerate(ids):
            fold_of[int(u)] = k % 10
    rf = np.array([fold_of[int(u)] for u in idx])
    sums = {"ad": {K: dict.fromkeys(FIELDS, 0.0) for K in KS}, "fx": {K: dict.fromkeys(FIELDS, 0.0) for K in KS},
            "full": dict.fromkeys(FIELDS, 0.0)}
    cnt, rows = 0, []
    for f in range(10):
        te, trr = np.where(rf == f)[0], np.where(rf != f)[0]
        tr_rows = idx[trr]
        prior = fit(tr_rows)
        order = order_fn(prior, tr_rows)
        uniq, mult = np.unique(idx[te], return_counts=True)
        for i, c in zip(uniq, mult):
            res = evaluate(prior, order, int(i), b)
            if res is None:
                continue
            ad, fx, full = res
            for nm, tr in [("ad", ad), ("fx", fx)]:
                for K in KS:
                    for fld in FIELDS:
                        sums[nm][K][fld] += c * tr[K][fld]
            for fld in FIELDS:
                sums["full"][fld] += c * full[fld]
            cnt += int(c)
            if keep_rows:
                for nm, tr in [("ad", ad), ("fx", fx)]:
                    for K in KS:
                        rows.append({"person": int(i), "fold": f, "design": nm, "K": K, **tr[K]})
                rows.append({"person": int(i), "fold": f, "design": "full", "K": full["n_items"], **full})
    out = {"b": int(b), "n_eval": cnt,
           "sums": {"ad": {str(K): sums["ad"][K] for K in KS}, "fx": {str(K): sums["fx"][K] for K in KS}, "full": sums["full"]}}
    return out, rows


def done_bs(outd, ds):
    done = set()
    for fp in glob.glob(os.path.join(outd, f"boot_{ds}_*.jsonl")):
        for ln in open(fp):
            try:
                done.add(json.loads(ln)["b"])
            except Exception:
                pass
    return done


def run(ds, outd, b0, b1):
    os.makedirs(outd, exist_ok=True)
    fp = os.path.join(outd, f"boot_{ds}_{b0}_{b1}.jsonl")
    done = done_bs(outd, ds)
    ctx = setup(ds)
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        rec, rows = replicate(b, ctx, keep_rows=(b < 0))
        rec["dataset"] = ds
        rec["sec"] = round(time.time() - t0, 2)
        if b < 0:
            pd.DataFrame(rows).to_csv(os.path.join(outd, f"per_person_orig_{ds}.csv"), index=False)
        with open(fp, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if b % 10 == 0 or b < 0:
            print(ds, "replicate", b, "n_eval", rec["n_eval"], "sec", rec["sec"], flush=True)


# ---------------------------------------------------------------- derived quantities and merge
def derive(rec, K):
    n = rec["n_eval"]
    a, f, full = rec["sums"]["ad"][str(K)], rec["sums"]["fx"][str(K)], rec["sums"]["full"]
    q = {}
    for nm, s in [("ad", a), ("fx", f)]:
        q[f"{nm}_err"] = s["n_err"] / n
        q[f"{nm}_hi"] = s["exp_hi"] / n
        q[f"{nm}_err_unpl"] = s["err_unpl"] / n
        q[f"{nm}_fn_unpl"] = s["fn_unpl"] / n
        q[f"{nm}_fp_unpl"] = s["fp_unpl"] / n
        q[f"{nm}_fn_all"] = s["fn_all"] / n
        q[f"{nm}_sens_unpl"] = 1 - s["fn_unpl"] / s["n_trig_unpl"] if s["n_trig_unpl"] > 0 else float("nan")
        q[f"{nm}_sens_all"] = 1 - s["fn_all"] / s["n_trig"] if s["n_trig"] > 0 else float("nan")
        q[f"{nm}_sens_person"] = s["sens_p"] / s["has_trig"] if s["has_trig"] > 0 else float("nan")
        q[f"{nm}_any_fn_unpl"] = s["any_fn_unpl"] / n
        q[f"{nm}_trig_played"] = s["trig_played"] / n
        q[f"{nm}_n_trig_unpl"] = s["n_trig_unpl"] / n
        q[f"{nm}_acc_unpl"] = 1 - s["err_unpl"] / s["n_unpl"]
        q[f"{nm}_acc_all"] = 1 - s["n_err"] / s["n_items"]
    q["n_trig"] = a["n_trig"] / n
    q["n_items"] = a["n_items"] / n
    q["ratio_err"] = q["ad_err"] / q["fx_err"] if q["fx_err"] > 0 else float("nan")
    q["ratio_hi"] = q["ad_hi"] / q["fx_hi"] if q["fx_hi"] > 0 else float("nan")
    q["ratio_err_unpl"] = q["ad_err_unpl"] / q["fx_err_unpl"] if q["fx_err_unpl"] > 0 else float("nan")
    q["ratio_fn_unpl"] = q["ad_fn_unpl"] / q["fx_fn_unpl"] if q["fx_fn_unpl"] > 0 else float("nan")
    for k in ["err", "hi", "err_unpl", "fn_unpl", "fp_unpl", "fn_all", "sens_unpl", "sens_all", "sens_person", "any_fn_unpl", "trig_played", "acc_unpl"]:
        q[f"d_{k}"] = q[f"ad_{k}"] - q[f"fx_{k}"]
    q["full_err"] = full["n_err"] / n
    q["full_fn"] = full["fn_all"] / n
    q["full_fp"] = (full["n_err"] - full["fn_all"]) / n
    q["full_sens"] = 1 - full["fn_all"] / full["n_trig"] if full["n_trig"] > 0 else float("nan")
    q["full_hi"] = full["exp_hi"] / n
    q["full_acc"] = 1 - full["n_err"] / full["n_items"]
    q["full_any_fn"] = full["any_fn_unpl"] / n
    return q


def load_recs(outd, ds):
    recs = {}
    for fp in sorted(glob.glob(os.path.join(outd, f"boot_{ds}_*.jsonl"))):
        for ln in open(fp):
            if ln.strip():
                r = json.loads(ln)
                recs.setdefault(r["b"], r)
    return recs


def merge(outd):
    out = {}
    for ds in DATASETS:
        recs = load_recs(outd, ds)
        if not recs:
            continue
        boots = [recs[b] for b in sorted(recs) if b >= 0]
        orig = recs.get(-1)
        res = {"n_boot": len(boots), "n_eval_orig": orig["n_eval"] if orig else None,
               "sec_per_replicate_median": float(np.median([r.get("sec", np.nan) for r in boots])) if boots else None}
        for K in KS:
            Q = [derive(r, K) for r in boots]
            q0 = derive(orig, K) if orig else {}
            keys = list(Q[0].keys()) if Q else list(q0.keys())
            summ = {}
            for k in keys:
                v = np.array([x[k] for x in Q], float)
                fin = v[np.isfinite(v)]
                d = {"orig": q0.get(k)}
                if len(fin):
                    d.update({"q025": float(np.quantile(fin, .025)), "q975": float(np.quantile(fin, .975)), "median": float(np.median(fin)), "n_finite": int(len(fin))})
                    if k.startswith("d_"):
                        d.update({"p_lt_0": float((fin < 0).mean()), "p_gt_0": float((fin > 0).mean())})
                    if k.startswith("ratio_"):
                        d.update({"p_lt_1": float((fin < 1).mean())})
                summ[k] = d
            res[f"K{K}"] = summ
        out[ds] = res
    json.dump(out, open(os.path.join(outd, "summary.json"), "w"), indent=1)
    show = ["ratio_err", "ratio_hi", "d_err", "ad_fn_unpl", "fx_fn_unpl", "d_fn_unpl", "ad_sens_unpl", "fx_sens_unpl", "d_sens_unpl",
            "d_err_unpl", "ad_sens_all", "fx_sens_all", "d_sens_all", "ad_any_fn_unpl", "fx_any_fn_unpl", "n_trig", "ad_trig_played", "fx_trig_played",
            "full_fn", "full_sens"]
    for ds, res in out.items():
        print(f"== {ds}: n_boot {res['n_boot']}, n_eval {res['n_eval_orig']}")
        for K in KS:
            s = res[f"K{K}"]
            print(f"  K{K}")
            for k in show:
                d = s[k]
                if d.get("q025") is None:
                    continue
                print(f"    {k:18s} {d['orig']:.4f} [{d['q025']:.4f}, {d['q975']:.4f}]")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif mode == "merge":
        merge(sys.argv[2])
