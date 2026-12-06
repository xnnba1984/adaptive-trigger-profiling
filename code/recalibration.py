"""Nested cross-fitted recalibration of the posterior trigger probabilities.

Same samples, designs, selection orders, folds and bootstrap seeds as the miss-cost analysis (miss_cost.py). Only the
classification changes. The posterior probability p of "rating >= tau" is recalibrated by P = expit(a + b logit p),
with (a, b) estimated from training persons only. For test fold f and each other fold g, the model and the fixed
short form are trained on the folds other than f and g, and the same test is run on the persons in g. The pooled
(p, truth) pairs over g != f give the map applied to fold f.

Usage: python code/recalibration.py selftest
       python code/recalibration.py run <fgv|enzler|iads> results/recalibration <b_start> <b_end>
       python code/recalibration.py merge results/recalibration
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import glob, json, sys, time
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri, expit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import miss_cost as MT

KS = MT.KS
SEED = MT.SEED
PCLIP = 1e-6
MISS_COST_DIR = f"{ROOT}/results/miss_cost"
W_MAIN = MT.W_MAIN
DESIGNS = ["ad", "fx"]


# ---------------------------------------------------------------- recalibration helpers
def logit_of_z(z):
    p = np.clip(ndtr(z), PCLIP, 1 - PCLIP)
    return np.log(p / (1 - p))


def fit_logistic(x, y, w):
    """Weighted logistic regression of y on (1, x): Newton-Raphson with backtracking on the (concave) log-likelihood,
    stopped when the Newton decrement is below 1e-10. Returns (a, b, converged)."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])

    def nll(bt):
        eta = X @ bt
        return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))
    f0 = nll(beta)
    for _ in range(500):
        p = expit(X @ beta)
        g = X.T @ (w * (y - p))
        H = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        if 0.5 * float(g @ step) < 1e-10:
            return float(beta[0]), float(beta[1]), True
        t = 1.0
        while True:
            nb = beta + t * step
            f1 = nll(nb)
            if f1 <= f0 or t < 1e-10:
                break
            t *= 0.5
        beta, f0 = nb, f1
    return float(beta[0]), float(beta[1]), False


def strata(ds, played_mask, design):
    """Which sounds are recalibrated, and with which map. Noise-free data: unplayed only (played truths are known)."""
    if ds == "enzler":
        if design == "full":
            return {"all": np.ones_like(played_mask)}
        return {"pl": played_mask, "un": ~played_mask}
    return {"un": ~played_mask}


def calib_stats(x, y, w):
    """Calibration intercept and slope (logistic of y on logit p), Brier, mean p and observed rate, all weighted."""
    p = expit(x)
    a, b, ok = fit_logistic(x, y, w)
    sw = w.sum()
    return {"icpt": a, "slope": b, "brier": float((w * (p - y) ** 2).sum() / sw), "mean_p": float((w * p).sum() / sw),
            "obs": float((w * y).sum() / sw), "n": float(sw), "ok": bool(ok)}


# ---------------------------------------------------------------- dataset extras (Enzler full-battery posterior)
def enzler_full(prior, i, A2, OBS, TRU, tau):
    mu, Sig, s2 = prior
    post = A2.NoisyPost(mu, Sig, s2)
    m = OBS.shape[1]
    for j in range(m):
        post.observe(j, OBS[i, j])
    return MT.z_noisy(post, tau), TRU[i] >= tau


def inner_seed(b, f, i):
    return SEED + 5_000_000 + 100_000 * (b + 1) + 1000 * f + int(i)


# ---------------------------------------------------------------- one bootstrap replicate
def replicate(b, ds, ctx, extra, keep_rows=False):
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

    raw = {"ad": {K: MT.zero_sums() for K in KS}, "fx": {K: MT.zero_sums() for K in KS}, "full": MT.zero_sums(),
           "full1": {"fn": 0.0, "fp": 0.0, "any_fn": 0.0}}
    rec = {"ad": {K: MT.zero_sums() for K in KS}, "fx": {K: MT.zero_sums() for K in KS}, "full": MT.zero_sums()}
    cal_pts = {}                      # (design, K) -> lists of x_raw, x_rec, y, w on test persons
    maps_out, n_fallback, cnt, rows = {}, 0, 0, []
    designs_keys = [(nm, K) for nm in DESIGNS for K in KS] + ([("full", 0)] if ds == "enzler" else [])

    def collect(store, key, z, played_mask, truth, c):
        nm = key[0]
        for st, mask in strata(ds, played_mask, nm).items():
            if mask.any():
                store.setdefault((key, st), []).append((logit_of_z(z[mask]), truth[mask].astype(float), np.full(int(mask.sum()), float(c))))

    for f in range(10):
        te, trr = np.where(rf == f)[0], np.where(rf != f)[0]
        tr_rows = idx[trr]
        prior = fit(tr_rows)
        order = order_fn(prior, tr_rows)
        # ---- inner cross-fitting on the training persons
        inner = {}
        for g in range(10):
            if g == f:
                continue
            in_rows = idx[(rf != f) & (rf != g)]
            prior_g = fit(in_rows)
            order_g = order_fn(prior_g, in_rows)
            ug, mg = np.unique(idx[rf == g], return_counts=True)
            for i, c in zip(ug, mg):
                res = evaluate(prior_g, order_g, int(i), b, seed=inner_seed(b, f, i), keep_z=True)
                if res is None:
                    continue
                ad, fx, full, full1 = res
                for nm, tr in [("ad", ad), ("fx", fx)]:
                    for K in KS:
                        z, played, truth = tr[K][2]
                        pm = np.zeros(len(z), bool)
                        pm[played] = True
                        collect(inner, (nm, K), z, pm, truth, c)
                if ds == "enzler":
                    zf, tf = enzler_full(prior_g, int(i), *extra)
                    collect(inner, ("full", 0), zf, np.ones(len(zf), bool), tf, c)
        maps = {}
        for (key, st), parts in inner.items():
            x = np.concatenate([p[0] for p in parts])
            y = np.concatenate([p[1] for p in parts])
            w = np.concatenate([p[2] for p in parts])
            a_, b_, ok = fit_logistic(x, y, w)
            if (not ok) or (not np.isfinite(b_)) or b_ <= 0:
                a_, b_ = 0.0, 1.0
                n_fallback += 1
            maps[(key, st)] = (a_, b_)
        maps_out[f] = {f"{key[0]}_K{key[1]}_{st}": [round(v, 6) for v in ab] for (key, st), ab in maps.items()}

        def apply(key, z, played_mask):
            znew = z.copy()
            xr = np.full(len(z), np.nan)
            for st, mask in strata(ds, played_mask, key[0]).items():
                if not mask.any():
                    continue
                a_, b_ = maps[(key, st)]
                pn = np.clip(expit(a_ + b_ * logit_of_z(z[mask])), 1e-15, 1 - 1e-15)
                znew[mask] = ndtri(pn)
                xr[mask] = np.log(pn / (1 - pn))
            return znew, xr

        # ---- test persons
        uniq, mult = np.unique(idx[te], return_counts=True)
        for i, c in zip(uniq, mult):
            res = evaluate(prior, order, int(i), b, keep_z=True)
            if res is None:
                continue
            ad, fx, full, full1 = res
            for nm, tr in [("ad", ad), ("fx", fx)]:
                for K in KS:
                    v, s, (z, played, truth) = tr[K]
                    for fld in MT.VFIELDS:
                        raw[nm][K]["v"][fld] += c * v[fld]
                    for fld in MT.SFIELDS:
                        raw[nm][K]["s"][fld] += c * s[fld]
                        rec[nm][K]["s"][fld] += c * s[fld]
                    pm = np.zeros(len(z), bool)
                    pm[played] = True
                    zr, xr = apply((nm, K), z, pm)
                    vr, _ = MT.metrics_c(truth, zr, played, np.zeros(len(z)), np.inf)
                    for fld in MT.VFIELDS:
                        rec[nm][K]["v"][fld] += c * vr[fld]
                    elig = ~np.isnan(xr)
                    cal_pts.setdefault((nm, K), []).append((logit_of_z(z[elig]), xr[elig], truth[elig].astype(float), np.full(int(elig.sum()), float(c))))
                    if keep_rows:
                        rows.append(pd.DataFrame({"person": int(i), "fold": f, "design": nm, "K": K, "sound": np.arange(len(z)),
                                                  "played": pm.astype(int), "truth": truth.astype(int), "p_raw": ndtr(z), "p_rec": ndtr(zr)}))
            v, s = full
            for fld in MT.VFIELDS:
                raw["full"]["v"][fld] += c * v[fld]
            for fld in MT.SFIELDS:
                raw["full"]["s"][fld] += c * s[fld]
                rec["full"]["s"][fld] += c * s[fld]
            if ds == "enzler":
                zf, tf = enzler_full(prior, int(i), *extra)
                allp = np.ones(len(zf), bool)
                zr, xr = apply(("full", 0), zf, allp)
                vr, _ = MT.metrics_c(tf, zr, np.arange(len(zf)), np.zeros(len(zf)), np.inf)
                cal_pts.setdefault(("full", 0), []).append((logit_of_z(zf), xr, tf.astype(float), np.full(len(zf), float(c))))
                if keep_rows:
                    rows.append(pd.DataFrame({"person": int(i), "fold": f, "design": "full", "K": len(zf), "sound": np.arange(len(zf)),
                                              "played": 1, "truth": tf.astype(int), "p_raw": ndtr(zf), "p_rec": ndtr(zr)}))
            else:
                vr = v
            for fld in MT.VFIELDS:
                rec["full"]["v"][fld] += c * vr[fld]
            if full1 is not None:
                for fld in full1:
                    raw["full1"][fld] += c * full1[fld]
            cnt += int(c)

    calib = {}
    for (nm, K), parts in cal_pts.items():
        xr0 = np.concatenate([p[0] for p in parts])
        xr1 = np.concatenate([p[1] for p in parts])
        y = np.concatenate([p[2] for p in parts])
        w = np.concatenate([p[3] for p in parts])
        calib[f"{nm}_K{K}"] = {"raw": calib_stats(xr0, y, w), "rec": calib_stats(xr1, y, w)}

    def pack(sm):
        return {"v": {f_: [float(x) for x in sm["v"][f_]] for f_ in MT.VFIELDS}, "s": {f_: float(sm["s"][f_]) for f_ in MT.SFIELDS}}
    out = {"b": int(b), "n_eval": cnt, "n_fallback": n_fallback,
           "sums_raw": {"ad": {str(K): pack(raw["ad"][K]) for K in KS}, "fx": {str(K): pack(raw["fx"][K]) for K in KS},
                        "full": pack(raw["full"]), "full1": raw["full1"]},
           "sums_rec": {"ad": {str(K): pack(rec["ad"][K]) for K in KS}, "fx": {str(K): pack(rec["fx"][K]) for K in KS},
                        "full": pack(rec["full"]), "full1": raw["full1"]},
           "calib": calib}
    if b < 0:
        out["maps"] = maps_out
    else:
        sl = [ab[1] for mp in maps_out.values() for ab in mp.values()]
        out["map_slope_range"] = [float(np.min(sl)), float(np.max(sl))]
    return out, rows


def make_extra(ds):
    if ds != "enzler":
        return None
    import enzler as A2
    R3, grp, text, mq, sounds, cat = A2.load()
    return (A2, R3[:, :, 0], R3[:, :, 1:].mean(axis=2), 75.0)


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
    ctx = MT.setup(ds)
    extra = make_extra(ds)
    for b in range(b0, b1):
        if b in done:
            continue
        t0 = time.time()
        rec, rows = replicate(b, ds, ctx, extra, keep_rows=(b < 0))
        rec["dataset"] = ds
        rec["sec"] = round(time.time() - t0, 2)
        if b < 0:
            pd.concat(rows, ignore_index=True).to_csv(os.path.join(outd, f"calib_recal_orig_{ds}.csv.gz"), index=False, compression="gzip")
        with open(fp, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if b % 10 == 0 or b < 0:
            print(ds, "replicate", b, "n_eval", rec["n_eval"], "fallbacks", rec["n_fallback"], "sec", rec["sec"], flush=True)


# ---------------------------------------------------------------- merge
def raw_vs_miss_cost(recs, ds):
    mt = MT.load_recs(MISS_COST_DIR, ds)
    maxd, ncmp = 0.0, 0
    for b, r in recs.items():
        if b not in mt:
            continue
        assert r["n_eval"] == mt[b]["n_eval"], (ds, b)
        for part in ["ad", "fx"]:
            for K in KS:
                A, B = r["sums_raw"][part][str(K)], mt[b]["sums"][part][str(K)]
                for f_ in MT.VFIELDS:
                    maxd = max(maxd, float(np.abs(np.asarray(A["v"][f_]) - np.asarray(B["v"][f_])).max()))
                for f_ in MT.SFIELDS:
                    maxd = max(maxd, abs(A["s"][f_] - B["s"][f_]))
        for f_ in MT.VFIELDS:
            maxd = max(maxd, float(np.abs(np.asarray(r["sums_raw"]["full"]["v"][f_]) - np.asarray(mt[b]["sums"]["full"]["v"][f_])).max()))
        ncmp += 1
    return {"n_replicates_compared": ncmp, "max_abs_diff": maxd}


def summarize(vals, ratio=False):
    v = np.asarray(vals, float)
    fin = v[np.isfinite(v)]
    if not len(fin):
        return {}
    d = {"q025": float(np.quantile(fin, .025)), "q975": float(np.quantile(fin, .975)), "median": float(np.median(fin)),
         "n_finite": int(len(fin)), "p_lt_0": float((fin < 0).mean()), "p_gt_0": float((fin > 0).mean())}
    if ratio:
        d["p_lt_1"] = float((fin < 1).mean())
    return d


PAIR = [f"w{w}_{k}" for w in W_MAIN for k in ["ad_loss", "fx_loss", "ad_sens", "fx_sens", "ad_fn", "fx_fn", "ad_fp", "fx_fp",
                                              "ratio_loss", "d_sens", "d_fp", "d_loss", "d_sens_same_fp", "ad_cstar", "fx_cstar",
                                              "full_sens", "full_fp", "d_sens_vs_full", "d_fp_vs_full"]]


def merge(outd):
    out = {}
    for ds in MT.DATASETS:
        recs = {}
        for fp in sorted(glob.glob(os.path.join(outd, f"boot_{ds}_*.jsonl"))):
            for ln in open(fp):
                if ln.strip():
                    r = json.loads(ln)
                    recs.setdefault(r["b"], r)
        if not recs:
            continue
        bs = [b for b in sorted(recs) if b >= 0]
        orig = recs.get(-1)
        res = {"n_boot": len(bs), "n_eval_orig": orig["n_eval"] if orig else None, "raw_reproduces_miss_cost": raw_vs_miss_cost(recs, ds),
               "n_fallback_total": int(sum(r["n_fallback"] for r in recs.values())),
               "sec_per_replicate_median": float(np.median([recs[b]["sec"] for b in bs])) if bs else None,
               "maps_orig": orig.get("maps") if orig else None}

        def as_rec(r, which):
            return {"n_eval": r["n_eval"], "sums": r[which]}
        for K in KS:
            QR = {b: MT.derive(as_rec(recs[b], "sums_raw"), K)[0] for b in bs}
            QC = {b: MT.derive(as_rec(recs[b], "sums_rec"), K)[0] for b in bs}
            q0r = MT.derive(as_rec(orig, "sums_raw"), K)[0] if orig else {}
            q0c = MT.derive(as_rec(orig, "sums_rec"), K)[0] if orig else {}
            summ = {"rec": {}, "raw": {}, "rec_minus_raw": {}}
            for key in (q0c.keys() if orig else QC[bs[0]].keys()):
                summ["rec"][key] = {"orig": q0c.get(key), **summarize([QC[b][key] for b in bs], ratio="_ratio_" in key)}
                summ["raw"][key] = {"orig": q0r.get(key), **summarize([QR[b][key] for b in bs], ratio="_ratio_" in key)}
            for key in PAIR:
                if key in q0c:
                    summ["rec_minus_raw"][key] = {"orig": (q0c[key] - q0r[key]) if orig else None,
                                                  **summarize([QC[b][key] - QR[b][key] for b in bs])}
            cal = {}
            for dk in [f"ad_K{K}", f"fx_K{K}"] + ([f"full_K0"] if ds == "enzler" else []):
                if orig and dk in orig["calib"]:
                    cal[dk] = {}
                    for which in ["raw", "rec"]:
                        cal[dk][which] = {}
                        for stat in ["icpt", "slope", "brier", "mean_p", "obs"]:
                            cal[dk][which][stat] = {"orig": orig["calib"][dk][which][stat],
                                                    **summarize([recs[b]["calib"][dk][which][stat] for b in bs])}
            summ["calibration"] = cal
            res[f"K{K}"] = summ
        out[ds] = res
    json.dump(out, open(os.path.join(outd, "summary.json"), "w"), indent=1)
    for ds, res in out.items():
        print(f"== {ds}: n_boot {res['n_boot']}, n_eval {res['n_eval_orig']}, raw vs miss-cost {res['raw_reproduces_miss_cost']}, "
              f"fallbacks {res['n_fallback_total']}")
        s = res["K8"]
        for dk, c in s["calibration"].items():
            print(f"  calib {dk}: slope raw {c['raw']['slope']['orig']:.2f} -> rec {c['rec']['slope']['orig']:.2f} "
                  f"[{c['rec']['slope'].get('q025', float('nan')):.2f}, {c['rec']['slope'].get('q975', float('nan')):.2f}]; "
                  f"icpt raw {c['raw']['icpt']['orig']:.2f} -> rec {c['rec']['icpt']['orig']:.2f}; "
                  f"brier {c['raw']['brier']['orig']:.4f} -> {c['rec']['brier']['orig']:.4f}")
        for w in W_MAIN:
            line = [f"  w{w}"]
            for key in ["ad_sens", "fx_sens", "ad_fp", "fx_fp", "ratio_loss", "ad_cstar"]:
                kk = f"w{w}_{key}"
                d, d0 = s["rec"][kk], s["raw"][kk]
                line.append(f"{key} raw {d0['orig']:.3f} rec {d['orig']:.3f} [{d.get('q025', float('nan')):.3f}, {d.get('q975', float('nan')):.3f}]")
            dl = s["rec_minus_raw"][f"w{w}_ad_loss"]
            line.append(f"ad_loss rec-raw {dl['orig']:+.3f} [{dl.get('q025', float('nan')):+.3f}, {dl.get('q975', float('nan')):+.3f}]")
            print("; ".join(line))


def selftest():
    for ds in ["fgv", "enzler"]:
        ctx = MT.setup(ds)
        extra = make_extra(ds)
        t0 = time.time()
        rec, _ = replicate(-1, ds, ctx, extra)
        chk = raw_vs_miss_cost({-1: rec}, ds)
        print(f"{ds} b=-1: n_eval {rec['n_eval']}, raw vs miss-cost {chk}, fallbacks {rec['n_fallback']}, {time.time() - t0:.1f}s")
        assert chk["max_abs_diff"] == 0.0
        for dk, c in rec["calib"].items():
            print(f"   {dk}: slope {c['raw']['slope']:.2f} -> {c['rec']['slope']:.2f}, icpt {c['raw']['icpt']:.2f} -> {c['rec']['icpt']:.2f}, "
                  f"brier {c['raw']['brier']:.4f} -> {c['rec']['brier']:.4f}, mean p {c['raw']['mean_p']:.3f} -> {c['rec']['mean_p']:.3f} (obs {c['raw']['obs']:.3f})")
        n = rec["n_eval"]
        for w in [1, 2, 4]:
            k = MT.IDX_W[w]
            for nm in ["ad", "fx"]:
                R0, R1 = rec["sums_raw"][nm]["8"], rec["sums_rec"][nm]["8"]
                fn0, fp0 = R0["v"]["fn_all"][k] / n, R0["v"]["fp_all"][k] / n
                fn1, fp1 = R1["v"]["fn_all"][k] / n, R1["v"]["fp_all"][k] / n
                print(f"   K8 w={w} {nm}: FN {fn0:.2f} -> {fn1:.2f}, FP {fp0:.2f} -> {fp1:.2f}, loss {w * fn0 + fp0:.2f} -> {w * fn1 + fp1:.2f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    elif mode == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif mode == "merge":
        merge(sys.argv[2])
