"""Classification thresholds for different costs of a missed trigger.

Same samples, designs, selection orders and retraining bootstrap as the primary analysis (main_bootstrap.py). Only
the classification rule changes. A sound is classified as a trigger when the posterior probability P(rating >= tau)
is at least c, for a grid of c = 1 / (1 + w), where w is the cost of a missed trigger relative to a false alarm.
c = 0.5 is the primary rule (posterior mean >= tau). Classification uses z = (m - tau) / sd and flags z >= Phi^-1(c),
so c = 0.5 reproduces the primary analysis exactly. The merge step checks this against results/main.

Usage: python code/miss_cost.py selftest
       python code/miss_cost.py run <fgv|enzler|iads> results/miss_cost <b_start> <b_end>
       python code/miss_cost.py merge results/miss_cost
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import glob, json, sys, time
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

SEED = 20261201
KS = [8, 12]
KMAX = 12
NDRAW = 2000
MIN_AVAIL = 30
SHRINK = 0.3
MAIN_DIR = f"{ROOT}/results/main"
DATASETS = ["fgv", "enzler", "iads"]
CGRID = np.unique(np.r_[np.arange(1, 100) / 100.0, 1.0 / 3.0])
ZT = ndtri(CGRID)                      # flag if z >= ZT[c]
W_MAIN = [1, 2, 3, 4, 9]
IDX_W = {w: int(np.argmin(np.abs(CGRID - 1.0 / (1 + w)))) for w in W_MAIN}
assert all(abs(CGRID[IDX_W[w]] - 1.0 / (1 + w)) < 1e-12 for w in W_MAIN)
I05 = IDX_W[1]
assert ZT[I05] == 0.0
VFIELDS = ["fn_all", "fp_all", "fn_unpl", "fp_unpl", "any_fn_all", "any_fn_unpl", "n_flag", "sens_p"]
SFIELDS = ["n_trig", "n_items", "n_unpl", "n_trig_unpl", "has_trig", "exp_hi"]


# ---------------------------------------------------------------- per-person metrics over the threshold grid
def metrics_c(truth, z, played, obs, tau_hi):
    """truth: bool (m,), z: (m,) z-scores (+-inf when certain); played: indices; obs: observed ratings (exposure)."""
    m = len(truth)
    pm = np.zeros(m, bool)
    pm[np.asarray(played, int)] = True
    un = ~pm
    F = z[:, None] >= ZT[None, :]                       # m x C
    tr = truth[:, None]
    fn = tr & ~F
    fp = ~tr & F
    n_trig = int(truth.sum())
    fn_all = fn.sum(0)
    v = {"fn_all": fn_all, "fp_all": fp.sum(0), "fn_unpl": (fn & un[:, None]).sum(0), "fp_unpl": (fp & un[:, None]).sum(0),
         "any_fn_all": (fn_all > 0).astype(int), "any_fn_unpl": ((fn & un[:, None]).sum(0) > 0).astype(int),
         "n_flag": F.sum(0), "sens_p": (1.0 - fn_all / n_trig) if n_trig > 0 else np.zeros(len(ZT))}
    s = {"n_trig": n_trig, "n_items": m, "n_unpl": int(un.sum()), "n_trig_unpl": int((truth & un).sum()),
         "has_trig": int(n_trig > 0), "exp_hi": int((obs[pm] >= tau_hi).sum())}
    return v, s


def z_engine(post, tau):
    sd = post.sd()
    pos = sd > 1e-9
    z = np.where(post.m >= tau, np.inf, -np.inf)
    z[pos] = (post.m[pos] - tau) / sd[pos]
    return z


def trace_engine(r, mu, Sig, design, tau, tau_hi, order=None, lam=1.0, keep_z=False):
    """Selection identical to main_bootstrap.trace_engine; returns per-K threshold-grid metrics (and z if asked)."""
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
            z = z_engine(post, tau)
            v, s = metrics_c(truth, z, played, r, tau_hi)
            out[step] = (v, s, (z, list(played), truth) if keep_z else None)
    return out


def z_noisy(post, tau):
    return (post.m - tau) / np.sqrt(np.clip(np.diag(post.C), 0, None) + post.s2 / 2.0)


def trace_noisy(A2, mu, Sig, s2, obs, truth_val, tau, tau_hi, design, order=None, keep_z=False):
    """Selection identical to main_bootstrap.trace_noisy (enzler.run, adapt_safe / fixed)."""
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
            z = z_noisy(post, tau)
            v, s = metrics_c(truth, z, played, obs, tau_hi)
            out[k] = (v, s, (z, list(played), truth) if keep_z else None)
    return out


def certain_z(truth):
    return np.where(truth, np.inf, -np.inf)


# ---------------------------------------------------------------- datasets (as in main_bootstrap.setup)
def setup(ds):
    if ds == "fgv":
        import andermane_checklist as CK
        R, X, group = CK.load(use_cat=True)
        tau, tau_hi = 50.0, 75.0

        def fit(rows):
            return E.fit_population(R[rows])

        def order_fn(prior, rows):
            return E.greedy_emp_order(prior[0], prior[1], R[rows], tau, KMAX)

        def evaluate(prior, order, i, b, seed=None, keep_z=False):
            if group[i] != "misophonic":
                return None
            r = R[i]
            ad = trace_engine(r, prior[0], prior[1], "adapt", tau, tau_hi, lam=1.0, keep_z=keep_z)
            fx = trace_engine(r, prior[0], prior[1], "fixed", tau, tau_hi, order=order, keep_z=keep_z)
            full = metrics_c(r >= tau, certain_z(r >= tau), np.arange(len(r)), r, tau_hi)
            return ad, fx, full, None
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

        def evaluate(prior, order, i, b, seed=None, keep_z=False):
            if grp[i] != "yes":
                return None
            mu, Sig, s2 = prior
            ad = trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "adapt", keep_z=keep_z)
            fx = trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=order, keep_z=keep_z)
            truth = TRU[i] >= tau
            post = A2.NoisyPost(mu, Sig, s2)
            for j in range(m):
                post.observe(j, OBS[i, j])
            full = metrics_c(truth, z_noisy(post, tau), np.arange(m), OBS[i], tau_hi)          # posterior, knob
            obs_cls = OBS[i] >= tau                                                               # rule of the primary analysis
            full1 = {"fn": int((truth & ~obs_cls).sum()), "fp": int((~truth & obs_cls).sum()),
                     "any_fn": int((truth & ~obs_cls).sum() > 0)}
            return ad, fx, full, full1
        return grp, fit, order_fn, evaluate

    import trumbull as V1
    import trumbull_designs as B3
    R, grp, tau, tau_hi = V1.load("NEG")

    def fit(rows):
        return V1.pairwise_cov(R[rows], SHRINK)

    def order_fn(prior, rows):
        return None

    def evaluate(prior, order, i, b, seed=None, keep_z=False):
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
        ad = trace_engine(r, muA, SA, "adapt", tau, tau_hi, lam=1.0, keep_z=keep_z)
        fx = trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=fo, keep_z=keep_z)
        full = metrics_c(r >= tau, certain_z(r >= tau), np.arange(len(r)), r, tau_hi)
        return ad, fx, full, None
    return grp, fit, order_fn, evaluate


# ---------------------------------------------------------------- bootstrap replicate (fold scheme as in the primary analysis)
def zero_sums():
    return {"v": {f: np.zeros(len(CGRID)) for f in VFIELDS}, "s": dict.fromkeys(SFIELDS, 0.0)}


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
    sums = {"ad": {K: zero_sums() for K in KS}, "fx": {K: zero_sums() for K in KS}, "full": zero_sums(),
            "full1": {"fn": 0.0, "fp": 0.0, "any_fn": 0.0}}
    cnt, rows = 0, []
    for f in range(10):
        te, trr = np.where(rf == f)[0], np.where(rf != f)[0]
        tr_rows = idx[trr]
        prior = fit(tr_rows)
        order = order_fn(prior, tr_rows)
        uniq, mult = np.unique(idx[te], return_counts=True)
        for i, c in zip(uniq, mult):
            res = evaluate(prior, order, int(i), b, keep_z=keep_rows)
            if res is None:
                continue
            ad, fx, full, full1 = res
            for nm, tr in [("ad", ad), ("fx", fx)]:
                for K in KS:
                    v, s, zz = tr[K]
                    for fld in VFIELDS:
                        sums[nm][K]["v"][fld] += c * v[fld]
                    for fld in SFIELDS:
                        sums[nm][K]["s"][fld] += c * s[fld]
                    if keep_rows:
                        z, played, truth = zz
                        pm = np.zeros(len(z), bool)
                        pm[played] = True
                        rows.append(pd.DataFrame({"person": int(i), "fold": f, "design": nm, "K": K, "sound": np.arange(len(z)),
                                                  "z": z, "played": pm.astype(int), "truth": truth.astype(int)}))
            v, s = full
            for fld in VFIELDS:
                sums["full"]["v"][fld] += c * v[fld]
            for fld in SFIELDS:
                sums["full"]["s"][fld] += c * s[fld]
            if full1 is not None:
                for fld in full1:
                    sums["full1"][fld] += c * full1[fld]
            cnt += int(c)

    def pack(sm):
        return {"v": {f: [float(x) for x in sm["v"][f]] for f in VFIELDS}, "s": {f: float(sm["s"][f]) for f in SFIELDS}}
    out = {"b": int(b), "n_eval": cnt,
           "sums": {"ad": {str(K): pack(sums["ad"][K]) for K in KS}, "fx": {str(K): pack(sums["fx"][K]) for K in KS},
                    "full": pack(sums["full"]), "full1": sums["full1"]}}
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
            df = pd.concat(rows, ignore_index=True)
            df["p"] = ndtr(df["z"].to_numpy())
            df.to_csv(os.path.join(outd, f"calib_orig_{ds}.csv.gz"), index=False, compression="gzip")
        with open(fp, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if b % 10 == 0 or b < 0:
            print(ds, "replicate", b, "n_eval", rec["n_eval"], "sec", rec["sec"], flush=True)


# ---------------------------------------------------------------- derived quantities
def curves(sm, n):
    v, s = {k: np.asarray(x, float) for k, x in sm["v"].items()}, sm["s"]
    non = s["n_items"] - s["n_trig"]
    out = {"fn": v["fn_all"] / n, "fp": v["fp_all"] / n, "fn_unpl": v["fn_unpl"] / n, "fp_unpl": v["fp_unpl"] / n,
           "sens": 1 - v["fn_all"] / s["n_trig"], "spec": 1 - v["fp_all"] / non,
           "sens_unpl": 1 - v["fn_unpl"] / s["n_trig_unpl"] if s["n_trig_unpl"] > 0 else np.full(len(CGRID), np.nan),
           "any_fn": v["any_fn_all"] / n, "any_fn_unpl": v["any_fn_unpl"] / n, "flag": v["n_flag"] / n,
           "sens_person": v["sens_p"] / s["has_trig"], "err": (v["fn_all"] + v["fp_all"]) / n}
    return out


def interp_at(x_target, x, y, take="max"):
    """y on the curve (x, y) at x_target; ties in x collapsed by max (or min) of y; NaN outside the range."""
    xs = np.unique(x)
    ys = np.array([(y[x == u].max() if take == "max" else y[x == u].min()) for u in xs])
    if x_target < xs[0] - 1e-12 or x_target > xs[-1] + 1e-12:
        return float("nan")
    return float(np.interp(x_target, xs, ys))


def derive(rec, K):
    n = rec["n_eval"]
    A = curves(rec["sums"]["ad"][str(K)], n)
    F = curves(rec["sums"]["fx"][str(K)], n)
    q = {"n_trig": rec["sums"]["ad"][str(K)]["s"]["n_trig"] / n, "n_items": rec["sums"]["ad"][str(K)]["s"]["n_items"] / n,
         "exp_hi_ad": rec["sums"]["ad"][str(K)]["s"]["exp_hi"] / n, "exp_hi_fx": rec["sums"]["fx"][str(K)]["s"]["exp_hi"] / n}
    FU = curves(rec["sums"]["full"], n)
    for w in W_MAIN:
        k = IDX_W[w]
        for nm, C in [("ad", A), ("fx", F)]:
            for key in ["fn", "fp", "sens", "spec", "any_fn", "flag", "sens_person", "fn_unpl", "fp_unpl", "sens_unpl", "err"]:
                q[f"w{w}_{nm}_{key}"] = float(C[key][k])
            q[f"w{w}_{nm}_loss"] = float(w * C["fn"][k] + C["fp"][k])
            # exchange rate relative to c = 0.5 within the design
            q[f"w{w}_{nm}_fn_saved"] = float(C["fn"][I05] - C["fn"][k])
            q[f"w{w}_{nm}_fp_added"] = float(C["fp"][k] - C["fp"][I05])
        q[f"w{w}_ratio_loss"] = q[f"w{w}_ad_loss"] / q[f"w{w}_fx_loss"] if q[f"w{w}_fx_loss"] > 0 else float("nan")
        for key in ["fn", "fp", "sens", "spec", "any_fn", "flag", "sens_person", "loss"]:
            q[f"w{w}_d_{key}"] = q[f"w{w}_ad_{key}"] - q[f"w{w}_fx_{key}"]
        # same false alarms: adaptive sensitivity at the fixed design's FP; same sensitivity: adaptive FP at fixed sens
        q[f"w{w}_ad_sens_at_fx_fp"] = interp_at(F["fp"][k], A["fp"], A["sens"], "max")
        q[f"w{w}_d_sens_same_fp"] = q[f"w{w}_ad_sens_at_fx_fp"] - float(F["sens"][k])
        q[f"w{w}_ad_fp_at_fx_sens"] = interp_at(F["sens"][k], A["sens"], A["fp"], "min")
        q[f"w{w}_d_fp_same_sens"] = q[f"w{w}_ad_fp_at_fx_sens"] - float(F["fp"][k])
        # full battery (posterior version; perfect on noise-free data)
        q[f"w{w}_full_sens"] = float(FU["sens"][k])
        q[f"w{w}_full_fp"] = float(FU["fp"][k])
        q[f"w{w}_full_fn"] = float(FU["fn"][k])
        q[f"w{w}_full_any_fn"] = float(FU["any_fn"][k])
        q[f"w{w}_d_sens_vs_full"] = q[f"w{w}_ad_sens"] - q[f"w{w}_full_sens"]
        q[f"w{w}_d_fp_vs_full"] = q[f"w{w}_ad_fp"] - q[f"w{w}_full_fp"]
    f1 = rec["sums"]["full1"]
    q["full1_fn"], q["full1_fp"], q["full1_any_fn"] = f1["fn"] / n, f1["fp"] / n, f1["any_fn"] / n
    tot_trig = rec["sums"]["full"]["s"]["n_trig"]
    q["full1_sens"] = 1 - f1["fn"] / tot_trig if tot_trig > 0 else float("nan")
    # empirical loss-minimising threshold on this replicate (for each w, each design)
    for w in W_MAIN:
        for nm, C in [("ad", A), ("fx", F)]:
            L = w * C["fn"] + C["fp"]
            q[f"w{w}_{nm}_cstar"] = float(CGRID[int(np.argmin(L))])
            q[f"w{w}_{nm}_loss_min"] = float(L.min())
    return q, A, F, FU


def load_recs(outd, ds):
    recs = {}
    for fp in sorted(glob.glob(os.path.join(outd, f"boot_{ds}_*.jsonl"))):
        for ln in open(fp):
            if ln.strip():
                r = json.loads(ln)
                recs.setdefault(r["b"], r)
    return recs


def main_compare(recs, ds):
    """c = 0.5 must reproduce the primary analysis exactly (sums per replicate)."""
    c1 = {}
    for fp in glob.glob(os.path.join(MAIN_DIR, f"boot_{ds}_*.jsonl")):
        for ln in open(fp):
            if ln.strip():
                r = json.loads(ln)
                c1.setdefault(r["b"], r)
    maxd, ncmp = 0.0, 0
    for b, r in recs.items():
        if b not in c1:
            continue
        assert r["n_eval"] == c1[b]["n_eval"], (ds, b)
        for nm in ["ad", "fx"]:
            for K in KS:
                mine, theirs = r["sums"][nm][str(K)], c1[b]["sums"][nm][str(K)]
                pairs = [(mine["v"]["fn_all"][I05] + mine["v"]["fp_all"][I05], theirs["n_err"]),
                         (mine["v"]["fn_all"][I05], theirs["fn_all"]), (mine["v"]["fn_unpl"][I05], theirs["fn_unpl"]),
                         (mine["v"]["fp_unpl"][I05], theirs["fp_unpl"]), (mine["v"]["any_fn_unpl"][I05], theirs["any_fn_unpl"]),
                         (mine["v"]["sens_p"][I05], theirs["sens_p"]), (mine["s"]["exp_hi"], theirs["exp_hi"]),
                         (mine["s"]["n_trig"], theirs["n_trig"]), (mine["s"]["n_trig_unpl"], theirs["n_trig_unpl"])]
                for a_, b_ in pairs:
                    maxd = max(maxd, abs(a_ - b_))
        ncmp += 1
    return {"n_replicates_compared": ncmp, "max_abs_diff": maxd}


def monotone_check(recs):
    bad = 0
    for r in recs.values():
        for nm in ["ad", "fx"]:
            for K in KS:
                v = r["sums"][nm][str(K)]["v"]
                # CGRID ascending: higher c -> fewer flags -> more FN, fewer FP
                bad += int(np.any(np.diff(v["fn_all"]) < -1e-9)) + int(np.any(np.diff(v["fp_all"]) > 1e-9))
    return bad


def calibration(outd, ds):
    fp = os.path.join(outd, f"calib_orig_{ds}.csv.gz")
    if not os.path.exists(fp):
        return None
    d = pd.read_csv(fp)
    if ds != "enzler":
        d = d[d["played"] == 0]
    out = {}
    for (nm, K), g in d.groupby(["design", "K"]):
        p = g["p"].to_numpy()
        y = g["truth"].to_numpy()
        bins = np.minimum((p * 10).astype(int), 9)
        tab = []
        for k in range(10):
            sel = bins == k
            if sel.sum():
                tab.append({"bin": f"{k / 10:.1f}-{(k + 1) / 10:.1f}", "n": int(sel.sum()), "mean_p": float(p[sel].mean()),
                            "obs_rate": float(y[sel].mean())})
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        lg = np.log(pc / (1 - pc))
        try:
            import statsmodels.api as sm
            fit = sm.GLM(y, sm.add_constant(lg), family=sm.families.Binomial()).fit()
            icpt, slope = float(fit.params[0]), float(fit.params[1])
        except Exception:
            icpt, slope = float("nan"), float("nan")
        out[f"{nm}_K{K}"] = {"n": int(len(p)), "brier": float(np.mean((p - y) ** 2)), "mean_p": float(p.mean()),
                             "obs_rate": float(y.mean()), "cal_intercept": icpt, "cal_slope": slope, "bins": tab}
    return out


def merge(outd):
    out = {}
    for ds in DATASETS:
        recs = load_recs(outd, ds)
        if not recs:
            continue
        boots = [recs[b] for b in sorted(recs) if b >= 0]
        orig = recs.get(-1)
        res = {"n_boot": len(boots), "n_eval_orig": orig["n_eval"] if orig else None, "main_reproduction": main_compare(recs, ds),
               "monotonicity_violations": monotone_check(recs), "calibration": calibration(outd, ds),
               "sec_per_replicate_median": float(np.median([r.get("sec", np.nan) for r in boots])) if boots else None,
               "cgrid": [float(c) for c in CGRID]}
        for K in KS:
            D = [derive(r, K) for r in boots]
            Q = [x[0] for x in D]
            q0, A0, F0, FU0 = derive(orig, K) if orig else ({}, None, None, None)
            summ = {}
            for k in (list(Q[0].keys()) if Q else list(q0.keys())):
                v = np.array([x[k] for x in Q], float)
                fin = v[np.isfinite(v)]
                d = {"orig": q0.get(k)}
                if len(fin):
                    d.update({"q025": float(np.quantile(fin, .025)), "q975": float(np.quantile(fin, .975)),
                              "median": float(np.median(fin)), "n_finite": int(len(fin))})
                    if "_d_" in k or k.startswith("d_"):
                        d.update({"p_lt_0": float((fin < 0).mean()), "p_gt_0": float((fin > 0).mean())})
                    if "_ratio_" in k:
                        d.update({"p_lt_1": float((fin < 1).mean())})
                summ[k] = d
            if A0 is not None:
                summ["curves_orig"] = {"ad": {k: [float(x) for x in v] for k, v in A0.items()},
                                       "fx": {k: [float(x) for x in v] for k, v in F0.items()},
                                       "full": {k: [float(x) for x in v] for k, v in FU0.items()}}
                # bootstrap bands for the sensitivity / FP curves
                for nm, j in [("ad", 1), ("fx", 2)]:
                    S = np.array([x[j]["sens"] for x in D])
                    P = np.array([x[j]["fp"] for x in D])
                    summ["curves_orig"][nm]["sens_q025"] = [float(x) for x in np.nanquantile(S, .025, axis=0)]
                    summ["curves_orig"][nm]["sens_q975"] = [float(x) for x in np.nanquantile(S, .975, axis=0)]
                    summ["curves_orig"][nm]["fp_q025"] = [float(x) for x in np.nanquantile(P, .025, axis=0)]
                    summ["curves_orig"][nm]["fp_q975"] = [float(x) for x in np.nanquantile(P, .975, axis=0)]
            res[f"K{K}"] = summ
        out[ds] = res
    json.dump(out, open(os.path.join(outd, "summary.json"), "w"), indent=1)
    for ds, res in out.items():
        print(f"== {ds}: n_boot {res['n_boot']}, n_eval {res['n_eval_orig']}, primary-analysis reproduction {res['main_reproduction']}, "
              f"monotonicity violations {res['monotonicity_violations']}")
        s = res["K8"]
        for w in W_MAIN:
            line = [f"w{w}"]
            for key in ["ad_sens", "fx_sens", "ad_fn", "fx_fn", "ad_fp", "fx_fp", "ratio_loss", "d_sens_same_fp", "ad_any_fn"]:
                d = s[f"w{w}_{key}"]
                line.append(f"{key} {d['orig']:.3f} [{d.get('q025', float('nan')):.3f}, {d.get('q975', float('nan')):.3f}]")
            print("  " + "; ".join(line))


# ---------------------------------------------------------------- self-test
def selftest():
    for ds in ["fgv", "enzler"]:
        ctx = setup(ds)
        c1 = {}
        for fp in glob.glob(os.path.join(MAIN_DIR, f"boot_{ds}_*.jsonl")):
            for ln in open(fp):
                r = json.loads(ln)
                c1.setdefault(r["b"], r)
        for b in [-1, 0]:
            t0 = time.time()
            rec, _ = replicate(b, ctx)
            cmp_ = main_compare({b: rec}, ds)
            print(f"{ds} b={b}: n_eval {rec['n_eval']} (primary {c1[b]['n_eval']}), c=0.5 vs the primary analysis: {cmp_}, "
                  f"monotone violations {monotone_check({b: rec})}, {time.time() - t0:.1f}s", flush=True)
            assert cmp_["max_abs_diff"] == 0.0
    # IADS: a subset of persons in the original sample, against the per-person table of the primary analysis
    import trumbull as V1
    group, fit, order_fn, evaluate = setup("iads")
    R, grp, tau, tau_hi = V1.load("NEG")
    pp = pd.read_csv(os.path.join(MAIN_DIR, "per_person_orig_iads.csv"))
    n = len(grp)
    frng = np.random.default_rng(SEED + 8000)
    idx = np.arange(n)
    fold_of = {}
    for g in np.unique(grp):
        ids = frng.permutation(idx[grp == g])
        for k, u in enumerate(ids):
            fold_of[int(u)] = k % 10
    rf = np.array([fold_of[int(u)] for u in idx])
    t0, n_cmp, n_bad, n_p = time.time(), 0, 0, 0
    for f in [0, 1]:
        prior = fit(idx[rf != f])
        for i in idx[rf == f]:
            res = evaluate(prior, None, int(i), -1)
            if res is None:
                continue
            ad, fx, full, _ = res
            n_p += 1
            for nm, tr in [("ad", ad), ("fx", fx)]:
                for K in KS:
                    v, s, _ = tr[K]
                    row = pp[(pp.person == i) & (pp.design == nm) & (pp.K == K)].iloc[0]
                    mine = (int(v["fn_all"][I05] + v["fp_all"][I05]), int(v["fn_unpl"][I05]), int(v["fp_unpl"][I05]), s["exp_hi"])
                    theirs = (int(row.n_err), int(row.fn_unpl), int(row.fp_unpl), int(row.exp_hi))
                    n_cmp += 1
                    n_bad += int(mine != theirs)
    print(f"iads folds 0-1 of the original sample: {n_p} persons, {n_cmp} comparisons with the primary analysis, mismatches {n_bad}, "
          f"{(time.time() - t0) / max(n_p, 1):.2f}s per person", flush=True)
    assert n_bad == 0


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
    elif mode == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif mode == "merge":
        merge(sys.argv[2])
