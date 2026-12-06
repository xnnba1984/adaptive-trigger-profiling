"""All strategies on the original sample of each data set (Table 2, the trade-off figure and the test-length
figure).

Same samples, folds (the original-sample folds of the primary analysis, seed 20261201 + 8000), population models and
engines as main_bootstrap.py, extended to K = 4, 8, 12 and 16 and to the reference strategies of frontier.py and
trumbull_designs.py:
  adapt            adaptive test, lambda in LAMS
  fixed            training-greedy fixed order with the same lambda (lambda = 0 is the accuracy-optimized fixed form)
  fixed_aopt       A-optimal fixed order
  cat_balanced     category-balanced order (Andermane, Enzler)
  random           5 random orders, averaged
  popmean          no sounds played; population-mean prediction
  checklist        prediction from the self-report checklist (Andermane, Enzler)
  checklist_adapt  adaptive test that starts from the checklist prediction (Andermane, Enzler)
  full_battery     all sounds played
Original sample only (b = -1). Intervals for these descriptive comparisons come from a person-level bootstrap of the
per-person results (make_numbers.py). Consistency check: adapt (lambda = 1) and fixed (lambda = 0) at K = 8 and 12
equal the per-person results of the primary analysis (results/main).

Usage: python code/strategies.py run <fgv|enzler|iads> results/strategies
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import sys, time
import json
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_bootstrap as C1
import engine as E

C1.KS = [4, 8, 12, 16]
C1.KMAX = 16
KS, KMAX = C1.KS, C1.KMAX
LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
N_RANDOM = 5
SEED = C1.SEED
MAIN_DIR = f"{ROOT}/results/main"


def folds_orig(group):
    n = len(group)
    idx = np.arange(n)
    frng = np.random.default_rng(SEED + 8000)
    fold_of = {}
    for g in np.unique(group):
        ids = frng.permutation(idx[group == g])
        for k, u in enumerate(ids):
            fold_of[int(u)] = k % 10
    return np.array([fold_of[int(i)] for i in idx])


RETEST, RETEST_KAPPA = {}, {}


def cls_noisy(A2, mu, Sig, s2, obs, tau, design, order, K):
    """Classification (posterior mean >= tau) after K sounds, selection as in main_bootstrap.trace_noisy (A2.LAM must be set)."""
    from scipy.special import ndtr
    post = A2.NoisyPost(mu, Sig, s2)
    for k in range(1, K + 1):
        if design == "fixed":
            j = order[k - 1]
        else:
            cand, emc = post.exp_misclass(tau)
            sd = np.sqrt(np.clip(np.diag(post.C)[cand] + s2, 1e-12, None))
            j = int(cand[np.argmin(emc + A2.LAM * (1 - ndtr((90.0 - post.m[cand]) / sd)))])
        post.observe(j, obs[j])
    return post.m >= tau


def avg_metrics(ms):
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def rows_for(ds, i, f, strat, lam, trace):
    return [{"dataset": ds, "person": int(i), "fold": f, "strategy": strat, "lam": lam, "K": K, **trace[K]} for K in KS]


def fixed_order_lam_nf(mu, Sig, Rtr, tau, tau_hi, lam, K):
    """frontier.NoiseFree.fixed_order: forward greedy, mean misclassification + lam * per-sound high-distress rate."""
    truth = Rtr >= tau
    hi = (Rtr >= tau_hi).mean(axis=0)
    m = Rtr.shape[1]
    order = []
    for _ in range(K):
        best, bsc = None, np.inf
        for j in range(m):
            if j in order:
                continue
            M = E.predict_fixed(mu, Sig, Rtr, order + [j])
            sc = ((M >= tau) != truth).sum(axis=1).mean() + lam * hi[j]
            if sc < bsc - 1e-12:
                best, bsc = j, sc
        order.append(best)
    return order


def fixed_order_lam_noisy(mu, Sig, s2, OBS, TRU, tau, tau_hi, lam, K):
    """frontier.Noisy.fixed_order."""
    truth = TRU >= tau
    hi = (OBS >= tau_hi).mean(axis=0)
    m = OBS.shape[1]
    order = []
    for _ in range(K):
        best, bsc = None, np.inf
        for j in range(m):
            if j in order:
                continue
            S = order + [j]
            A = Sig[:, S] @ np.linalg.inv(Sig[np.ix_(S, S)] + s2 * np.eye(len(S)))
            M = mu[None, :] + (OBS[:, S] - mu[S][None, :]) @ A.T
            sc = ((M >= tau) != truth).sum(axis=1).mean() + lam * hi[j]
            if sc < bsc - 1e-12:
                best, bsc = j, sc
        order.append(best)
    return order


def run_fgv():
    import andermane_checklist as CK
    import andermane as RC
    import frontier as B12
    R, X, group = CK.load(use_cat=True)
    R2, Xc, group2 = CK.load(use_cat=True, cat_only=True)                   # checklist features: eight category indicators
    assert np.array_equal(R, R2) and np.array_equal(group, group2)
    _, _, sounds, cat = RC.load("NEG")
    tau, tau_hi = 50.0, 75.0
    m = R.shape[1]
    rf = folds_orig(group)
    rows = []
    for f in range(10):
        tr = np.where(rf != f)[0]
        mu, Sig = E.fit_population(R[tr])
        orders = {0.0: E.greedy_emp_order(mu, Sig, R[tr], tau, KMAX)}
        for lam in LAMS[1:]:
            orders[lam] = fixed_order_lam_nf(mu, Sig, R[tr], tau, tau_hi, lam, KMAX)
        o_aopt = E.greedy_aopt_order(Sig, KMAX)
        o_cat = B12.cat_balanced_order(R[tr].var(axis=0), cat)[:KMAX]
        pred_fn, _alpha = CK.fit_check(Xc[tr], R[tr])                       # eight-category checklist -> ratings (ridge)
        Sig_res = LedoitWolf().fit(R[tr] - pred_fn(Xc[tr])).covariance_
        for i in np.where((rf == f) & (group == "misophonic"))[0]:
            r = R[i]
            p_check = pred_fn(Xc[i:i + 1])[0]
            ck = C1.metrics(r >= tau, p_check >= tau, [], r, tau_hi)
            rows.append({"dataset": "fgv", "person": int(i), "fold": f, "strategy": "checklist", "lam": -1.0, "K": 0, **ck})
            rows += rows_for("fgv", i, f, "checklist_adapt", 1.0, C1.trace_engine(r, p_check, Sig_res, "adapt", tau, tau_hi, lam=1.0))
            for lam in LAMS:
                rows += rows_for("fgv", i, f, "adapt", lam, C1.trace_engine(r, mu, Sig, "adapt", tau, tau_hi, lam=lam))
                rows += rows_for("fgv", i, f, "fixed", lam, C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=orders[lam]))
            rows += rows_for("fgv", i, f, "fixed_aopt", -1.0, C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=o_aopt))
            rows += rows_for("fgv", i, f, "cat_balanced", -1.0, C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=o_cat))
            prng = np.random.default_rng(SEED + 4_000_000 + int(i))
            tr_r = [C1.trace_engine(r, mu, Sig, "fixed", tau, tau_hi, order=list(prng.permutation(m))) for _ in range(N_RANDOM)]
            rows += rows_for("fgv", i, f, "random", -1.0, {K: avg_metrics([t[K] for t in tr_r]) for K in KS})
            pm = C1.metrics(r >= tau, mu >= tau, [], r, tau_hi)
            fu = C1.metrics(r >= tau, r >= tau, np.arange(m), r, tau_hi)
            rows += [{"dataset": "fgv", "person": int(i), "fold": f, "strategy": "popmean", "lam": -1.0, "K": 0, **pm},
                     {"dataset": "fgv", "person": int(i), "fold": f, "strategy": "full_battery", "lam": -1.0, "K": m, **fu}]
        print("fgv fold", f, "done", flush=True)
    return rows


def run_enzler():
    import enzler as A2
    R3, grp, text, mq, sounds, cat = A2.load()
    OBS, TRU = R3[:, :, 0], R3[:, :, 1:].mean(axis=2)
    m = R3.shape[1]
    tau, tau_hi = 75.0, 90.0
    Xt = A2.text_features(text, mq)
    rf = folds_orig(grp)
    rows = []
    for f in range(10):
        tr = np.where(rf != f)[0]
        Rbar = R3[tr].mean(axis=2)
        s2 = float(np.mean(np.var(R3[tr], axis=2, ddof=1)))
        mu, Sig = Rbar.mean(axis=0), A2.psd(np.cov(Rbar, rowvar=False) - (s2 / 3) * np.eye(m))
        orders = {0.0: A2.greedy_emp(mu, Sig, s2, OBS[tr], TRU[tr], tau, KMAX)}
        for lam in LAMS[1:]:
            orders[lam] = fixed_order_lam_noisy(mu, Sig, s2, OBS[tr], TRU[tr], tau, tau_hi, lam, KMAX)
        o_aopt = A2.greedy_aopt(Sig, s2, KMAX)
        o_cat = A2.cat_bal(Rbar.var(axis=0), cat, KMAX)
        # self-report: keyword-coded trigger text (6 categories) + MisoQuest total -> reference ratings (ridge), as in enzler
        TRU_tr = TRU[tr]
        xm, xs = Xt[tr].mean(0), Xt[tr].std(0) + 1e-9
        Ztr = (Xt[tr] - xm) / xs
        best_a, best_e = 1.0, np.inf
        for al in [0.1, 1, 10, 100, 1000]:
            e = 0.0
            for itr, iva in KFold(5, shuffle=True, random_state=SEED).split(Ztr):
                e += np.mean((Ridge(alpha=al).fit(Ztr[itr], TRU_tr[itr]).predict(Ztr[iva]) - TRU_tr[iva]) ** 2)
            if e < best_e:
                best_a, best_e = al, e
        rid = Ridge(alpha=best_a).fit(Ztr, TRU_tr)
        Sig_res = A2.psd(np.cov(TRU_tr - rid.predict(Ztr), rowvar=False) - (s2 / 2) * np.eye(m))
        for i in np.where((rf == f) & (grp == "yes"))[0]:
            p_check = rid.predict(((Xt[i] - xm) / xs)[None, :])[0]
            ck = C1.metrics(TRU[i] >= tau, p_check >= tau, [], OBS[i], tau_hi)
            rows.append({"dataset": "enzler", "person": int(i), "fold": f, "strategy": "checklist", "lam": -1.0, "K": 0, **ck})
            A2.LAM = 1.0
            rows += rows_for("enzler", i, f, "checklist_adapt", 1.0, C1.trace_noisy(A2, p_check, Sig_res, s2, OBS[i], TRU[i], tau, tau_hi, "adapt"))
            # retest agreement at K = 8: classifications from rating-1 vs rating-2 observations
            for nm, design, order in [("adapt", "adapt", None), ("fixed", "fixed", orders[0.0])]:
                ca = cls_noisy(A2, mu, Sig, s2, OBS[i], tau, design, order, 8)
                cb = cls_noisy(A2, mu, Sig, s2, R3[i, :, 1], tau, design, order, 8)
                RETEST.setdefault(nm, []).append((ca, cb))
            RETEST.setdefault("full", []).append((OBS[i] >= tau, R3[i, :, 1] >= tau))
            for lam in LAMS:
                A2.LAM = lam
                rows += rows_for("enzler", i, f, "adapt", lam, C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "adapt"))
                rows += rows_for("enzler", i, f, "fixed", lam, C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=orders[lam]))
            rows += rows_for("enzler", i, f, "fixed_aopt", -1.0, C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=o_aopt))
            rows += rows_for("enzler", i, f, "cat_balanced", -1.0, C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=o_cat))
            prng = np.random.default_rng(SEED + 4_000_000 + int(i))
            tr_r = [C1.trace_noisy(A2, mu, Sig, s2, OBS[i], TRU[i], tau, tau_hi, "fixed", order=list(prng.permutation(m))) for _ in range(N_RANDOM)]
            rows += rows_for("enzler", i, f, "random", -1.0, {K: avg_metrics([t[K] for t in tr_r]) for K in KS})
            pm = C1.metrics(TRU[i] >= tau, mu >= tau, [], OBS[i], tau_hi)
            fu = C1.metrics(TRU[i] >= tau, OBS[i] >= tau, np.arange(m), OBS[i], tau_hi)
            rows += [{"dataset": "enzler", "person": int(i), "fold": f, "strategy": "popmean", "lam": -1.0, "K": 0, **pm},
                     {"dataset": "enzler", "person": int(i), "fold": f, "strategy": "full_battery", "lam": -1.0, "K": m, **fu}]
        print("enzler fold", f, "done", flush=True)
    A2.LAM = 1.0
    for nm, pairs in RETEST.items():
        a = np.concatenate([p[0] for p in pairs])
        b = np.concatenate([p[1] for p in pairs])
        RETEST_KAPPA[nm] = A2.kappa(a, b)
    return rows


def run_iads():
    import trumbull as V1
    import trumbull_designs as B3
    R, grp, tau, tau_hi = V1.load("NEG")
    rf = folds_orig(grp)
    rows = []
    for f in range(10):
        tr = np.where(rf != f)[0]
        mu, Sig = V1.pairwise_cov(R[tr], C1.SHRINK)
        for i in np.where((rf == f) & (grp == 1))[0]:
            A = np.where(~np.isnan(R[i]))[0]
            if len(A) < C1.MIN_AVAIL:
                continue
            r, muA, SA = R[i, A], mu[A], Sig[np.ix_(A, A)]
            prng = np.random.default_rng(SEED + 3_000_000 + int(i))          # = the primary analysis with b = -1
            D = np.clip(prng.multivariate_normal(muA, SA, size=C1.NDRAW, method="eigh"), 1, 9)
            fo = B3.fixed_orders(muA, SA, D, tau, tau_hi, LAMS, KMAX)
            for lam in LAMS:
                rows += rows_for("iads", i, f, "adapt", lam, C1.trace_engine(r, muA, SA, "adapt", tau, tau_hi, lam=lam))
                rows += rows_for("iads", i, f, "fixed", lam, C1.trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=fo[lam]))
            rows += rows_for("iads", i, f, "fixed_aopt", -1.0, C1.trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=E.greedy_aopt_order(SA, KMAX)))
            rrng = np.random.default_rng(SEED + 4_000_000 + int(i))
            tr_r = [C1.trace_engine(r, muA, SA, "fixed", tau, tau_hi, order=list(rrng.permutation(len(A)))) for _ in range(N_RANDOM)]
            rows += rows_for("iads", i, f, "random", -1.0, {K: avg_metrics([t[K] for t in tr_r]) for K in KS})
            pm = C1.metrics(r >= tau, muA >= tau, [], r, tau_hi)
            fu = C1.metrics(r >= tau, r >= tau, np.arange(len(A)), r, tau_hi)
            rows += [{"dataset": "iads", "person": int(i), "fold": f, "strategy": "popmean", "lam": -1.0, "K": 0, **pm},
                     {"dataset": "iads", "person": int(i), "fold": f, "strategy": "full_battery", "lam": -1.0, "K": len(A), **fu}]
        print("iads fold", f, "done", flush=True)
    return rows


def check_vs_main(df, ds):
    pp = pd.read_csv(os.path.join(MAIN_DIR, f"per_person_orig_{ds}.csv"))
    bad, n = 0, 0
    for design, strat, lam in [("ad", "adapt", 1.0), ("fx", "fixed", 0.0)]:
        for K in [8, 12]:
            a = df[(df.strategy == strat) & (df.lam == lam) & (df.K == K)].set_index("person")
            b = pp[(pp.design == design) & (pp.K == K)].set_index("person")
            for col in ["n_err", "exp_hi", "fn_all", "fn_unpl", "fp_unpl"]:
                x = a[col].reindex(b.index).to_numpy(float)
                y = b[col].to_numpy(float)
                bad += int(np.sum(np.abs(x - y) > 1e-9))
                n += len(y)
    full = df[df.strategy == "full_battery"].set_index("person")
    b = pp[pp.design == "full"].set_index("person")
    for col in ["n_err", "exp_hi"]:
        bad += int(np.sum(np.abs(full[col].reindex(b.index).to_numpy(float) - b[col].to_numpy(float)) > 1e-9))
    return {"n_compared": n, "mismatches": bad}


def main(ds, outd):
    os.makedirs(outd, exist_ok=True)
    t0 = time.time()
    rows = {"fgv": run_fgv, "enzler": run_enzler, "iads": run_iads}[ds]()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outd, f"per_person_{ds}.csv.gz"), index=False, compression="gzip")
    chk = check_vs_main(df, ds)
    if RETEST_KAPPA:
        json.dump(RETEST_KAPPA, open(os.path.join(outd, f"retest_kappa_{ds}.json"), "w"), indent=1)
        print("retest kappa", RETEST_KAPPA, flush=True)
    with open(os.path.join(outd, f"check_{ds}.txt"), "w") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} {ds}: persons {df.person.nunique()}, vs the primary analysis {chk}, sec {time.time() - t0:.0f}\n")
    print(ds, "persons", df.person.nunique(), "vs the primary analysis", chk, "sec", round(time.time() - t0), flush=True)
    s = df.groupby(["strategy", "lam", "K"])[["n_err", "exp_hi"]].mean().reset_index()
    print(s[s.K.isin([0, 8, 28, 32]) | s.strategy.eq("full_battery")].round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        main(sys.argv[2], sys.argv[3])
