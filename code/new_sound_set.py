"""Apply the adaptive trigger test to a new sound set.

Commands
  fit       Fit the population model (mean and covariance of the ratings) to a rating matrix of previous listeners
            and save it.
  evaluate  Replay each listener's ratings through the adaptive test and the accuracy-optimized fixed form under
            person-level cross-validation, as in the article, and compare the two designs.
  next      During a live session, propose the next sound from the ratings given so far and report the current
            trigger probabilities.

Rating matrix
  A CSV file with one row per listener and one column per sound. Higher ratings mean a more aversive sound. A first
  column with text entries (or the column named by --id-col) holds listener identifiers. Empty cells are allowed.
  With complete ratings the covariance is the Ledoit-Wolf estimate. With missing ratings it is the pairwise-complete
  covariance shrunk toward its diagonal (--shrink, default 0.3), as for the Trumbull data in the article. With
  complete ratings, the accuracy-optimized fixed form is built on the training listeners of each fold. With missing
  ratings, each listener is replayed on the sounds that listener rated, and the fixed form is built on those sounds
  from rating vectors drawn from the population model, as in the Trumbull analysis. --group-col names a column of
  group labels (for example misophonia and control): folds are then formed within groups, and --eval-group restricts
  the evaluation to one group.

Thresholds
  --tau is the trigger threshold and --tau-hi the high-distress threshold on the rating scale. --lam is the exposure
  penalty (expected misclassifications traded for one expected high-distress play). --w is the miss cost: a sound is
  classified as a trigger when its posterior probability reaches 1 / (1 + w). Selection does not depend on w.

Ratings are treated as measured without error, as in the Andermane and Trumbull analyses. For repeated ratings with
measurement noise, see enzler.py and main_bootstrap.py.

Examples
  python code/new_sound_set.py fit ratings.csv --out model.npz
  python code/new_sound_set.py evaluate ratings.csv --tau 50 --tau-hi 75 --K 8 --lam 1 \
      --group-col group --eval-group misophonia --out-prefix results/new_set/eval
  python code/new_sound_set.py next model.npz --tau 50 --tau-hi 75 --lam 1 --rated "chewing=82" "rain=10"
"""
from __future__ import annotations

import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E                      # noqa: E402
from trumbull import pairwise_cov       # noqa: E402
from trumbull_designs import fixed_orders  # noqa: E402

FOLD_SEED = 20269201                    # seed of the fold assignment in the article's primary analysis
DRAW_SEED = 20261201                    # base seed of the model draws for the fixed forms (as in main_bootstrap.py)


# ---------------------------------------------------------------- data and model
def read_ratings(path, id_col=None, group_col=None):
    df = pd.read_csv(path)
    groups = None
    if group_col is not None:
        groups = df.pop(group_col).astype(str).to_numpy()
    if id_col is not None:
        ids = df.pop(id_col).astype(str).to_numpy()
    elif not pd.api.types.is_numeric_dtype(df[df.columns[0]]):
        ids = df.pop(df.columns[0]).astype(str).to_numpy()
    else:
        ids = np.array([str(i + 1) for i in range(len(df))])
    R = df.apply(pd.to_numeric, errors="coerce").to_numpy(float)
    names = [str(c) for c in df.columns]
    if R.shape[1] < 2:
        sys.exit("The rating matrix needs at least two sound columns.")
    return R, names, ids, groups


def describe_cov(R, shrink=None):
    if np.isnan(R).any():
        return f"pairwise-complete covariance, shrunk {0.3 if shrink is None else shrink:g} toward the diagonal"
    return "Ledoit-Wolf covariance" if shrink is None else f"covariance shrunk {shrink:g} toward the diagonal"


def fit_model(R, shrink=None):
    """Population mean and covariance from training ratings (rows = listeners)."""
    if np.isnan(R).any():
        mu, S = pairwise_cov(R, 0.3 if shrink is None else shrink)
    else:
        mu, S = E.fit_population(R, shrink)
    return mu, S, describe_cov(R, shrink)


def trigger_prob(post, tau):
    """Posterior probability that each sound is a trigger (1 or 0 for rated sounds)."""
    sd = post.sd()
    p = (post.m >= tau).astype(float)
    pos = sd > 1e-9
    p[pos] = ndtr((post.m[pos] - tau) / sd[pos])
    return p


def high_distress_prob(post, tau_hi):
    sd = post.sd()
    p = (post.m >= tau_hi).astype(float)
    pos = sd > 1e-9
    p[pos] = ndtr((post.m[pos] - tau_hi) / sd[pos])
    return p


def next_sound(post, tau, tau_hi, lam):
    """Sound that minimizes expected misclassifications plus lam times the predicted chance of high distress."""
    cand, emc = E.expected_misclass_after(post, tau)
    if len(cand) == 0:
        rest = np.where(~post.obs)[0]
        return int(rest[0]) if len(rest) else None
    score = emc.copy()
    if lam > 0:
        sd = post.sd()[cand]
        score = score + lam * ndtr((post.m[cand] - tau_hi) / np.maximum(sd, 1e-9))
    return int(cand[np.argmin(score)])


def replay(r, mu, S, tau, tau_hi, K, lam=1.0, order=None, w=1.0):
    """Play K sounds to a listener with ratings r (adaptive if order is None) and score the final profile."""
    post = E.Posterior(mu, S)
    played = []
    for step in range(K):
        j = order[step] if order is not None else next_sound(post, tau, tau_hi, lam)
        post.observe(j, r[j])
        played.append(j)
    cls = trigger_prob(post, tau) >= 1.0 / (1.0 + w)
    truth = r >= tau
    return {"misclassifications": int((cls != truth).sum()), "missed_triggers": int((truth & ~cls).sum()),
            "false_alarms": int((~truth & cls).sum()), "high_distress_plays": int((r[played] >= tau_hi).sum()),
            "triggers": int(truth.sum()), "sounds": int(len(r)), "played": " ".join(str(j) for j in played)}


def make_folds(n, groups, n_folds, seed):
    rng = np.random.default_rng(seed)
    g = groups if groups is not None else np.zeros(n, dtype=object)
    fold = np.empty(n, int)
    for lev in np.unique(g):
        ids = rng.permutation(np.where(g == lev)[0])
        fold[ids] = np.arange(len(ids)) % n_folds
    return fold


# ---------------------------------------------------------------- commands
def cmd_fit(a):
    R, names, ids, _ = read_ratings(a.ratings, a.id_col, a.group_col)
    mu, S, method = fit_model(R, a.shrink)
    np.savez(a.out, mu=mu, Sigma=S, names=np.array(names), method=np.array(method), n_listeners=np.array(len(R)))
    print(f"Fitted {method} for {len(names)} sounds from {len(R)} listeners; saved to {a.out}")


def summarize(df):
    out = {}
    for d in ["adaptive", "fixed"]:
        x = df[df.design == d]
        trig = x.triggers.sum()
        out[d] = {"misclassifications": x.misclassifications.mean(), "high_distress_plays": x.high_distress_plays.mean(),
                  "missed_triggers": x.missed_triggers.mean(), "false_alarms": x.false_alarms.mean(),
                  "sensitivity": (1 - x.missed_triggers.sum() / trig) if trig > 0 else float("nan")}
    return out


def cmd_evaluate(a):
    R, names, ids, groups = read_ratings(a.ratings, a.id_col, a.group_col)
    n, m = R.shape
    if a.K >= m:
        sys.exit(f"K = {a.K} must be smaller than the number of sounds ({m}).")
    fold = make_folds(n, groups, a.folds, a.seed)
    incomplete = bool(np.isnan(R).any())
    n_rated = (~np.isnan(R)).sum(axis=1)
    min_rated = a.min_rated if a.min_rated is not None else 2 * a.K
    target = n_rated >= (min_rated if incomplete else m)
    if incomplete and min_rated <= a.K:
        sys.exit("--min-rated must exceed K.")
    if a.eval_group is not None:
        target &= groups == a.eval_group
    if target.sum() == 0:
        sys.exit("No listener to evaluate: too few rated sounds, or no listener in the evaluation group.")
    lo, hi = np.nanmin(R), np.nanmax(R)
    rows = []
    for f in range(a.folds):
        tr, te = np.where(fold != f)[0], np.where((fold == f) & target)[0]
        if len(te) == 0:
            continue
        mu, S, _ = fit_model(R[tr], a.shrink)
        order = None if incomplete else E.greedy_emp_order(mu, S, R[tr], a.tau, a.K)
        for i in te:
            A = np.where(~np.isnan(R[i]))[0]
            muA, SA = mu[A], S[np.ix_(A, A)]
            if incomplete:
                # Incomplete design (as in the Trumbull analysis): the fixed form for this listener is built on the
                # sounds the listener rated, from rating vectors drawn from the population model.
                prng = np.random.default_rng(DRAW_SEED + 3_000_000 + int(i))
                D = np.clip(prng.multivariate_normal(muA, SA, size=a.draws, method="eigh"), lo, hi)
                fo = fixed_orders(muA, SA, D, a.tau, a.tau_hi, [0.0], a.K)[0.0]
            else:
                fo = order
            for design, kw in [("adaptive", {"lam": a.lam}), ("fixed", {"order": fo})]:
                res = replay(R[i, A], muA, SA, a.tau, a.tau_hi, a.K, w=a.w, **kw)
                res["played"] = " | ".join(names[int(A[int(j)])] for j in res["played"].split())
                rows.append({"listener": ids[i], "fold": f, "design": design, **res})
    df = pd.DataFrame(rows)
    summ = summarize(df)
    ad = df[df.design == "adaptive"].reset_index(drop=True)     # rows come in adaptive/fixed pairs per listener
    fx = df[df.design == "fixed"].reset_index(drop=True)
    rng = np.random.default_rng(a.seed + 1)
    idx = np.arange(len(ad))
    red = {"misclassifications": [], "high_distress_plays": []}
    for _ in range(a.bootstrap):
        s = rng.choice(idx, size=len(idx), replace=True)
        for k in red:
            den = fx[k].to_numpy()[s].mean()
            red[k].append(1 - ad[k].to_numpy()[s].mean() / den if den > 0 else np.nan)
    rep = {"settings": {"tau": a.tau, "tau_hi": a.tau_hi, "K": a.K, "lam": a.lam, "w": a.w, "folds": a.folds,
                        "seed": a.seed, "listeners_evaluated": int(len(ad)), "listeners_fitted": int(n),
                        "sounds": int(m), "covariance": describe_cov(R, a.shrink)},
           "means": summ, "relative_reduction": {}}
    for k in red:
        est = 1 - summ["adaptive"][k] / summ["fixed"][k] if summ["fixed"][k] > 0 else float("nan")
        lo, hi = np.nanpercentile(red[k], [2.5, 97.5]) if a.bootstrap > 0 else (np.nan, np.nan)
        rep["relative_reduction"][k] = {"estimate": est, "ci95_person_bootstrap": [lo, hi]}
    print(f"Evaluated {len(ad)} listeners with K = {a.K}, tau = {a.tau:g}, tau_hi = {a.tau_hi:g}, lambda = {a.lam:g}, w = {a.w:g}")
    print(f"{'':22s}{'adaptive':>10s}{'fixed':>10s}")
    for k in ["misclassifications", "high_distress_plays", "missed_triggers", "false_alarms", "sensitivity"]:
        print(f"{k:22s}{summ['adaptive'][k]:10.3f}{summ['fixed'][k]:10.3f}")
    for k, v in rep["relative_reduction"].items():
        lo, hi = v["ci95_person_bootstrap"]
        print(f"Reduction in {k}: {100 * v['estimate']:.1f}% (person-level bootstrap 95% CI {100 * lo:.1f}% to {100 * hi:.1f}%)")
    print("The intervals hold the fitted models fixed. The article's retraining bootstrap (main_bootstrap.py) also refits them.")
    if a.out_prefix:
        os.makedirs(os.path.dirname(a.out_prefix) or ".", exist_ok=True)
        df.to_csv(f"{a.out_prefix}_per_listener.csv", index=False)
        with open(f"{a.out_prefix}_summary.json", "w") as fh:
            json.dump(rep, fh, indent=1, default=float)
        print(f"Wrote {a.out_prefix}_per_listener.csv and {a.out_prefix}_summary.json")


def parse_rated(items, names):
    obs = []
    for it in items:
        if "=" not in it:
            sys.exit(f"Use sound=rating, not {it!r}.")
        nm, val = it.rsplit("=", 1)
        if nm not in names:
            sys.exit(f"Unknown sound {nm!r}. Known sounds: {', '.join(names)}")
        obs.append((names.index(nm), float(val)))
    return obs


def cmd_next(a):
    z = np.load(a.model, allow_pickle=False)
    mu, S, names = z["mu"], z["Sigma"], [str(x) for x in z["names"]]
    post = E.Posterior(mu, S)
    rated = parse_rated(a.rated or [], names)
    if a.rated_file:
        rf = pd.read_csv(a.rated_file)
        rated += parse_rated([f"{s}={v}" for s, v in zip(rf.iloc[:, 0], rf.iloc[:, 1])], names)
    for j, y in rated:
        post.observe(j, y)
    j = next_sound(post, a.tau, a.tau_hi, a.lam)
    p = trigger_prob(post, a.tau)
    ph = high_distress_prob(post, a.tau_hi)
    c = 1.0 / (1.0 + a.w)
    tab = pd.DataFrame({"sound": names, "rated": post.obs, "posterior_mean": post.m, "posterior_sd": post.sd(),
                        "p_trigger": p, "p_high_distress": ph, "trigger": p >= c})
    tab = tab.sort_values(["rated", "p_trigger"], ascending=[False, False])
    print(f"Sounds rated: {len(rated)} of {len(names)}")
    print("All sounds have been rated." if j is None else f"Next sound: {names[j]}")
    with pd.option_context("display.max_rows", None, "display.width", 120, "display.float_format", "{:.3f}".format):
        print(tab.to_string(index=False))
    if a.out:
        tab.to_csv(a.out, index=False)
        print(f"Wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--id-col")
    common.add_argument("--group-col")
    common.add_argument("--shrink", type=float, default=None,
                        help="diagonal shrinkage of the covariance (default: Ledoit-Wolf, or 0.3 with missing ratings)")
    thr = argparse.ArgumentParser(add_help=False)
    thr.add_argument("--tau", type=float, required=True, help="trigger threshold")
    thr.add_argument("--tau-hi", type=float, required=True, help="high-distress threshold")
    thr.add_argument("--lam", type=float, default=1.0, help="exposure penalty (default 1)")
    thr.add_argument("--w", type=float, default=1.0, help="miss cost (default 1)")

    p = sub.add_parser("fit", parents=[common], help="fit and save the population model")
    p.add_argument("ratings")
    p.add_argument("--out", default="model.npz")
    p.set_defaults(fn=cmd_fit)

    p = sub.add_parser("evaluate", parents=[common, thr], help="replay evaluation under cross-validation")
    p.add_argument("ratings")
    p.add_argument("--K", type=int, default=8, help="number of sounds played (default 8)")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--seed", type=int, default=FOLD_SEED, help="seed of the fold assignment")
    p.add_argument("--eval-group")
    p.add_argument("--bootstrap", type=int, default=2000, help="person-level bootstrap replicates (default 2000)")
    p.add_argument("--min-rated", type=int, default=None,
                   help="with missing ratings, evaluate listeners who rated at least this many sounds (default 2K)")
    p.add_argument("--draws", type=int, default=2000,
                   help="with missing ratings, model draws used to build each listener's fixed form (default 2000)")
    p.add_argument("--out-prefix")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("next", parents=[thr], help="propose the next sound in a live session")
    p.add_argument("model")
    p.add_argument("--rated", nargs="*", help="ratings given so far, as sound=rating")
    p.add_argument("--rated-file", help="CSV with sound names in the first column and ratings in the second")
    p.add_argument("--out", help="CSV file for the table of trigger probabilities")
    p.set_defaults(fn=cmd_next)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
