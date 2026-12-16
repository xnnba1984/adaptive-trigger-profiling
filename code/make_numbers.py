"""Build every number reported in the article from the result files.

Writes results/numbers/NUMBERS.json with
  fmt     key -> formatted string used by the {{key}} placeholders of the manuscript source
  raw     key -> unrounded value(s) behind each formatted string
  src     key -> result file the number comes from
  tables  the tables of the article and its supplement (header, rows, note)
  pending keys whose source analysis has not been run
and results/numbers/curves.json (curves for the figures) and results/numbers/NUMBERS.md for reading.

Sources (read only):
  primary analysis                      results/main/ (summary.json, boot_*.jsonl)
  miss cost                             results/miss_cost/summary.json
  all strategies on the primary folds   results/strategies/
  repeated cross-validation and logit   results/robustness/
  threshold and penalty grid            results/threshold_grid/
  Enzler noise-free contrast            results/enzler_noise_free/
  daily-impact validity                 results/daily_impact/result.json
  convergent validity                   results/validity/summary.json
  recalibration, run time, factor model results/recalibration/, results/runtime/, results/factor_model/
  further sensitivity analyses          results/sensitivity/, results/cases_only/, results/enzler_drift_correction/,
                                        results/trumbull_sensitivity/, results/equal_exposure/
Formatting: no trailing zeros; a leading zero except for statistics bounded by 1 (r, kappa), following APA style;
U+2212 minus sign; percentages rounded to whole numbers unless |value| < 1%.

Usage: python code/make_numbers.py
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import json, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/numbers"
T2 = f"{ROOT}/results/strategies"
SUPP = f"{ROOT}/results"
GRID = f"{ROOT}/results/threshold_grid/result.json"
SENS_DIR = f"{ROOT}/results/sensitivity"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_bootstrap as C1                     # noqa: E402
from frontier import lower_hull, err_at_exposure, exposure_at_err   # noqa: E402

DS = ["fgv", "enzler", "iads"]
# data-set names as in the text; avoids an ambiguous "Andermane et al. (2023)" in the supplement, which cites two such papers
DSNAME = {"fgv": "Andermane data", "enzler": "Enzler data", "iads": "Trumbull data"}
NBOOT_PERSON = 2000
SEED = 20261205
MINUS = "−"
RAND_HULL = {}  # (ds, K) -> [(lambda, d_err without random orders, d_err with random orders)]

FMT, RAW, SRC, PENDING = {}, {}, {}, []
TABLES = {}


# ------------------------------------------------------------------------------------------------ formatting
def _strip(s):
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", MINUS)


def fnum(x, d=2):
    """Plain number, d decimals, no trailing zeros, leading zero kept."""
    if x is None or not np.isfinite(x):
        return "NA"
    return _strip(f"{x:.{d}f}")


def fbound(x, d=2):
    """Statistic bounded by 1 (r, kappa): APA style without the leading zero."""
    s = fnum(x, d)
    return s.replace("0.", ".", 1) if s.startswith(("0.", MINUS + "0.")) else s


def fpct(x, d=0):
    """Proportion as a percentage. Values below 1% in absolute size keep one decimal."""
    if x is None or not np.isfinite(x):
        return "NA"
    v = 100 * x
    if d == 0 and 0 < abs(v) < 0.95:
        d = 1
    return _strip(f"{v:.{d}f}") + "%"


def fpp(x, d=1):
    """Difference of proportions in percentage points."""
    if x is None or not np.isfinite(x):
        return "NA"
    v = 100 * x
    s = _strip(f"{v:.{d}f}")
    return ("+" + s) if v > 0 and not s.startswith(MINUS) and s != "0" else s


def _nz(x, f, **kw):
    """Interval bound; a nonzero bound that would round to zero is shown to its first nonzero digit,
    so that its sign is visible."""
    s = f(x, **kw)
    if x is None or not np.isfinite(x) or x == 0:
        return s
    if s.lstrip(MINUS + "+").rstrip("%") not in ("0", ".0"):
        return s
    d0 = kw.get("d", 1 if f is fpp else (0 if f is fpct else 2))
    for d in range(d0 + 1, d0 + 8):
        kw2 = dict(kw, d=d)
        s2 = f(x, **kw2)
        if s2.lstrip(MINUS + "+").rstrip("%") not in ("0", ".0"):
            return s2
    return s


def ci(lo, hi, f, **kw):
    return f"[{_nz(lo, f, **kw)}, {_nz(hi, f, **kw)}]"


def add(key, s, raw=None, src=None):
    if key in FMT and FMT[key] != s:
        raise ValueError(f"duplicate key with a different value: {key}: {FMT[key]} vs {s}")
    FMT[key] = s
    RAW[key] = raw
    if src:
        SRC[key] = os.path.relpath(src, ROOT) if os.path.isabs(src) else src   # repository-relative source


def add_red(key, ratio_d, src):
    """ratio summary dict (orig, q025, q975) -> relative reduction 1 - ratio and its interval."""
    r, lo, hi = ratio_d["orig"], ratio_d["q025"], ratio_d["q975"]
    add(key, fpct(1 - r), 1 - r, src)
    add(key + "_ci", ci(1 - hi, 1 - lo, fpct), [1 - hi, 1 - lo], src)


def qq(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, .025)), float(np.quantile(v, .975))


# ------------------------------------------------------------------------------------------------ datasets (Table 1)
def datasets():
    src = "data loaders in code (andermane_checklist, enzler, trumbull)"
    import andermane_checklist as CK
    import enzler as A2
    import trumbull as V1
    R, X, group = CK.load(use_cat=True)
    R3, grp, text, mq, sounds, cat = A2.load()
    RI, gI, tauI, tauhiI = V1.load("NEG")
    availI = (~np.isnan(RI)).sum(axis=1)
    keepI = (gI == 1) & (availI >= C1.MIN_AVAIL)
    info = {
        "fgv": {"n_total": int(len(group)), "n_an": int((group == "misophonic").sum()), "m": int(R.shape[1]), "m_pp": int(R.shape[1])},
        "enzler": {"n_total": int(len(grp)), "n_an": int((grp == "yes").sum()), "m": int(R3.shape[1]), "m_pp": int(R3.shape[1])},
        "iads": {"n_total": int(len(gI)), "n_mq": int((gI == 1).sum()), "n_an": int(keepI.sum()), "m": int(RI.shape[1]),
                 "m_pp": int(np.median(availI[keepI])), "m_pp_min": int(availI[keepI].min()), "m_pp_max": int(availI[keepI].max())},
    }
    for ds, d in info.items():
        for k, v in d.items():
            add(f"ds.{ds}.{k}", f"{v:,}" if v >= 1000 else str(v), v, src)
    tot = sum(info[d]["n_an"] for d in DS)
    add("ds.total_n", str(tot), tot, src)
    # raters per IADS sound among all raters
    rps = (~np.isnan(RI)).sum(axis=0)
    add("ds.iads.raters_per_sound_min", str(int(rps.min())), int(rps.min()), src)
    add("ds.iads.raters_per_sound_max", str(int(rps.max())), int(rps.max()), src)
    # Enzler noise: mean within-person variance of the three ratings and the reliability of one rating
    s2 = float(np.mean(np.var(R3[grp == "yes"], axis=2, ddof=1)))
    Rbar = R3[grp == "yes"].mean(axis=2)
    tot_var = float(np.mean(np.var(R3[grp == "yes"][:, :, 0], axis=0, ddof=1)))
    add("ds.enzler.noise_sd", fnum(np.sqrt(s2), 1), np.sqrt(s2), src)
    add("ds.enzler.rel_single", fbound(1 - s2 / tot_var), 1 - s2 / tot_var, src)
    return info


# ------------------------------------------------------------------------------------------------ primary analysis
def main_analysis():
    src = "results/main/summary.json"
    V = json.load(open(f"{ROOT}/results/main/summary.json"))
    for ds in DS:
        v = V[ds]
        recs = C1.load_recs(f"{ROOT}/results/main", ds)
        boots = [recs[b] for b in sorted(recs) if b >= 0]
        add(f"main.{ds}.n_boot", str(v["n_boot"]), v["n_boot"], src)
        add(f"main.{ds}.n_eval", str(v["n_eval_orig"]), v["n_eval_orig"], src)
        for K in C1.KS:
            s = v[f"K{K}"]
            p = f"main.{ds}.K{K}"
            g = lambda k: s[k]
            for nm in ["ad", "fx"]:
                add(f"{p}.err.{nm}", fnum(g(f"{nm}_err")["orig"]), g(f"{nm}_err"), src)
                add(f"{p}.hi.{nm}", fnum(g(f"{nm}_hi")["orig"]), g(f"{nm}_hi"), src)
                add(f"{p}.sens.{nm}", fpct(g(f"{nm}_sens_all")["orig"]), g(f"{nm}_sens_all"), src)
                add(f"{p}.fn.{nm}", fnum(g(f"{nm}_fn_all")["orig"]), g(f"{nm}_fn_all"), src)
                add(f"{p}.acc.{nm}", fpct(g(f"{nm}_acc_all")["orig"], 1), g(f"{nm}_acc_all"), src)
                add(f"{p}.anyfn.{nm}", fpct(g(f"{nm}_any_fn_unpl")["orig"]), g(f"{nm}_any_fn_unpl"), src)
                add(f"{p}.trigplayed.{nm}", fnum(g(f"{nm}_trig_played")["orig"]), g(f"{nm}_trig_played"), src)
            for nm in ["err", "hi", "err", "hi"]:
                add(f"{p}.{nm}.ad_ci", ci(g(f"ad_{nm}")["q025"], g(f"ad_{nm}")["q975"], fnum), g(f"ad_{nm}"), src)
                add(f"{p}.{nm}.fx_ci", ci(g(f"fx_{nm}")["q025"], g(f"fx_{nm}")["q975"], fnum), g(f"fx_{nm}"), src)
            add_red(f"{p}.err.red", g("ratio_err"), src)
            add_red(f"{p}.hi.red", g("ratio_hi"), src)
            add_red(f"{p}.errunpl.red", g("ratio_err_unpl"), src)
            for nm in ["ad", "fx"]:
                add(f"{p}.errunpl.{nm}", fnum(g(f"{nm}_err_unpl")["orig"]), g(f"{nm}_err_unpl"), src)
                if ds == "enzler":   # played sounds stay uncertain only in the Enzler data
                    xpl = g(f"{nm}_err")["orig"] - g(f"{nm}_err_unpl")["orig"]
                    add(f"{p}.errpl.{nm}", fnum(xpl), xpl, src)
            add(f"{p}.err.ratio", fnum(g("ratio_err")["orig"]), g("ratio_err"), src)
            add(f"{p}.err.ratio_ci", ci(g("ratio_err")["q025"], g("ratio_err")["q975"], fnum), g("ratio_err"), src)
            add(f"{p}.hi.ratio", fnum(g("ratio_hi")["orig"]), g("ratio_hi"), src)
            add(f"{p}.hi.ratio_ci", ci(g("ratio_hi")["q025"], g("ratio_hi")["q975"], fnum), g("ratio_hi"), src)
            add(f"{p}.err.d", fnum(g("d_err")["orig"]), g("d_err"), src)
            add(f"{p}.err.d_ci", ci(g("d_err")["q025"], g("d_err")["q975"], fnum), g("d_err"), src)
            add(f"{p}.hi.d", fnum(g("d_hi")["orig"]), g("d_hi"), src)
            add(f"{p}.hi.d_ci", ci(g("d_hi")["q025"], g("d_hi")["q975"], fnum), g("d_hi"), src)
            add(f"{p}.sens.d", fpp(g("d_sens_all")["orig"]), g("d_sens_all"), src)
            add(f"{p}.sens.d_ci", ci(g("d_sens_all")["q025"], g("d_sens_all")["q975"], fpp), g("d_sens_all"), src)
            add(f"{p}.fn.d", fnum(g("d_fn_all")["orig"]), g("d_fn_all"), src)
            add(f"{p}.fn.d_ci", ci(g("d_fn_all")["q025"], g("d_fn_all")["q975"], fnum), g("d_fn_all"), src)
            add(f"{p}.ntrig", fnum(g("n_trig")["orig"], 1), g("n_trig"), src)
            add(f"{p}.nitems", fnum(g("n_items")["orig"], 0), g("n_items"), src)
            add(f"{p}.full.acc", fpct(g("full_acc")["orig"], 1), g("full_acc"), src)
            add(f"{p}.full.hi", fnum(g("full_hi")["orig"]), g("full_hi"), src)
            add(f"{p}.full.sens", fpct(g("full_sens")["orig"]), g("full_sens"), src)
            add(f"{p}.full.err", fnum(g("full_err")["orig"]), g("full_err"), src)
            add(f"{p}.full.fn", fnum(g("full_fn")["orig"]), g("full_fn"), src)
            add(f"{p}.full.fp", fnum(g("full_fp")["orig"]), g("full_fp"), src)
            # share of bootstrap replicates in which the adaptive test had fewer misclassifications / high-distress plays
            Q = [C1.derive(r, K) for r in boots]
            pe = float(np.mean([x["ratio_err"] < 1 for x in Q]))
            ph = float(np.mean([x["ratio_hi"] < 1 for x in Q]))
            add(f"{p}.err.p_lt1", fpct(pe, 1), pe, src + " + boot_*.jsonl")
            add(f"{p}.hi.p_lt1", fpct(ph, 1), ph, src + " + boot_*.jsonl")
            # adaptive versus the full battery: fewer high-distress plays (retraining bootstrap)
            q0 = C1.derive(recs[-1], K)
            # false alarms over all sounds, played and unplayed (= misclassifications - missed triggers). With noisy
            # observations (Enzler) a played sound can also be misclassified; the *_fp_unpl fields count unplayed sounds only.
            for nm in ["ad", "fx"]:
                f0 = q0[f"{nm}_err"] - q0[f"{nm}_fn_all"]
                add(f"{p}.fp.{nm}", fnum(f0), f0, src + " + boot_*.jsonl")
            f0 = (q0["ad_err"] - q0["ad_fn_all"]) - (q0["fx_err"] - q0["fx_fn_all"])
            lo, hi = qq([(x["ad_err"] - x["ad_fn_all"]) - (x["fx_err"] - x["fx_fn_all"]) for x in Q])
            add(f"{p}.fp.d", fnum(f0), f0, src + " + boot_*.jsonl")
            add(f"{p}.fp.d_ci", ci(lo, hi, fnum), [lo, hi], src + " + boot_*.jsonl")
            rf = 1 - q0["ad_hi"] / q0["full_hi"]
            lo, hi = qq([1 - x["ad_hi"] / x["full_hi"] for x in Q])
            add(f"{p}.hi.red_vs_full", fpct(rf), rf, src + " + boot_*.jsonl")
            add(f"{p}.hi.red_vs_full_ci", ci(lo, hi, fpct), [lo, hi], src + " + boot_*.jsonl")
            da = q0["ad_acc_all"] - q0["full_acc"]
            lo, hi = qq([x["ad_acc_all"] - x["full_acc"] for x in Q])
            add(f"{p}.acc.d_vs_full", fpp(da), da, src + " + boot_*.jsonl")
            add(f"{p}.acc.d_vs_full_ci", ci(lo, hi, fpp), [lo, hi], src + " + boot_*.jsonl")
            # bias and standard error of the relative reductions over the replicates
            for lab in ["err", "hi"]:
                r0 = 1 - q0[f"ratio_{lab}"]
                assert abs(r0 - RAW[f"{p}.{lab}.red"]) < 1e-9, (ds, K, lab)
                Rb = np.array([1 - x[f"ratio_{lab}"] for x in Q], float)
                b_, s_ = float(Rb.mean() - r0), float(Rb.std(ddof=1))
                add(f"{p}.{lab}.bias", fpp(b_) if abs(100 * b_) >= .05 else fpp(b_, d=2), b_, src + " + boot_*.jsonl")
                add(f"{p}.{lab}.se", _strip(f"{100 * s_:.1f}"), s_, src + " + boot_*.jsonl")
        add(f"main.{ds}.sec_per_rep", fnum(v["sec_per_replicate_median"]), v["sec_per_replicate_median"], src)
    return V


# ------------------------------------------------------------------------------------------------ all strategies (Table 2)
STRAT_ROWS = [  # (label, strategy, lam, K or None for the test length)
    ("Adaptive, exposure penalty λ = 1 (main)", "adapt", 1.0, None),
    ("Adaptive, λ = 0 (accuracy only)", "adapt", 0.0, None),
    ("Accuracy-optimized fixed form (comparator)", "fixed", 0.0, None),
    ("Exposure-penalized fixed form (λ = 1)", "fixed", 1.0, None),
    ("A-optimal fixed order", "fixed_aopt", -1.0, None),
    ("Category-balanced fixed order", "cat_balanced", -1.0, None),
    ("Random order (mean of 5)", "random", -1.0, None),
    ("Self-report checklist + adaptive (λ = 1)", "checklist_adapt", 1.0, None),
    ("Self-report checklist only (no sounds)", "checklist", -1.0, 0),
    ("Population-mean baseline (no sounds)", "popmean", -1.0, 0),
    ("Full set (all sounds)", "full_battery", -1.0, "all"),
]


def strat_load(ds):
    d = pd.read_csv(f"{T2}/per_person_{ds}.csv.gz")
    persons = np.array(sorted(d.person.unique()))
    return d, persons


def strat_vec(d, persons, s, lam, K, col):
    x = d[(d.strategy == s) & (np.isclose(d.lam, lam)) & (d.K == K)].set_index("person")[col]
    if len(x) == 0:
        return None
    return x.reindex(persons).to_numpy(float)


def strat_metrics(d, persons, s, lam, K):
    cols = {c: strat_vec(d, persons, s, lam, K, c) for c in ["n_err", "exp_hi", "fn_all", "n_trig", "fp_unpl", "n_items"]}
    if cols["n_err"] is None:
        return None
    return {"err": cols["n_err"].mean(), "hi": cols["exp_hi"].mean(), "sens": 1 - cols["fn_all"].sum() / cols["n_trig"].sum(),
            "fp": (cols["n_err"] - cols["fn_all"]).mean(), "acc": 1 - cols["n_err"].sum() / cols["n_items"].sum(), "fn": cols["fn_all"].mean()}


def strat_K(d, s, K):
    if K == 0:
        return 0
    if K == "all":
        return int(d[d.strategy == "full_battery"].K.iloc[0])
    return K


def strategies():
    src = "results/strategies/per_person_{ds}.csv.gz"
    rng = np.random.default_rng(SEED)
    rows_by_ds = {}
    curves = {}
    for ds in DS:
        d, persons = strat_load(ds)
        n = len(persons)
        BI = rng.integers(0, n, size=(NBOOT_PERSON, n))
        pK = 8
        out = []
        for label, s, lam, Kspec in STRAT_ROWS:
            K = pK if Kspec is None else strat_K(d, s, Kspec)
            m = strat_metrics(d, persons, s, lam, K)
            if m is None:
                continue
            out.append((label, s, lam, K, m))
            key = f"t2.{ds}.{s}" + ("" if lam < 0 else f".l{lam:g}") + (f".K{K}" if Kspec is None else "")
            add(key + ".err", fnum(m["err"]), m["err"], src)
            add(key + ".hi", fnum(m["hi"]), m["hi"], src)
            add(key + ".sens", fpct(m["sens"]), m["sens"], src)
            add(key + ".fp", fnum(m["fp"]), m["fp"], src)
            add(key + ".acc", fpct(m["acc"], 1), m["acc"], src)
        rows_by_ds[ds] = out
        # lambda curves and K curves (for figures and text)
        lams = sorted(d[d.strategy == "adapt"].lam.unique())
        Ks = sorted(k for k in d[d.strategy == "adapt"].K.unique() if k > 0)
        cv = {"lams": [float(x) for x in lams], "Ks": [int(k) for k in Ks]}
        for s in ["adapt", "fixed"]:
            for K in Ks:
                cv[f"{s}_K{K}"] = [strat_metrics(d, persons, s, l, K) for l in lams]
        for s, lam in [("fixed_aopt", -1.0), ("cat_balanced", -1.0), ("random", -1.0), ("checklist_adapt", 1.0)]:
            for K in Ks:
                m = strat_metrics(d, persons, s, lam, K)
                if m is not None:
                    cv[f"{s}_K{K}"] = m
        for s in ["checklist", "popmean"]:
            m = strat_metrics(d, persons, s, -1.0, 0)
            if m is not None:
                cv[s] = m
        cv["full"] = strat_metrics(d, persons, "full_battery", -1.0, strat_K(d, "full_battery", "all"))
        curves[ds] = cv
        # lambda 0 -> 4 at K = 8 for the adaptive test
        a0, a4 = strat_metrics(d, persons, "adapt", 0.0, 8), strat_metrics(d, persons, "adapt", 4.0, 8)
        add(f"t2.{ds}.lam0to4.err0", fnum(a0["err"]), a0["err"], src)
        add(f"t2.{ds}.lam0to4.err4", fnum(a4["err"]), a4["err"], src)
        add(f"t2.{ds}.lam0to4.hi_red", fpct(1 - a4["hi"] / a0["hi"]), 1 - a4["hi"] / a0["hi"], src)
        add(f"t2.{ds}.lam0to4.err_change", fpct(a4["err"] / a0["err"] - 1), a4["err"] / a0["err"] - 1, src)
        # same-exposure comparison against the lower convex hull of the fixed designs (person-level bootstrap)
        fixed_designs = [("fixed", l) for l in lams] + [(s, -1.0) for s in ["fixed_aopt", "cat_balanced"]
                                                         if strat_vec(d, persons, s, -1.0, 8, "n_err") is not None]
        for K in [8, 12]:
            E = {sd: (strat_vec(d, persons, sd[0], sd[1], K, "exp_hi"), strat_vec(d, persons, sd[0], sd[1], K, "n_err")) for sd in fixed_designs}
            A = {l: (strat_vec(d, persons, "adapt", l, K, "exp_hi"), strat_vec(d, persons, "adapt", l, K, "n_err")) for l in lams}

            def hull(ix):
                return lower_hull([(E[sd][0][ix].mean(), E[sd][1][ix].mean()) for sd in fixed_designs])
            all_ix = np.arange(n)
            H0 = hull(all_ix)
            # check: add the random orders to the fixed designs and recompute the comparison
            if strat_vec(d, persons, "random", -1.0, K, "n_err") is not None:
                rnd = (strat_vec(d, persons, "random", -1.0, K, "exp_hi").mean(), strat_vec(d, persons, "random", -1.0, K, "n_err").mean())
                H0r = lower_hull([(E[sd][0].mean(), E[sd][1].mean()) for sd in fixed_designs] + [rnd])
                chg = []
                for l in lams:
                    h0_, e0_ = A[l][0].mean(), A[l][1].mean()
                    a_, b_ = e0_ - err_at_exposure(h0_, H0), e0_ - err_at_exposure(h0_, H0r)
                    chg.append((float(l), a_, b_))
                RAND_HULL[(ds, K)] = chg
            boots_H = [hull(ix) for ix in BI]
            for l in lams:
                h0, e0 = A[l][0].mean(), A[l][1].mean()
                de0 = e0 - err_at_exposure(h0, H0)
                dh0 = h0 - exposure_at_err(e0, H0)
                bde = np.array([A[l][1][ix].mean() - err_at_exposure(A[l][0][ix].mean(), Hb) for ix, Hb in zip(BI, boots_H)])
                bdh = np.array([A[l][0][ix].mean() - exposure_at_err(A[l][1][ix].mean(), Hb) for ix, Hb in zip(BI, boots_H)])
                base_e = err_at_exposure(h0, H0)
                key = f"t2.{ds}.same_exp.K{K}.l{l:g}"
                add(key + ".d_err", fnum(de0), de0, src)
                if np.isfinite(bde).mean() > .9:
                    add(key + ".d_err_ci", ci(*qq(bde), fnum), qq(bde), src)
                if np.isfinite(base_e) and base_e > 0:
                    add(key + ".err_red", fpct(-de0 / base_e), -de0 / base_e, src)
                # adaptive error below every fixed design: the exposure a fixed design needs for the same error is undefined
                beyond = bool(e0 < H0[-1, 1] - 1e-12)
                add(key + ".beyond_hull", "yes" if beyond else "no", beyond, src)
                add(key + ".hull_min_err", fnum(H0[-1, 1]), float(H0[-1, 1]), src)
                if not beyond:
                    add(key + ".d_hi", fnum(dh0), dh0, src)
                    if np.isfinite(bdh).mean() > .9:
                        add(key + ".d_hi_ci", ci(*qq(bdh), fnum), qq(bdh), src)
            curves[ds][f"hull_K{K}"] = H0.tolist()
        # checklist comparisons (27fgv, Enzler)
        if strat_vec(d, persons, "checklist", -1.0, 0, "n_err") is not None:
            ck = strat_vec(d, persons, "checklist", -1.0, 0, "n_err")
            for K in [8, 12]:
                ad = strat_vec(d, persons, "adapt", 1.0, K, "n_err")
                cka = strat_vec(d, persons, "checklist_adapt", 1.0, K, "n_err")
                r0 = 1 - ad.mean() / ck.mean()
                br = np.array([1 - ad[ix].mean() / ck[ix].mean() for ix in BI])
                add(f"t2.{ds}.vs_check.K{K}.err_red", fpct(r0), r0, src)
                add(f"t2.{ds}.vs_check.K{K}.err_red_ci", ci(*qq(br), fpct), qq(br), src)
                dd = cka - ad
                add(f"t2.{ds}.check_adapt.K{K}.d_err", fnum(dd.mean()), dd.mean(), src)
                add(f"t2.{ds}.check_adapt.K{K}.d_err_ci", ci(*qq(dd[BI].mean(axis=1)), fnum), qq(dd[BI].mean(axis=1)), src)
                add(f"t2.{ds}.check_adapt.K{K}.err", fnum(cka.mean()), cka.mean(), src)
                adh = strat_vec(d, persons, "adapt", 1.0, K, "exp_hi")
                ckh = strat_vec(d, persons, "checklist_adapt", 1.0, K, "exp_hi")
                dh_ = ckh - adh
                add(f"t2.{ds}.check_adapt.K{K}.hi", fnum(ckh.mean()), ckh.mean(), src)
                add(f"t2.{ds}.check_adapt.K{K}.d_hi", fnum(dh_.mean()), dh_.mean(), src)
                add(f"t2.{ds}.check_adapt.K{K}.d_hi_ci", ci(*qq(dh_[BI].mean(axis=1)), fnum), qq(dh_[BI].mean(axis=1)), src)
            add(f"t2.{ds}.checklist.err0", fnum(ck.mean()), ck.mean(), src)
        pm = strat_vec(d, persons, "popmean", -1.0, 0, "n_err")
        add(f"t2.{ds}.popmean.err0", fnum(pm.mean()), pm.mean(), src)
        # random order versus adaptive (reported in full)
        rd, ad = strat_metrics(d, persons, "random", -1.0, 8), strat_metrics(d, persons, "adapt", 1.0, 8)
        add(f"t2.{ds}.random.err_ratio_vs_ad", fnum(rd["err"] / ad["err"], 1), rd["err"] / ad["err"], src)
    # retest agreement (Enzler)
    kap = json.load(open(f"{T2}/retest_kappa_enzler.json"))
    for k, v in kap.items():
        add(f"kappa.enzler.{k}", fbound(v), v, "results/strategies/retest_kappa_enzler.json")
    # Table 2
    head = ["Strategy", "Sounds played", "Misclassifications per person", "Sensitivity", "False alarms per person",
            "High-distress plays per person"]
    rows = []
    for ds in DS:
        rows.append({"panel": f"{DSNAME[ds]}: {FMT[f'ds.{ds}.n_an']} people, {FMT[f'ds.{ds}.m_pp']} sounds each"})
        for label, s, lam, K, m in rows_by_ds[ds]:
            rows.append([label, str(K), fnum(m["err"]), fpct(m["sens"]), fnum(m["fp"]), fnum(m["hi"])])
    TABLES["T2"] = {"header": head, "rows": rows}
    return curves


# ------------------------------------------------------------------------------------------------ miss cost
def miss_tolerance():
    src = "results/miss_cost/summary.json"
    M = json.load(open(f"{ROOT}/results/miss_cost/summary.json"))
    for ds in DS:
        m = M[ds]
        for K in [8, 12]:
            s = m[f"K{K}"]
            for w in [1, 2, 3, 4, 9]:
                p = f"miss_cost.{ds}.K{K}.w{w}"
                for nm in ["ad", "fx"]:
                    add(f"{p}.{nm}.sens", fpct(s[f"w{w}_{nm}_sens"]["orig"]), s[f"w{w}_{nm}_sens"], src)
                    add(f"{p}.{nm}.fn", fnum(s[f"w{w}_{nm}_fn"]["orig"]), s[f"w{w}_{nm}_fn"], src)
                    add(f"{p}.{nm}.fp", fnum(s[f"w{w}_{nm}_fp"]["orig"]), s[f"w{w}_{nm}_fp"], src)
                    add(f"{p}.{nm}.anyfn", fpct(s[f"w{w}_{nm}_any_fn"]["orig"]), s[f"w{w}_{nm}_any_fn"], src)
                    add(f"{p}.{nm}.loss", fnum(s[f"w{w}_{nm}_loss"]["orig"]), s[f"w{w}_{nm}_loss"], src)
                    add(f"{p}.{nm}.cstar", fbound(s[f"w{w}_{nm}_cstar"]["orig"]), s[f"w{w}_{nm}_cstar"], src)   # a probability: no leading zero (APA)
                    add(f"{p}.{nm}.sens_ci", ci(s[f"w{w}_{nm}_sens"]["q025"], s[f"w{w}_{nm}_sens"]["q975"], fpct), s[f"w{w}_{nm}_sens"], src)
                r = s[f"w{w}_ratio_loss"]
                add(f"{p}.loss.change", fpct(r["orig"] - 1), r["orig"] - 1, src)
                add(f"{p}.loss.change_ci", ci(r["q025"] - 1, r["q975"] - 1, fpct), [r["q025"] - 1, r["q975"] - 1], src)
                ds_ = s[f"w{w}_d_sens"]
                add(f"{p}.sens.d", fpp(ds_["orig"]), ds_, src)
                add(f"{p}.sens.d_ci", ci(ds_["q025"], ds_["q975"], fpp), ds_, src)
                for k2 in ["d_sens_same_fp", "d_fp_same_sens", "d_sens_vs_full", "d_fp_vs_full"]:
                    x = s.get(f"w{w}_{k2}")
                    if x and x.get("orig") is not None:
                        f = fpp if "sens" in k2.split("_")[1] else fnum
                        add(f"{p}.{k2}", f(x["orig"]), x, src)
                        if "q025" in x:
                            add(f"{p}.{k2}_ci", ci(x["q025"], x["q975"], f), x, src)
                for k2 in ["full_sens", "full_fn", "full_fp"]:
                    x = s.get(f"w{w}_{k2}")
                    if x:
                        add(f"{p}.{k2}", (fpct if k2 == "full_sens" else fnum)(x["orig"]), x, src)
        for key, c in m["calibration"].items():
            p = f"miss_cost.{ds}.cal.{key}"
            add(p + ".slope", fnum(c["cal_slope"]), c["cal_slope"], src)
            add(p + ".icpt", fnum(c["cal_intercept"]), c["cal_intercept"], src)
            add(p + ".brier", fbound(c["brier"], 3), c["brier"], src)
            add(p + ".mean_p", fpct(c["mean_p"], 1), c["mean_p"], src)
            add(p + ".obs", fpct(c["obs_rate"], 1), c["obs_rate"], src)
    # Table 3: K = 8, w = 1, 2, 4
    head = ["Miss cost w (threshold c)", "Design", "Sensitivity", "Missed triggers per person", "False alarms per person",
            "People with ≥ 1 missed trigger", "Weighted loss, adaptive vs fixed"]
    rows = []
    cl = {1: ".5", 2: "1/3", 4: ".2"}   # thresholds are probabilities: no leading zero (APA)
    for ds in DS:
        rows.append({"panel": f"{DSNAME[ds]}"})
        for w in [1, 2, 4]:
            p = f"miss_cost.{ds}.K8.w{w}"
            rows.append([f"{w} ({cl[w]})", "Adaptive", FMT[f"{p}.ad.sens"], FMT[f"{p}.ad.fn"], FMT[f"{p}.ad.fp"], FMT[f"{p}.ad.anyfn"],
                         f"{FMT[p + '.loss.change']} {FMT[p + '.loss.change_ci']}"])
            rows.append(["", "Fixed", FMT[f"{p}.fx.sens"], FMT[f"{p}.fx.fn"], FMT[f"{p}.fx.fp"], FMT[f"{p}.fx.anyfn"], ""])
    TABLES["T3"] = {"header": head, "rows": rows}
    return M


# ------------------------------------------------------------------------------------------------ robustness and validity
def robustness():
    src = "results/robustness/repcv/result.json"
    r = json.load(open(f"{ROOT}/results/robustness/repcv/result.json"))
    for K in [8, 12]:
        for nm, kk in [("err_red", f"K{K}_rel_err_vs_fixed"), ("hi_red", f"K{K}_rel_hi_vs_fixed"), ("check_red", f"K{K}_rel_err_vs_check")]:
            x = r[kk]
            add(f"robust.repcv.K{K}.{nm}", fpct(x["mean"]), x, src)
            add(f"robust.repcv.K{K}.{nm}_range", f"{fpct(x['min'])} to {fpct(x['max'])}", x, src)
    # threshold grid on the fold assignment of the primary analysis
    src = "results/threshold_grid/result.json"
    g = json.load(open(GRID))["grid"]
    nom = [x for x in g if x["tau"] == 50 and x["tau_hi"] == 75 and x["lam"] == 1]
    assert len(nom) == 1
    for K in [8, 12]:
        for c, key in [("ad_err", "err.ad"), ("fx_err", "err.fx"), ("ad_hi", "hi.ad"), ("fx_hi", "hi.fx")]:
            assert abs(nom[0][f"K{K}_{c}"] - RAW[f"main.fgv.K{K}.{key}"]["orig"]) < 1e-12, ("grid nominal row", K, c)
    e8 = sorted(g, key=lambda x: x["K8_rel_err_vs_fixed"])
    assert (e8[0]["tau"], e8[0]["tau_hi"], e8[0]["lam"]) == (60, 70, 2) and e8[1]["K8_rel_err_vs_fixed"] > 0.1
    neg12 = [x for x in g if x["K12_rel_err_vs_fixed"] < 0]
    assert len(neg12) == 1 and (neg12[0]["tau"], neg12[0]["tau_hi"], neg12[0]["lam"]) == (60, 70, 2)
    assert min(x["K8_rel_err_vs_fixed"] for x in g) > 0
    add("robust.grid.K12.n_err_neg", str(len(neg12)), len(neg12), src)
    add("robust.grid.K12.neg.hi_red", fpct(neg12[0]["K12_rel_hi_vs_fixed"]), neg12[0]["K12_rel_hi_vs_fixed"], src)
    add("robust.grid.K12.neg.err_inc", fpct(-neg12[0]["K12_rel_err_vs_fixed"]), -neg12[0]["K12_rel_err_vs_fixed"], src)
    add("robust.grid.n", str(len(g)), len(g), src)
    for K in [8, 12]:
        e = [x[f"K{K}_rel_err_vs_fixed"] for x in g]
        h = [x[f"K{K}_rel_hi_vs_fixed"] for x in g]
        add(f"robust.grid.K{K}.err_red_min", fpct(min(e)), min(e), src)
        add(f"robust.grid.K{K}.err_red_max", fpct(max(e)), max(e), src)
        add(f"robust.grid.K{K}.hi_red_min", fpct(min(h)), min(h), src)
        add(f"robust.grid.K{K}.hi_red_max", fpct(max(h)), max(h), src)
        npos = sum(x > 0.1 for x in e)
        add(f"robust.grid.K{K}.n_err_gt10", str(npos), npos, src)
        # Discussion: settings in which each outcome fell (high-distress plays fell in every setting at both lengths)
        n_e, n_h = sum(x > 0 for x in e), sum(x > 0 for x in h)
        add(f"robust.grid.K{K}.n_err_pos", str(n_e), n_e, src)
        add(f"robust.grid.K{K}.n_hi_pos", str(n_h), n_h, src)
        assert n_h == len(g) and n_e == (len(g) if K == 8 else len(g) - 1), (K, n_e, n_h)
        e2 = sorted(e)
        add(f"robust.grid.K{K}.err_red_2nd_min", fpct(e2[1]), e2[1], src)
    src = "results/robustness/logit/result.json"
    lg = json.load(open(f"{ROOT}/results/robustness/logit/result.json"))["summary"]
    for K in [8, 12]:
        add(f"robust.logit.K{K}.err_red", fpct(lg[f"K{K}"]["rel_err_vs_fixed"]), lg[f"K{K}"]["rel_err_vs_fixed"], src)
        add(f"robust.logit.K{K}.hi_red", fpct(lg[f"K{K}"]["rel_hi_vs_fixed"]), lg[f"K{K}"]["rel_hi_vs_fixed"], src)
    # Enzler noise-free contrast: adaptive lambda 1 versus the accuracy-optimized fixed form, person-level bootstrap
    src = "results/enzler_noise_free/per_person.csv"
    d = pd.read_csv(f"{ROOT}/results/enzler_noise_free/per_person.csv")
    persons = np.array(sorted(d.person.unique()))
    rng = np.random.default_rng(SEED + 1)
    BI = rng.integers(0, len(persons), size=(NBOOT_PERSON, len(persons)))
    for K in [8, 12]:
        v = lambda s, l, c: d[(d.strategy == s) & np.isclose(d.lam, l) & (d.K == K)].set_index("person")[c].reindex(persons).to_numpy(float)
        ae, fe = v("adapt", 1.0, "n_err"), v("fixed", 0.0, "n_err")
        ah, fh = v("adapt", 1.0, "exp_hi"), v("fixed", 0.0, "exp_hi")
        add(f"noisefree.K{K}.err.ad", fnum(ae.mean()), ae.mean(), src)
        add(f"noisefree.K{K}.err.fx", fnum(fe.mean()), fe.mean(), src)
        add(f"noisefree.K{K}.err.red", fpct(1 - ae.mean() / fe.mean()), 1 - ae.mean() / fe.mean(), src)
        br = np.array([1 - ae[ix].mean() / fe[ix].mean() for ix in BI])
        add(f"noisefree.K{K}.err.red_ci", ci(*qq(br), fpct), qq(br), src)
        add(f"noisefree.K{K}.hi.red", fpct(1 - ah.mean() / fh.mean()), 1 - ah.mean() / fh.mean(), src)
        bh = np.array([1 - ah[ix].mean() / fh[ix].mean() for ix in BI])
        add(f"noisefree.K{K}.hi.red_ci", ci(*qq(bh), fpct), qq(bh), src)
    # convergent and discriminant validity (w9ukb)
    src = "results/validity/summary.json"
    c = json.load(open(f"{ROOT}/results/validity/summary.json"))
    add("validity.n", str(c["n"]), c["n"], src)
    for k, nm in [("TRIG-SMS|HQ", "trig_sms"), ("TRIG-HQ|SMS", "trig_hq"), ("LOUD-HQ|SMS", "loud_hq"), ("LOUD-SMS|HQ", "loud_sms")]:
        x = c["paths"][k]
        add(f"validity.{nm}", fbound(x["est"]), x["est"], src)
        add(f"validity.{nm}_ci", ci(x["ci"][0], x["ci"][1], fbound), x["ci"], src)
    add("validity.r_sms_hq", fbound(c["secondary"]["corr_SMS_HQ"]), c["secondary"]["corr_SMS_HQ"], src)
    # daily-impact incremental validity
    src = "results/daily_impact/result.json"
    a = json.load(open(f"{ROOT}/results/daily_impact/result.json"))
    for grp in ["all", "misophonic"]:
        for out, nm in [("sms_f2_life_consequences", "life"), ("sms_total", "total"), ("sms_f1_feelings_isolation", "f1"),
                        ("sms_f3_intersocial_reactivity", "f3"), ("sms_f4_avoidance_repulsion", "f4"), ("sms_f5_pain", "f5")]:
            x = a[grp][out]
            p = f"daily.{grp}.{nm}"
            # cross-validated R^2 and its increment: bounded by 1, APA style without the leading zero
            add(p + ".base", fbound(x["base"], 2), x["base"], src)
            add(p + ".prof", fbound(x["prof"], 2), x["prof"], src)
            add(p + ".inc", fbound(x["inc_mean"], 3), x["inc_mean"], src)
            add(p + ".inc_range", f"{fbound(x['inc_min'], 3)} to {fbound(x['inc_max'], 3)}", [x["inc_min"], x["inc_max"]], src)
            if x.get("group_only") is not None:
                add(p + ".group_only", fbound(x["group_only"], 2), x["group_only"], src)


# ------------------------------------------------------------------------------------------------ supplementary analyses (run time, factor model, recalibration)
def supplementary():
    # run time
    fp = f"{SUPP}/runtime/runtime.json"
    if os.path.exists(fp):
        R = json.load(open(fp))
        add("runtime.cpu", R["env"]["cpu"], R["env"]["cpu"], fp)
        add("runtime.numpy", R["env"]["numpy"], R["env"]["numpy"], fp)
        add("runtime.python", R["env"]["python"], R["env"]["python"], fp)
        for r in R["results"]:
            nm = r["setting"]
            key = ("fgv" if nm.startswith("27fgv") else "enzler" if nm.startswith("Enzler") else "iads" if nm.startswith("IADS")
                   else "syn" + str(int(r["m_median"])))
            add(f"runtime.{key}.m", fnum(r["m_median"], 0), r["m_median"], fp)
            add(f"runtime.{key}.sel_ms", fnum(r["select_ms_median"], 2 if r["select_ms_median"] < 10 else 0), r["select_ms_median"], fp)
            add(f"runtime.{key}.sel_ms_p95", fnum(r["select_ms_p95"], 2 if r["select_ms_p95"] < 10 else 0), r["select_ms_p95"], fp)
            add(f"runtime.{key}.test_ms", fnum(r["test8_ms_median"], 1 if r["test8_ms_median"] < 100 else 0), r["test8_ms_median"], fp)
            add(f"runtime.{key}.n", str(r["n_persons"]), r["n_persons"], fp)
    else:
        PENDING.append("runtime")
    # factor model
    fp = f"{SUPP}/factor_model/summary.json"
    if os.path.exists(fp):
        V = json.load(open(fp))
        for ds, byk in V.items():
            for kk, res in byk.items():
                p = f"factor.{ds}.{kk}"
                add(p + ".n_boot", str(res["n_boot"]), res["n_boot"], fp)
                add(p + ".n_eval_ok", str(res["n_eval_matches_main"]), res["n_eval_matches_main"], fp)
                add(p + ".full_diff", fnum(res["full_battery_max_abs_diff_vs_main"], 6), res["full_battery_max_abs_diff_vs_main"], fp)
                for K in [8, 12]:
                    s = res.get(f"K{K}")
                    if not s:
                        continue
                    q = f"{p}.K{K}"
                    if res["n_boot"] > 0 and "q025" in s["ratio_err"]:
                        add_red(q + ".err.red", s["ratio_err"], fp)
                        add_red(q + ".hi.red", s["ratio_hi"], fp)
                    else:
                        add(q + ".err.red", fpct(1 - s["ratio_err"]["orig"]), 1 - s["ratio_err"]["orig"], fp)
                        add(q + ".hi.red", fpct(1 - s["ratio_hi"]["orig"]), 1 - s["ratio_hi"]["orig"], fp)
                    add(q + ".err.ad", fnum(s["ad_err"]["orig"]), s["ad_err"], fp)
                    add(q + ".err.fx", fnum(s["fx_err"]["orig"]), s["fx_err"], fp)
                    pm = s["factor_minus_main"]
                    for k2 in ["ad_err", "fx_err", "ad_hi"]:
                        x = pm[k2]
                        add(f"{q}.fm.{k2}", fnum(x["orig"]), x, fp)
                        if "q025" in x:
                            add(f"{q}.fm.{k2}_ci", ci(x["q025"], x["q975"], fnum), x, fp)
                    x = s["d_sens_all"]
                    add(q + ".sens.d", fpp(x["orig"]), x, fp)
                    if "q025" in x:
                        add(q + ".sens.d_ci", ci(x["q025"], x["q975"], fpp), x, fp)
        if any(len(byk) < 3 for byk in V.values()) or len(V) < 3:
            PENDING.append("factor model (some datasets or factor counts missing)")
        else:
            KS_FACTOR = [1, 3, 5]
            for ds in DS:
                reds = [RAW[f"factor.{ds}.k{k}.K8.err.red"] for k in KS_FACTOR]
                add(f"factor.{ds}.K8.err.red_min", fpct(min(reds)), min(reds), fp)
                add(f"factor.{ds}.K8.err.red_max", fpct(max(reds)), max(reds), fp)
            his = [RAW[f"factor.{ds}.k{k}.K8.hi.red"] for ds in DS for k in KS_FACTOR]
            add("factor.K8.hi.red_min", fpct(min(his)), min(his), fp)
            add("factor.K8.hi.red_max", fpct(max(his)), max(his), fp)
            fm = [V[ds][f"k{k}"]["K8"]["factor_minus_main"]["ad_err"] for ds in DS for k in KS_FACTOR]
            mx = max(abs(x["orig"]) for x in fm)
            add("factor.K8.fm.ad_err.maxabs", fnum(mx), mx, fp)
            # guards: the text states these interval patterns in words
            lo_ci = lambda ds, k, key: RAW[f"factor.{ds}.k{k}.K8.{key}.red_ci"]
            for k in KS_FACTOR:
                assert lo_ci("fgv", k, "err")[0] > 0 and lo_ci("iads", k, "err")[0] > 0, "factor model: err interval claim (fgv, iads)"
                assert lo_ci("enzler", k, "err")[0] < 0 < lo_ci("enzler", k, "err")[1], "factor model: err interval claim (enzler)"
                for ds in DS:
                    assert lo_ci(ds, k, "hi")[0] > 0, "factor model: hi interval claim"
            assert all(x["q025"] < 0 < x["q975"] for x in fm), "factor model: factor minus main interval claim"
    else:
        PENDING.append("factor model")
    # recalibration
    fp = f"{SUPP}/recalibration/summary.json"
    if os.path.exists(fp):
        V = json.load(open(fp))
        for ds in DS:
            if ds not in V or V[ds]["n_boot"] < 400:
                PENDING.append(f"recalibration {ds}")
                continue
            res = V[ds]
            assert res["raw_reproduces_miss_cost"]["max_abs_diff"] == 0, f"recalibration {ds}: original probabilities differ from the miss-cost analysis"
            add(f"recal.{ds}.n_boot", str(res["n_boot"]), res["n_boot"], fp)
            add(f"recal.{ds}.fallbacks", str(res["n_fallback_total"]), res["n_fallback_total"], fp)
            for K in [8, 12]:
                sK = res[f"K{K}"]
                q = f"recal.{ds}.K{K}"
                for dk, c in sK["calibration"].items():
                    nm = dk.split("_")[0]
                    for which in ["raw", "rec"]:
                        for stat in ["slope", "icpt"]:
                            x = c[which][stat]
                            add(f"{q}.cal.{nm}.{which}.{stat}", fnum(x["orig"]), x, fp)
                            if "q025" in x:
                                add(f"{q}.cal.{nm}.{which}.{stat}_ci", ci(x["q025"], x["q975"], fnum), x, fp)
                        x = c[which]["brier"]
                        add(f"{q}.cal.{nm}.{which}.brier", fbound(x["orig"], 3), x, fp)
                for w in [1, 2, 3, 4, 9]:
                    pw = f"{q}.w{w}"
                    for which in ["raw", "rec"]:
                        S = sK[which]
                        for nm in ["ad", "fx"]:
                            add(f"{pw}.{which}.{nm}.sens", fpct(S[f"w{w}_{nm}_sens"]["orig"]), S[f"w{w}_{nm}_sens"], fp)
                            add(f"{pw}.{which}.{nm}.fn", fnum(S[f"w{w}_{nm}_fn"]["orig"]), S[f"w{w}_{nm}_fn"], fp)
                            add(f"{pw}.{which}.{nm}.fp", fnum(S[f"w{w}_{nm}_fp"]["orig"]), S[f"w{w}_{nm}_fp"], fp)
                            add(f"{pw}.{which}.{nm}.loss", fnum(S[f"w{w}_{nm}_loss"]["orig"]), S[f"w{w}_{nm}_loss"], fp)
                            add(f"{pw}.{which}.{nm}.cstar", fbound(S[f"w{w}_{nm}_cstar"]["orig"]), S[f"w{w}_{nm}_cstar"], fp)
                        r = S[f"w{w}_ratio_loss"]
                        add(f"{pw}.{which}.loss.change", fpct(r["orig"] - 1), r["orig"] - 1, fp)
                        add(f"{pw}.{which}.loss.change_ci", ci(r["q025"] - 1, r["q975"] - 1, fpct), [r["q025"] - 1, r["q975"] - 1], fp)
                    d = sK["rec_minus_raw"][f"w{w}_ad_loss"]
                    add(f"{pw}.ad.loss.d_rec", fnum(d["orig"]), d, fp)
                    add(f"{pw}.ad.loss.d_rec_ci", ci(d["q025"], d["q975"], fnum), d, fp)
        if not any(x.startswith("recalibration") for x in PENDING):
            # guards for the statements made in words (eight sounds)
            for ds in DS:
                c = V[ds]["K8"]["calibration"]["ad_K8"]["rec"]["slope"]
                assert c["q025"] < 1 < c["q975"], f"recalibration {ds}: recalibrated slope interval should contain 1"
                for w in [1, 2, 3, 4, 9]:
                    r = V[ds]["K8"]["rec"][f"w{w}_ratio_loss"]
                    assert r["orig"] < 1, f"recalibration {ds} w{w}: adaptive loss not lower after recalibration"
                    excl = r["q975"] < 1
                    assert excl == ((ds == "fgv" and w <= 4) or (ds == "iads" and w == 1)), f"recalibration {ds} w{w}: interval pattern changed"
                    d = V[ds]["K8"]["rec_minus_raw"][f"w{w}_ad_loss"]
                    assert (d["q975"] < 0) == (ds == "iads" and w == 9), f"recalibration {ds} w{w}: recalibration-change interval pattern changed"
    else:
        PENDING.append("recalibration")


# ------------------------------------------------------------------------------------------------ supplementary tables
SUPP_CLASS = {"eat": "Eating and mouth", "breath": "Breathing and nose", "throat": "Throat", "tap": "Tapping and repetitive",
              "scrape": "Scraping and objects"}
SMS_FACTORS = [("sms_total", "total", "Total score"), ("sms_f1_feelings_isolation", "f1", "Feelings and isolation"),
               ("sms_f2_life_consequences", "life", "Life consequences"), ("sms_f3_intersocial_reactivity", "f3", "Intersocial reactivity"),
               ("sms_f4_avoidance_repulsion", "f4", "Avoidance and repulsion"), ("sms_f5_pain", "f5", "Pain")]
CVAL = {1: ".5", 2: "1/3", 3: ".25", 4: ".2", 9: ".1"}


def supp_tables(curves):
    import importlib.util
    # Enzler keyword dictionary, read from the coding script itself
    spec = importlib.util.spec_from_file_location("a2kw", f"{ROOT}/code/enzler.py")
    A2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A2)
    extra = {"tap": "; phrases “pas du/des/sur/de”, “bruit(s) de pas”, “cliquet”", "throat": "; words “rot(s)”, “bâill-”"}
    rows = [[SUPP_CLASS[k], ", ".join(v) + extra.get(k, "")] for k, v in A2.KW.items()]
    rows.append(["Other sources (coded separately, not exclusive)", ", ".join(A2.OTHER_KW)])
    TABLES["S_KW"] = {"header": ["Class", "Word stems (English and French), matched at the start of a word"], "rows": rows,
                      "widths": [1.6, 4.9], "align": ["l", "l"]}

    # adaptive versus fixed at every test length
    head = ["Sounds played", "Design", "Misclassifications per person", "High-distress plays per person", "Sensitivity",
            "False alarms per person"]
    rows = []
    for ds in DS:
        cv = curves[ds]
        li, l0 = cv["lams"].index(1.0), cv["lams"].index(0.0)
        rows.append({"panel": DSNAME[ds]})
        for K in cv["Ks"]:
            a, f = cv[f"adapt_K{K}"][li], cv[f"fixed_K{K}"][l0]
            rows.append([str(K), "Adaptive (λ = 1)", fnum(a["err"]), fnum(a["hi"]), fpct(a["sens"]), fnum(a["fp"])])
            rows.append(["", "Accuracy-optimized fixed form", fnum(f["err"]), fnum(f["hi"]), fpct(f["sens"]), fnum(f["fp"])])
        fu = cv["full"]
        rows.append([FMT[f"ds.{ds}.m_pp"], "Full set", fnum(fu["err"]), fnum(fu["hi"]), fpct(fu["sens"]), fnum(fu["fp"])])
    TABLES["S_K"] = {"header": head, "rows": rows, "widths": [0.7, 1.75, 1.15, 1.05, 0.85, 1.0], "align": ["l", "l", "c", "c", "c", "c"]}

    # all strategies with 12 sounds (layout of Table 2)
    head = ["Strategy", "Sounds played", "Misclassifications per person", "Sensitivity", "False alarms per person",
            "High-distress plays per person"]
    rows = []
    for ds in DS:
        d, persons = strat_load(ds)
        rows.append({"panel": f"{DSNAME[ds]}: {FMT[f'ds.{ds}.n_an']} people, {FMT[f'ds.{ds}.m_pp']} sounds each"})
        for label, st, lam, Kspec in STRAT_ROWS:
            K = 12 if Kspec is None else strat_K(d, st, Kspec)
            m = strat_metrics(d, persons, st, lam, K)
            if m is None:
                continue
            rows.append([label, str(K), fnum(m["err"]), fpct(m["sens"]), fnum(m["fp"]), fnum(m["hi"])])
    TABLES["S_T12"] = {"header": head, "rows": rows, "widths": [2.4, 0.55, 1.12, 0.7, 0.8, 0.93]}

    # exposure penalty sweep with eight sounds and the equal-exposure comparison
    head = ["Penalty λ", "Adaptive, misclassifications", "Adaptive, high-distress plays", "Fixed form, misclassifications",
            "Fixed form, high-distress plays", "Adaptive minus fixed-design hull at no greater exposure [95% CI]"]
    rows = []
    for ds in DS:
        cv = curves[ds]
        rows.append({"panel": DSNAME[ds]})
        for i, lam in enumerate(cv["lams"]):
            a, f = cv["adapt_K8"][i], cv["fixed_K8"][i]
            k = f"equal_exposure.{ds}.l{lam:g}" if HB_READY[0] else f"t2.{ds}.same_exp.K8.l{lam:g}"
            dd = f"{FMT[k + '.d_err']} {FMT.get(k + '.d_err_ci', '')}".strip()
            rows.append([f"{lam:g}", fnum(a["err"]), fnum(a["hi"]), fnum(f["err"]), fnum(f["hi"]), dd])
    TABLES["S_LAM"] = {"header": head, "rows": rows, "widths": [0.62, 1.13, 1.13, 1.13, 1.13, 1.36]}

    # miss cost with eight sounds, all five values of w
    head = ["Miss cost w (threshold c)", "Design", "Sensitivity", "Missed triggers per person", "False alarms per person",
            "Weighted loss per person", "Loss-minimizing threshold"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for w in [1, 2, 3, 4, 9]:
            p = f"miss_cost.{ds}.K8.w{w}"
            for j, (nm, lab) in enumerate([("ad", "Adaptive"), ("fx", "Fixed")]):
                rows.append([f"{w} ({CVAL[w]})" if j == 0 else "", lab, FMT[f"{p}.{nm}.sens"], FMT[f"{p}.{nm}.fn"], FMT[f"{p}.{nm}.fp"],
                             FMT[f"{p}.{nm}.loss"], FMT[f"{p}.{nm}.cstar"]])
    TABLES["S_MISS_COST"] = {"header": head, "rows": rows, "widths": [1.0, 0.8, 0.8, 0.95, 0.95, 0.95, 1.05]}

    # matched comparisons with eight sounds
    head = ["Miss cost w (threshold c)", "Sensitivity difference at matched false alarms (points)",
            "False-alarm difference at matched sensitivity", "Sensitivity difference from the full set (points)",
            "False-alarm difference from the full set"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for w in [1, 2, 3, 4, 9]:
            p = f"miss_cost.{ds}.K8.w{w}"
            cell = lambda k: f"{FMT[p + '.' + k]} {FMT.get(p + '.' + k + '_ci', '')}".strip() if p + "." + k in FMT else "NA"
            rows.append([f"{w} ({CVAL[w]})", cell("d_sens_same_fp"), cell("d_fp_same_sens"), cell("d_sens_vs_full"), cell("d_fp_vs_full")])
    TABLES["S_MATCH"] = {"header": head, "rows": rows, "widths": [1.0, 1.4, 1.4, 1.35, 1.35]}

    # calibration of the posterior probabilities for unplayed sounds
    head = ["Sounds played", "Design", "Calibration slope", "Calibration intercept", "Brier score", "Mean predicted probability",
            "Observed trigger rate"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for K in [8, 12]:
            for j, (nm, lab) in enumerate([("ad", "Adaptive"), ("fx", "Fixed")]):
                p = f"miss_cost.{ds}.cal.{nm}_K{K}"
                rows.append([str(K) if j == 0 else "", lab, FMT[p + ".slope"], FMT[p + ".icpt"], FMT[p + ".brier"], FMT[p + ".mean_p"],
                             FMT[p + ".obs"]])
    TABLES["S_CAL"] = {"header": head, "rows": rows, "widths": [0.7, 0.85, 0.9, 0.95, 0.8, 1.15, 1.15]}

    # robustness summary
    head = ["Analysis", "Sounds played", "Reduction in misclassifications", "Reduction in high-distress plays"]
    rows = [{"panel": f"{DSNAME['fgv']}"}]
    for K in [8, 12]:
        rows.append(["20 random fold assignments: mean (range)" if K == 8 else "", str(K),
                     f"{FMT[f'robust.repcv.K{K}.err_red']} ({FMT[f'robust.repcv.K{K}.err_red_range']})",
                     f"{FMT[f'robust.repcv.K{K}.hi_red']} ({FMT[f'robust.repcv.K{K}.hi_red_range']})"])
    for K in [8, 12]:
        rows.append([f"{FMT['robust.grid.n']} threshold and penalty settings: range" if K == 8 else "", str(K),
                     f"{FMT[f'robust.grid.K{K}.err_red_min']} to {FMT[f'robust.grid.K{K}.err_red_max']}",
                     f"{FMT[f'robust.grid.K{K}.hi_red_min']} to {FMT[f'robust.grid.K{K}.hi_red_max']}"])
    for K in [8, 12]:
        rows.append(["Ratings modeled on the logit scale" if K == 8 else "", str(K), FMT[f"robust.logit.K{K}.err_red"], FMT[f"robust.logit.K{K}.hi_red"]])
    rows.append({"panel": f"{DSNAME['enzler']}"})
    for K in [8, 12]:
        rows.append(["Mean of three ratings as observation and reference [95% CI]" if K == 8 else "", str(K),
                     f"{FMT[f'noisefree.K{K}.err.red']} {FMT[f'noisefree.K{K}.err.red_ci']}", f"{FMT[f'noisefree.K{K}.hi.red']} {FMT[f'noisefree.K{K}.hi.red_ci']}"])
    for K in [8, 12]:
        rows.append([f"Original study\u2019s misophonia definition (*n*\u00a0=\u00a0{FMT['strict.n']}) [95% CI]" if K == 8 else "", str(K),
                     f"{FMT[f'strict.K{K}.err.red']} {FMT[f'strict.K{K}.err.red_ci']}", f"{FMT[f'strict.K{K}.hi.red']} {FMT[f'strict.K{K}.hi.red_ci']}"])
    for K in [8, 12]:
        rows.append(["First rating corrected for order drift [95% CI]" if K == 8 else "", str(K),
                     f"{FMT[f'drift.K{K}.err.red']} {FMT[f'drift.K{K}.err.red_ci']}", f"{FMT[f'drift.K{K}.hi.red']} {FMT[f'drift.K{K}.hi.red_ci']}"])
    # cases-only training rows: one block per data set, inserted at the end of each panel
    def cases_rows(ds):
        # One decimal only where whole percentages would hide that the estimate lies above its interval
        # (Trumbull, 12 sounds, misclassifications; Supplementary Section S5). r3, 2026-12-07.
        def cell(K, outcome):
            k = f"cases.{ds}.K{K}.{outcome}.red" + ("1" if (ds == "iads" and K == 12 and outcome == "err") else "")
            return f"{FMT[k]} {FMT[k + '_ci']}"
        return [["Models fitted to misophonia training participants only [95% CI]" if K == 8 else "", str(K),
                 cell(K, "err"), cell(K, "hi")] for K in [8, 12]]
    i_enz = next(j for j, r in enumerate(rows) if isinstance(r, dict) and r["panel"] == DSNAME["enzler"])
    rows = rows[:i_enz] + cases_rows("fgv") + rows[i_enz:] + cases_rows("enzler")
    def psens_rows():
        out = []
        for key, lab in [("shr01", "Covariance shrinkage 10% (main analysis 30%) [95% CI]"),
                         ("shr05", "Covariance shrinkage 50% (main analysis 30%) [95% CI]"),
                         ("sim", "Similarity rating alone, thresholds 7 and 9 [95% CI]")]:
            for K in [8, 12]:
                out.append([lab if K == 8 else "", str(K),
                            f"{FMT[f'trumbull_sens.{key}.K{K}.err.red']} {FMT[f'trumbull_sens.{key}.K{K}.err.red_ci']}",
                            f"{FMT[f'trumbull_sens.{key}.K{K}.hi.red']} {FMT[f'trumbull_sens.{key}.K{K}.hi.red_ci']}"])
        return out
    rows += [{"panel": DSNAME["iads"]}] + psens_rows() + cases_rows("iads")
    TABLES["S_ROB"] = {"header": head, "rows": rows, "widths": [2.7, 0.7, 1.55, 1.55]}

    # primary comparison at both prespecified lengths (retraining bootstrap)
    head = ["Sounds played", "Misclassifications per person, adaptive / fixed", "Reduction in misclassifications [95% CI]",
            "High-distress plays per person, adaptive / fixed", "Reduction in high-distress plays [95% CI]"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for K in [8, 12]:
            p = f"main.{ds}.K{K}"
            rows.append([str(K), f"{FMT[p + '.err.ad']} / {FMT[p + '.err.fx']}", f"{FMT[p + '.err.red']} {FMT[p + '.err.red_ci']}",
                         f"{FMT[p + '.hi.ad']} / {FMT[p + '.hi.fx']}", f"{FMT[p + '.hi.red']} {FMT[p + '.hi.red_ci']}"])
    TABLES["S_PRIMARY"] = {"header": head, "rows": rows, "widths": [0.8, 1.3, 1.45, 1.3, 1.45],
                           "align": ["l", "c", "c", "c", "c"]}

    # person-level distribution of high-distress plays
    head = ["Sounds played", "At least one high-distress play, adaptive / fixed", "Two or more, adaptive / fixed",
            "Difference in people with at least one, points [95% CI]", "Fewer / more high-distress plays with the adaptive test"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for K in [8, 12]:
            p = f"pp.{ds}.K{K}"
            rows.append([str(K), f"{FMT[p + '.any_ad']} / {FMT[p + '.any_fx']}", f"{FMT[p + '.two_plus_ad']} / {FMT[p + '.two_plus_fx']}",
                         f"{FMT[p + '.d_any']} {FMT[p + '.d_any_ci']}", f"{FMT[p + '.fewer']} / {FMT[p + '.more']}"])
    TABLES["S_PERSON"] = {"header": head, "rows": rows, "widths": [0.6, 1.3, 1.05, 1.85, 1.7], "align": ["l", "c", "c", "c", "c"]}

    # unplayed sounds: sensitivity and accuracy
    # the title names the unplayed sounds, so the headers do not repeat it; widths keep every interval on one line (r3)
    head = ["Sounds played", "Sensitivity, adaptive / fixed", "Difference, points [95% CI]",
            "Accuracy, adaptive / fixed", "Difference, points [95% CI]",
            "Misclassified sounds per person, adaptive / fixed", "Reduction [95% CI]"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for K in [8, 12]:
            p = f"main.{ds}.K{K}"
            rows.append([str(K), f"{FMT[p + '.sensunpl.ad']} / {FMT[p + '.sensunpl.fx']}", f"{FMT[p + '.sensunpl.d']} {FMT[p + '.sensunpl.d_ci']}",
                         f"{FMT[p + '.accunpl.ad']} / {FMT[p + '.accunpl.fx']}", f"{FMT[p + '.accunpl.d']} {FMT[p + '.accunpl.d_ci']}",
                         f"{FMT[p + '.errunpl.ad']} / {FMT[p + '.errunpl.fx']}", f"{FMT[p + '.errunpl.red']} {FMT[p + '.errunpl.red_ci']}"])
    TABLES["S_UNPL"] = {"header": head, "rows": rows, "widths": [0.5, 0.76, 1.3, 0.76, 1.09, 1.0, 1.09],
                        "align": ["l", "c", "c", "c", "c", "c", "c"]}

    # percentile versus basic bootstrap intervals
    head = ["Sounds played", "Outcome", "Reduction", "Percentile 95% CI (main)", "Basic 95% CI", "Bias, points", "SE, points"]
    rows = []
    for ds in DS:
        rows.append({"panel": DSNAME[ds]})
        for K in [8, 12]:
            for j, (lab, nm) in enumerate([("err", "Misclassifications"), ("hi", "High-distress plays")]):
                p = f"main.{ds}.K{K}.{lab}"
                rows.append([str(K) if j == 0 else "", nm, FMT[p + ".red"], FMT[p + ".red_ci"], FMT[f"bas.{ds}.K{K}.{lab}.red_ci"],
                             FMT[p + ".bias"], FMT[p + ".se"]])
    TABLES["S_BASIC"] = {"header": head, "rows": rows, "widths": [0.7, 1.25, 0.8, 1.15, 1.05, 0.6, 0.6],
                         "align": ["l", "l", "c", "c", "c", "c", "c"]}

    # the 27 threshold and penalty settings (Andermane data)
    g = json.load(open(GRID))["grid"]
    head = ["τ", "τhi", "λ", "Misclassifications, 8 sounds", "High-distress plays, 8 sounds", "Misclassifications, 12 sounds",
            "High-distress plays, 12 sounds"]
    rows = [[fnum(x["tau"]), fnum(x["tau_hi"]), fnum(x["lam"]), fpct(x["K8_rel_err_vs_fixed"]), fpct(x["K8_rel_hi_vs_fixed"]),
             fpct(x["K12_rel_err_vs_fixed"]), fpct(x["K12_rel_hi_vs_fixed"])] for x in sorted(g, key=lambda x: (x["tau"], x["tau_hi"], x["lam"]))]
    TABLES["S_GRID"] = {"header": head, "rows": rows, "widths": [0.55, 0.55, 0.55, 1.2, 1.2, 1.2, 1.25]}

    # daily-life impact (cross-validated R^2)
    head = ["Sussex Misophonia Scale outcome", "Sample", "Checklist model", "Checklist model plus profile", "Increment, mean (range over 10 repeats)"]
    rows = []
    for out, nm, lab in SMS_FACTORS:
        for j, (grp, glab) in enumerate([("all", "All participants"), ("misophonic", "Misophonia group")]):
            p = f"daily.{grp}.{nm}"
            rows.append([lab if j == 0 else "", glab, FMT[p + ".base"], FMT[p + ".prof"], f"{FMT[p + '.inc']} ({FMT[p + '.inc_range']})"])
    TABLES["S_DAILY"] = {"header": head, "rows": rows, "widths": [1.55, 1.15, 0.95, 1.2, 1.65]}   # two-line header (r3)

    # computation time
    if "runtime.fgv.m" in FMT:
        head = ["Setting", "Candidate sounds", "Selection step, median (ms)", "Selection step, 95th percentile (ms)", "Eight-sound test, median (ms)"]
        rows = []
        for key, lab in [("fgv", "Andermane data"), ("enzler", "Enzler data"), ("iads", "Trumbull data"), ("syn100", "Synthetic"),
                         ("syn200", "Synthetic"), ("syn500", "Synthetic")]:
            rows.append([lab, FMT[f"runtime.{key}.m"], FMT[f"runtime.{key}.sel_ms"], FMT[f"runtime.{key}.sel_ms_p95"], FMT[f"runtime.{key}.test_ms"]])
        TABLES["S_RT"] = {"header": head, "rows": rows, "widths": [1.6, 1.0, 1.25, 1.4, 1.25]}


def supp_tables_s6_s9():
    if not any(x.startswith("recalibration") for x in PENDING):
        head = ["Miss cost *w* (threshold *c*)", "Sensitivity, original", "Sensitivity, recalibrated", "False alarms per person, original",
                "False alarms per person, recalibrated", "Loss-minimizing threshold, recalibrated",
                "Weighted loss, adaptive vs. fixed, recalibrated"]
        rows = []
        for ds in DS:
            rows.append({"panel": DSNAME[ds]})
            for w in [1, 2, 3, 4, 9]:
                p = f"recal.{ds}.K8.w{w}"
                rows.append([f"{w} ({CVAL[w]})", FMT[f"{p}.raw.ad.sens"], FMT[f"{p}.rec.ad.sens"], FMT[f"{p}.raw.ad.fp"], FMT[f"{p}.rec.ad.fp"],
                             FMT[f"{p}.rec.ad.cstar"], f"{FMT[p + '.rec.loss.change']} {FMT[p + '.rec.loss.change_ci']}"])
        TABLES["S_RECAL"] = {"header": head, "rows": rows, "widths": [0.95, 0.75, 0.8, 0.8, 0.9, 0.9, 1.4]}
        head = ["Miss cost *w* (threshold *c*)", DSNAME["fgv"], DSNAME["enzler"], DSNAME["iads"]]
        rows = []
        for w in [1, 2, 3, 4, 9]:
            rows.append([f"{w} ({CVAL[w]})"] + [f"{FMT[f'recal.{ds}.K8.w{w}.ad.loss.d_rec']} {FMT[f'recal.{ds}.K8.w{w}.ad.loss.d_rec_ci']}" for ds in DS])
        TABLES["S_RECAL_LOSS"] = {"header": head, "rows": rows, "widths": [1.6, 1.6, 1.6, 1.7], "align": ["l", "c", "c", "c"]}
    if not any(x.startswith("factor model") for x in PENDING):
        head = ["Covariance model", "Misclassifications per person, adaptive / fixed", "Reduction in misclassifications [95% CI]",
                "Reduction in high-distress plays [95% CI]", "Sensitivity difference, points [95% CI]",
                "Change from main covariance, adaptive test [95% CI]"]
        rows = []
        for ds in DS:
            rows.append({"panel": DSNAME[ds]})
            c = f"main.{ds}.K8"
            rows.append(["Main covariance", f"{FMT[c + '.err.ad']} / {FMT[c + '.err.fx']}", f"{FMT[c + '.err.red']} {FMT[c + '.err.red_ci']}",
                         f"{FMT[c + '.hi.red']} {FMT[c + '.hi.red_ci']}", f"{FMT[c + '.sens.d']} {FMT[c + '.sens.d_ci']}", "—"])
            for k in [1, 3, 5]:
                q = f"factor.{ds}.k{k}.K8"
                rows.append([f"Factor model, *q* = {k}", f"{FMT[q + '.err.ad']} / {FMT[q + '.err.fx']}", f"{FMT[q + '.err.red']} {FMT[q + '.err.red_ci']}",
                             f"{FMT[q + '.hi.red']} {FMT[q + '.hi.red_ci']}", f"{FMT[q + '.sens.d']} {FMT[q + '.sens.d_ci']}",
                             f"{FMT[q + '.fm.ad_err']} {FMT[q + '.fm.ad_err_ci']}"])
        TABLES["S_FACTOR"] = {"header": head, "rows": rows, "widths": [1.15, 1.0, 1.1, 1.1, 1.05, 1.1], "align": ["l", "c", "c", "c", "c", "c"]}


# ------------------------------------------------------------------------------------------------ Table 1
def table1(info):
    head = ["Characteristic", DSNAME["fgv"], DSNAME["enzler"], DSNAME["iads"]]
    rows = [
        ["Recruitment and setting", "Online survey; people with and without misophonia", "Online survey; self-report item on intense reactions to particular sounds",
         "Online survey; people with and without misophonia"],
        ["People in the analysis (all groups)", FMT["ds.fgv.n_total"], FMT["ds.enzler.n_total"], FMT["ds.iads.n_total"]],
        ["People evaluated (misophonia group)", FMT["ds.fgv.n_an"], FMT["ds.enzler.n_an"], FMT["ds.iads.n_an"]],
        ["Sounds in the set (per person)", f"{FMT['ds.fgv.m']} ({FMT['ds.fgv.m_pp']})", f"{FMT['ds.enzler.m']} ({FMT['ds.enzler.m_pp']})",
         f"{FMT['ds.iads.m']} ({FMT['ds.iads.m_pp']})"],
        ["Rating used", "Mean of six negative-reaction ratings, 0–100", "Visual analog scale from 0 (very pleasant) to 100 (very unpleasant), given three times",
         "Composite of valence, similarity to own triggers, and avoidance, 1–9"],
        ["Rating that drives the test", "Negative-reaction score", "First rating", "Aversion score"],
        ["Reference standard", "The same score", "Mean of the second and third ratings", "The same score"],
        ["Trigger threshold τ / high-distress threshold τhi", "50 / 75", "75 / 90", "7 / 8.5"],
        ["Triggers per person, mean", FMT["main.fgv.K8.ntrig"], FMT["main.enzler.K8.ntrig"], FMT["main.iads.K8.ntrig"]],
        ["High-distress sounds per person in the full set", FMT["main.fgv.K8.full.hi"], FMT["main.enzler.K8.full.hi"], FMT["main.iads.K8.full.hi"]],
        ["Self-report trigger information", "Checklist of eight trigger categories", "Free-text trigger list and MisoQuest score", "None used"],
        ["License", "CC BY 4.0", "CC BY 4.0", "CC0"],
    ]
    TABLES["T1"] = {"header": head, "rows": rows}


# ------------------------------------------------------------------------------------------------ main
def extra_sensitivity():
    """Further sensitivity analyses: Enzler strict definition, person-level exposure, Trumbull overlap and the analyses after it."""
    src = "results/sensitivity/summary_strict.json"
    v = json.load(open(f"{SENS_DIR}/summary_strict.json"))
    assert v["n_eval_orig"] == 78 and v["n_boot"] == 400
    add("strict.n", str(v["n_eval_orig"]), v["n_eval_orig"], src)
    for K in [8, 12]:
        x = v[f"K{K}"]
        for nm in ["err_red", "hi_red"]:
            k = nm.replace("_red", ".red")
            add(f"strict.K{K}.{k}", fpct(x[nm]["est"]), x[nm], src)
            add(f"strict.K{K}.{k}_ci", ci(x[nm]["lo"], x[nm]["hi"], fpct), x[nm], src)
        for nm in ["ad_err", "fx_err", "ad_hi", "fx_hi"]:
            add(f"strict.K{K}.{nm}", fnum(x[nm]["est"]), x[nm], src)
        for nm in ["sens_ad", "sens_fx"]:
            add(f"strict.K{K}.{nm}", fpct(x[nm]["est"]), x[nm], src)
        assert x["hi_red"]["lo"] > 0 and x["err_red"]["lo"] < 0 < x["err_red"]["hi"], ("strict", K)
    src = "results/sensitivity/per_person_exposure.json"
    pp = json.load(open(f"{SENS_DIR}/per_person_exposure.json"))
    for ds in DS:
        for K in [8, 12]:
            x = pp[ds][f"K{K}"]
            for nm in ["any_ad", "any_fx", "two_plus_ad", "two_plus_fx", "more", "fewer", "equal"]:
                add(f"pp.{ds}.K{K}.{nm}", fpct(x[nm]["est"]), x[nm], src)
            add(f"pp.{ds}.K{K}.d_any", fpp(x["d_any"]["est"], 0), x["d_any"], src)
            add(f"pp.{ds}.K{K}.d_any_ci", ci(x["d_any"]["lo"], x["d_any"]["hi"], fpp, d=0), x["d_any"], src)
    src = "results/sensitivity/trumbull_overlap.json"
    t = json.load(open(f"{SENS_DIR}/trumbull_overlap.json"))["summary"]
    assert t["pair_zero_share"] == [0.0, 0.0] and t["used_pair_zero_share"] == [0.0, 0.0]
    rng2 = lambda a, f=fnum: f(a[0]) if f(a[0]) == f(a[1]) else f"{f(a[0])} to {f(a[1])}"
    add("tov.ntrain", rng2(t["n_train"], lambda x: fnum(x, 0)), t["n_train"], src)
    add("tov.raters", rng2(t["raters_per_sound_range"], lambda x: fnum(x, 0)), t["raters_per_sound_range"], src)
    add("tov.pair_median", rng2(t["used_pair_raters_median_range"], lambda x: fnum(x, 0)), t["used_pair_raters_median_range"], src)
    add("tov.pair_q05", rng2(t["used_pair_raters_q05_range"], lambda x: fnum(x, 0)), t["used_pair_raters_q05_range"], src)
    add("tov.pair_min", rng2(t["used_pair_raters_min_range"], lambda x: fnum(x, 0)), t["used_pair_raters_min_range"], src)
    add("tov.neg_eig", rng2(t["n_neg_eig"], lambda x: fnum(x, 0)), t["n_neg_eig"], src)
    add("tov.neg_mass", rng2(t["neg_eig_mass_over_trace"], fpct), t["neg_eig_mass_over_trace"], src)
    add("tov.frob", rng2(t["frob_change_rel"], fpct), t["frob_change_rel"], src)

    # unplayed sounds: sensitivity and accuracy (primary analysis; the two designs leave different sounds unplayed)
    src = "results/main/summary.json"
    VC = json.load(open(f"{ROOT}/results/main/summary.json"))
    for ds in DS:
        for K in [8, 12]:
            x, p = VC[ds][f"K{K}"], f"main.{ds}.K{K}"
            for nm in ["ad", "fx"]:
                add(f"{p}.sensunpl.{nm}", fpct(x[f"{nm}_sens_unpl"]["orig"]), x[f"{nm}_sens_unpl"], src)
                add(f"{p}.accunpl.{nm}", fpct(x[f"{nm}_acc_unpl"]["orig"]), x[f"{nm}_acc_unpl"], src)
            for k2, lab in [("d_sens_unpl", "sensunpl"), ("d_acc_unpl", "accunpl")]:
                add(f"{p}.{lab}.d", fpp(x[k2]["orig"]), x[k2], src)
                add(f"{p}.{lab}.d_ci", ci(x[k2]["q025"], x[k2]["q975"], fpp), x[k2], src)
            assert x["d_sens_unpl"]["q025"] > 0, ("unplayed sensitivity interval", ds, K)

    # interval method: percentile (main) versus basic bootstrap intervals from the same 400 replicates
    src = "results/sensitivity/basic_intervals.json"
    bi = json.load(open(f"{SENS_DIR}/basic_intervals.json"))
    nchg = len(bi["conclusion_changes"])
    add("bas.n_checked", str(bi["n_checked"]), bi["n_checked"], src)
    add("bas.n_changes", str(nchg), nchg, src)
    add("bas.n_same", str(bi["n_checked"] - nchg), bi["n_checked"] - nchg, src)
    prim = [f"{ds}.K{K}.{k2}" for ds in DS for K in [8, 12] for k2 in ["ratio_err", "ratio_hi"]]
    assert all(k in bi["intervals"] for k in prim)
    n12chg = sum(k in bi["conclusion_changes"] for k in prim)
    add("bas.n12", str(len(prim)), len(prim), src)
    add("bas.n12_same", str(len(prim) - n12chg), len(prim) - n12chg, src)
    assert len(prim) == 12 and len(prim) - n12chg == 10   # Results: 10 of the 12 prespecified relative contrasts
    for ds in DS:
        for K in [8, 12]:
            for k2, lab in [("ratio_err", "err"), ("ratio_hi", "hi"), ("ratio_err_unpl", "errunpl")]:
                r = bi["intervals"][f"{ds}.K{K}.{k2}"]
                assert FMT[f"main.{ds}.K{K}.{lab}.red_ci"] == ci(1 - r["pct"][1], 1 - r["pct"][0], fpct), (ds, K, lab)
                add(f"bas.{ds}.K{K}.{lab}.red_ci", ci(1 - r["basic"][1], 1 - r["basic"][0], fpct), [1 - r["basic"][1], 1 - r["basic"][0]], src)
    for key in ["fgv.K12.d_err", "fgv.K8.d_any_fn_unpl"]:
        r = bi["intervals"][key]
        f = fnum if "d_err" in key else fpp
        add(f"bas.{key}.pct_ci", ci(r["pct"][0], r["pct"][1], f), r["pct"], src)
        add(f"bas.{key}.basic_ci", ci(r["basic"][0], r["basic"][1], f), r["basic"], src)
    # the text names these changes; fail if the set changes
    assert set(bi["conclusion_changes"]) == {
        "fgv.K8.d_any_fn_unpl", "fgv.K12.d_err", "fgv.K12.d_err_unpl", "fgv.K12.d_acc_unpl", "enzler.K8.ratio_err",
        "enzler.K8.d_err", "iads.K8.ratio_err", "iads.K8.ratio_err_unpl", "iads.K8.d_err", "iads.K8.d_err_unpl",
        "iads.K8.d_acc_unpl"}, bi["conclusion_changes"]
    assert not bi["intervals"]["fgv.K12.ratio_err"]["pct"][0] <= 1 <= bi["intervals"]["fgv.K12.ratio_err"]["pct"][1]
    assert not bi["intervals"]["fgv.K12.ratio_err"]["basic"][0] <= 1 <= bi["intervals"]["fgv.K12.ratio_err"]["basic"][1]

    # every comparison of the expanded check, for the extended methods and results (r3: the supplement points to it)
    qlab = [("ratio_err", "Misclassifications, relative reduction"),
            ("ratio_hi", "High-distress plays, relative reduction"),
            ("ratio_err_unpl", "Misclassifications on unplayed sounds, relative reduction"),
            ("d_err", "Misclassifications per person, difference"),
            ("d_hi", "High-distress plays per person, difference"),
            ("d_err_unpl", "Misclassifications on unplayed sounds per person, difference"),
            ("d_fn_all", "Missed triggers per person, difference"),
            ("d_sens_all", "Sensitivity, difference in points"),
            ("d_sens_unpl", "Sensitivity on unplayed sounds, difference in points"),
            ("d_acc_unpl", "Accuracy on unplayed sounds, difference in points"),
            ("d_any_fn_unpl", "People with \u2265 1 missed trigger among unplayed sounds, difference in points")]
    assert sorted(k for k, _ in qlab) == sorted({k.split(".")[-1] for k in bi["intervals"]}), "quantities of the expanded check"
    yn = {True: "Yes", False: "No"}
    head = ["Sounds played", "Quantity", "Estimate", "Percentile 95% CI", "Basic 95% CI", "Excludes zero, percentile / basic"]
    nrows, nflip = 0, 0
    for ds in DS:   # one table per data set, so that each fits on one page (house rule S33)
        rows = []
        for K in [8, 12]:
            for j, (k2, lab) in enumerate(qlab):
                r = bi["intervals"][f"{ds}.K{K}.{k2}"]
                if k2.startswith("ratio"):
                    f = fpct
                    est, pct, bas = 1 - r["est"], (1 - r["pct"][1], 1 - r["pct"][0]), (1 - r["basic"][1], 1 - r["basic"][0])
                else:
                    f = fpp if k2 in ("d_sens_all", "d_sens_unpl", "d_acc_unpl", "d_any_fn_unpl") else fnum
                    est, pct, bas = r["est"], tuple(r["pct"]), tuple(r["basic"])
                rows.append([str(K) if j == 0 else "", lab, f(est), ci(*pct, f), ci(*bas, f),
                             f"{yn[r['excl_pct']]} / {yn[r['excl_basic']]}"])
                nrows += 1
                nflip += r["excl_pct"] != r["excl_basic"]
        TABLES[f"S_BASIC_ALL_{ds.upper()}"] = {"header": head, "rows": rows, "widths": [0.6, 2.25, 0.65, 1.0, 1.0, 0.75],
                                               "align": ["l", "l", "c", "c", "c", "c"]}
    assert nflip == nchg == 11 and nrows == bi["n_checked"] == 66, (nflip, nrows)

    # Enzler: order drift across the three presentations, and the primary comparison with the drift removed
    src = "results/sensitivity/enzler_drift.json"
    dr = json.load(open(f"{SENS_DIR}/enzler_drift.json"))["evaluated"]
    for t_ in ["r1", "r2", "r3"]:
        add(f"drift.mean.{t_}", fnum(dr["mean"][t_], 1), dr["mean"][t_], src)
    x = dr["mean"]["d1_ref"]
    add("drift.d1ref", fnum(x["est"], 1), x, src)
    add("drift.d1ref_ci", ci(x["lo"], x["hi"], fnum, d=1), x, src)
    assert x["hi"] < 0, "first rating lower than the reference"
    add("drift.d1ref_abs", fnum(-x["est"], 1), -x["est"], src)
    add("drift.d1ref_abs_ci", ci(-x["hi"], -x["lo"], fnum, d=1), [-x["hi"], -x["lo"]], src)
    x = dr["trig_first_minus_ref"]
    add("drift.trig_d", fpp(x["est"]), x, src)
    add("drift.trig_d_ci", ci(x["lo"], x["hi"], fpp), x, src)
    src = "results/enzler_drift_correction/summary_drift.json"
    vd = json.load(open(f"{ROOT}/results/enzler_drift_correction/summary_drift.json"))
    assert vd["n_eval"] == 174 and vd["n_boot"] == 400
    for K in [8, 12]:
        x = vd[f"K{K}"]
        add_red(f"drift.K{K}.err.red", x["ratio_err"], src)
        add_red(f"drift.K{K}.hi.red", x["ratio_hi"], src)
        add_red(f"drift.K{K}.errunpl.red", x["ratio_err_unpl"], src)

    # models and fixed forms fitted to misophonia training participants only
    src = "results/cases_only/summary_cases_only.json"
    co = json.load(open(f"{ROOT}/results/cases_only/summary_cases_only.json"))
    for ds in DS:
        assert co[ds]["n_boot"] == 400, ds
        for K in [8, 12]:
            x = co[ds][f"K{K}"]
            for nm in ["err_red", "hi_red", "unpl_red"]:
                k = nm.replace("_red", ".red")
                add(f"cases.{ds}.K{K}.{k}", fpct(x[nm]["est"]), x[nm], src)
                add(f"cases.{ds}.K{K}.{k}_ci", ci(x[nm]["lo"], x[nm]["hi"], fpct), x[nm], src)
                # one decimal: in the Trumbull data the estimate and an interval limit round to the same whole percent
                add(f"cases.{ds}.K{K}.{k}1", fpct(x[nm]["est"], 1), x[nm], src)
                add(f"cases.{ds}.K{K}.{k}1_ci", ci(x[nm]["lo"], x[nm]["hi"], fpct, d=1), x[nm], src)
            for nm in ["sens_ad", "sens_fx"]:
                add(f"cases.{ds}.K{K}.{nm}", fpct(x[nm]["est"]), x[nm], src)
            # resampling shift of the case-only fits (bootstrap medians against the original sample)
            for nm in ["ad_err", "fx_err"]:
                add(f"cases.{ds}.K{K}.{nm}.est", fnum(x[nm]["est"]), x[nm], src)
                add(f"cases.{ds}.K{K}.{nm}.med", fnum(x[nm]["med"]), x[nm], src)
            add(f"cases.{ds}.K{K}.err.share_ge", fpct(x["err_red"]["share_ge"], 1), x["err_red"], src)
    # Trumbull, 12 sounds: the original estimate lies above the percentile interval, because resampled case-only
    # training sets are smaller still and the adaptive test loses more than the fixed form (stated in the supplement)
    xi = co["iads"]["K12"]
    assert xi["err_red"]["est"] > xi["err_red"]["hi"]
    assert xi["ad_err"]["med"] - xi["ad_err"]["est"] > xi["fx_err"]["med"] - xi["fx_err"]["est"] > 0

    # Trumbull sensitivity analyses: shrinkage 0.1 and 0.5, similarity-only
    # score; original sample with the article's designs, paired person-level bootstrap (2,000 replicates, models fixed)
    src = "results/trumbull_sensitivity/summary_iads_sens.json"
    ps = json.load(open(f"{ROOT}/results/trumbull_sensitivity/summary_iads_sens.json"))
    assert ps["n_boot"] == 2000 and ps["main"]["n_eval"] == 132 and "reproduces" in ps["self_check"]
    for nm, key in [("shr0.1", "shr01"), ("shr0.5", "shr05"), ("sim", "sim")]:
        for K in [8, 12]:
            for o in ["err", "hi"]:
                x = ps[nm][f"K{K}"][o]
                add(f"trumbull_sens.{key}.K{K}.{o}.red", fpct(x["red"]), x, src)
                add(f"trumbull_sens.{key}.K{K}.{o}.red_ci", ci(x["lo"], x["hi"], fpct), x, src)
                assert x["lo"] > 0, (nm, K, o)   # Results: all person-level intervals exclude zero

    # equal-exposure comparison in the retraining bootstrap (every fixed design rebuilt, hull recomputed per replicate)
    fp_hb = f"{ROOT}/results/equal_exposure/summary_hull_boot.json"
    HB_READY[0] = os.path.exists(fp_hb)
    if HB_READY[0]:
        src = "results/equal_exposure/summary_hull_boot.json"
        hb = json.load(open(fp_hb))
        for ds in DS:
            assert hb[ds]["n_boot"] == 400, ds
            # original sample equals the person-level analysis (same designs, same hull)
            assert abs(hb[ds]["hull_min_err"] - RAW[f"t2.{ds}.same_exp.K8.l1.hull_min_err"]) < 1e-9, ds
            for lam in ["0.0", "0.25", "0.5", "1.0", "2.0", "4.0", "8.0"]:
                L = f"{float(lam):g}"
                x = hb[ds][lam]
                key = f"equal_exposure.{ds}.l{L}"
                de = x["d_err"]
                if de["est"] is None or not np.isfinite(de["est"]):
                    assert FMT[f"t2.{ds}.same_exp.K8.l{L}.d_err"] == "NA", (ds, lam)
                    add(key + ".d_err", "NA", None, src)
                    continue
                assert abs(de["est"] - RAW[f"t2.{ds}.same_exp.K8.l{L}.d_err"]) < 1e-9, (ds, lam)
                add(key + ".d_err", fnum(de["est"]), de, src)
                if de["n_finite"] / 400 > .9:
                    add(key + ".d_err_ci", ci(de["lo"], de["hi"], fnum), de, src)
                er = x["err_red"]
                add(key + ".err_red", fpct(er["est"]), er, src)
                if er["n_finite"] / 400 > .9:
                    add(key + ".err_red_ci", ci(er["lo"], er["hi"], fpct), er, src)
                add(key + ".share_beyond", fpct(x["share_beyond"]), x["share_beyond"], src)
            # interval pattern for the Results text: which penalty values give retraining intervals that exclude zero
            excl, incl, noci, na = [], [], [], []
            for lam in ["0.0", "0.25", "0.5", "1.0", "2.0", "4.0", "8.0"]:
                L = f"{float(lam):g}"
                de = hb[ds][lam]["d_err"]
                if de["est"] is None or not np.isfinite(de["est"]):
                    na.append(L)
                    continue
                assert de["est"] < 0, (ds, lam)        # Results: every defined point estimate favors the adaptive test
                if de["n_finite"] / 400 <= .9:
                    noci.append(L)
                    continue
                assert de["lo"] < 0, (ds, lam)
                (excl if de["hi"] < 0 else incl).append(L)
            assert not noci, (ds, noci)                # Results text assumes an interval at every defined penalty value
            assert "1" in excl, ds                     # Abstract, Results, Discussion: main penalty excludes zero
            HB_PATTERN[ds] = {"excl": excl, "incl": incl, "na": na}
            # replicates with a defined comparison (note of the equal-exposure table): all 400 except at the largest penalty
            for lam in ["0.0", "0.25", "0.5", "1.0", "2.0", "4.0"]:
                assert hb[ds][lam]["d_err"]["n_finite"] == 400, (ds, lam)
            n8 = hb[ds]["8.0"]["d_err"]["n_finite"]
            add(f"equal_exposure.{ds}.l8.n_finite", str(n8), n8, src)
            add(f"equal_exposure.{ds}.excl_lams", join_and(excl), excl, src)
            add(f"equal_exposure.{ds}.incl_lams", join_and(incl), incl, src)
        assert not HB_PATTERN["fgv"]["incl"]          # Results: in the Andermane data all intervals excluded zero
        assert HB_PATTERN["enzler"]["incl"] and HB_PATTERN["iads"]["incl"]   # Results lists included values for both
        assert not HB_PATTERN["fgv"]["na"] and not HB_PATTERN["enzler"]["na"] and HB_PATTERN["iads"]["na"] == ["8"]
        assert RAW["equal_exposure.fgv.l8.n_finite"] == 400 and RAW["equal_exposure.enzler.l8.n_finite"] < 400   # the note of the equal-exposure table names the Enzler count
        # supplement: in the original sample, only Enzler with lambda = 0 lies beyond the most accurate fixed design (flat hull)
        flat = []
        for ds in DS:
            rec = [json.loads(ln) for ln in open(os.path.join(os.path.dirname(fp_hb), f"hull_{ds}_-1_0.jsonl"))][0]
            n = rec["n_eval"]
            pts = {k: (v["exp_hi"] / n, v["n_err"] / n) for k, v in rec["sums"].items()}
            fx = [v for k, v in pts.items() if not k.startswith("adapt_")]
            e_min = min(e for _, e in fx)
            h_at_min = min(h for h, e in fx if e == e_min)
            assert abs(e_min - hb[ds]["hull_min_err"]) < 1e-9, ds
            for lam in ["0.0", "0.25", "0.5", "1.0", "2.0", "4.0", "8.0"]:
                if pts[f"adapt_{lam}"][0] > h_at_min:
                    flat.append((ds, lam))
        assert flat == [("enzler", "0.0")], flat
        # decomposition without the penalty (Exposure Penalty section): adaptive test with lambda = 0 versus the accuracy-optimized
        # fixed form, from the same 400 retraining replicates
        hdir = os.path.dirname(fp_hb)
        srcl = "results/equal_exposure/hull_*.jsonl"
        for ds in DS:
            H = {}
            for fn in sorted(os.listdir(hdir)):
                if fn.startswith(f"hull_{ds}_") and fn.endswith(".jsonl"):
                    for ln in open(os.path.join(hdir, fn)):
                        r_ = json.loads(ln)
                        H[r_["b"]] = r_
            assert sorted(H) == list(range(-1, 400)), ds
            mh = lambda r_, k_, w_: r_["sums"][k_][w_] / r_["n_eval"]
            recs = C1.load_recs(f"{ROOT}/results/main", ds)
            for b in range(400):   # the hull replicates are those of the primary bootstrap
                q = C1.derive(recs[b], 8)
                assert abs(mh(H[b], "adapt_1.0", "exp_hi") - q["ad_hi"]) < 1e-9, (ds, b)
                assert abs(mh(H[b], "fixed_0.0", "n_err") - q["fx_err"]) < 1e-9, (ds, b)
            for lab, w_ in [("err", "n_err"), ("hi", "exp_hi")]:
                assert abs(mh(H[-1], "adapt_0.0", w_) - RAW[f"t2.{ds}.adapt.l0.K8.{lab}"]) < 1e-9, (ds, lab)
                assert abs(mh(H[-1], "fixed_0.0", w_) - RAW[f"t2.{ds}.fixed.l0.K8.{lab}"]) < 1e-9, (ds, lab)
                e0 = 1 - mh(H[-1], "adapt_0.0", w_) / mh(H[-1], "fixed_0.0", w_)
                lo, hi = qq([1 - mh(H[b], "adapt_0.0", w_) / mh(H[b], "fixed_0.0", w_) for b in range(400)])
                add(f"l0.{ds}.K8.{lab}.red", fpct(e0), e0, srcl)
                add(f"l0.{ds}.K8.{lab}.red_ci", ci(lo, hi, fpct), [lo, hi], srcl)
            a0, a1, f0 = (mh(H[-1], k_, "exp_hi") for k_ in ["adapt_0.0", "adapt_1.0", "fixed_0.0"])
            sh = (a0 - a1) / (f0 - a1)
            assert .45 <= sh <= .8, (ds, sh)
            add(f"pen.{ds}.share", fpct(sh), sh, srcl)
        # interval pattern named in the Results text
        incl0 = {(ds, lab) for ds in DS for lab in ["err", "hi"]
                 if RAW[f"l0.{ds}.K8.{lab}.red_ci"][0] < 0 < RAW[f"l0.{ds}.K8.{lab}.red_ci"][1]}
        assert incl0 == {("enzler", "err"), ("enzler", "hi"), ("iads", "err")}, incl0
    else:
        print("WARNING: results/equal_exposure/summary_hull_boot.json not found; equal-exposure intervals stay person-level")


HB_READY = [False]
HB_PATTERN = {}


def join_and(xs):
    """'1', '1 and 2', '0.5, 1, and 2'."""
    xs = list(xs)
    if len(xs) <= 2:
        return " and ".join(xs)
    return ", ".join(xs[:-1]) + ", and " + xs[-1]


def main():
    t0 = time.time()
    info = datasets()
    main_analysis()
    curves = strategies()
    miss_tolerance()
    robustness()
    extra_sensitivity()
    # directions stated in the decomposition paragraph (Exposure Penalty section), Table 2 values
    v = lambda k: RAW[k] if not isinstance(RAW[k], dict) else RAW[k].get("orig", RAW[k].get("est"))
    for ds in DS:
        assert v(f"t2.{ds}.adapt.l0.K8.err") < v(f"t2.{ds}.fixed.l0.K8.err"), ds
        assert v(f"t2.{ds}.adapt.l0.K8.hi") < v(f"t2.{ds}.fixed.l0.K8.hi"), ds
        assert v(f"t2.{ds}.fixed.l1.K8.err") > v(f"t2.{ds}.adapt.l1.K8.err"), ds
    for ds in ["fgv", "enzler"]:
        assert v(f"t2.{ds}.fixed.l1.K8.hi") < v(f"t2.{ds}.adapt.l1.K8.hi"), ds
    assert v("t2.iads.fixed.l1.K8.hi") >= v("t2.iads.adapt.l1.K8.hi")
    # same-penalty decomposition (Exposure Penalty section): the penalty lowers exposure in both designs, costs the fixed
    # form accuracy, and leaves the adaptive test's misclassifications almost unchanged (within 5%)
    for ds in DS:
        assert v(f"t2.{ds}.fixed.l1.K8.hi") < v(f"t2.{ds}.fixed.l0.K8.hi"), ds
        assert v(f"t2.{ds}.fixed.l1.K8.err") > v(f"t2.{ds}.fixed.l0.K8.err"), ds
        assert v(f"t2.{ds}.adapt.l1.K8.hi") < v(f"t2.{ds}.adapt.l0.K8.hi"), ds
        assert abs(v(f"t2.{ds}.adapt.l1.K8.err") / v(f"t2.{ds}.adapt.l0.K8.err") - 1) < .05, ds
    # more false alarms with the adaptive test in all three data sets (Comparison section)
    for ds in DS:
        assert v(f"main.{ds}.K8.fp.ad") > v(f"main.{ds}.K8.fp.fx"), ds
    # matched false alarms: Enzler and Trumbull point estimates favor the adaptive test, all four intervals include zero
    for ds in ["enzler", "iads"]:
        for w in [1, 4]:
            x = RAW[f"miss_cost.{ds}.K8.w{w}.d_sens_same_fp"]
            assert x["orig"] > 0 and x["q025"] < 0 < x["q975"], (ds, w)
    # population-mean baseline: most sounds are not triggers for most people (Full Set section)
    for ds in DS:
        assert v(f"main.{ds}.K8.ntrig") / RAW[f"ds.{ds}.m_pp"] < .5, ds
    # person-level statements (Comparison section)
    for ds in DS:
        assert RAW[f"pp.{ds}.K8.fewer"]["est"] > RAW[f"pp.{ds}.K8.more"]["est"], ds
        assert RAW[f"pp.{ds}.K8.two_plus_ad"]["est"] < RAW[f"pp.{ds}.K8.two_plus_fx"]["est"], ds
    assert RAW["pp.fgv.K8.d_any"]["lo"] > 0
    for ds in ["enzler", "iads"]:
        assert RAW[f"pp.{ds}.K8.d_any"]["est"] < 0, ds
    # unplayed-sound statement: equals the all-sound reduction except in the Enzler data, whose interval excludes zero
    for ds in ["fgv", "iads"]:
        assert abs(RAW[f"main.{ds}.K8.errunpl.red"] - RAW[f"main.{ds}.K8.err.red"]) < 1e-12, ds
    assert RAW["main.enzler.K8.errunpl.red_ci"][0] > 0
    # in the Enzler data the adaptive test made more misclassifications on played sounds than the fixed form
    for K in [8, 12]:
        assert RAW[f"main.enzler.K{K}.errpl.ad"] > RAW[f"main.enzler.K{K}.errpl.fx"], K
    # unplayed-sound sensitivity: the difference is larger than over all sounds (Comparison section)
    for ds in DS:
        assert RAW[f"main.{ds}.K8.sensunpl.d"]["orig"] > RAW[f"main.{ds}.K8.sens.d"]["orig"], ds
    # lambda = 1 slightly more accurate than lambda = 0 in the Enzler data (Exposure Penalty section)
    assert v("t2.enzler.adapt.l1.K8.err") < v("t2.enzler.adapt.l0.K8.err")
    # checklist added to the adaptive test lowered high-distress plays in the Enzler data (Self-Report section)
    assert v("t2.enzler.check_adapt.K8.hi") < v("t2.enzler.adapt.l1.K8.hi")
    # Discussion: with the same penalty, the fixed form played about as many high-distress sounds as the adaptive test in the
    # Andermane and Trumbull data and fewer in the Enzler data, and made more misclassifications in all three
    for ds in ["fgv", "iads"]:
        assert abs(v(f"t2.{ds}.fixed.l1.K8.hi") - v(f"t2.{ds}.adapt.l1.K8.hi")) < 0.1, ds
    assert v("t2.enzler.adapt.l1.K8.hi") - v("t2.enzler.fixed.l1.K8.hi") > 0.3
    for ds in DS:
        assert v(f"t2.{ds}.fixed.l1.K8.err") > v(f"t2.{ds}.adapt.l1.K8.err"), ds
    # cases-only training (Robustness section): exposure gain holds everywhere; accuracy gain clear only in the Andermane data
    for ds in DS:
        assert RAW[f"cases.{ds}.K8.hi.red_ci"]["lo"] > 0, ds
    assert RAW["cases.fgv.K8.err.red_ci"]["lo"] > 0
    for ds in ["enzler", "iads"]:
        assert RAW[f"cases.{ds}.K8.err.red_ci"]["lo"] < 0 < RAW[f"cases.{ds}.K8.err.red_ci"]["hi"], ds
    # random orders added to the hull of fixed designs do not change any comparison (Method, equal exposure)
    assert len(RAND_HULL) == 6
    for (ds, K), chg in sorted(RAND_HULL.items()):
        for l, a_, b_ in chg:
            assert (np.isnan(a_) and np.isnan(b_)) or abs(a_ - b_) < 1e-12, (ds, K, l, a_, b_)
    # checklist added to the adaptive test: Enzler interval for high-distress plays excludes zero ("lowered")
    assert RAW["t2.enzler.check_adapt.K8.d_hi_ci"][1] < 0
    supplementary()
    table1(info)
    supp_tables(curves)
    supp_tables_s6_s9()
    # selection time: 95th percentile below 1 ms in the three data sets (Abstract)
    for ds in DS:
        assert RAW[f"runtime.{ds}.sel_ms_p95"] < 1, ds
    # recalibration raised sensitivity and false alarms at the lower thresholds (w = 3, 4, 9)
    for ds in DS:
        for w in [3, 4, 9]:
            p_ = f"recal.{ds}.K8.w{w}"
            sv = lambda k: RAW[k]["orig"] if isinstance(RAW[k], dict) else RAW[k]
            assert sv(p_ + ".rec.ad.sens") > sv(p_ + ".raw.ad.sens") and sv(p_ + ".rec.ad.fp") > sv(p_ + ".raw.ad.fp"), (ds, w)
    # guard: Results, "With lambda = 0 and lambda = 1, no evaluated fixed design ... reached the accuracy of the adaptive test"
    for ds in DS:
        for lam in ["0", "1"]:
            assert RAW[f"t2.{ds}.same_exp.K8.l{lam}.beyond_hull"] is True, (ds, lam)
    # guard: pattern of the person-level (fixed-model) equal-exposure intervals; the text and the equal-exposure table use the
    # retraining intervals of the equal-exposure comparison (equal_exposure.* keys) once results/equal_exposure/summary_hull_boot.json exists
    for ds in DS:
        for lam in ["0", "0.25", "0.5", "1", "2", "4", "8"]:
            k = f"t2.{ds}.same_exp.K8.l{lam}"
            if ds == "iads" and lam == "8":
                assert FMT[k + ".d_err"] == "NA", "equal exposure: Trumbull, budget 8 should lie below every fixed design"
                continue
            lo, hi = RAW[k + ".d_err_ci"]
            assert RAW[k + ".d_err"] < 0, f"equal exposure: point estimate no longer favors the adaptive test ({ds}, {lam})"
            assert (lo < 0 < hi) == (ds == "enzler" and lam in ("0", "0.25", "0.5", "8")), f"equal exposure: interval pattern changed ({ds}, {lam})"
    # Results, Validity section: which partial-correlation intervals include zero (labels in the text)
    for k_, inc in [("validity.trig_sms_ci", False), ("validity.trig_hq_ci", True), ("validity.loud_hq_ci", True), ("validity.loud_sms_ci", False)]:
        assert (RAW[k_][0] < 0 < RAW[k_][1]) == inc, k_
    # Results, Comparison With the Full Set: the range of reductions runs from the Andermane to the Trumbull data
    assert v("main.fgv.K8.hi.red_vs_full") <= v("main.enzler.K8.hi.red_vs_full") <= v("main.iads.K8.hi.red_vs_full")
    # supplement: the Enzler eight-sound reduction in misclassifications has the largest bias of the 12 primary comparisons
    bb = {(ds, K, lab): abs(RAW[f"main.{ds}.K{K}.{lab}.bias"]) for ds in DS for K in [8, 12] for lab in ["err", "hi"]}
    assert max(bb, key=bb.get) == ("enzler", 8, "err") and RAW["main.enzler.K8.err.bias"] < 0, bb
    # Results, Comparison With Self-Report: adding the checklist to the adaptive test ("Both intervals included zero")
    for ds in ["fgv", "enzler"]:
        lo, hi = RAW[f"t2.{ds}.check_adapt.K8.d_err_ci"]
        assert lo < 0 < hi, ds
    os.makedirs(OUT, exist_ok=True)
    out = {"built": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "fmt": FMT, "raw": RAW, "src": SRC, "tables": TABLES,
           "pending": PENDING}
    json.dump(out, open(f"{OUT}/NUMBERS.json", "w"), indent=1, default=float)
    json.dump(curves, open(f"{OUT}/curves.json", "w"), indent=1, default=float)
    with open(f"{OUT}/NUMBERS.md", "w") as fh:
        fh.write(f"# Numbers reported in the article ({out['built']})\n\nPending: {PENDING}\n\n| key | value | source |\n|---|---|---|\n")
        for k in sorted(FMT):
            fh.write(f"| {k} | {FMT[k]} | {SRC.get(k, '')} |\n")
    print(f"{len(FMT)} numbers; pending {PENDING}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
