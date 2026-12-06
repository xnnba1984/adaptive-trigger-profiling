"""Order drift across the three Enzler ratings.

The primary analysis treats the first rating as the observation and the mean of ratings 2 and 3 as the reference
standard. This script checks for systematic drift across the three presentations: the per-person mean rating and the
shares of ratings at or above the trigger threshold (75) and the high-distress threshold (90). Paired differences get
person-level bootstrap intervals (2,000 resamples), in the evaluated group (self-report yes) and in all participants.

Usage: python code/enzler_drift.py results/sensitivity
"""
import os
for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import json, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enzler as A2

TAU, TAU_HI, NB, SEED = 75.0, 90.0, 2000, 20261205


def per_person(R3):
    # R3: n x m x 3 ratings; per-person summaries for each presentation
    mean = R3.mean(axis=1)                  # n x 3
    trig = (R3 >= TAU).mean(axis=1)         # n x 3
    hi = (R3 >= TAU_HI).mean(axis=1)        # n x 3
    return {"mean": mean, "trig": trig, "hi": hi}


def summarize(R3, rng):
    pp = per_person(R3)
    n = R3.shape[0]
    out = {"n": int(n)}
    idx = rng.integers(0, n, size=(NB, n))
    for k, X in pp.items():
        o = {f"r{t + 1}": float(X[:, t].mean()) for t in range(3)}
        for a, b in [(1, 0), (2, 0), (2, 1)]:
            d = X[:, a] - X[:, b]
            bs = d[idx].mean(axis=1)
            o[f"d{a + 1}{b + 1}"] = {"est": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
        # first rating vs reference (mean of 2 and 3)
        d = X[:, 0] - X[:, 1:].mean(axis=1) if k == "mean" else None
        if d is not None:
            bs = d[idx].mean(axis=1)
            o["d1_ref"] = {"est": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
        out[k] = o
    # reference-standard triggers vs first-rating triggers (share of sounds)
    ref = R3[:, :, 1:].mean(axis=2)
    d = (R3[:, :, 0] >= TAU).mean(axis=1) - (ref >= TAU).mean(axis=1)
    bs = d[idx].mean(axis=1)
    out["trig_first_minus_ref"] = {"est": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
    return out


def main(out_dir):
    R3, grp, text, mq, sounds, cat = A2.load()
    rng = np.random.default_rng(SEED)
    res = {"evaluated": summarize(R3[grp == "yes"], rng), "all": summarize(R3, rng)}
    json.dump(res, open(f"{out_dir}/enzler_drift.json", "w"), indent=1)
    for g, r in res.items():
        m = r["mean"]
        print(g, "n", r["n"], "mean r1 %.2f r2 %.2f r3 %.2f" % (m["r1"], m["r2"], m["r3"]),
              "| r1-ref %.2f [%.2f, %.2f]" % (m["d1_ref"]["est"], m["d1_ref"]["lo"], m["d1_ref"]["hi"]),
              "| r2-r1 %.2f [%.2f, %.2f]" % (m["d21"]["est"], m["d21"]["lo"], m["d21"]["hi"]),
              "| r3-r2 %.2f [%.2f, %.2f]" % (m["d32"]["est"], m["d32"]["lo"], m["d32"]["hi"]))
        t = r["trig"]
        print("   share>=75: r1 %.3f r2 %.3f r3 %.3f" % (t["r1"], t["r2"], t["r3"]),
              "| first-ref %.3f [%.3f, %.3f]" % (r["trig_first_minus_ref"]["est"], r["trig_first_minus_ref"]["lo"], r["trig_first_minus_ref"]["hi"]))
        h = r["hi"]
        print("   share>=90: r1 %.3f r2 %.3f r3 %.3f" % (h["r1"], h["r2"], h["r3"]))


if __name__ == "__main__":
    main(sys.argv[1])
