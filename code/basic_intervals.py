"""Interval method for the primary comparison.

The article reports percentile intervals from 400 retraining bootstrap replicates (main_bootstrap.py). Each replicate
trains on a resample with about 63% distinct participants. Replicate estimates can therefore be shifted relative to
the original-sample estimate. The basic (reverse-percentile) interval [2 est - q97.5, 2 est - q2.5] corrects a constant
shift. The script computes both intervals and lists every quantity whose interval-based conclusion (excludes 0 for
differences, excludes 1 for ratios) differs between the two methods.

Usage: python code/basic_intervals.py results/sensitivity
"""
import os
import json, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = json.load(open(f"{ROOT}/results/main/summary.json"))
KEYS = ["ratio_err", "ratio_hi", "ratio_err_unpl", "d_err", "d_hi", "d_err_unpl", "d_sens_all", "d_sens_unpl",
        "d_acc_unpl", "d_any_fn_unpl", "d_fn_all"]


def main(out_dir):
    res, flips = {}, []
    for ds in ["fgv", "enzler", "iads"]:
        for K in ["K8", "K12"]:
            for k in KEYS:
                x = V[ds][K][k]
                est, lo, hi = x["orig"], x["q025"], x["q975"]
                blo, bhi = 2 * est - hi, 2 * est - lo
                null = 1.0 if k.startswith("ratio") else 0.0
                ex_p = not (lo <= null <= hi)
                ex_b = not (blo <= null <= bhi)
                res[f"{ds}.{K}.{k}"] = {"est": est, "pct": [lo, hi], "basic": [blo, bhi], "excl_pct": ex_p, "excl_basic": ex_b}
                if ex_p != ex_b:
                    flips.append(f"{ds}.{K}.{k}")
    out = {"intervals": res, "conclusion_changes": flips, "n_checked": len(res)}
    json.dump(out, open(f"{out_dir}/basic_intervals.json", "w"), indent=1)
    print("checked", len(res), "conclusion changes:", flips)
    for key in ["ratio_err", "ratio_hi", "ratio_err_unpl"]:
        for ds in ["fgv", "enzler", "iads"]:
            r = res[f"{ds}.K8.{key}"]
            print(f"{ds} K8 {key}: est {1 - r['est']:.3f} pct [{1 - r['pct'][1]:.3f}, {1 - r['pct'][0]:.3f}] basic [{1 - r['basic'][1]:.3f}, {1 - r['basic'][0]:.3f}]  (as reductions)")


if __name__ == "__main__":
    main(sys.argv[1])
