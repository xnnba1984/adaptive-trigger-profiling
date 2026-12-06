"""Person-level exposure in the primary comparison.

From the per-person results of the primary analysis on the original sample (results/main), at K = 8 and 12: the share
of people with at least one high-distress play under each design, and the shares with more, fewer or equal
high-distress plays under the adaptive test than under the accuracy-optimized fixed short form. Intervals come from a
person-level bootstrap with 2,000 replicates and fixed models.

Usage: python code/per_person_exposure.py results/sensitivity/per_person_exposure.json
"""
import os
import json, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261205
res = {}
for ds in ["fgv", "enzler", "iads"]:
    pp = pd.read_csv(f"{ROOT}/results/main/per_person_orig_{ds}.csv")
    res[ds] = {}
    for K in [8, 12]:
        a = pp[(pp.design == "ad") & (pp.K == K)].set_index("person").sort_index()
        x = pp[(pp.design == "fx") & (pp.K == K)].set_index("person").sort_index()
        assert (a.index == x.index).all()
        ea, ex = a.exp_hi.to_numpy(), x.exp_hi.to_numpy()
        n = len(ea)

        def stats(idx):
            A, X = ea[idx], ex[idx]
            return {"any_ad": float((A > 0).mean()), "any_fx": float((X > 0).mean()),
                    "d_any": float((A > 0).mean() - (X > 0).mean()),
                    "more": float((A > X).mean()), "fewer": float((A < X).mean()), "equal": float((A == X).mean()),
                    "two_plus_ad": float((A >= 2).mean()), "two_plus_fx": float((X >= 2).mean())}
        est = stats(np.arange(n))
        rng = np.random.default_rng(SEED + K + {"fgv": 0, "enzler": 100, "iads": 200}[ds])
        bs = [stats(rng.integers(0, n, n)) for _ in range(2000)]
        out = {"n": n}
        for k, v in est.items():
            arr = np.array([b[k] for b in bs])
            out[k] = {"est": v, "lo": float(np.percentile(arr, 2.5)), "hi": float(np.percentile(arr, 97.5))}
        res[ds][f"K{K}"] = out
json.dump(res, open(sys.argv[1], "w"), indent=1)
for ds in res:
    for K in ["K8", "K12"]:
        o = res[ds][K]
        p = lambda k: f"{o[k]['est']*100:.0f}% [{o[k]['lo']*100:.0f}, {o[k]['hi']*100:.0f}]"
        print(ds, K, "n", o["n"], "| any ad", p("any_ad"), "fx", p("any_fx"), "| d_any", p("d_any"),
              "| more", p("more"), "fewer", p("fewer"), "equal", p("equal"), "| 2+ ad", p("two_plus_ad"), "fx", p("two_plus_fx"))
