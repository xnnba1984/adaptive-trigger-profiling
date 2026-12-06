"""Pairwise-covariance diagnostics for the Trumbull data in each training fold of the primary analysis.

For each fold (primary fold assignment, original sample): the number of training raters per sound and per sound pair
(all pairs of the 167 sounds and the pairs within each test participant's 56 sounds), the share of pairs set to zero
(two or fewer joint raters), and the size of the eigenvalue repair applied after 30% shrinkage.

Usage: python code/trumbull_overlap.py results/sensitivity/trumbull_overlap.json
"""
import os
import json, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import main_bootstrap as C1
import trumbull as V1

R, grp, tau, tau_hi = V1.load("NEG")
n, m = R.shape
idx = np.arange(n)
frng = np.random.default_rng(C1.SEED + 8000)
fold_of = {}
for g in np.unique(grp):
    ids = frng.permutation(idx[grp[idx] == g])
    for k, u in enumerate(ids):
        fold_of[int(u)] = k % 10
rf = np.array([fold_of[int(u)] for u in idx])
iu = np.triu_indices(m, 1)
folds = []
for f in range(10):
    tr, te = np.where(rf != f)[0], np.where(rf == f)[0]
    Rt = R[tr]
    M = (~np.isnan(Rt)).astype(float)
    cnt = M.T @ M
    per_sound = np.diag(cnt)
    pairs = cnt[iu]
    # pairs actually used: within each evaluated test participant's available sounds
    used = []
    for i in te:
        if grp[i] != 1:
            continue
        A = np.where(~np.isnan(R[i]))[0]
        if len(A) < C1.MIN_AVAIL:
            continue
        sub = cnt[np.ix_(A, A)]
        used.append(sub[np.triu_indices(len(A), 1)])
    used = np.concatenate(used)
    # eigenvalue repair size
    mu = np.nanmean(Rt, axis=0)
    Xz = np.nan_to_num(Rt - mu)
    S = np.where(cnt > 2, (Xz.T @ Xz) / np.maximum(cnt - 1, 1), 0.0)
    S = 0.7 * S + 0.3 * np.diag(np.diag(S))
    w, V = np.linalg.eigh((S + S.T) / 2)
    floor = 1e-6 * max(w.max(), 1e-12)
    wc = np.clip(w, floor, None)
    Sc = (V * wc) @ V.T
    folds.append({"fold": f, "n_train": int(len(tr)),
                  "raters_per_sound": [float(np.min(per_sound)), float(np.median(per_sound)), float(np.max(per_sound))],
                  "pair_raters_q": [float(np.percentile(pairs, q)) for q in (0, 5, 25, 50, 75, 95, 100)],
                  "pair_zero_share": float(np.mean(pairs <= 2)),
                  "used_pair_raters_q": [float(np.percentile(used, q)) for q in (0, 5, 25, 50, 75, 95, 100)],
                  "used_pair_zero_share": float(np.mean(used <= 2)),
                  "n_neg_eig": int(np.sum(w < floor)), "neg_eig_mass_over_trace": float(np.sum(np.clip(floor - w, 0, None)) / np.trace(S)),
                  "frob_change_rel": float(np.linalg.norm(Sc - S) / np.linalg.norm(S))})
summary = {k: [min(f[k] for f in folds), max(f[k] for f in folds)] for k in
           ["pair_zero_share", "used_pair_zero_share", "n_neg_eig", "neg_eig_mass_over_trace", "frob_change_rel", "n_train"]}
summary["pair_raters_median_range"] = [min(f["pair_raters_q"][3] for f in folds), max(f["pair_raters_q"][3] for f in folds)]
summary["used_pair_raters_median_range"] = [min(f["used_pair_raters_q"][3] for f in folds), max(f["used_pair_raters_q"][3] for f in folds)]
summary["used_pair_raters_min_range"] = [min(f["used_pair_raters_q"][0] for f in folds), max(f["used_pair_raters_q"][0] for f in folds)]
summary["used_pair_raters_q05_range"] = [min(f["used_pair_raters_q"][1] for f in folds), max(f["used_pair_raters_q"][1] for f in folds)]
summary["raters_per_sound_range"] = [min(f["raters_per_sound"][0] for f in folds), max(f["raters_per_sound"][2] for f in folds)]
json.dump({"folds": folds, "summary": summary}, open(sys.argv[1], "w"), indent=1)
print(json.dumps(summary, indent=1))
print("fold 0:", json.dumps(folds[0]))
