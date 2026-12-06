"""Convergent validity of the trigger score in the OSF w9ukb data.

Participants rated 12 sounds on 17 reaction scales and completed the Sussex Misophonia Scale (SMS) and the
Hyperacusis Questionnaire (HQ). The script uses six negative-reaction scales (annoyance, anxiety, discomfort, disgust,
distress, rage) and two loudness scales (too loud, painful). The trigger score is the mean negative-reaction score for
two mouth sounds (crunching, sipping) minus that for four neutral sounds. The loudness score averages the two loudness
scales over all sounds. The script estimates partial Spearman correlations (trigger
score with SMS given HQ, loudness score with HQ given SMS, and the two cross paths) with person-level bootstrap
intervals (2,000 resamples). It also compares how much of the standardized difference between SMS and HQ the two
scores and a general negative-reaction score explain in 10-fold cross-validation.

Usage: python code/validity.py results/validity
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = f"{ROOT}/data/raw/w9ukb/masterfile_soundprofiles.xlsx"
SOUNDS = ["Water", "Scream", "Siren", "Piano", "Birds", "Whistle", "Gas", "Bonfire", "Crunch", "Malechuckle", "Sipping", "Basketball"]
NEG = ["Annoyance", "Anxiety", "Discomfort", "Disgust", "Distress", "Rage"]
TRIG_S, NEUT_S = ["Crunch", "Sipping"], ["Water", "Birds", "Piano", "Bonfire"]
SEED = 20261201


def scale_total(df, cols, offset):
    X = df[cols].astype(float)
    ok = X.notna().mean(axis=1) >= 0.8
    filled = X.apply(lambda row: row.fillna(row.mean()), axis=1)
    tot = filled.sum(axis=1) - offset
    return tot.where(ok)


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    ex, ey = resid(rx, rz), resid(ry, rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def main(out):
    os.makedirs(out, exist_ok=True)
    df = pd.read_excel(XLSX, "Sheet1")
    resp = [f"{s}_{r}" for s in SOUNDS for r in NEG + ["Tooloud", "Pain"]]
    df = df[df[resp].notna().all(axis=1)].copy()
    negm = {s: df[[f"{s}_{r}" for r in NEG]].astype(float).mean(axis=1) for s in SOUNDS}
    df["LOUD"] = np.mean([df[[f"{s}_Tooloud", f"{s}_Pain"]].astype(float).mean(axis=1) for s in SOUNDS], axis=0)
    df["TRIG"] = np.mean([negm[s] for s in TRIG_S], axis=0) - np.mean([negm[s] for s in NEUT_S], axis=0)
    df["TRIG2"] = np.mean([negm[s] for s in TRIG_S + ["Malechuckle"]], axis=0) - np.mean([negm[s] for s in NEUT_S], axis=0)
    df["GEN"] = np.mean([negm[s] for s in SOUNDS], axis=0)
    sms_cols = [f"SMS{i}_num" for i in range(1, 40)]
    hq_cols = [f"HQ{i}_num" for i in range(1, 15)]
    df["SMS"] = scale_total(df, sms_cols, 0)
    df["HQ"] = scale_total(df, hq_cols, 14)
    d = df.dropna(subset=["SMS", "HQ", "LOUD", "TRIG", "GEN"]).reset_index(drop=True)
    n = len(d)
    rng = np.random.default_rng(SEED)
    paths = {"TRIG-SMS|HQ": ("TRIG", "SMS", "HQ"), "LOUD-HQ|SMS": ("LOUD", "HQ", "SMS"),
             "TRIG-HQ|SMS": ("TRIG", "HQ", "SMS"), "LOUD-SMS|HQ": ("LOUD", "SMS", "HQ")}
    res = {"n": n, "paths": {}}
    for k, (a, b, c) in paths.items():
        est = partial_spearman(d[a].values, d[b].values, d[c].values)
        bs = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            bs.append(partial_spearman(d[a].values[idx], d[b].values[idx], d[c].values[idx]))
        res["paths"][k] = {"est": est, "ci": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    zs = lambda v: (v - v.mean()) / v.std()
    D = (zs(d["SMS"]) - zs(d["HQ"])).values
    kf = KFold(10, shuffle=True, random_state=SEED)
    def cvr2(cols):
        pred = cross_val_predict(LinearRegression(), d[cols].values, D, cv=kf)
        return float(1 - np.sum((D - pred) ** 2) / np.sum((D - D.mean()) ** 2))
    res["cv_r2_two"] = cvr2(["TRIG", "LOUD"])
    res["cv_r2_gen"] = cvr2(["GEN"])
    # secondary
    sec = {}
    sec["TRIG2-SMS|HQ"] = partial_spearman(d["TRIG2"].values, d["SMS"].values, d["HQ"].values)
    sec["TRIG2-HQ|SMS"] = partial_spearman(d["TRIG2"].values, d["HQ"].values, d["SMS"].values)
    grp = d[d["Misoscreen"].isin(["Yes", "No"]) & d["Hypscreen"].isin(["Yes", "No"])]
    sec["group_means"] = grp.groupby(["Misoscreen", "Hypscreen"])[["TRIG", "LOUD", "GEN"]].mean().round(2).reset_index().to_dict("records")
    sec["group_n"] = grp.groupby(["Misoscreen", "Hypscreen"]).size().to_dict()
    sec["group_n"] = {f"{k[0]}/{k[1]}": int(v) for k, v in sec["group_n"].items()}
    sec["corr_SMS_HQ"] = float(np.corrcoef(rankdata(d["SMS"]), rankdata(d["HQ"]))[0, 1])
    res["secondary"] = sec
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
