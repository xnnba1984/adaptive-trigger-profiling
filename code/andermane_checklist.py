"""Andermane et al. data (OSF 27fgv) linked to the self-report trigger checklist of the screening questionnaires.

load() returns the mean negative-reaction ratings, the checklist answers of each participant and the group.
fit_check() fits the checklist model, a ridge regression of the ratings on the checklist answers with the penalty
chosen by 5-fold cross-validation on the training participants.
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = f"{ROOT}/data/raw/andermane/"
NEG_DIMS = ["annoyance", "anxiety", "discomfort", "disgust", "distress", "rage"]
TAU, TAU_HI, LAM, SEED = 50.0, 75.0, 1.0, 20261201
KS = [0, 4, 8, 12]
CATS = ["trigger-people-eating", "repetitive-tapping", "repetitive-visuals", "rustling-sounds", "throat-sounds",
        "breathing-nasal-sounds", "voice-sounds", "environment-sounds"]


def load(use_cat=True, cat_only=False):
    fd = pd.read_excel(BASE + "auditory_sensitivity_table.xlsx", "final data")
    ms = pd.read_excel(BASE + "input_anonymised_FINAL SAMPLE_masterfile_bothparts_14-04-2022.xlsx", "all groups part 2 + screener")
    sms = [c for c in ms.columns if str(c).startswith("screener_adult-misophonia-sms_") and "sounds" in str(c)]
    feats = ms[sms].astype(float).copy() if not cat_only else pd.DataFrame(index=ms.index)
    if use_cat or cat_only:
        for c in CATS:
            feats[f"cat_{c}"] = (ms[f"screener_misophonia-adolescent-questionnaire_{c}"] == 1).astype(float)
    feats["sid"] = ms["part2_session_id"].astype(str).values
    fd["sid"] = fd["session_id"].astype(str)
    m = fd.merge(feats, on="sid", how="inner")
    sounds = [c[len("distress_"):] for c in fd.columns if c.startswith("distress_")]
    R = np.mean([m[[f"{d}_{s}" for s in sounds]].to_numpy(float) for d in NEG_DIMS], axis=0)
    X = m[[c for c in feats.columns if c != "sid"]].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    return R, X, m["group"].to_numpy()


def fit_check(Xtr, Rtr):
    mu_x, sd_x = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = (Xtr - mu_x) / sd_x
    best_a, best_e = None, np.inf
    for a in [0.1, 1, 10, 100, 1000]:
        err = 0.0
        for tr, va in KFold(5, shuffle=True, random_state=SEED).split(Z):
            mdl = Ridge(alpha=a).fit(Z[tr], Rtr[tr])
            err += np.mean((mdl.predict(Z[va]) - Rtr[va]) ** 2)
        if err < best_e:
            best_a, best_e = a, err
    mdl = Ridge(alpha=best_a).fit(Z, Rtr)
    return (lambda X: mdl.predict((X - mu_x) / sd_x)), best_a
