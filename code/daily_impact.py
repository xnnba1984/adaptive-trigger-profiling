"""Data for the daily-impact analysis of the Andermane data.

load_all() links each participant's sound ratings, self-report checklist answers and Sussex Misophonia Scale scores.
Used by daily_impact_nested.py.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import andermane_checklist as CK

BASE = CK.BASE
SEED, TAU, TAU_HI, LAM, K = 20261201, 50.0, 75.0, 1.0, 8
OUTCOMES = ["sms_f2_life_consequences", "sms_f1_feelings_isolation", "sms_f3_intersocial_reactivity", "sms_f4_avoidance_repulsion", "sms_f5_pain", "sms_total"]


def load_all():
    fd = pd.read_excel(BASE + "auditory_sensitivity_table.xlsx", "final data")
    ms = pd.read_excel(BASE + "input_anonymised_FINAL SAMPLE_masterfile_bothparts_14-04-2022.xlsx", "all groups part 2 + screener")
    sms = [c for c in ms.columns if str(c).startswith("screener_adult-misophonia-sms_") and "sounds" in str(c)]
    feats = ms[sms].astype(float).copy()
    for c in CK.CATS:
        feats[f"cat_{c}"] = (ms[f"screener_misophonia-adolescent-questionnaire_{c}"] == 1).astype(float)
    for o in OUTCOMES:
        feats[o] = ms[o].astype(float)
    feats["sid"] = ms["part2_session_id"].astype(str).values
    fd["sid"] = fd["session_id"].astype(str)
    m = fd.merge(feats, on="sid", how="inner")
    sounds = [c[len("distress_"):] for c in fd.columns if c.startswith("distress_")]
    R = np.mean([m[[f"{d}_{s}" for s in sounds]].to_numpy(float) for d in CK.NEG_DIMS], axis=0)
    Xc = m[[f"cat_{c}" for c in CK.CATS]].to_numpy(float)  # SMS items excluded because they compose the SMS outcomes
    Xc = np.where(np.isnan(Xc), np.nanmean(Xc, axis=0), Xc)
    Y = m[OUTCOMES].to_numpy(float)
    group = (m["group"] == "misophonic").astype(float).to_numpy()
    cat = np.array([int(s.split("_")[1]) for s in sounds])
    cat = np.where(cat == 4, -1, cat)  # scrambled versions keep their own code below
    cat = np.array([int(s.split("_")[0][0]) for s in sounds])  # 1x oral/nasal, 2x other human, 3x non-human, 4x scrambled
    return R, Xc, Y, group, cat, m["group"].to_numpy()
