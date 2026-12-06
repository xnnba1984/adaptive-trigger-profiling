"""Loader for the Andermane et al. data (OSF 27fgv), in which 418 adults rated 32 sounds.

load(score) returns the rating matrix (persons x sounds), the group of each person, the sound names and the sound
category (1 oral or nasal, 2 other human, 3 non-human). With score = "NEG" a rating is the mean of six
negative-reaction scales (annoyance, anxiety, discomfort, disgust, distress, rage). Any other value selects that
single scale.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = f"{ROOT}/data/raw/andermane/auditory_sensitivity_table.xlsx"
NEG_DIMS = ["annoyance", "anxiety", "discomfort", "disgust", "distress", "rage"]
TAU, TAU_HI = 50.0, 75.0
KS = [4, 6, 8, 10, 12, 16]
KMAX = max(KS)
SEED = 20261201
LAM = 1.0
N_RANDOM = 5


def load(score):
    df = pd.read_excel(XLSX, "final data")
    sounds = [c[len("distress_"):] for c in df.columns if c.startswith("distress_")]
    if score == "NEG":
        mats = [df[[f"{d}_{s}" for s in sounds]].to_numpy(float) for d in NEG_DIMS]
        R = np.mean(mats, axis=0)
    else:
        R = df[[f"{score}_{s}" for s in sounds]].to_numpy(float)
    group = df["group"].to_numpy()
    cat = np.array([int(s.split("_")[1]) for s in sounds])          # 1 oral/nasal, 2 other human, 3 non-human
    return R, group, sounds, cat
