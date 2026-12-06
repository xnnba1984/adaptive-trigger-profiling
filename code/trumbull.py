"""Trumbull et al. (2024) data: 377 participants rated sounds from the International Affective Digitized
Sounds, 56 of 167 sounds per participant by design.

load(score) returns the rating matrix (NaN where a sound was not presented), the misophonia group indicator and the
trigger and high-distress thresholds. score = "NEG" gives the aversion score (10 - valence + similarity + avoidance) / 3
with thresholds 7 and 8.5. Any other value uses similarity alone with thresholds 7 and 9.

pairwise_cov() estimates the mean and a shrunken pairwise-complete covariance, repaired to be positive definite.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = f"{ROOT}/data/raw/trumbull/IADS_Data_Clean.xlsx"
SEED, LAM = 20261201, 1.0
KS = [4, 8, 12, 16, 24]


def load(score):
    cols = lambda c: isinstance(c, str) and (c == "MQincluded" or (c.startswith("S") and (c.endswith("_SAM_V_") or c.endswith("_sim_") or c.endswith("_avd"))))
    df = pd.read_excel(XLSX, usecols=cols)
    ids = sorted({int(c[1:].split("_")[0]) for c in df.columns if c.startswith("S") and c.endswith("_sim_")})
    V = np.column_stack([pd.to_numeric(df[f"S{j}_SAM_V_"], errors="coerce") for j in ids])
    SIM = np.column_stack([pd.to_numeric(df[f"S{j}_sim_"], errors="coerce") for j in ids])
    AVD = np.column_stack([pd.to_numeric(df[f"S{j}_avd"], errors="coerce") for j in ids])
    if score == "NEG":
        R = (10 - V + SIM + AVD) / 3.0
        tau, tau_hi = 7.0, 8.5
    else:
        R = SIM.copy(); tau, tau_hi = 7.0, 9.0
    return R, df["MQincluded"].to_numpy().astype(int), tau, tau_hi


def pairwise_cov(R, shrink):
    mu = np.nanmean(R, axis=0)
    X = R - mu
    M = (~np.isnan(R)).astype(float)
    Xz = np.nan_to_num(X)
    num = Xz.T @ Xz; cnt = M.T @ M
    S = np.where(cnt > 2, num / np.maximum(cnt - 1, 1), 0.0)
    D = np.diag(np.diag(S))
    S = (1 - shrink) * S + shrink * D
    w, Vv = np.linalg.eigh((S + S.T) / 2)
    S = (Vv * np.clip(w, 1e-6 * max(w.max(), 1e-12), None)) @ Vv.T
    return mu, S
