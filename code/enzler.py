"""Enzler et al. (2021) data: 253 participants rated 28 sounds three times each.

load() returns the ratings (persons x sounds x 3), the self-report group, the free-text trigger descriptions, the
MisoQuest score, the sound names and the sound categories. The first rating serves as the observation and the mean of
ratings 2 and 3 as the reference standard.

The module also provides the posterior for noisy ratings (NoisyPost), the adaptive test with noisy ratings (run), the
greedy fixed orders (greedy_emp, accuracy-optimized; greedy_aopt, A-optimal; cat_bal, category-balanced), the keyword
coding of the free-text trigger descriptions into checklist categories (KW, text_features) and Cohen's kappa.
"""
import os, re
import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/data/raw/enzler/"
SEED, LAM = 20261201, 1.0
KS = [0, 4, 6, 8, 12]
GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(7)
GH_W = GH_W / GH_W.sum()
KW = {  # word-start regex matching; ambiguous short tokens removed
    "eat": ["chew", "eat", "crunch", "munch", "mach", "mâch", "mastic", "mang", "bouche", "mouth", "lip", "lèvre", "levre",
            "slurp", "aspir", "swallow", "déglu", "deglu", "saliv", "smack", "gum", "food", "nourrit", "repas", "meal", "teeth", "tongue", "langue", "dent"],
    "breath": ["breath", "respir", "souffl", "sniff", "renifl", "nose", "nez", "snor", "ronfl", "nasal", "inhal", "exhal", "sigh", "soupir"],
    "throat": ["throat", "gorge", "cough", "toux", "touss", "racl", "hiccup", "hoquet", "gargl", "sneez", "étern", "etern", "burp"],
    "tap": ["click", "clic", "tap", "typing", "keyboard", "clavier", "pen", "stylo", "finger", "doigt", "foot", "footstep", "step", "walk",
            "tick", "clock", "horloge", "pendule", "knock", "frapp", "drum", "tambour", "mouse", "souris"],
    "scrape": ["scratch", "gratt", "fork", "fourchette", "plate", "assiette", "nail", "ongle", "chalk", "craie", "metal", "métal", "couvert",
               "silverware", "cutlery", "frott", "rub", "rustl", "papier", "paper", "plastic", "plastique", "sachet", "bag"],
}
OTHER_KW = ["voice", "voix", "speak", "talk", "parl", "music", "musique", "dog", "chien", "bark", "aboi", "baby", "bébé", "bebe", "cry", "pleur",
            "phone", "téléphone", "telephone", "tv", "télé", "radio", "voiture", "avion", "plane", "klaxon", "horn", "door", "porte", "water", "eau", "engine", "moteur", "bird", "oiseau"]
_RX = {k: re.compile(r"(?<![a-zà-ÿ])(" + "|".join(re.escape(w) for w in v) + ")", re.I) for k, v in KW.items()}
# refinements from a manual check of 30 texts: exact-word tokens and phrase patterns
_EXTRA = {"tap": [r"(?<![a-zà-ÿ])pas (du|des|sur|de)\b", r"bruits? de pas", r"(?<![a-zà-ÿ])cliquet"],
          "throat": [r"(?<![a-zà-ÿ])rots?(?![a-zà-ÿ])", r"(?<![a-zà-ÿ])b(â|ã¢|a)ill"]}
_RX_EXTRA = {k: re.compile("|".join(v), re.I) for k, v in _EXTRA.items()}
_RX_OTHER = re.compile(r"(?<![a-zà-ÿ])(" + "|".join(re.escape(w) for w in OTHER_KW) + ")", re.I)


def load():
    m2 = pd.read_excel(SRC + "41598_2021_90355_MOESM2_ESM.xlsx")
    m1 = pd.read_excel(SRC + "41598_2021_90355_MOESM1_ESM.xlsx")
    m3 = pd.read_excel(SRC + "41598_2021_90355_MOESM3_ESM.xlsx")
    sounds = [s for s in m3["Sound"].tolist()]
    subj = sorted(m2["Subject ID"].unique())
    idx = {s: i for i, s in enumerate(subj)}
    J = {s: j for j, s in enumerate(sounds)}
    R = np.full((len(subj), len(sounds), 3), np.nan)
    for row in m2.itertuples(index=False):
        R[idx[row[0]], J[row[1]], :] = [row[2], row[3], row[4]]
    info = m1.set_index("Subject ID").loc[subj]
    grp = info["Misophonia?"].astype(str).str.strip("'").to_numpy()
    text = info["Self-Reported Triggers"].astype(str).str.strip("'").str.lower().to_numpy()
    mq = info["MisoQuest Score"].astype(float).to_numpy()
    cat = np.array([1] * 14 + [2] * 9 + [3] * 5)
    return R, grp, text, mq, sounds, cat


def text_features(text, mq):
    F = []
    for t in text:
        row = [float(bool(_RX[k].search(t)) or (k in _RX_EXTRA and bool(_RX_EXTRA[k].search(t)))) for k in KW]
        row.append(float(bool(_RX_OTHER.search(t))))  # other sources (own keyword list, not exclusive)
        F.append(row)
    F = np.array(F)
    return np.c_[F, mq]


def psd(S, floor=1e-6):
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.clip(w, floor * max(w.max(), 1e-12), None)) @ V.T


class NoisyPost:
    def __init__(self, mu, Sig, s2):
        self.m, self.C, self.s2 = mu.astype(float).copy(), Sig.astype(float).copy(), s2
        self.played = np.zeros(len(mu), bool)

    def observe(self, j, y):
        c = self.C[:, j].copy(); den = c[j] + self.s2
        self.m = self.m + c / den * (y - self.m[j])
        self.C = self.C - np.outer(c, c) / den
        self.played[j] = True

    def exp_misclass(self, tau):
        m, C, s2 = self.m, self.C, self.s2
        d = np.clip(np.diag(C), 0, None)
        cand = np.where(~self.played)[0]
        Cj = C[:, cand]; den = d[cand] + s2
        var_new = np.clip(d[:, None] - Cj ** 2 / den, 1e-12, None) + s2 / 2.0   # misclassification of the noisy reference T
        sd_new = np.sqrt(var_new); shift = Cj / np.sqrt(den)
        tot = np.zeros(len(cand))
        for z, w in zip(GH_Z, GH_W):
            p = ndtr((m[:, None] + shift * z - tau) / sd_new)
            tot += w * np.minimum(p, 1 - p).sum(axis=0)
        return cand, tot


def run(mu, Sig, s2, obs, truth, tau, tau_hi, strategy, K, order=None, rng=None):
    post = NoisyPost(mu, Sig, s2); played = []; out = []
    for k in range(K + 1):
        if k > 0:
            if strategy in ("adapt_lse", "adapt_safe"):
                cand, emc = post.exp_misclass(tau)
                sc = emc.copy()
                if strategy == "adapt_safe":
                    sd = np.sqrt(np.clip(np.diag(post.C)[cand] + s2, 1e-12, None))
                    sc = sc + LAM * (1 - ndtr((tau_hi - post.m[cand]) / sd))
                j = int(cand[np.argmin(sc)])
            elif strategy == "random":
                j = int(rng.choice(np.where(~post.played)[0]))
            else:
                j = order[k - 1]
            post.observe(j, obs[j]); played.append(j)
        cls = post.m >= tau; tr = truth >= tau
        out.append({"K": k, "n_err": int((cls != tr).sum()), "exp_hi": int(sum(obs[j] >= tau_hi for j in played)), "cls": cls.copy()})
    return out


def greedy_emp(mu, Sig, s2, OBS, TRU, tau, K):
    order = []; m = OBS.shape[1]
    for _ in range(K):
        best, bacc = None, -1
        for j in range(m):
            if j in order: continue
            S = order + [j]
            A = Sig[:, S] @ np.linalg.inv(Sig[np.ix_(S, S)] + s2 * np.eye(len(S)))
            M = mu[None, :] + (OBS[:, S] - mu[S][None, :]) @ A.T
            acc = ((M >= tau) == (TRU >= tau)).mean()
            if acc > bacc + 1e-12: best, bacc = j, acc
        order.append(best)
    return order


def greedy_aopt(Sig, s2, K):
    C = Sig.copy(); order = []
    for _ in range(K):
        gain = (C ** 2).sum(axis=0) / (np.diag(C) + s2); gain[order] = -np.inf
        j = int(np.argmax(gain)); order.append(j)
        c = C[:, j].copy(); C = C - np.outer(c, c) / (c[j] + s2)
    return order


def cat_bal(var, cat, K):
    idx = {c: list(np.where(cat == c)[0][np.argsort(-var[cat == c])]) for c in sorted(set(cat))}
    order = []
    while len(order) < K and any(idx.values()):
        for c in sorted(idx):
            if idx[c] and len(order) < K: order.append(int(idx[c].pop(0)))
    return order


def kappa(a, b):
    a, b = a.ravel().astype(int), b.ravel().astype(int)
    po = (a == b).mean(); pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
