"""Run time of the adaptive test.

Times, on one thread, each selection step (one-step look-ahead expected misclassification with 7-point Gauss-Hermite
quadrature plus the exposure term, then the argmin) and each posterior update, over eight-sound adaptive tests with
lambda = 1. Real population models: Enzler (m = 28, noisy-rating engine), Andermane (m = 32) and the person-level
sound sets of the Trumbull data (median m = 56). Synthetic 5-factor models: m = 100, 200 and 500.

Usage: python code/runtime.py run results/runtime [n_persons]
"""
import os

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import json, platform, subprocess, sys, time
import numpy as np
import scipy
from scipy.special import ndtr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E

K = 8
LAM = 1.0
pc = time.perf_counter


def run_engine(r, mu, Sig, tau, tau_hi):
    post = E.Posterior(mu, Sig)
    sel, upd = [], []
    for step in range(K):
        t0 = pc()
        cand, emc = E.expected_misclass_after(post, tau)
        sd = post.sd()[cand]
        score = emc + LAM * ndtr((post.m[cand] - tau_hi) / np.maximum(sd, 1e-9))
        j = int(cand[np.argmin(score)])
        t1 = pc()
        post.observe(j, r[j])
        t2 = pc()
        sel.append(t1 - t0)
        upd.append(t2 - t1)
    return sel, upd


def run_noisy(A2, obs, mu, Sig, s2, tau, tau_hi):
    post = A2.NoisyPost(mu, Sig, s2)
    sel, upd = [], []
    for step in range(K):
        t0 = pc()
        cand, emc = post.exp_misclass(tau)
        sd = np.sqrt(np.clip(np.diag(post.C)[cand] + s2, 1e-12, None))
        sc = emc + LAM * (1 - ndtr((tau_hi - post.m[cand]) / sd))
        j = int(cand[np.argmin(sc)])
        t1 = pc()
        post.observe(j, obs[j])
        t2 = pc()
        sel.append(t1 - t0)
        upd.append(t2 - t1)
    return sel, upd


def summarize(name, m_list, sel, upd, tot):
    ms = lambda a: np.asarray(a) * 1000.0
    return {"setting": name, "m_median": float(np.median(m_list)), "m_min": int(np.min(m_list)), "m_max": int(np.max(m_list)),
            "n_persons": len(tot), "select_ms_median": float(np.median(ms(sel))), "select_ms_p95": float(np.percentile(ms(sel), 95)),
            "update_ms_median": float(np.median(ms(upd))), "update_ms_p95": float(np.percentile(ms(upd), 95)),
            "test8_ms_median": float(np.median(ms(tot))), "test8_ms_p95": float(np.percentile(ms(tot), 95))}


def main(outd, n_persons=100):
    os.makedirs(outd, exist_ok=True)
    res = []
    # 27fgv
    import andermane_checklist as CK
    R, X, group = CK.load(use_cat=True)
    mu, Sig = E.fit_population(R)
    rows = np.where(group == "misophonic")[0][:n_persons]
    S, U, T, M = [], [], [], []
    for i in rows:
        s, u = run_engine(R[i], mu, Sig, 50.0, 75.0)
        S += s; U += u; T.append(sum(s) + sum(u)); M.append(R.shape[1])
    res.append(summarize("27fgv prior (noise-free engine)", M, S, U, T))
    # Enzler
    import enzler as A2
    R3, grp, text, mq, sounds, cat = A2.load()
    Rbar = R3.mean(axis=2)
    s2 = float(np.mean(np.var(R3, axis=2, ddof=1)))
    m = R3.shape[1]
    muE, SigE = Rbar.mean(axis=0), A2.psd(np.cov(Rbar, rowvar=False) - (s2 / 3) * np.eye(m))
    rows = np.where(grp == "yes")[0][:n_persons]
    S, U, T, M = [], [], [], []
    for i in rows:
        s, u = run_noisy(A2, R3[i, :, 0], muE, SigE, s2, 75.0, 90.0)
        S += s; U += u; T.append(sum(s) + sum(u)); M.append(m)
    res.append(summarize("Enzler prior (noisy-rating engine)", M, S, U, T))
    # IADS person-level sets
    import trumbull as V1
    R, grp, tau, tau_hi = V1.load("NEG")
    muI, SigI = V1.pairwise_cov(R, 0.3)
    rows = [i for i in np.where(grp == 1)[0] if (~np.isnan(R[i])).sum() >= 30][:n_persons]
    S, U, T, M = [], [], [], []
    for i in rows:
        A = np.where(~np.isnan(R[i]))[0]
        s, u = run_engine(R[i, A], muI[A], SigI[np.ix_(A, A)], tau, tau_hi)
        S += s; U += u; T.append(sum(s) + sum(u)); M.append(len(A))
    res.append(summarize("IADS person-level sets (noise-free engine)", M, S, U, T))
    # synthetic 5-factor priors
    rng = np.random.default_rng(20261205)
    for m in [100, 200, 500]:
        L = rng.normal(size=(m, 5)) * np.array([1.0, 0.6, 0.5, 0.4, 0.3])
        C = L @ L.T + np.diag(np.full(m, 0.6))
        dsd = np.sqrt(np.diag(C))
        Sg = (C / np.outer(dsd, dsd)) * 20.0 ** 2
        mu_s = rng.uniform(15, 45, size=m)
        draws = rng.multivariate_normal(mu_s, Sg, size=n_persons, method="eigh")
        S, U, T, M = [], [], [], []
        for r in draws:
            s, u = run_engine(r, mu_s, Sg, 50.0, 75.0)
            S += s; U += u; T.append(sum(s) + sum(u)); M.append(m)
        res.append(summarize(f"synthetic 5-factor prior, m = {m}", M, S, U, T))
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu = platform.processor()
    env = {"cpu": cpu, "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads": os.environ.get("OMP_NUM_THREADS"), "load_avg_at_start": os.getloadavg(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "K": K, "lambda": LAM}
    json.dump({"env": env, "results": res}, open(os.path.join(outd, "runtime.json"), "w"), indent=1)
    with open(os.path.join(outd, "runtime.md"), "w") as fh:
        fh.write(f"# Run time ({env['time']})\n\n{env}\n\n| setting | m (median) | selection ms median | p95 | update ms median | 8-sound test ms median | p95 |\n|---|---|---|---|---|---|---|\n")
        for r in res:
            fh.write(f"| {r['setting']} | {r['m_median']:.0f} | {r['select_ms_median']:.2f} | {r['select_ms_p95']:.2f} | {r['update_ms_median']:.3f} | "
                     f"{r['test8_ms_median']:.1f} | {r['test8_ms_p95']:.1f} |\n")
    print(open(os.path.join(outd, "runtime.md")).read())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        main(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100)
