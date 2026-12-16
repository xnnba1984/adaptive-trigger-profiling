"""Figures 1 to 6 of the article.

Reads results/numbers/NUMBERS.json and curves.json (written by make_numbers.py) and the miss-cost curves in
results/miss_cost/summary.json. Writes results/figures/fig{1..6}.png (600 dpi) and .pdf, numbered in the order of
first mention in the article: 1 procedure, 2 forest plot, 3 trade-off (function fig5), 4 test length (function fig3),
5 self-report (function fig4), 6 miss cost.

Style: no titles inside the images; Arial; recessive axes; a categorical palette checked for color-vision deficiency
(blue, orange, aqua) with marker shapes and direct labels; gray for references.

Usage: python code/make_figures.py
"""
import json, os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter, ScalarFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/results/figures"
N = json.load(open(f"{ROOT}/results/numbers/NUMBERS.json"))
F, RAW = N["fmt"], N["raw"]
CV = json.load(open(f"{ROOT}/results/numbers/curves.json"))
MT = json.load(open(f"{ROOT}/results/miss_cost/summary.json"))

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e7e7e7", "#8a8a8a"
DS = ["fgv", "enzler", "iads"]
LABEL = {"fgv": "Andermane", "enzler": "Enzler", "iads": "Trumbull"}
SUB = {"fgv": "32 sounds", "enzler": "28 sounds", "iads": "56 of 167 sounds"}
MM = 1 / 25.4
W2 = 6.5        # inches: build_paper.py inserts every figure at this width, so sizes below are final sizes
FINAL_W, MIN_PT = 6.5, 8.0   # house rule 24 and APA 7: figure text at least 8 pt at the printed size
FS = 8.4        # smallest text in the figures, with headroom for the tight bounding box

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.labelsize": 8.8, "axes.titlesize": 9.2, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "legend.fontsize": FS, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.6, "lines.markersize": 5,
    "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "bold",
    # variables in italics, as in the text ($w$, $c$, $K$)
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "mathtext.bfit": "Arial:bold:italic",
})


def _tick_g(v, _pos=None):
    """Tick label without trailing zeros, with a true minus sign."""
    v = round(float(v), 10)
    if abs(v) < 1e-12:
        v = 0.0
    return f"{v:.6g}".replace("-", "\u2212")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    # numeric tick labels: 100 not 100.0, 0.5 not 0.50 (manual tick labels keep their own formatter)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(_tick_g))
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", facecolor="white",
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    # every piece of text at least MIN_PT at the printed width (the PNG is scaled to FINAL_W inches in the article)
    from PIL import Image
    scale = FINAL_W / (Image.open(f"{OUT}/{name}.png").size[0] / 600)
    small = sorted({(t.get_text().strip()[:28], round(t.get_fontsize() * scale, 2)) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip() and t.get_fontsize() * scale < MIN_PT - 1e-6})
    assert not small, f"{name}: text below {MIN_PT} pt at the printed width (scale {scale:.3f}): {small[:6]}"
    print(f"{name}: printed scale {scale:.3f}, smallest text {min(t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()) * scale:.2f} pt")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def panel_title(ax, ds):
    ax.set_title(f"{LABEL[ds]} ({SUB[ds]})", loc="left", color=INK, pad=6)


# ------------------------------------------------------------------------------------------------ Figure 1: the procedure
def fig1():
    fig = plt.figure(figsize=(W2, 76 * MM))
    ax = fig.add_axes([0, 0, 1, 1])   # the drawing spans the full printed width
    ax.set_xlim(0, 174)
    ax.set_ylim(-6, 70)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 7.8, body, ha="center", va="top", fontsize=FS, color=INK, linespacing=1.3)

    def arrow(p, q, color=INK2):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color, shrinkA=0, shrinkB=0))

    light, lblue = "#f3f3f3", "#e8f1fc"
    box(1, 26, 33, 32, "1. Population model", "Mean and covariance\nof the sound ratings,\nestimated on training\nparticipants only", light, GRAY)
    box(41, 38, 43, 28, "2. Choose the next sound", "Fewest expected\nmisclassifications\n+ \u03bb \u00d7 Pr(rating \u2265\nhigh-distress threshold)", lblue, BLUE)
    box(91, 38, 37, 28, "3. Play and rate", "The person rates\nthe sound. A rating\n\u2265 $\\tau_{\\mathrm{hi}}$ counts as a\nhigh-distress play", lblue, BLUE)
    box(91, 6, 37, 24, "4. Update", "Gaussian conditioning\ngives the posterior\nfor every sound", lblue, BLUE)
    box(41, 6, 43, 24, r"$\mathbfit{K}$ sounds played?", "No: choose the next sound\nYes: stop\n($K$ = 8 in the main analysis)", light, GRAY)
    box(135, 10, 38, 52, "5. Profile and decision", "Pr(trigger) for every\nsound, played or not\n\nClassify as a trigger\nwhen Pr(trigger)\n\u2265 1/(1 + $w$)\n\n$w$: false alarms the\nperson accepts to avoid\none missed trigger", light, GRAY)
    arrow((34.6, 46), (40.4, 50))
    arrow((84.6, 52), (90.4, 52))
    arrow((109.5, 37.4), (109.5, 30.6))
    arrow((90.4, 18), (84.6, 18))
    arrow((62.5, 30.6), (62.5, 37.4))
    ax.text(64, 34, "no", fontsize=FS, color=INK2, va="center")
    ax.plot([62.5, 62.5, 154], [5.4, 0.5, 0.5], color=INK2, lw=0.9, solid_capstyle="butt")
    arrow((154, 0.5), (154, 9.4))
    ax.text(108, -1.2, "yes: after $K$ sounds", fontsize=FS, color=INK2, ha="center", va="top")
    save(fig, "fig1")


# ------------------------------------------------------------------------------------------------ Figure 2: forest plot
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(W2, 62 * MM), sharey=True)
    ylab, ypos = [], []
    for j, (key, xl) in enumerate([("err", "Misclassifications per person"), ("hi", "High-distress plays per person")]):
        ax = axes[j]
        for i, ds in enumerate(DS):
            for kk, (K, col, mk, off) in enumerate([(8, BLUE, "o", 0.17), (12, ORANGE, "s", -0.17)]):
                r = RAW[f"main.{ds}.K{K}.{key}.ratio"]
                y = 2 - i + off
                x, lo, hi = 100 * (r["orig"] - 1), 100 * (r["q025"] - 1), 100 * (r["q975"] - 1)
                ax.plot([lo, hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
                ax.plot([x], [y], marker=mk, color=col, ms=5.5, mec="white", mew=0.8,
                        label=f"{K} sounds" if (i == 0 and j == 0) else None, zorder=3)
                ax.text(26, y, f"{x:+.0f}%".replace("-", "−"), va="center", ha="right", fontsize=FS, color=INK)
            if j == 0:
                ylab.append(f"{LABEL[ds]}\n({SUB[ds]})")
                ypos.append(2 - i)
        ax.axvline(0, color=INK2, lw=0.8)
        # outcome as the panel title, so the two-line axis label fits under each panel at the printed size (r3)
        ax.set_title(xl, loc="left", color=INK, pad=6)
        ax.set_xlabel("Change relative to the\naccuracy-optimized fixed form (%)")
        grid(ax, "x")
        ax.set_xlim(-68, 28)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([-60, -40, -20, 0, 20])
        ax.set_xticklabels(["−60", "−40", "−20", "0", "20"])
        ax.text(-66, 2.75, "Fewer with the adaptive test", fontsize=FS, color=INK2, va="center")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(ylab)
    axes[0].set_ylim(-0.6, 2.95)
    axes[0].tick_params(axis="y", length=0)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, -0.02), handlelength=1.2, ncol=1)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig2")


# ------------------------------------------------------------------------------------------------ Figure 3: test length and the full set
def fig3():
    fig, axes = plt.subplots(2, 3, figsize=(W2, 105 * MM))
    for c, ds in enumerate(DS):
        cv = CV[ds]
        Ks = cv["Ks"]
        li = cv["lams"].index(1.0)
        l0 = cv["lams"].index(0.0)
        acc_a = [100 * cv[f"adapt_K{K}"][li]["acc"] for K in Ks]
        acc_f = [100 * cv[f"fixed_K{K}"][l0]["acc"] for K in Ks]
        hi_a = [cv[f"adapt_K{K}"][li]["hi"] for K in Ks]
        hi_f = [cv[f"fixed_K{K}"][l0]["hi"] for K in Ks]
        full = cv["full"]
        base = 100 * cv["popmean"]["acc"]   # population-mean baseline: no sounds played
        lo = min(min(acc_a), min(acc_f), 100 * full["acc"], base)
        ylims = [(np.floor(lo / 5) * 5 - 1, 101), (0, max(max(hi_f), full["hi"]) * 1.12)]
        for r, (ya, yf, yfull, ylab) in enumerate([(acc_a, acc_f, 100 * full["acc"], "Sounds classified correctly (%)"),
                                                   (hi_a, hi_f, full["hi"], "High-distress plays per person")]):
            ax = axes[r, c]
            ax.axhline(yfull, color=GRAY, lw=1.1, ls=(0, (4, 2)))
            ax.plot(Ks, ya, color=BLUE, marker="o", label="Adaptive (λ = 1)")
            ax.plot(Ks, yf, color=ORANGE, marker="s", label="Accuracy-optimized fixed form")
            ax.set_ylim(*ylims[r])
            span = ylims[r][1] - ylims[r][0]
            # label under the dashed line at the right edge, clear of the K = 16 points (the panel title gives the set size)
            ax.text(Ks[-1] + 5.2, yfull - 0.02 * span, "Full set", fontsize=FS, color=INK2, va="top", ha="right")
            if r == 0:
                ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
                ax.axhline(base, color=GRAY, lw=1.0, ls=(0, (1, 1.6)))
                ax.text(Ks[-1] + 5.2, base + 0.02 * span, "Population-mean baseline", fontsize=FS, color=INK2, va="bottom", ha="right")
            ax.set_xticks(Ks)
            ax.set_xlim(Ks[0] - 1, Ks[-1] + 5.5)
            grid(ax)
            if r == 1:
                ax.set_xlabel("Sounds played")
            if c == 0:
                ax.set_ylabel(ylab)
            if r == 0:
                panel_title(ax, ds)
    # legend below the panels: the longer comparator name does not fit inside the Andermane panel without covering data
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.005), handlelength=1.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=1.2, w_pad=1.6)
    save(fig, "fig4")   # manuscript Figure 4: accuracy and exposure by test length


# ------------------------------------------------------------------------------------------------ Figure 4: measured sounds versus self-report
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(W2, 58 * MM), sharey=True)
    items = [("Population-mean baseline (no sounds)", lambda cv: cv["popmean"]["err"], GRAY),
             ("Self-report checklist only (no sounds)", lambda cv: cv["checklist"]["err"], GRAY),
             ("Accuracy-optimized fixed form, 8 sounds", lambda cv: cv["fixed_K8"][cv["lams"].index(0.0)]["err"], ORANGE),
             ("Adaptive test, 8 sounds", lambda cv: cv["adapt_K8"][cv["lams"].index(1.0)]["err"], BLUE),
             ("Checklist + adaptive test, 8 sounds", lambda cv: cv["checklist_adapt_K8"]["err"], BLUE)]
    for c, ds in enumerate(["fgv", "enzler"]):
        ax = axes[c]
        cv = CV[ds]
        vals = [f(cv) for _, f, _ in items]
        y = np.arange(len(items))[::-1]
        ax.barh(y, vals, color=[col for _, _, col in items], height=0.62, edgecolor="white", linewidth=1.0)
        for yy, v in zip(y, vals):
            ax.text(v + max(vals) * 0.015, yy, f"{v:.2f}".rstrip("0").rstrip("."), va="center", fontsize=FS, color=INK)
        ax.set_xlim(0, max(vals) * 1.15)
        ax.set_xlabel("Misclassifications per person")
        grid(ax, "x")
        panel_title(ax, ds)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(items))[::-1])
    axes[0].set_yticklabels([lab for lab, _, _ in items])
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig5")   # manuscript Figure 5: self-report comparison


# ------------------------------------------------------------------------------------------------ Figure 5: exposure-penalty trade-off
def fig5():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 68 * MM))
    for c, ds in enumerate(DS):
        ax = axes[c]
        cv = CV[ds]
        lams = cv["lams"]
        A = [(m["hi"], m["err"]) for m in cv["adapt_K8"]]
        Fx = [(m["hi"], m["err"]) for m in cv["fixed_K8"]]
        H = np.array(cv["hull_K8"])
        H = H[np.argsort(H[:, 0])]
        j = int(np.argmin(H[:, 1]))
        xmax = max(x for x, _ in A)
        if xmax > H[j, 0]:   # beyond the most accurate fixed design the hull is flat
            H = np.vstack([H[:j + 1], [xmax, H[j, 1]]])
        ax.plot(H[:, 0], H[:, 1], color=ORANGE, lw=1.0, ls=(0, (3, 2)), label="Fixed-design hull")
        ax.plot(*zip(*Fx), color=ORANGE, marker="s", ms=4, lw=1.2, label="Exposure-penalized fixed forms")
        ax.plot(*zip(*A), color=BLUE, marker="o", ms=4.5, lw=1.6, label="Adaptive")
        i1 = lams.index(1.0)
        ax.plot([A[i1][0]], [A[i1][1]], marker="o", ms=8, mfc="none", mec=BLUE, mew=1.3)
        # lambda = 0 and 1 below their points; lambda = 8 beside its point, on the side clear of the fixed-design curve
        # (offset in points, ha, va, leader line)
        # at the printed size the labels for lambda = 0 and 1 collide where the two points lie close together, so there
        # they sit below left and below right of their points; lambda = 8 in the Enzler panel goes up and right, clear of
        # the y axis (r3)
        below, b_left, b_right = ((0, -11), "center", "top", False), ((-3, -11), "right", "top", False), ((3, -11), "left", "top", False)
        lab = {"fgv": {8.0: ((-6, 0), "right", "center", False), 1.0: b_left, 0.0: b_right},
               "enzler": {8.0: ((22, 6), "left", "bottom", True), 1.0: below, 0.0: below},
               "iads": {8.0: ((10, 5), "left", "bottom", True), 1.0: b_left, 0.0: b_right}}
        for lam in [0.0, 1.0, 8.0]:
            k = lams.index(lam)
            off, ha, va, lead = lab[ds][lam]
            ax.annotate(f"\u03bb = {lam:g}", A[k], xytext=off, textcoords="offset points", fontsize=FS, color=INK,
                        ha=ha, va=va, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=0.5, shrinkB=3) if lead else None)
        ys = [y for _, y in A] + [y for _, y in Fx]
        ax.set_ylim(min(ys) - 0.27 * (max(ys) - min(ys)), max(ys) + 0.05 * (max(ys) - min(ys)))   # room for the labels below (r3)
        others = [("fixed_aopt_K8", "A-optimal", "^"), ("cat_balanced_K8", "Category-balanced", "D"), ("random_K8", "Random", "X")]
        for key, lab, mk in others:
            if key in cv:
                ax.plot([cv[key]["hi"]], [cv[key]["err"]], marker=mk, color=GRAY, ms=4.5, ls="none", label=lab if c == 0 else None)
        ax.set_xlabel("High-distress plays per person")
        if c == 0:
            ax.set_ylabel("Misclassifications per person")
        ax.set_xlim(left=0)
        grid(ax)
        panel_title(ax, ds)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in ["Adaptive", "Exposure-penalized fixed forms", "Fixed-design hull", "A-optimal", "Category-balanced", "Random"] if x in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.4)
    save(fig, "fig3")   # manuscript Figure 3: exposure-penalty trade-off


# ------------------------------------------------------------------------------------------------ Figure 6: thresholds and miss cost
def fig6():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 66 * MM))
    for c, ds in enumerate(DS):
        ax = axes[c]
        m = MT[ds]
        cg = np.array(m["cgrid"])
        cur = m["K8"]["curves_orig"]
        for nm, col, mk, lab in [("ad", BLUE, "o", "Adaptive, 8 sounds"), ("fx", ORANGE, "s", "Fixed form, 8 sounds")]:
            fp, se = np.array(cur[nm]["fp"]), 100 * np.array(cur[nm]["sens"])
            ax.plot(fp, se, color=col, lw=1.5, label=lab)
            for w, mk2 in [(1, "o"), (2, "s"), (4, "D")]:
                k = int(np.argmin(np.abs(cg - 1 / (1 + w))))
                ax.plot([fp[k]], [se[k]], marker=mk2, color=col, ms=5, mec="white", mew=0.7, zorder=3)
        if ds == "enzler":
            fp, se = np.array(cur["full"]["fp"]), 100 * np.array(cur["full"]["sens"])
            ax.plot(fp, se, color=GRAY, lw=1.1, ls=(0, (4, 2)), label="Full set, posterior from all 28 first ratings")
            # the full set classified directly from the first rating of each sound (Table 2)
            ax.plot([RAW["t2.enzler.full_battery.fp"]], [100 * RAW["t2.enzler.full_battery.sens"]], marker="*", color=GRAY, ms=8,
                    ls="none", zorder=4)
        else:
            ax.plot([0], [100], marker="*", color=GRAY, ms=8, ls="none", label="Full set", clip_on=False, zorder=4)
        ax.set_xlabel("False alarms per person")
        if c == 0:
            ax.set_ylabel("Sensitivity (%)")
        grid(ax)
        panel_title(ax, ds)
        xmax = {"fgv": 2.0, "enzler": 8.0, "iads": 16.0}[ds]
        ax.set_xlim(0, xmax)
        ax.set_ylim({"fgv": 60, "enzler": 50, "iads": 20}[ds], 101)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, lw=1.5), Line2D([], [], color=ORANGE, lw=1.5), Line2D([], [], color=GRAY, lw=1.1, ls=(0, (4, 2))),
          Line2D([], [], color=GRAY, marker="*", ls="none", ms=8)]
    ls = ["Adaptive, 8 sounds", "Fixed form, 8 sounds", "Full set, posterior from all first ratings (Enzler)", "Full set"]
    hs += [Line2D([], [], color=INK2, marker=mk, ls="none", ms=5) for mk in ["o", "s", "D"]]
    ls += ["$w$ = 1 ($c$ = .5)", "$w$ = 2 ($c$ = 1/3)", "$w$ = 4 ($c$ = .2)"]   # APA: no leading zero for probabilities
    fig.legend(hs, ls, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.4)
    save(fig, "fig6")


if __name__ == "__main__":
    for f in [fig1, fig2, fig3, fig4, fig5, fig6]:
        f()
        print("done", f.__name__)
