"""Rebuild the paper's tables and figures, and the README figure, from the saved output in results/."""
import re
from pathlib import Path

import numpy as np

from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DIVERGE, DOT, FAINT, FULL, GREEN, GREY, INK,
                      LIGHT, ORANGE, RUSTS, clean, dot, label, panel, plt, rows, save)

ROOT = Path(__file__).resolve().parents[1]
RES, TAB, FIG = ROOT / "results", ROOT / "paper" / "tables", ROOT / "paper" / "figs"
CELLS = [("iid gauss", "i.i.d. Gaussian"), ("AR(0.90) gauss", "Persistent, AR(0.90)"),
         ("t(3) iid", "Heavy tails, t(3)"), ("GARCH", "GARCH"), ("MIX all four", "Mixture of all four")]
NUM = r"[+-]?\d+\.\d+"


def read(name):
    return (RES / name).read_text(encoding="utf-8")


def turn8():
    cost_part, diff_part = read("turn8.txt").split("PAIRED")
    costs, diffs = {}, {}
    for key, _ in CELLS:
        row = next(l for l in cost_part.splitlines() if l.strip().startswith(key))
        costs[key] = [float(a) for a, _ in re.findall(rf"({NUM})\+/-({NUM})", row)]
        row = next(l for l in diff_part.splitlines() if l.strip().startswith(key))
        diffs[key] = [(float(d), float(t)) for d, t in re.findall(rf"({NUM}) t=\s*({NUM})", row)]
        assert len(costs[key]) == 4 and len(diffs[key]) == 3, key
    return costs, diffs


def turn7():
    out = {}
    for tag in ("(neither)", "(persist)", "(tails only)", "(both)"):
        row = next(l for l in read("turn7.txt").splitlines() if tag in l and "+/-" in l)
        out[tag] = [float(a) for a, _ in re.findall(rf"({NUM})\+/-({NUM})", row)][:2]
    return out


def turn5():
    text = read("turn5.txt").split("GATES 1-3")[0]
    out = {}
    for key in ("iid", "AR(0.90)", "GARCH(.08,.90)", "t(3)"):
        row = next(l for l in text.splitlines() if l.strip().startswith(key + " "))
        out[key] = [float(p) for p in re.findall(r"(\d+\.\d+)%", row)][:2]
        assert len(out[key]) == 2, row
    return out


def selection():
    """Coverage for an asset fixed in advance, and for the lowest-variance asset."""
    return [float(v) for v in re.findall(r"(\d+\.\d)%", read("optimizers_curse.txt"))]


def loss():
    """Expected cost of the certificate and of the naive rule for each prior and cost ratio."""
    out = {}
    for line in read("loss.txt").split("CONTROL")[1].splitlines():
        v = line.split()
        if v and v[-1] in ("naive", "cert"):
            out[float(v[0]), int(v[1])] = float(v[2]), float(v[3])
    assert len(out) == 20
    return out


def write(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tables(costs, diffs, two):
    tex = {"i.i.d. Gaussian": r"i.i.d.\ Gaussian", "Persistent, AR(0.90)": "Persistent",
           "Heavy tails, t(3)": "Heavy tails", "Mixture of all four": "Mixture"}
    rows = [r"\begin{tabular}{@{}lcccc@{}}\toprule",
            r" & Certificate & H-CLUB & Robust & Naive\\\midrule"]
    for key, name in CELLS:
        rows.append(tex.get(name, name) + " & " + " & ".join(f"{c:.3f}" for c in costs[key]) + r"\\")
    rows += [r"\midrule", r"\multicolumn{5}{l}{\emph{Certificate minus alternative ($t$)}}\\"]
    for key, name in CELLS:
        cells = [f"${d:+.3f}$\\,(${t:.1f}$)" for d, t in diffs[key]]
        rows.append(tex.get(name, name) + " & " + " & ".join(["", *cells]) + r"\\")
    write("cost.tex", rows + [r"\bottomrule\end{tabular}"])

    label = {"(neither)": "Neither", "(persist)": r"Persistence, $\phi=0.90$",
             "(tails only)": r"Heavy tails, $t(3)$", "(both)": "Both"}
    rows = [r"\begin{tabular}{lccc}\toprule", r" & Certificate & Naive & Advantage\\\midrule"]
    rows += [f"{label[k]} & {c:.3f} & {n:.3f} & {n - c:.3f}" + r"\\" for k, (c, n) in two.items()]
    write("two_by_two.tex", rows + [r"\bottomrule\end{tabular}"])


def minus(v):
    return f"{v:+.3f}".replace("-", "\u2212")


def selection_experiment():
    """The draws behind the coverage numbers: same seed and order as optimizers_curse.py (simulated)."""
    from optimizers_curse import N, P, REPS
    rng = np.random.default_rng(20261222)
    for _ in range(REPS):                       # the fixed-asset run comes first and consumes these draws
        rng.standard_normal((N, P))
    var, se, example = np.empty((REPS, P)), np.empty((REPS, P)), None
    for r in range(REPS):
        x = rng.standard_normal((N, P))
        x -= x.mean(axis=0)
        s = x ** 2
        var[r], se[r] = s.mean(axis=0), s.std(axis=0, ddof=1) / np.sqrt(N)
        if r == 0:
            example = var[0].copy(), se[0].copy()
    return var, se, example


def selection_figure(chosen):
    """What choosing on the same data does to an interval."""
    var, se, (v1, s1) = selection_experiment()
    reps, p = var.shape
    z = 1.959964
    fig = plt.figure(figsize=(FULL, 2.35))
    a = fig.add_axes([.062, .175, .375, .72])
    b = fig.add_axes([.515, .175, .2, .72])
    c = fig.add_axes([.79, .175, .2, .72])

    order = np.argsort(v1)
    a.axhline(1, color=INK, lw=.7, ls=DASH)
    for k, j in enumerate(order, 1):
        miss = abs(v1[j] - 1) > z * s1[j]
        color = ORANGE if k == 1 else (RUSTS[0] if miss else BLUES[1])
        a.plot([k, k], [v1[j] - z * s1[j], v1[j] + z * s1[j]], color=color, lw=2.2 if k == 1 else 1.3, solid_capstyle="butt")
        dot(a, k, v1[j], ORANGE if k == 1 else (RUSTS[2] if miss else BLUES[3]), size=4.6 if k == 1 else 2.6)
    k_min = v1[order[0]]
    a.annotate("the one picked:\nits interval ends below 1" if k_min + z * s1[order[0]] < 1 else "the one picked",
               (1.3, k_min), (6, .36), color=ORANGE, fontsize=7.2, va="center",
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=.6, shrinkA=1, shrinkB=3))
    label(a, 1.2, 1.3, "true variance of every asset", ha="left", va="bottom")
    a.set_xlim(0, p + 1)
    a.set_ylim(.2, 2.05)
    a.set_xticks([1, 10, 20, 30, 40])
    a.set_xlabel("assets of one simulated sample, lowest estimate first")
    a.set_ylabel("estimated variance, 95% interval")
    clean(a)
    panel(a, "a", "One sample: 40 assets, all alike", dx=-.02)

    bins = np.linspace(.2, 1.8, 65)
    for data, fill, edge, name, at, ha in ((var[:, 0], BAND_BLUE, BLUE, "an asset fixed\nin advance", (1.17, 2.5), "left"),
                                          (var.min(axis=1), BAND_ORANGE, ORANGE, "the lowest\nof 40", (.56, 4.0), "right")):
        h, _ = np.histogram(data, bins=bins, density=True)
        b.stairs(h, bins, fill=True, color=fill)
        b.stairs(h, bins, color=edge, lw=.9)
        label(b, *at, name, color=edge, ha=ha, va="center")
    b.axvline(1, color=INK, lw=.7, ls=DASH)
    b.set_xlim(.3, 1.75)
    b.set_ylim(0, None)
    b.set_yticks([])
    b.set_xlabel("estimated variance")
    clean(b)
    b.spines["left"].set_visible(False)
    panel(b, "b", "20,000 samples")

    ps = np.arange(1, p + 1)
    cover = []
    idx = np.arange(reps)
    for m in ps:
        j = var[:, :m].argmin(axis=1)
        cover.append(100 * np.mean(np.abs(var[idx, j] - 1) <= z * se[idx, j]))
    assert abs(cover[-1] - chosen[1]) < .06, (cover[-1], chosen)
    c.axhline(95, color=INK, lw=.7, ls=DASH)
    c.fill_between(ps, cover, 95, color=BAND_ORANGE, lw=0)
    c.plot(ps, cover, color=ORANGE)
    dot(c, [1, 40], [cover[0], cover[-1]], ORANGE, size=4.4)
    label(c, 2.2, cover[0] - 1, f"{cover[0]:.0f}%", color=ORANGE, va="top")
    label(c, 39.5, cover[-1] + 5, f"{cover[-1]:.1f}%", color=ORANGE, ha="right", va="bottom")
    label(c, 39, 97, "claimed 95%", ha="right", va="bottom")
    label(c, 25, 62, "coverage lost\nto selection", color=RUSTS[3], ha="center", va="center")
    c.set_xlim(0, 41)
    c.set_ylim(0, 108)
    c.set_xticks([1, 10, 20, 30, 40])
    c.set_yticks([0, 25, 50, 75, 100])
    c.set_xlabel("number of assets chosen from")
    c.set_ylabel("coverage (%)", labelpad=1)
    clean(c)
    panel(c, "c", "Coverage", dx=-.02)
    save(fig, "selection", FIG, ROOT / "figures/selection.png")


def summary(diffs, cov):
    """Coverage of a fixed query, and the certificate's cost against each alternative."""
    fig = plt.figure(figsize=(FULL, 2.3))
    a = fig.add_axes([.1, .185, .215, .69])
    b = fig.add_axes([.475, .185, .235, .69])
    c = fig.add_axes([.74, .185, .25, .69])

    names = ["i.i.d. Gaussian", "persistent", "GARCH", "heavy tails"]
    y = np.arange(4)[::-1].astype(float)
    kernel, boot = np.array(list(cov.values())).T
    a.axvline(95, color=INK, lw=.7, ls=DASH)
    a.axvspan(95, 100, color=LIGHT, lw=0, alpha=.6)
    for yi, k, v in zip(y, kernel, boot):
        a.plot([min(k, v), max(k, v)], [yi, yi], color=FAINT, lw=1.4)
        a.plot([v, 95], [yi, yi], color=FAINT, lw=.6, ls=DOT)
    dot(a, kernel, y, GREY, size=4.8, hollow=True, label="kernel s.e.")
    dot(a, boot, y, BLUE, size=4.8, label="block bootstrap")
    rows(a, names, y)
    a.set_xlim(60, 100)
    a.set_ylim(-.6, 3.6)
    a.set_xticks([60, 70, 80, 90, 95])
    a.legend(loc="lower left", bbox_to_anchor=(-.02, .0), handletextpad=.1, labelspacing=.2)
    clean(a, "x")
    a.set_xlabel("coverage of a nominal 95% interval (%)")
    panel(a, "a", "A fixed portfolio pair", dx=-.4)

    y = np.arange(len(CELLS))[::-1].astype(float)
    for ax, cols in ((b, [(2, ORANGE, "naive rule", 0)]), (c, [(0, BLUE, "vs H-CLUB", .17), (1, GREEN, "vs Robust H-CLUB", -.17)])):
        ax.axvspan(-1, 0, color=BAND_BLUE, lw=0, alpha=.45)
        ax.axvline(0, color=INK, lw=.7)
        for col, color, name, shift in cols:
            for yi, (key, _) in zip(y, CELLS):
                d, t = diffs[key][col]
                se = abs(d / t) if t else 0.0
                ax.plot([d - 1.96 * se, d + 1.96 * se], [yi + shift] * 2, color=color, lw=1.1)
                for end in (d - 1.96 * se, d + 1.96 * se):
                    ax.plot([end, end], [yi + shift - .09, yi + shift + .09], color=color, lw=.8)
                dot(ax, d, yi + shift, color, size=4.8, label=name if key == CELLS[0][0] else None)
                if ax is b:
                    label(ax, d, yi + .16, minus(d), color=ORANGE, ha="right" if abs(d) < .05 else "center", va="bottom")
        ax.set_ylim(-.6, len(CELLS) + (.25 if ax is c else -.1))
        clean(ax)
        ax.set_xlabel("cost difference (certificate minus other)")
    rows(b, ["i.i.d. Gaussian", "persistent", "heavy tails", "GARCH", "mixture"], y)
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    b.set_xlim(-.66, .07)
    c.set_xlim(-.2, .17)
    label(b, -.65, -.5, "certificate cheaper", color=BLUES[4], va="bottom")
    c.legend(loc="upper center", bbox_to_anchor=(.5, 1.06), ncol=2, handletextpad=.1, columnspacing=.8)
    panel(b, "b", "Against the naive rule", dx=-.3)
    panel(c, "c", "Against published intervals")
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def boundary(cost):
    """Where the certificate pays: every prior and cost ratio that was run."""
    from matplotlib.colors import TwoSlopeNorm
    priors, kappa = (.1, .3, .5, .7, .9), (1, 5, 20, 100)
    v = np.array([[100 * (1 - cost[p, k][0] / cost[p, k][1]) for k in kappa] for p in priors])
    fig = plt.figure(figsize=(COL, 2.05))
    ax = fig.add_axes([.165, .175, .815, .805])
    norm = TwoSlopeNorm(vmin=-45, vcenter=0, vmax=12)
    ax.pcolormesh(np.arange(5), np.arange(6), v, cmap=DIVERGE.reversed(), norm=norm, edgecolors="white", linewidth=1.4)
    for i in range(5):
        for j in range(4):
            val = v[i, j]
            ax.text(j + .5, i + .5, ("0%" if round(val) == 0 else f"{val:+.0f}%").replace("-", "\u2212"), ha="center", va="center", fontsize=7.6,
                    color="white" if val < -25 else INK)
    ax.set_xticks(np.arange(4) + .5, [str(k) for k in kappa])
    ax.set_yticks(np.arange(5) + .5, [f"{100 * p:.0f}%" for p in priors])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("cost of a false claim, in missed gains")
    ax.set_ylabel("candidates with no gain")
    save(fig, "boundary", FIG, ROOT / "figures/boundary.png")


if __name__ == "__main__":
    costs, diffs = turn8()
    tables(costs, diffs, turn7())
    chosen = selection()
    selection_figure(chosen)
    summary(diffs, turn5())
    boundary(loss())
    print("wrote paper/tables/*.tex, paper/figs/*.pdf and figures/summary.png")
