"""Rebuild the paper's tables and figures, and the README figure, from the saved output in results/."""
import re
from pathlib import Path

import numpy as np

from figstyle import BLUE, BLUES, COL, DASH, FULL, GREEN, GREY, INK, LIGHT, ORANGE, clean, dot, panel, plt, save
from figstyle import rows as names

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


def summary(diffs, cov, chosen):
    """Coverage with and without selection, and the paired differences in cost."""
    fig = plt.figure(figsize=(FULL, 2.45))
    a, b, c = fig.add_axes([.115, .2, .215, .66]), fig.add_axes([.485, .2, .21, .66]), fig.add_axes([.735, .2, .255, .66])

    label = ["i.i.d. Gaussian", "persistent", "GARCH", "heavy tails"]
    y = np.array([6.6, 5.6, 4.6, 3.6])
    a.axvline(95, color=INK, lw=.8, ls=DASH)
    kernel, boot = np.array(list(cov.values())).T
    a.hlines(y, kernel, boot, color=LIGHT, lw=2.6)
    dot(a, kernel, y, GREY)
    dot(a, boot, y, BLUE)
    dot(a, chosen, [1.5, .5], ORANGE)
    a.text(87, 1.5, "91.7", ha="right", va="center", fontsize=7)
    a.text(12, .5, "6.7", ha="left", va="center", fontsize=7)
    names(a, label + ["fixed asset", "lowest-variance\nasset of 40"], list(y) + [1.5, .5])
    a.axhline(2.55, color="#c4c8cd", lw=.6)
    a.text(1, 2.62, "one asset, same data", fontsize=6.6, va="bottom")
    a.text(1, 7.15, "portfolio pair", fontsize=6.6, va="bottom")
    a.text(kernel[1] - 4, y[1], "kernel", ha="right", va="center", fontsize=6.6)
    a.text(boot[1] - 1, y[1] + .32, "bootstrap", ha="right", va="bottom", fontsize=6.6)
    a.set_xlim(0, 104)
    a.set_ylim(-.1, 7.8)
    a.set_xticks([0, 50, 95])
    clean(a, "x")
    a.set_xlabel("coverage of a 95% interval (%)")
    panel(a, "a", "Coverage", x=-.5)

    y = np.arange(len(CELLS))[::-1].astype(float)
    for ax, cols in ((b, [(2, ORANGE, "naive rule", 0)]), (c, [(0, BLUE, "H-CLUB", .17), (1, GREEN, "Robust H-CLUB", -.17)])):
        ax.axvline(0, color=INK, lw=.8)
        for col, color, name, shift in cols:
            for yi, (key, _) in zip(y, CELLS):
                d, t = diffs[key][col]
                se = abs(d / t) if t else 0.0
                ax.plot([d - 1.96 * se, d + 1.96 * se], [yi + shift] * 2, color=color, lw=1.6, alpha=.45)
                dot(ax, d, yi + shift, color, label=name if key == CELLS[0][0] else None)
                if ax is b:
                    near = abs(d) < .05
                    ax.text(d - .07 if near else d, yi if near else yi + .2, minus(d), ha="right" if near else "center",
                            va="center" if near else "bottom", fontsize=7)
        ax.set_ylim(-.6, len(CELLS) + .05)
        clean(ax, "x")
        ax.set_xlabel("difference in expected cost")
    names(b, ["i.i.d. Gaussian", "persistent", "heavy tails", "GARCH", "mixture"], y)
    c.set_yticks([])
    b.set_xlim(-.66, .1)
    c.set_xlim(-.23, .17)
    c.legend(loc="upper left", bbox_to_anchor=(-.04, 1.045), ncol=2, handletextpad=.1, columnspacing=1)
    panel(b, "b", "Certificate vs naive rule", x=-.42)
    panel(c, "c", "Certificate vs published intervals")
    save(fig, "summary", FIG, ROOT / "figures/summary.png")


def boundary(cost):
    """Where the certificate pays, as the cost of a false claim grows."""
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    fig.subplots_adjust(.135, .19, .985, .97)
    kappa = [1, 5, 20, 100]
    x = np.arange(4)
    ax.axhline(0, color=INK, lw=.8)
    for prior, color in zip((.1, .3, .5, .7, .9), ("#cfe2fa",) + BLUES):
        v = [100 * (1 - cost[prior, k][0] / cost[prior, k][1]) for k in kappa]
        ax.plot(x, v, color=color, marker="o", ms=4.4, mec="white", mew=.7, label=f"{100 * prior:.0f}%")
    ax.legend(title="candidates with no gain", title_fontsize=7, loc="lower right", bbox_to_anchor=(1.02, -.03), ncol=3,
              columnspacing=1, handletextpad=.5)
    ax.set_xticks(x, [str(k) for k in kappa])
    ax.set_xlim(-.15, 3.1)
    ax.set_ylim(-48, 7)
    ax.set_xlabel("cost of a false claim, relative to a missed gain")
    ax.set_ylabel("cost saved by certificate (%)")
    clean(ax)
    save(fig, "boundary", FIG)


if __name__ == "__main__":
    costs, diffs = turn8()
    tables(costs, diffs, turn7())
    summary(diffs, turn5(), selection())
    boundary(loss())
    print("wrote paper/tables/*.tex, paper/figs/*.pdf and figures/summary.png")
