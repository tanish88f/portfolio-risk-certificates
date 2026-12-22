"""Rebuild the paper's tables and the README figure from the saved output in results/."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, TAB, FIG = ROOT / "results", ROOT / "paper" / "tables", ROOT / "figures"
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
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


def write(name, lines):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def tables(costs, diffs, two, cov):
    tex = {"i.i.d. Gaussian": r"i.i.d.\ Gaussian", "Persistent, AR(0.90)": r"AR(1), $\phi=0.90$",
           "Heavy tails, t(3)": r"Student-$t$, 3 d.f."}
    rows = [r"\begin{tabular}{lcccc}\toprule",
            r" & Certificate & H-CLUB & Robust H-CLUB & Naive\\\midrule"]
    for key, name in CELLS:
        rows.append(tex.get(name, name) + " & " + " & ".join(f"{c:.3f}" for c in costs[key]) + r"\\")
    rows += [r"\midrule", r"\multicolumn{5}{l}{\emph{Certificate minus alternative ($t$)}}\\"]
    for key, name in CELLS:
        cells = [f"${d:+.3f}$ (${t:.1f}$)" for d, t in diffs[key]]
        rows.append(tex.get(name, name) + " & & " + " & ".join(cells) + r"\\")
    write("cost.tex", rows + [r"\bottomrule\end{tabular}"])

    label = {"(neither)": "Neither", "(persist)": r"Persistence, $\phi=0.90$",
             "(tails only)": r"Heavy tails, $t(3)$", "(both)": "Both"}
    rows = [r"\begin{tabular}{lccc}\toprule", r" & Certificate & Naive & Advantage\\\midrule"]
    rows += [f"{label[k]} & {c:.3f} & {n:.3f} & {n - c:.3f}" + r"\\" for k, (c, n) in two.items()]
    write("two_by_two.tex", rows + [r"\bottomrule\end{tabular}"])

    label = {"iid": r"i.i.d.\ Gaussian", "AR(0.90)": r"AR(1), $\phi=0.90$",
             "GARCH(.08,.90)": "GARCH(0.08, 0.90)", "t(3)": r"Student-$t$, 3 d.f."}
    rows = [r"\begin{tabular}{lcc}\toprule", r"Data & Kernel standard error & Block bootstrap\\\midrule"]
    rows += [f"{label[k]} & {a:.1f}" + r"\% & " + f"{b:.1f}" + r"\%\\" for k, (a, b) in cov.items()]
    write("coverage.tex", rows + [r"\bottomrule\end{tabular}"])


def figure(diffs):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    y = np.arange(len(CELLS))[::-1]
    for ax, col, colour, title in ((axes[0], 2, ORANGE, "Certificate minus naive rule"),
                                   (axes[1], 0, BLUE, "Certificate minus H-CLUB (published 2015)")):
        for yi, (key, _) in zip(y, CELLS):
            d, t = diffs[key][col]
            se = abs(d / t) if t else 0.0
            ax.plot([d - 1.96 * se, d + 1.96 * se], [yi, yi], color=colour, lw=2, solid_capstyle="round")
            ax.plot(d, yi, "o", color=colour, ms=8, mec="white", mew=1.5)
            ax.text(d, yi + 0.2, f"{d:+.3f}".replace("-", "\u2212"), ha="center", va="bottom", fontsize=9.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlim(-0.64, 0.16)
        ax.set_ylim(-0.5, len(CELLS) - 0.35)
        ax.set_yticks(y, [n for _, n in CELLS])
        ax.set_title(title, loc="left", fontsize=11, pad=10)
        ax.set_xlabel("difference in expected cost (left of zero: certificate cheaper)", fontsize=9, color=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=MUTED, labelsize=9.5)
        ax.tick_params(axis="y", colors=INK)
    fig.tight_layout(w_pad=2.5)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "summary.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    costs, diffs = turn8()
    tables(costs, diffs, turn7(), turn5())
    figure(diffs)
    print("wrote paper/tables/*.tex and figures/summary.png")
