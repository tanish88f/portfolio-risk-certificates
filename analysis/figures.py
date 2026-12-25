"""The four figures of the paper. Exact curves come from horizon.py, simulated marks from results/."""
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

import horizon as hz
from figstyle import (BAND_BLUE, BAND_ORANGE, BLUE, BLUES, COL, DASH, DIVERGE, DOT, FAINT, FULL, GREEN, GREY,
                      INK, LIGHT, ORANGE, clean, dot, label, panel, plt, rows, save)

CELL_NAMES = {"iid gauss": "i.i.d. Gaussian", "AR(0.90) gauss": "persistent", "t(3) iid": "heavy tails",
              "t(3) AR(0.90)": "both", "GARCH": "GARCH", "MIX all four": "mixture"}


def principle(folder, sim, png=None):
    """(a) observations needed; (b) power for Gaussian returns; (c) the same for Student t(5)."""
    fig = plt.figure(figsize=(FULL, 2.36))
    a = fig.add_axes([.08, .17, .245, .73])
    b = fig.add_axes([.406, .17, .25, .73])
    c = fig.add_axes([.732, .17, .247, .73])

    rs = np.r_[np.linspace(0.0, 0.9, 19), 0.925, 0.95, 0.97, 0.98, 0.99]
    for red, color in ((0.05, BLUES[2]), (0.10, BLUE), (0.20, BLUES[0])):
        days = [hz.days_needed(lambda n, x=hz.rho(red, r): hz.test_power(n, x)) for r in rs]
        a.plot(rs, days, color=color)
        label(a, 0.02, days[0] * 1.13, f"{red:.0%} less variance", color=color, va="bottom")
    a.set_yscale("log")
    a.set_ylim(8, 4e4)
    for years, y in ((1, 252), (10, 2520)):
        a.axhline(y, color=FAINT, lw=.6, ls=DOT)
        label(a, 0.05 if years == 1 else 0.64, y * 1.07, f"{years} year" + ("s" if years > 1 else ""),
              color=GREY, ha="left", va="bottom")
    for r, dx, ha, f in ((0.5, -.03, "right", .72), (0.9, -.035, "right", .79)):
        d = hz.days_needed(lambda n: hz.test_power(n, hz.rho(0.1, r)))
        dot(a, r, d, BLUE, size=4.6)
        label(a, r + dx, d * f, f"{d:,} days", color=INK, ha=ha, va="center")
    a.set_xlim(0, 1.0)
    a.set_xticks([0, .25, .5, .75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    a.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"])
    a.set_xlabel("correlation of the two portfolios")
    a.set_ylabel("observations needed", labelpad=1)
    clean(a)
    panel(a, "a", "Days to believe a claim", dx=-.02)

    rh = hz.rho(0.1, 0.9)
    ns = np.r_[np.arange(5, 100, 5), np.arange(100, 1601, 4)]
    exact = [hz.test_power(int(n), rh) for n in ns]
    grid_b = np.r_[np.arange(5, 100, 5), np.arange(100, 1601, 50)]
    bound = [hz.bound_power(int(n), rh) for n in grid_b]
    signs = [hz.sign_power(int(n), rh) for n in ns]
    dots = [int(n) for n in sim["gauss"]["claim"]]
    for ax in (b, c):
        ax.axhline(.8, color=FAINT, lw=.6, ls=DOT)
        ax.set_xlim(0, 1600)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([0, 400, 800, 1200, 1600], ["0", "400", "800", "1,200", "1,600"])
        ax.set_xlabel("observations")
        clean(ax)
    b.plot(ns, exact, color=BLUE, lw=1.6)
    b.plot(grid_b, bound, color=INK, lw=.8, ls=DASH)
    b.plot(ns, signs, color=GREEN, lw=.8)
    dot(b, dots, [sim["gauss"]["claim"][str(n)]["test"] for n in dots], BLUE)
    dot(b, dots, [sim["gauss"]["claim"][str(n)]["sign"] for n in dots], GREEN)
    b.set_ylabel("probability of accepting", labelpad=1)
    label(b, 1590, .81, "80%", color=GREY, ha="right", va="bottom")
    b.legend(handles=[Line2D([], [], color=BLUE, lw=1.6, label="correlation test"),
                      Line2D([], [], color=INK, lw=.8, ls=DASH, label="bound for any rule"),
                      Line2D([], [], color=GREEN, lw=.8, label="sign count")],
             loc="lower right", handlelength=2.0)
    panel(b, "b", "Gaussian returns", dx=-.02)

    c.plot(ns, signs, color=GREEN, lw=.8)
    c.plot(ns, exact, color=BLUES[0], lw=.9, ls=DASH)
    stud = [sim["t5"]["claim"][str(n)]["studentised"] for n in dots]
    c.plot(dots, stud, color=BLUE, lw=1.0)
    dot(c, dots, stud, BLUE, hollow=True)
    dot(c, dots, [sim["t5"]["claim"][str(n)]["sign"] for n in dots], GREEN)
    c.legend(handles=[Line2D([], [], color=BLUES[0], lw=.9, ls=DASH, label="test, Gaussian case"),
                      Line2D([], [], color=BLUE, lw=1.0, marker="o", ms=4.2, mfc="white", mec=BLUE,
                             label="studentized mean score"),
                      Line2D([], [], color=GREEN, lw=.8, label="sign count")],
             loc="lower right", handlelength=2.0)
    panel(c, "c", "Student t(5) returns", dx=-.02)
    save(fig, "principle", folder, png)


def selection(folder, var, se, exact_normal, png=None):
    """One sample of 40 identical assets, the estimates over all samples, coverage against p."""
    reps, p = var.shape
    z = hz.Z95
    v1, s1 = var[0], se[0]
    fig = plt.figure(figsize=(FULL, 2.3))
    a = fig.add_axes([.062, .175, .375, .72])
    b = fig.add_axes([.515, .175, .2, .72])
    c = fig.add_axes([.79, .175, .2, .72])

    order = np.argsort(v1)
    a.axhline(1, color=INK, lw=.7, ls=DASH)
    for k, j in enumerate(order, 1):
        miss = abs(v1[j] - 1) > z * s1[j]
        color = ORANGE if (k == 1 or miss) else BLUES[0]
        a.plot([k, k], [v1[j] - z * s1[j], v1[j] + z * s1[j]], color=color, lw=2.6 if k == 1 else 1.2,
               solid_capstyle="butt")
        dot(a, k, v1[j], color if not (k > 1 and not miss) else BLUES[1], size=4.6 if k == 1 else 2.6)
    low = v1[order[0]]
    a.annotate("the one picked:\nits interval ends below 1" if low + z * s1[order[0]] < 1 else "the one picked",
               (1.3, low), (6, .36), color=ORANGE, fontsize=7.2, va="center",
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=.6, shrinkA=1, shrinkB=3))
    label(a, 1.2, 1.3, "true variance of every asset is 1", ha="left", va="bottom")
    a.set_xlim(0, p + 1)
    a.set_ylim(.2, 2.05)
    a.set_xticks([1, 10, 20, 30, 40])
    a.set_xlabel("assets of one simulated sample, lowest estimate first")
    a.set_ylabel("estimated variance, 95% interval")
    clean(a)
    panel(a, "a", "One sample of 40 assets", dx=-.02)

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
    panel(b, "b", f"{reps:,} samples")

    ps = np.arange(1, p + 1)
    idx = np.arange(reps)
    exact_chi2 = [100 * hz.selection_exact_interval(int(m)) for m in ps]
    c.axhline(95, color=INK, lw=.7, ls=DASH)
    c.plot(ps, exact_chi2, color=ORANGE, lw=1.0, ls=DASH)
    c.plot(ps, 100 * exact_normal, color=ORANGE)
    marks = [1, 2, 5, 10, 20, 30, 40]
    sim = []
    for m in marks:
        j = var[:, :m].argmin(axis=1)
        sim.append(100 * np.mean(np.abs(var[idx, j] - 1) <= z * se[idx, j]))
    dot(c, marks, sim, ORANGE, size=3.8)
    label(c, 39.5, exact_chi2[-1] + 3, "exact interval", color=ORANGE, ha="right", va="bottom")
    label(c, 39.5, 100 * exact_normal[-1] + 5, "normal interval", color=ORANGE, ha="right", va="bottom")
    label(c, 40, 97, "claimed 95%", ha="right", va="bottom")
    c.set_xlim(0, 41)
    c.set_ylim(0, 108)
    c.set_xticks([1, 10, 20, 30, 40])
    c.set_yticks([0, 25, 50, 75, 100])
    c.set_xlabel("number of assets chosen from")
    c.set_ylabel("coverage (%)", labelpad=1)
    clean(c)
    panel(c, "c", "Coverage", dx=-.02)
    save(fig, "selection", folder, png)


def simulations(folder, coverage, table, png=None):
    """Coverage of a fixed pair, and the certificate's cost against each other rule."""
    fig = plt.figure(figsize=(FULL, 2.3))
    a = fig.add_axes([.1, .185, .215, .69])
    b = fig.add_axes([.475, .185, .235, .69])
    c = fig.add_axes([.74, .185, .25, .69])

    names = ["i.i.d. Gaussian", "persistent", "GARCH", "heavy tails"]
    y = np.arange(4)[::-1].astype(float)
    kernel, boot = 100 * np.array([coverage[k] for k in ("i.i.d. Gaussian", "AR(0.90)", "GARCH", "t(3)")]).T
    a.axvline(95, color=INK, lw=.7, ls=DASH)
    a.axvspan(95, 100, color=LIGHT, lw=0, alpha=.6)
    for yi, k, v in zip(y, kernel, boot):
        a.plot([min(k, v), max(k, v)], [yi, yi], color=FAINT, lw=1.4)
        a.plot([max(k, v), 95], [yi, yi], color=FAINT, lw=.6, ls=DOT)
    dot(a, kernel, y, GREY, size=4.8, hollow=True, label="kernel s.e.")
    dot(a, boot, y, BLUE, size=4.8, label="block bootstrap")
    rows(a, names, y)
    a.set_xlim(70, 100)
    a.set_ylim(-.6, 3.6)
    a.set_xticks([70, 80, 90, 95])
    a.legend(loc="upper left", bbox_to_anchor=(-.04, 1.03), handletextpad=.1, labelspacing=.2)
    clean(a, "x")
    a.set_xlabel("coverage of a nominal 95% interval (%)")
    panel(a, "a", "A fixed portfolio pair", dx=-.4)

    cells = list(table)
    y = np.arange(len(cells))[::-1].astype(float)
    for ax, series in ((b, [("naive", ORANGE, "o", False, "naive rule", 0.0)]),
                       (c, [("hclub", GREY, "o", False, "H-CLUB", .17),
                            ("robust_hclub", GREY, "s", True, "Robust H-CLUB", -.17)])):
        ax.axvspan(-1, 0, color=BAND_BLUE, lw=0, alpha=.45)
        ax.axvline(0, color=INK, lw=.7)
        for rule, color, marker, hollow, name, shift in series:
            for yi, key in zip(y, cells):
                d, lo, hi = table[key]["difference"][rule]
                ax.plot([lo, hi], [yi + shift] * 2, color=color, lw=1.1)
                for end in (lo, hi):
                    ax.plot([end, end], [yi + shift - .09, yi + shift + .09], color=color, lw=.8)
                dot(ax, d, yi + shift, color, size=4.6, hollow=hollow, marker=marker,
                    label=name if key == cells[0] else None)
        ax.set_ylim(-.6, len(cells) + (.25 if ax is c else -.1))
        clean(ax)
        ax.set_xlabel("certificate minus other rule, cost")
    rows(b, [CELL_NAMES[k] for k in cells], y)
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    lows = [table[k]["difference"]["naive"][1] for k in cells]
    b.set_xlim(min(lows) - .03, .08)
    span = max(max(abs(table[k]["difference"][r][1]), abs(table[k]["difference"][r][2]))
               for k in cells for r in ("hclub", "robust_hclub"))
    c.set_xlim(-span - .02, span + .02)
    label(b, min(lows) - .02, -.5, "certificate cheaper", color=BLUE, va="bottom")
    c.legend(loc="upper center", bbox_to_anchor=(.5, 1.06), ncol=2, handletextpad=.1, columnspacing=.8)
    panel(b, "b", "Against the naive rule", dx=-.3)
    panel(c, "c", "Against published intervals")
    save(fig, "simulations", folder, png)


def boundary(folder, table, png=None):
    """Saving of the certificate over the naive rule for each share of worthless candidates and cost ratio."""
    priors, kappas = (.1, .3, .5, .7, .9), (1, 5, 20, 100)
    v = np.array([[table[f"{p},{k}"]["saving_percent"] for k in kappas] for p in priors])
    fig = plt.figure(figsize=(COL, 2.05))
    ax = fig.add_axes([.165, .175, .815, .805])
    bound = max(1.0, np.abs(v).max())
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
    ax.pcolormesh(np.arange(5), np.arange(6), v, cmap=DIVERGE.reversed(), norm=norm, edgecolors="white",
                  linewidth=1.4)
    for i, p in enumerate(priors):
        for j, k in enumerate(kappas):
            val = v[i, j]
            text = "0%" if round(val) == 0 else f"{val:+.0f}%".replace("-", "\u2212")
            clear = table[f"{p},{k}"]["clear"]
            dark = abs(val) > .6 * bound
            color = ("white" if dark else INK) if clear else ("#d9d9d9" if dark else "#7a7a7a")
            ax.text(j + .5, i + .5, text, ha="center", va="center", fontsize=7.6, color=color,
                    fontstyle="normal" if clear else "italic")
    ax.set_xticks(np.arange(4) + .5, [str(k) for k in kappas])
    ax.set_yticks(np.arange(5) + .5, [f"{100 * p:.0f}%" for p in priors])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("cost of a false claim, in missed gains")
    ax.set_ylabel("candidates with no gain")
    save(fig, "boundary", folder, png)
