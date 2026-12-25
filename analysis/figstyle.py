"""Shared look of the figures: vector PDFs at the paper's true width, set in the paper's type.

One colour per object: blue = tests of the paired score, green = sign count, orange = the naive use
of the data, grey = published comparators, black = limits that no rule can pass.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COL, FULL = 3.39, 7.0                                   # column and text width of the paper, in inches
INK, FAINT, GRID, GREY, LIGHT = "#141414", "#b9bcc0", "#ececee", "#8d9298", "#e4e6e9"
BLUE, ORANGE, GREEN = "#1f5fa8", "#c8501e", "#1f7556"
BLUES = ("#8fb0da", "#4a82c0", "#12406f")               # light to dark
BAND_BLUE, BAND_ORANGE = "#dbe6f3", "#f6e0d4"
DASH, DOT = (0, (4, 2.2)), (0, (1, 1.6))
DIVERGE = LinearSegmentedColormap.from_list("diverge", ["#12406f", "#6d98cb", "#f4f4f2", "#e08d62", "#8a3209"])

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#3c3f43", "axes.linewidth": 0.6, "lines.linewidth": 1.25, "lines.solid_capstyle": "round",
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.5, "pdf.fonttype": 42,
    "figure.dpi": 150, "savefig.pad_inches": 0.02,
})


def clean(ax, grid=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)


def panel(ax, letter, title="", dx=0.0, pad=5):
    ax.set_title(f"({letter})  {title}", loc="left", pad=pad, x=dx, color=INK)


def dot(ax, x, y, color, size=4.2, hollow=False, marker="o", **kw):
    face, edge, width = ("white", color, 0.9) if hollow else (color, "white", 0.5)
    return ax.plot(x, y, marker, ms=size, mfc=face, mec=edge, mew=width, ls="none", **kw)[0]


def label(ax, x, y, text, color=INK, **kw):
    """Direct label next to a curve, with a thin white halo so it can sit on lines."""
    import matplotlib.patheffects as pe
    kw.setdefault("fontsize", 7.2)
    return ax.text(x, y, text, color=color, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], **kw)


def save(fig, name, folder, png=None):
    """PDF for the paper (no date, so that reruns give the same bytes); PNG when the README shows it."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(folder) / f"{name}.pdf", metadata={"CreationDate": None})
    if png:
        Path(png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=260, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def rows(ax, names, y):
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0, pad=3)
