"""Decision cost of acceptance rules with tuned thresholds, and intervals by a bootstrap over markets.

A rule accepts a candidate when its statistic exceeds a threshold. The expected cost per decision is
pi0 * kappa * FPR + (1 - pi0) * (1 - TPR). The threshold is chosen on a random half of the markets
(calibration) and scored on the other half. Bootstrap draws resample markets and keep each market in
its half, so a market never sits on both sides.
"""
from __future__ import annotations

import numpy as np

import experiments as ex

PI0, KAPPA = 0.50, 20.0
SETTINGS = tuple((pi0, kappa) for pi0 in (0.3, 0.5, 0.7) for kappa in (5.0, 20.0, 100.0))  # asked for by the plan


def split_costs(stat, good, calib, counts, grid, pairs=((PI0, KAPPA),)):
    """Held-out cost for every row of counts (market multiplicities) and every (pi0, kappa) pair."""
    acc = (stat[:, None] > grid[None, :]).astype(float)
    g = good.astype(float)
    sides = []
    for half in (calib, ~calib):
        w = counts * half[None, :]
        tp = w @ (acc * g[:, None])
        fp = w @ (acc * (1 - g)[:, None])
        sides.append((tp, fp, (w @ g)[:, None], (w @ (1 - g))[:, None]))
    out = np.empty((len(pairs), counts.shape[0]))
    rows = np.arange(counts.shape[0])
    for i, (pi0, kappa) in enumerate(pairs):
        cost = [pi0 * (fp / np.maximum(1, neg)) * kappa + (1 - pi0) * (1 - tp / np.maximum(1, pos))
                for tp, fp, pos, neg in sides]
        out[i] = cost[1][rows, np.argmin(cost[0], axis=1)]
    return out


def bootstrap_counts(n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """First row: the data themselves. Further rows: multinomial market multiplicities."""
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1.0 / n), size=draws)]).astype(float)


def cell_costs(pools, columns, rules, materiality, splits, split_seed, draws, seed=11, pairs=((PI0, KAPPA),)):
    """Mean held-out cost of each rule over pools and splits, one row per (pi0, kappa) pair; the first
    column is the data, the rest are bootstrap draws."""
    rng = np.random.default_rng(seed)
    total = {r: 0.0 for r in rules}
    for p, a in enumerate(pools):
        col = {c: a[:, i] for i, c in enumerate(columns)}
        good = col["gain"] > materiality * col["bench_var"]
        counts = bootstrap_counts(len(a), draws, rng)
        for s in range(splits):
            order = np.random.default_rng(split_seed(p, s)).permutation(len(a))
            calib = np.zeros(len(a), bool)
            calib[order[: len(a) // 2]] = True
            for r in rules:
                grid = np.r_[np.quantile(col[r], np.linspace(0.0, 0.98, 45)), np.inf]   # inf rejects all
                total[r] = total[r] + split_costs(col[r], good, calib, counts, grid, pairs)
    return {r: v / (len(pools) * splits) for r, v in total.items()}


def interval(draws: np.ndarray) -> tuple[float, float]:
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


RULES = ("certificate", "hclub", "robust_hclub", "naive", "correlation", "sign")


def comparison_table(pools_by_cell, draws: int = 1000):
    """For each market cell: costs and certificate-minus-alternative gaps at (PI0, KAPPA), certificate minus
    naive at every other setting of the plan, all with 95% intervals."""
    out, gaps = {}, {}
    for i, (label, pools) in enumerate(pools_by_cell.items()):
        pairs = ((PI0, KAPPA), *SETTINGS)
        costs = cell_costs(pools, ex.COMPARISON_COLUMNS, RULES, ex.MATERIALITY, ex.SPLITS,
                           lambda p, s: 20260825 + 313 + 71 * p + s, draws, seed=11 + i, pairs=pairs)
        gap = costs["naive"] - costs["certificate"]
        gaps[label] = gap[0]
        out[label] = {"cost": {r: float(c[0, 0]) for r, c in costs.items()},
                      "difference": {r: (float(costs["certificate"][0, 0] - costs[r][0, 0]),
                                         *interval(costs["certificate"][0, 1:] - costs[r][0, 1:]))
                                     for r in RULES if r != "certificate"},
                      "settings": {pair: (float(-gap[j, 0]), *interval(-gap[j, 1:]),
                                          float(costs["certificate"][j, 0]), float(costs["naive"][j, 0]))
                                   for j, pair in enumerate(pairs) if j}}
    # persistence x tail weight: advantage over the naive rule, four of the six cells
    cells = ("iid gauss", "AR(0.90) gauss", "t(3) iid", "t(3) AR(0.90)")
    neither, persist, tails, both = (gaps[c] for c in cells)
    two = {c: (float(gaps[c][0]), *interval(gaps[c][1:])) for c in cells}
    inter = both - persist - tails + neither
    two["interaction"] = (float(inter[0]), *interval(inter[1:]))
    return out, two


def boundary_table(pool, priors=(0.1, 0.3, 0.5, 0.7, 0.9), kappas=(1, 5, 20, 100),
                   splits: int = 200, draws: int = 400, boot_splits: int = 20):
    """Saving of the certificate over the naive rule, percent of the naive cost, for every (pi0, kappa)."""
    gain, lcb, point = pool[:, 0], pool[:, 1], pool[:, 2]
    good = gain > 0.0
    pairs = [(p, k) for p in priors for k in kappas]
    levels = np.linspace(0.0, 1.0, 101)
    grids = {0: np.r_[-np.inf, np.quantile(lcb, levels)], 1: np.r_[-np.inf, np.quantile(point, levels)]}

    def run(counts, n_splits):
        total = np.zeros((2, len(pairs), counts.shape[0]))
        for s in range(n_splits):
            order = np.random.default_rng(20261224 + s).permutation(len(gain))
            calib = np.zeros(len(gain), bool)
            calib[order[: len(gain) // 2]] = True
            for j, stat in enumerate((lcb, point)):
                total[j] += split_costs(stat, good, calib, counts, grids[j], pairs)
        return total / n_splits

    mean = run(np.ones((1, len(gain))), splits)[:, :, 0]
    boot = run(bootstrap_counts(len(gain), draws, np.random.default_rng(17))[1:], boot_splits)
    out = {}
    for i, (p, k) in enumerate(pairs):
        cert, naive = mean[0, i], mean[1, i]
        lo, hi = interval(boot[1, i] - boot[0, i])          # naive minus certificate
        out[f"{p},{k}"] = {"certificate": float(cert), "naive": float(naive),
                           "saving_percent": float(100 * (1 - cert / naive)),
                           "clear": bool(lo > 0 or hi < 0)}
    out["share_without_gain"] = float(1 - good.mean())
    return out
