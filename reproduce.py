"""Rebuild the tables and figures of the paper and check the numbers it quotes.

    python reproduce.py          from the saved simulation arrays in results/ (a few minutes)
    python reproduce.py --slow   first rerun the simulations that wrote those arrays

Everything is simulated from fixed seeds; there is no external data. Exit status 1 if a check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))

import numpy as np                                       # noqa: E402

import decisions as dc                                   # noqa: E402
import experiments as ex                                 # noqa: E402
import figures as fg                                     # noqa: E402
import horizon as hz                                     # noqa: E402

RESULTS, TABLES, FIGS = ROOT / "results", ROOT / "paper" / "tables", ROOT / "paper" / "figs"
REDUCTIONS, CORRELATIONS = (0.05, 0.10, 0.20), (0.5, 0.9, 0.99)
CELL_LABELS = {"iid gauss": r"i.i.d.\ Gaussian", "AR(0.90) gauss": "Persistent", "t(3) iid": "Heavy tails",
               "t(3) AR(0.90)": "Both", "GARCH": "GARCH", "MIX all four": "Mixture"}


def simulate() -> None:
    write = lambda name, value: (RESULTS / name).write_text(json.dumps(value, indent=1) + "\n",
                                                            encoding="utf-8", newline="\n")
    write("coverage.json", ex.coverage())
    write("horizon_simulation.json", ex.horizon_simulation())
    ex.save_pools(RESULTS / "comparison_markets.npz", ex.generate_comparison(), ex.COMPARISON_COLUMNS)
    ex.save_table(RESULTS / "boundary_markets.csv", ex.boundary_pool(), ex.BOUNDARY_COLUMNS)


def days_table() -> dict:
    rows = {}
    for red in REDUCTIONS:
        for r in CORRELATIONS:
            rho = hz.rho(red, r)
            rows[red, r] = (rho, hz.days_needed(lambda n: hz.test_power(n, rho)),
                            hz.days_needed(lambda n: hz.bound_power(n, rho)), hz.sign_days_needed(rho))
    return rows


def write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_tables(days: dict, costs: dict, two: dict) -> None:
    lines = [r"\begin{tabular}{@{}lccrrr@{}}\toprule",
             r"Reduction & $r$ & $\rho$ & Test & Any rule & Signs\\\midrule"]
    for red in REDUCTIONS:
        for r in CORRELATIONS:
            rho, test, bound, sign = days[red, r]
            head = f"{100 * red:.0f}\\%" if r == CORRELATIONS[0] else ""
            lines.append(f"{head} & {r} & {rho:.3f} & {test:,} & {bound:,} & {sign:,}\\\\")
        lines.append(r"\addlinespace" if red != REDUCTIONS[-1] else r"\bottomrule\end{tabular}")
    write(TABLES / "days.tex", lines)

    rules = ("certificate", "hclub", "robust_hclub", "naive", "correlation", "sign")
    lines = [r"\begin{tabular}{@{}lcccccc@{}}\toprule",
             r" & Cert. & H-CLUB & Robust & Naive & Test$^\ast$ & Signs$^\ast$\\\midrule"]
    for cell, label in CELL_LABELS.items():
        lines.append(label + " & " + " & ".join(f"{costs[cell]['cost'][x]:.3f}" for x in rules) + r"\\")
    write(TABLES / "cost.tex", lines + [r"\bottomrule\end{tabular}"])

    lines = [r"\begin{tabular}{@{}lccc@{\hspace{14pt}}ccc@{\hspace{14pt}}ccc@{}}\toprule",
             r" & \multicolumn{3}{c}{$\pi_0=0.3$} & \multicolumn{3}{c}{$\pi_0=0.5$} & \multicolumn{3}{c}{$\pi_0=0.7$}\\",
             r"Returns, $\kappa$ & 5 & 20 & 100 & 5 & 20 & 100 & 5 & 20 & 100\\\midrule"]
    for cell, label in CELL_LABELS.items():
        entries = [f"${-d:+.3f}{'^{\\ast}' if lo > 0 or hi < 0 else ''}$" for d, lo, hi, *_ in
                   (costs[cell]["settings"][pair] for pair in dc.SETTINGS)]
        lines.append(label + " & " + " & ".join(entries) + r"\\")
    write(TABLES / "sensitivity.tex", lines + [r"\bottomrule\end{tabular}"])

    lines = [r"\begin{tabular}{@{}lccc@{}}\toprule",
             r" & Certificate & Naive & Naive minus certificate\\\midrule"]
    signed = lambda t: f"${t[0]:+.3f}$ $[{t[1]:+.3f},\\,{t[2]:+.3f}]$"
    for cell, label in (("iid gauss", "Neither"), ("AR(0.90) gauss", "Persistent"),
                        ("t(3) iid", "Heavy tails"), ("t(3) AR(0.90)", "Both")):
        c = costs[cell]["cost"]
        lines.append(f"{label} & {c['certificate']:.3f} & {c['naive']:.3f} & {signed(two[cell])}\\\\")
    lines += [r"\midrule", r"\multicolumn{3}{@{}l}{Interaction} & " + signed(two["interaction"]) + r"\\"]
    write(TABLES / "two_by_two.tex", lines + [r"\bottomrule\end{tabular}"])


HEADLINES = [  # (what the paper says, key, value as quoted, tolerance)
    ("days, 10% reduction, correlation 0.9, exact test", "days/0.1/0.9/test", 427, 0),
    ("days, same, any rule", "days/0.1/0.9/bound", 424, 0),
    ("days, 10% reduction, correlation 0.5, exact test", "days/0.1/0.5/test", 1674, 0),
    ("days, same, any rule", "days/0.1/0.5/bound", 1670, 0),
    ("sum-difference correlation at 0.9 (10%)", "rho/0.1/0.9", 0.12, 0.005),
    ("size of the Gaussian test under t(5), per cent", "t5_limit_size", 17.0, 0.5),
    ("normal interval, one asset, per cent", "selection/normal/1", 91.8, 0.05),
    ("normal interval, lowest of 40, per cent", "selection/normal/40", 6.9, 0.05),
    ("exact interval, lowest of 40, per cent", "selection/exact/40", 36.3, 0.05),
    ("chance of a positive limit among 100 null candidates", "screen100", 0.920, 0.0005),
    ("share of overlapping 21-day windows, per cent", "overlap21", 7.0, 0.5),
    ("of 9 settings, certificate cheaper, persistent", "count/AR(0.90) gauss/certificate_cheaper", 6, 0),
    ("of 9 settings, certificate cheaper, t(3)", "count/t(3) iid/certificate_cheaper", 8, 0),
    ("of 9 settings, certificate cheaper, mixture", "count/MIX all four/certificate_cheaper", 8, 0),
    ("of 9 settings, certificate cheaper, persistent and t(3)", "count/t(3) AR(0.90)/certificate_cheaper", 4, 0),
    ("of 9 settings, naive cheaper, persistent and t(3)", "count/t(3) AR(0.90)/naive_cheaper", 3, 0),
    ("of 9 settings, certificate cheaper, i.i.d. Gaussian", "count/iid gauss/certificate_cheaper", 0, 0),
    ("of 9 settings, naive cheaper, i.i.d. Gaussian", "count/iid gauss/naive_cheaper", 0, 0),
    ("of 9 settings, certificate cheaper, GARCH", "count/GARCH/certificate_cheaper", 0, 0),
    ("of 9 settings, naive cheaper, GARCH", "count/GARCH/naive_cheaper", 0, 0),
    ("of 9 settings, negative interaction", "count/interaction_negative", 9, 0),
    ("of 4 cells, both rules dearer than rejecting all", "count/worse_than_rejecting_all", 4, 0),
    ("t(5), 427 days, studentized mean accepts, per cent", "horizon/t5/claim/427/studentised", 54, 0.5),
    ("t(5), 427 days, sign count accepts, per cent", "horizon/t5/claim/427/sign", 46, 0.5),
    ("t(5), studentized mean past 80% at 1,000 days (1 = yes)", "horizon/t5/past_80_at_1000", 1, 0),
    ("t(5), studentized mean above the sign count at every size", "horizon/t5/studentised_above_sign", 1, 0),
    ("t(5), no gain, Gaussian test accepts, lowest, per cent", "horizon/t5/boundary/test/low", 11, 0.5),
    ("t(5), no gain, Gaussian test accepts, highest, per cent", "horizon/t5/boundary/test/high", 14, 0.5),
    ("t(5), no gain, the other two rules, lowest, per cent", "horizon/t5/boundary/others/low", 4, 0.5),
    ("t(5), no gain, the other two rules, highest, per cent", "horizon/t5/boundary/others/high", 5.4, 0.05),
    ("second experiment, naive cheaper beyond sampling error", "boundary/count/naive_cheaper", 8, 0),
    ("second experiment, certificate cheaper beyond sampling error", "boundary/count/certificate_cheaper", 0, 0),
    ("second experiment, those eight are at low prior and cost ratio", "boundary/count/eight_as_stated", 8, 0),
    ("second experiment, saving at the fixed setting, per cent", "boundary/0.5,20", -1, 0.5),
    ("second experiment, largest saving (prior 0.9, ratio 100), per cent", "boundary/0.9,100", 20, 0.5),
]


def simulated_numbers(sim: dict, bound: dict) -> dict:
    """Figures the text quotes from the horizon simulation and from the second experiment."""
    out = {}
    claim, none = sim["t5"]["claim"], sim["t5"]["boundary"]
    for n in ("427", "1000"):
        for rule in ("studentised", "sign"):
            out[f"horizon/t5/claim/{n}/{rule}"] = 100 * claim[n][rule]
    out["horizon/t5/studentised_above_sign"] = float(all(v["studentised"] > v["sign"] for v in claim.values()))
    out["horizon/t5/past_80_at_1000"] = float(claim["1000"]["studentised"] > 0.8)
    for name, rules in (("test", ("test",)), ("others", ("studentised", "sign"))):
        values = [100 * v[r] for v in none.values() for r in rules]
        out[f"horizon/t5/boundary/{name}/low"], out[f"horizon/t5/boundary/{name}/high"] = min(values), max(values)
    clear = {tuple(float(x) for x in k.split(",")): v["saving_percent"]
             for k, v in bound.items() if isinstance(v, dict) and v["clear"]}
    out["boundary/count/naive_cheaper"] = sum(s < 0 for s in clear.values())
    out["boundary/count/certificate_cheaper"] = sum(s > 0 for s in clear.values())
    out["boundary/count/eight_as_stated"] = sum(s < 0 and ((p <= 0.5 and k <= 20) or k == 1)
                                                for (p, k), s in clear.items())
    return out


def numbers(days: dict, cover: dict, costs: dict, two: dict, bound: dict, exact_normal, regime: dict) -> dict:
    out = {}
    for (red, r), (rho, test, ceiling, sign) in days.items():
        out.update({f"rho/{red}/{r}": rho, f"days/{red}/{r}/test": test, f"days/{red}/{r}/bound": ceiling,
                    f"days/{red}/{r}/sign": sign})
    out["t5_limit_size"] = 100 * hz.heavy_tail_level(2.0)
    out["selection/normal/1"], out["selection/normal/40"] = 100 * exact_normal[0], 100 * exact_normal[-1]
    out["selection/exact/40"] = 100 * hz.selection_exact_interval(40)
    out["screen100"] = 1 - 0.975**100
    out["overlap21"] = 100 * hz.overlap_share(21)
    out["regime/gamma_star"] = regime["gamma_star"]
    for name, (kernel, boot) in cover.items():
        out[f"coverage/{name}/kernel"], out[f"coverage/{name}/bootstrap"] = 100 * kernel, 100 * boot
    for cell, value in costs.items():
        for rule, cost in value["cost"].items():
            out[f"cost/{cell}/{rule}"] = cost
        for (pi0, kappa), (diff, lo, hi, cert, naive) in value["settings"].items():
            out[f"sensitivity/{cell}/{pi0}/{kappa:g}"] = diff
            out[f"sensitivity/{cell}/{pi0}/{kappa:g}/significant"] = float(lo > 0 or hi < 0)
            out[f"sensitivity/{cell}/{pi0}/{kappa:g}/certificate"] = cert
            out[f"sensitivity/{cell}/{pi0}/{kappa:g}/naive"] = naive
    out.update(sensitivity_counts(costs))
    for cell, value in two.items():
        out[f"two_by_two/{cell}"] = value[0]
    for key, value in bound.items():
        if isinstance(value, dict):
            out[f"boundary/{key}"] = value["saving_percent"]
    return out


def sensitivity_counts(costs: dict) -> dict:
    """The counts quoted for the nine combinations of the sensitivity table."""
    at = lambda cell, pair: costs[cell]["settings"][pair]        # (difference, low, high, certificate, naive)
    out = {}
    for cell in CELL_LABELS:
        out[f"count/{cell}/certificate_cheaper"] = sum(at(cell, pair)[2] < 0 for pair in dc.SETTINGS)
        out[f"count/{cell}/naive_cheaper"] = sum(at(cell, pair)[1] > 0 for pair in dc.SETTINGS)
    gap = lambda cell, pair: -at(cell, pair)[0]
    out["count/interaction_negative"] = sum(
        gap("t(3) AR(0.90)", pair) - gap("AR(0.90) gauss", pair) - gap("t(3) iid", pair) + gap("iid gauss", pair) < 0
        for pair in dc.SETTINGS)
    out["count/worse_than_rejecting_all"] = sum(
        min(at(cell, (0.7, 100.0))[3], at(cell, (0.7, 100.0))[4]) > 1 - 0.7
        for cell in ("AR(0.90) gauss", "t(3) iid", "t(3) AR(0.90)", "MIX all four"))
    return out


def check(found: dict) -> int:
    """Quoted headline numbers, then every other number against results/reference.json."""
    failed = 0
    for what, key, value, tol in HEADLINES:
        ok = abs(found[key] - value) <= tol + 1e-9
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {what}: {found[key]:.6g} (paper: {value})")
    reference = json.loads((RESULTS / "reference.json").read_text(encoding="utf-8"))
    off = [k for k, v in reference.items() if k not in found or abs(found[k] - v) > 1e-3 * max(1.0, abs(v))]
    failed += bool(off)
    print(f"{'FAIL' if off else 'PASS'}  {len(reference) - len(off)} of {len(reference)} saved values reproduced"
          + (f"; differ: {', '.join(off[:8])}" if off else ""))
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slow", action="store_true", help="rerun the simulations first")
    args = ap.parse_args()
    if args.slow:
        print("rerunning the simulations ...", flush=True)
        simulate()
    load = lambda name: json.loads((RESULTS / name).read_text(encoding="utf-8"))
    cover, sim = load("coverage.json"), load("horizon_simulation.json")
    print("exact sample sizes ...", flush=True)
    days = days_table()
    regime = hz.regime_example()
    print("decision costs ...", flush=True)
    pools = ex.load_pools(RESULTS / "comparison_markets.npz", [c for c, _ in ex.COMPARISON_CELLS])
    costs, two = dc.comparison_table(pools)
    bound = dc.boundary_table(ex.load_table(RESULTS / "boundary_markets.csv"))
    print("selection ...", flush=True)
    var, se = hz.selection_simulation()
    exact_normal = hz.selection_normal_interval(80, range(1, 41), hz.relative_se_draws(80, 2_000_000))
    print("tables and figures ...", flush=True)
    write_tables(days, costs, two)
    fg.principle(FIGS, sim, png=ROOT / "figures" / "principle.png")
    fg.selection(FIGS, var, se, exact_normal)
    fg.simulations(FIGS, cover, costs)
    fg.boundary(FIGS, bound)
    found = numbers(days, cover, costs, two, bound, exact_normal, regime)
    failed = check({**found, **simulated_numbers(sim, bound)})
    print("all checks passed" if not failed else f"{failed} check(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
