"""Coverage of an ordinary 95% interval after picking the lowest-variance asset.

Independent standard normal assets, so every true variance is 1. Pick the asset with the smallest sample
variance, then attach the usual normal-approximation interval computed from the same data. For comparison,
attach the same interval to an asset chosen in advance.
"""
import numpy as np

N, P, REPS = 80, 40, 20_000


def coverage(rng, select):
    hits = 0
    for _ in range(REPS):
        x = rng.standard_normal((N, P))
        x -= x.mean(axis=0)
        var = (x**2).mean(axis=0)
        j = int(np.argmin(var)) if select else 0
        s = x[:, j] ** 2
        se = s.std(ddof=1) / np.sqrt(N)
        hits += abs(s.mean() - 1.0) <= 1.959964 * se
    return hits / REPS


def main():
    rng = np.random.default_rng(20261222)
    fixed, chosen = coverage(rng, False), coverage(rng, True)
    se = lambda c: np.sqrt(c * (1 - c) / REPS)
    print(f"n={N} p={P} replications={REPS}")
    print(f"asset fixed in advance   {100*fixed:5.1f}%  (s.e. {100*se(fixed):.1f})")
    print(f"lowest-variance asset    {100*chosen:5.1f}%  (s.e. {100*se(chosen):.1f})")


if __name__ == "__main__":
    main()
