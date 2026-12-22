"""Certify one portfolio pair. The candidate is chosen on the first half and tested on the second."""
import numpy as np

from p6tpt import robust_paired_gain_certificate

rng = np.random.default_rng(1)
vol = np.array([1.0, 0.55, 0.55, 0.55, 0.55, 0.55])
corr = 0.6 * np.eye(6) + 0.4
returns = rng.standard_normal((800, 6)) @ np.linalg.cholesky(corr).T * vol

fit, test = returns[:400], returns[400:]
candidate = np.linalg.solve(np.cov(fit, rowvar=False), np.ones(6))
candidate /= candidate.sum()
benchmark = np.full(6, 1 / 6)

c = robust_paired_gain_certificate(
    test, candidate, benchmark,
    weights_data_independent=True,      # true here because `candidate` used only the first half
    dependence_policy_validated=True,   # true here because the data are independent draws
)
sigma = corr * np.outer(vol, vol)
print(f"estimated variance reduction  {c.gain_estimate:.4f}")
print(f"95% interval                  [{c.lower_gain:.4f}, {c.upper_gain:.4f}]")
print(f"true variance reduction       {benchmark @ sigma @ benchmark - candidate @ sigma @ candidate:.4f}")
print(f"claim accepted                {c.diversification_certified}")
