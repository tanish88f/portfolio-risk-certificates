# When may an optimizer claim it reduced risk?

An optimizer hands back a portfolio and says it has less variance than the benchmark. This project works
out when that statement can be trusted, gives a test for it, and measures the test against a naive rule and
two published methods. All evidence is simulated, so the truth is known in every experiment.

![Three panels. a: one simulated sample of 40 identical assets with their 95% intervals; the one picked for its low estimate has an interval that ends below the truth. b: over 20,000 samples the lowest of 40 estimates sits far below that of an asset fixed in advance. c: coverage falls from 92% to 6.7% as the number of assets to choose from grows.](figures/selection.png)

**What choosing on the same data does to a 95% interval** (simulated).

![Three panels. a: coverage of a nominal 95% interval for a fixed portfolio pair, between 76% and 94%. b: the certificate is far cheaper than the naive rule under persistence, heavy tails and mixed data. c: against two published intervals the differences are much smaller.](figures/summary.png)

**a:** how often a 95% interval is right for a fixed portfolio pair. **b, c:** expected cost of the certificate minus that of each
alternative, with 95% intervals. Left of zero the certificate is cheaper.

**The certificate beats the naive rule when returns are persistent or heavy-tailed. Most of that gain is
shared with H-CLUB, a method published in 2015.** Its own advantage is about 0.06 to 0.07 in cost, in two of
the five cells.

The paper is [paper/main.pdf](paper/main.pdf). It is a working paper and has not been peer reviewed.

## The idea

The claim "`w` is less risky than `v`" is one number,

```
gain = v'Σv − w'Σw = ⟨vv' − ww', Σ⟩,
```

so it can be checked for one pair of portfolios without estimating the whole covariance matrix well. The
certificate has three steps:

1. Choose `w` on one part of the data.
2. On the other part, form the paired scores `(v'x)² − (w'x)²` and a block-bootstrap interval for their mean,
   with the block length set by how persistent the scores are.
3. Accept the claim only if the lower end of the interval clears a threshold. Otherwise hold the benchmark.

## What is proved

The proofs are short, and most are standard arguments applied to this one claim.

| | Result |
|---|---|
| Theorem 1 | A covariance matrix can describe a family of strategies only if their risk is quadratic. Position-dependent stops break this. |
| Theorem 2 | The claim is identified exactly when its query matrix is orthogonal to everything the data cannot distinguish. |
| Theorem 4 | A covariance estimated only inside a market regime misses two terms of the risk of a position held through the regime's end. More data of the same kind does not help, and the sign of the error is not fixed. |
| Theorem 5 | The lower-bound rule is the most permissive sound rule for a given confidence set. |
| Theorem 6 | It stays sound after optimization and repeated use if the confidence set covers uniformly. |

## What the simulations show

| Question | Answer |
|---|---|
| Does choosing the portfolio on the same data break the interval? | Yes. Picking the lowest-variance asset of 40 leaves a nominal 95% interval covering 6.7% of the time. |
| Does the certificate cover at 95%? | No. 80% to 94% depending on the data, for a fixed pair at n = 400. |
| Is it better than a naive rule with a tuned threshold? | In persistent, heavy-tailed and mixed data, by 0.20 to 0.52 in expected cost. In easy data the difference is small. |
| Is it better than H-CLUB? | By 0.070 with persistent data and 0.057 with mixed data. Not distinguishable elsewhere. |
| When should you not use it? | When accepting a false claim costs less than about 20 times a missed one. The naive rule is then cheaper, by up to 41%. |

H-CLUB and Robust H-CLUB are re-implementations from the papers, not the authors' code.

## Run it

```bash
pip install -e ".[dev]"
python -m pytest                              # about 15 seconds
python examples/certify.py                    # certify one portfolio pair
python scripts/verify_foundations_reconstruction.py
python scripts/turn8_comparator_benchmark.py  # the main comparison, about 7 minutes
python scripts/make_tables.py                 # rebuilds the paper's tables and figures from results/
```

## Where the numbers come from

| Script | Output | In the paper |
|---|---|---|
| `scripts/turn5_engine_benchmark.py` | `results/turn5.txt` | Fig. 1(a), coverage |
| `scripts/turn8_comparator_benchmark.py` | `results/turn8.txt` | Fig. 1(b, c) and Table 1, the comparison |
| `scripts/turn7_sweep_and_decompose.py` | `results/turn7.txt` | Table 2, persistence and tails |
| `scripts/loss_function_settlement.py` | `results/loss.txt` | Fig. 2, when not to use it |
| `scripts/optimizers_curse.py` | `results/optimizers_curse.txt` | Fig. 1(a), selection |

The scripts are named after the rounds of the project. Several earlier conclusions were wrong and were
replaced; [docs/CLAIM_REGISTER.md](docs/CLAIM_REGISTER.md) lists every claim with its current status, and the
round records in `docs/` keep the failed ones.

## Limits

- No market data was used. [docs/EMPIRICAL_PROTOCOL.md](docs/EMPIRICAL_PROTOCOL.md) is a superseded draft and
  has not been run.
- The interval has no finite-sample guarantee under dependence, and it under-covers.
- Splitting the sample costs data. A useful set that covers uniformly over the optimizer's choices would
  avoid that. I do not have one.

This is research on a statistical method. It is not investment advice.

## What's here

```
paper/      the paper and its LaTeX source
src/p6tpt/  the package: certificates, comparators, query geometry, audit records
scripts/    one script per simulation study
results/    their saved output
tests/      software tests and numerical checks
docs/       theory notes, claim register, round records
schemas/    JSON schemas for the audit records
examples/   small runnable examples
```

To cite the paper: Singh, T. (2026). *When Is Diversification Earned? Identification and Selection-Valid Certification of Portfolio Risk Reduction*. Preprint.
https://github.com/tanish88f/portfolio-risk-certificates

DOIs are reserved for the paper (10.6084/m9.figshare.35468968) and the code (10.6084/m9.figshare.35468977). They are not active yet,
so please cite this repository for now. See also
[CITATION.cff](CITATION.cff).

---

© 2026 Tanish Singh · Iowa State University · Code released under the [MIT License](LICENSE). The paper and its
figures are © Tanish Singh, available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
