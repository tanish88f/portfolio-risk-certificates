# When is diversification earned?

A risk report says that an optimized portfolio has 10% less variance than its benchmark. How many days of
returns does it take to believe this?

The claim says that the sum and the difference of the two portfolio returns are positively correlated. So for
independent Gaussian days the classical correlation test is exact for it. When the two portfolios have
correlation 0.9, accepting a true 10% reduction with probability 80%, at a 5% rate of false acceptance, takes
**427 daily observations, and no rule can do it with fewer than 424**. At correlation 0.5 the numbers are
1,674 and 1,670.

![Three panels. a: the number of observations needed rises steeply as the two portfolios become less alike and as the claimed reduction shrinks; at correlation 0.9 a 10% reduction needs 427 and at correlation 0.5 it needs 1,674. b: for Gaussian returns the correlation test is on the bound for every rule, and a count of days needs about 2.5 times as many observations. c: with Student t(5) returns the studentized mean of the paired scores is slower than in the Gaussian case and the sign count is nearly unchanged.](figures/principle.png)

**a:** observations needed, against the correlation of the two portfolio returns. **b:** probability of
accepting a true 10% reduction at correlation 0.9, with the bound for every rule. **c:** the same with
Student t(5) returns.

The paper is [paper/main.pdf](paper/main.pdf), version 1.0, December 2026. It is a working paper and has not
been peer reviewed. All evidence in it is simulated.

## What the paper says

| Question | Answer |
|---|---|
| Is there an exact test? | Yes, for independent Gaussian returns: the Pitman–Morgan correlation test, with its power in closed form. No rule of the same size does much better, at any sample size. |
| What if returns have heavy tails or volatility moves? | Counting the days on which the benchmark moved more than the candidate keeps its error rate for elliptical returns centred at zero, also when one volatility factor, independent of the day's shock, moves all assets from day to day. It takes about 2.5 times as many days. |
| Can the data that chose the portfolio test it? | Not with an ordinary interval. After picking the lowest-variance asset of 40 on 80 observations, the usual 95% interval covers 6.9% of the time (an exact chi-square interval: 36.3%). |
| Can a claim stay open however long you observe? | Yes, when the observations do not determine the covariance along the claim. |
| Does an estimate from inside a market regime carry over? | Not when the position is held through the end of the regime, and the error can have either sign. |

## Rules for an optimizer's candidate, in simulation

At the cost of a false claim fixed in advance, and with each rule's threshold tuned on the true gains, a
block-bootstrap lower bound beats a rule that uses the point
estimate when returns are autocorrelated or Student-t distributed, but not when they are both, nor when they are
Gaussian or GARCH. With returns that are both, the better of the two rules changes with the cost and with the
share of bad candidates. The published interval H-CLUB does about as well in most cases. The 95% interval behind
the bound, tried on a pair fixed in advance, covers only 80% to 94% of the time. Of four criteria fixed before the certificate was built, three
failed; see [registration/](registration/). H-CLUB and Robust H-CLUB are re-implementations, not the authors'
code.

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py          # tables, figures and checks from the saved arrays, about two minutes
python reproduce.py --slow   # first reruns the simulations, about twenty minutes
python -m pytest -q tests
```

`reproduce.py` prints PASS or FAIL for each number it checks and exits with status 1 on any failure.
There is no external data.

## Files

```
paper/          the paper and its LaTeX source
analysis/       certificates, simulated markets, decision costs, exact formulas, figures
results/        saved simulation arrays and reference values
reproduce.py    rebuilds the tables and figures and checks the numbers
tests/          tests of the theorems and of the saved results
lean/           Lean 4 proofs of the algebraic core, with a map to the statements
registration/   the first test plan and its outcomes, unchanged
figures/        the figure shown above
```

## Licence and citation

Code: [MIT](LICENSE). Paper and figures: © 2026 Tanish Singh, [CC BY 4.0](paper/LICENSE.md).

Singh, T. (2026). *When Is Diversification Earned? Identification and Selection-Valid Certification of
Portfolio Risk Reduction.* Working paper, version 1.0.
https://github.com/tanish88f/portfolio-risk-certificates

DOIs are reserved for the paper (10.6084/m9.figshare.35468968) and the code (10.6084/m9.figshare.35468977).
They are not active yet, so please cite this repository. See [CITATION.cff](CITATION.cff).

This is research on a statistical method. It is not investment advice.
