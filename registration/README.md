# The first test plan and its outcomes

`plan.md` records the loss (a prior of 0.5 that a candidate has no gain, a false claim costing 20 missed
gains, a materiality threshold of 1.49% of the benchmark variance) and what the certificate had to achieve.
It was written before the certificate was built. `outcomes.txt` is the output of the run that judged it.
Both files are kept byte for byte as written; script names inside them refer to an earlier layout of this
repository.
The plan also asked for a prior of 0.3 and 0.7 and a cost ratio of 5 and 100; Table 5 of the paper gives them.

| | Criterion | Outcome |
|---|---|---|
| G1 | False acceptance at most 1% in every dependent or heavy-tailed cell | met (worst 0.9%) |
| G2 | Detection above 61% | failed (worst 13%) |
| G3 | Cost more than 2.3% below the naive rule's, both rules at one threshold | failed (worst 45% above) |
| G4 | Coverage of at least 90% | failed (worst 80%) |

Read `plan.md` with one correction: its loss table and operating curve were computed with an earlier interval
(a kernel standard error) and with thresholds chosen on the same markets that scored them. Fig. 4 of the paper
recomputes the table with the block-bootstrap certificate and with thresholds chosen on separate markets, and
does not confirm that the certificate is ahead at a cost ratio of 20.
