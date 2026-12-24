# Independent numerical checks for the forecast bounds

This AI-assisted implementation was written from the revised V8 manuscript. It checks the analytic results below using Python's standard library. It does not reproduce the international market data, forecast pipeline, or simulation rows.

## Run from the repository root

```sh
python checks/bounds.py
```

Tested with Python 3.12. See [saved output](output.txt). The script computes each result before comparing it with the reported precision of the working paper. A discrepancy raises an error.

- **Table 2, Corollary 1.** Convert the two information requirements into years by dividing by twelve times the monthly rate, with timing factor one. All 40 entries match. For 1% predictability and activity every month, the two rounded horizons are 31 and 51 years.
- **Table 4, first two rows.** Divide the information requirements by the squared distance between the alignment and the break-even threshold. All eight entries match.
- **Corollary 4 and the following paragraph.** The lower bounds on expected loss before exit are 10.9 and 18.4 variance units under the stated power and eventual-exit conditions.
