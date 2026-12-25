# When Should Dropped Predictors Return to Market Forecasts? Sequential Evaluation under Weak and Intermittent Predictability

Wencheng Zhang · UC San Diego · Working paper, 2026

[Paper](manuscript.pdf)

When a rolling Lasso drops a predictor, a forecaster can keep tracking its contribution at zero weight. This paper develops sequential tests for deciding when the evidence warrants reintroduction. In separate evaluations across 19 developed and 19 emerging equity markets, neither group produced enough evidence for re-entry.

## Numerical checks

[Code and results](checks/) for Table 2, the analytic rows of Table 4 and the exit bounds. These independently implemented checks cover selected results only.

## International market reproduction

[Run the analysis](reproduction/) · [Results](reproduction/results/) · [250 comparisons](reproduction/results/verification.csv) · [Data sources](reproduction/results/sources.csv)

The reproduction code and documentation in this section were prepared with AI assistance. Starting from public monthly returns, it refits the rolling forecasts in 38 markets; both panels reproduce the reported baseline MSEs and the Table 9 gate decisions, with checks covering selected results in Tables 1, 9 and 10. The [reproduction guide](reproduction/README.md) records the bootstrap and Table 4 simulation differences, test commands and excluded analyses.
