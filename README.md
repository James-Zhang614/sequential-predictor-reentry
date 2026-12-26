# When Should Dropped Predictors Return to Market Forecasts? Sequential Evaluation under Weak and Intermittent Predictability

Wencheng Zhang · UC San Diego · Working paper, version 9, 25 December 2026

[Paper](manuscript.pdf) · [Supplement](supplement.pdf)

When a rolling Lasso drops a predictor, a forecaster can keep tracking its contribution at zero weight. This paper develops sequential tests for deciding when the evidence warrants reintroduction. In separate evaluations across 19 developed and 19 emerging equity markets, neither group produced enough evidence for re-entry. For the pooled portfolio, the evidence ruled out an average improvement from full exposure in both groups. Half exposure was ruled out in the developed markets and remained inconclusive in the emerging ones.

## Original programs and results

| Folder | Content |
|---|---|
| [replication_v9](replication_v9/) | Programs, results, analysis plans with their hashes and time stamps, seeds and checksums of the current version |
| [replication_v8](replication_v8/) | The same for version 8, unchanged, with its paper and supplement |

The input files are not redistributed. Their sources and checksums are [listed here](replication_v9/data/).

## Numerical checks

[Code and results](checks/) for Table 2, the analytic rows of Table 4 and the exit bounds. These independently implemented checks cover selected results only.

## International market reproduction

[Run the analysis](reproduction/) · [Results](reproduction/results/) · [250 comparisons](reproduction/results/verification.csv) · [Data sources](reproduction/results/sources.csv)

The reproduction code and documentation in this section were prepared with AI assistance. Starting from public monthly returns, it refits the rolling forecasts in 38 markets; both panels reproduce the reported baseline MSEs and the Table 9 gate decisions, with checks covering selected results in Tables 1, 9 and 10. The [reproduction guide](reproduction/README.md) records the bootstrap draws, the source of the earlier difference in Table 4, test commands and excluded analyses.

## Use of AI

The author conducted the research independently and wrote the manuscript as its sole author. AI tools were used only to check mathematical derivations, code and experimental results and to assist with typesetting. The separate verification scripts and public replication of selected results were prepared with AI assistance, as documented in Appendix C and the accompanying code.

The disclosure in revision 9 corrects and supersedes the wording on authorship and AI use in revision 8. The revision 8 archive is preserved unchanged for reproducibility.
