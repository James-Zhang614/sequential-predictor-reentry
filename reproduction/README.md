# Reproducing the international market results

[Manuscript](../manuscript.pdf) · [All comparisons](results/verification.csv) · [Input checksums](results/sources.csv) · [Tables and chart](results/)

This is an AI-assisted reimplementation, written from the text of version 8 without access to its programs. They are now in [replication_v8](../replication_v8/). The programs use public data and test reported results only after estimation. This is a partial reproduction, with no claim of third-party verification.

## Main result

The 38 markets contribute 5,984 forecasts. Neither the developed nor the emerging portfolio clears both opening thresholds. Full exposure is rejected on average from month 38 in the first panel and month 146 in the second. A blank crossing time means no qualifying crossing by the end of the panel.

![Pooled evidence and the two opening thresholds](results/evidence.svg)

| Output | What can be verified |
|---|---|
| [Table 1](results/table1.csv) | Two panels of 19 markets, 3,829 and 2,155 series-months. Ten MSEs plus four sample counts agree. |
| [Table 9](results/table9.csv) | Ten target rows. All 110 comparisons agree, including no opening and the reported rejection times. |
| [Table 10](results/table10.csv) | Fourteen correction–baseline pairs. All 126 point estimates, time and opening checks agree. The 95% intervals use new bootstrap draws. |
| [Table 4 simulation](results/table4_simulation.csv) | Four normal experiments, each with 10,000 histories and four decision rules. Version 9 of the paper uses the same design with 50,000 histories. The quantiles of version 8 differ, see below. |
| [Analytic checks](../checks/) | Table 2, the first two rows of Table 4 and the exit bounds. |

The 250 comparisons include missing event indicators. Counts and months must agree exactly. For decimal estimates the tolerance is half the last printed unit. No pass rate is assigned to simulations or bootstrap limits. For a perfect correction tested against zero, the fixed-bet median information is 7.4 here and was 8.1 in Table 4 of version 8. The difference comes from the design. Version 8 drew the size of the correction from a normal distribution, so that a month carried 0.1 units of information only on average, while the note of its table described the constant amount that is used here. Version 9 uses the constant amount and reports 7.5. With the same random numbers all 16 cells of this file agree with the program of version 9 ([check_table4.py](../replication_v9/code/check_table4.py)). The simulation clock skips inactive months, which carry zero information. The CSV includes the horizon and count still censored at that horizon.

## Run from the repository root

Tested on Linux with Python 3.12. Use a new virtual environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduction/requirements.txt
python checks/bounds.py
python reproduction/run_all.py --jobs 2
python reproduction/test_pipeline.py
```

The first run needs internet access. To repeat the calculation using the downloaded inputs, run `python reproduction/run_all.py --offline --jobs 2`. Use `--data-dir PATH` to choose an existing input location. The default is `reproduction/data/`. Every normal run refits the models and overwrites the aggregate output. Only `--resume` reuses the forecast cache. Use it for diagnostics when the estimation code and data are unchanged. Run without it after code changes. For a clean comparison, use a fresh checkout and inspect changes to the tracked CSVs, including the input hashes.

## How the results are built

1. [Data preparation](data_processing.py) downloads the 76 precomputed monthly country files, checks the layout and converts decimal returns to percentage points. The sample ends in December 2025 or at the last available market observation, whichever comes first. Russia ends in July 2022. The code does not impute a missing outcome. The list of 38 countries is fixed by the paper.
2. [Rolling forecasts](rolling_lasso.py) fit the historical mean, combination, ridge, elastic net and Lasso. Each training window has 120 lagged observations. At least 100 features must be usable over all 121 dates. Penalties use the last 60 eligible errors, with ties resolved toward larger penalties. Predictors selected in the previous six months and absent now enter a ridge correction. Table 10 uses elastic-net exclusions for the elastic-net baseline and Lasso exclusions for the mean.
3. [Portfolio evaluation](empirical_analysis.py) forms the five monthly targets. [Sequential tests](sequential_test.py) implement the standalone 5% analysis for Table 9 and a separate stateful exposure monitor following Algorithm 1. The monitor reads the weight before the outcome. Its default cap and exposure of interest are both one. Monthly diagnostics and forecasts remain local in `reproduction/cache/`.
4. [Reporting](report.py) averages errors across markets within each month before averaging over months. It uses 10,000 circular block resamples of paired monthly losses, block length 12, seeds 20261224 and 20261225, conditional on the fitted forecasts. [Simulation](simulation.py) uses a separate stream with seed 20261224.
5. [Tests](test_pipeline.py) perturb the last outcome and last feature row, check the observation threshold and penalty tie break, exercise state transitions and retest the saved tables.

## Data and scope

The public [JKP factor portfolios](https://jkpfactors.com/data) are from Theis Ingerslev Jensen, Bryan Kelly and Lasse Heje Pedersen (2023), [Is There a Replication Crisis in Finance?](https://doi.org/10.1111/jofi.13249). See the provider's [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). This project uses capped value-weighted returns and reports aggregate calculations. No raw return panels are redistributed. Future revisions of provider files may change the hashes or estimates.

The development panel, US long-history series, other simulation designs and remaining supplement analyses are outside this run. The original programs for them are in [replication_v9](../replication_v9/). The gate tests check the specified statistical criteria under their assumptions. Failure to open does not establish that a correction can never help.
