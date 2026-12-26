# When should dropped predictors return to market forecasts?

Replication package for revision 8 (23 December 2026). Wencheng Zhang, UC San Diego.
Revision 8 has the results of revision 6, with revised wording, in the format of the International Journal of Forecasting (Elsevier's LaTeX class elsarticle).

Everything that is needed to rebuild the paper is in this folder, the data included.

    pip install -r requirements.txt
    sh code/run_all.sh quick     # empirical results, tables, figures, number check: about five minutes
    sh code/run_all.sh           # the same with all simulations: about two hours on two cores
    sh build_paper.sh            # needs pdfLaTeX, latexmk and the class elsarticle (TeX Live: texlive-publishers)

Python 3.10 or later and a C compiler (`gcc`) on Linux, or on macOS with OpenMP. `quick` uses the simulation results in `out/`.

## What is here

| Folder or file | Content |
|---|---|
| `paper/` | The article (`Dropped_Predictors_v8.pdf`), the supplement and the LaTeX sources. `main.tex` is the article in two columns, `manuscript.tex` the same text as an anonymised manuscript in one column |
| `code/` | All programs. The forecasting engine is `engine.c`; the rest is Python |
| `data/` | All input files, with `CHECKSUMS.txt` |
| `out/`, `out5/` | Every result file; `out5/` holds the results of revision 5 that are quoted |
| `tex/`, `figures/` | Tables and figures, built from `out/` |
| `plan.txt`, `deviations.txt`, `plan.sha256` | First plan (nineteen developed markets, 22 December 2026) |
| `plan2.txt`, `plan2.sha256`, `plan2.sha256.ots` | Second plan (emerging markets, 23 December 2026) with its time stamp |
| `plan3.txt`, `plan3.sha256`, `plan3.sha256.ots` | Third plan: a test on data from January 2026 on, with its time stamp |
| `registration_osf.md` | Text for a public registration of the third plan. It has not been submitted |
| `sources_read.md` | For every reference: whether the full text, the published abstract or only the bibliographic record was read |

## Which program makes what

| Step | Program | Results | Time, two cores |
|---|---|---|---|
| Frozen files unchanged | `verify_plans.sh` | | 1 s |
| Large data file restored | `restore_data.py`, `verify_data.sh` | `data/` | 10 s |
| Second set of markets, frozen program | `second_set.py` | `second_*.csv` | 1 min |
| All panels, baselines, targets, entry in real time | `all_panels.py` | `panels_*.csv`, `realtime_entry.csv` | 2 min |
| Horizons, bandwidths, centre, single markets | `design.py` | `design.csv`, `hac.csv`, `centre.csv`, `market_gates.csv`, `bounds_monthly.csv` | 5 s |
| What the records could have shown | `record_power.py` | `record_power.csv`, `levels.csv` | 4 min |
| Information a decision takes | `cost.py` | `cost.csv`, `cost_curves.csv` | 5 min |
| Stress tests, moving alignment, crises | `stress.py` | `stress_*.csv`, `varying.csv`, `crisis.csv` | 20 min |
| Whole procedure with a known conditional mean | `exact_panel.py` | `exact_runs.csv`, `exact_monthly.npz` | 75 min |
| Monitoring rule and centre of the bounds on these runs | `monitor_rule.py`, `centre_check.py`, `summarise_exact.py` | `centre_exact.csv`, `exact_summary.csv`, `monitor_summary.csv` | 6 min |
| Checks of the derivations | `check_proofs.py` | `check_proofs.csv` | 4 min |
| Stand-alone tool against the analysis | `test_tool.py` | | 10 s |
| Tables, figures, numbers quoted in the text | `tables.py`, `figures.py`, `check_text.py` | `tex/`, `figures/` | 10 s |

`run_revision5.sh` recomputes the quoted results of revision 5 (placebo runs, planted signals, two data vintages, simulated predictors) into `rev5/out`, for comparison with `out5/`.

## Use the tests on your own forecast

`code/evidence_gate.py` needs only numpy. Record every month the baseline error `e`, the proposed correction `q` (0 if none) and a variance `s2` known before the month.

    from evidence_gate import EvidenceGate, AverageGain, Monitor, design_check, pool_month

    print(design_check(q, s2))            # before any outcome: size, weight cap, time a decision will take
    gate, average = EvidenceGate(), AverageGain()
    for e_t, q_t, s2_t in history:
        gate.update(e_t, q_t, s2_t)       # claims about every month so far
        average.update(e_t, q_t, s2_t)    # claims about the average so far
    print(gate.lower, gate.upper, average.bounds(), average.gain(0.5))

`Monitor` is the complete rule with watching, exposure, expiry, closing and stopping. `pool_month` turns one month of several series into a portfolio. `python code/evidence_gate.py ledger.csv` runs everything on a file with the columns `e,q,s2`.

## The prospective test

Global Factor Data ended in December 2025 when this was written. After a release that contains later months, download "All factors" and "Market" for region "All countries", monthly, capped value weights, from <https://jkpfactors.com> and run

    python code/prospective.py FACTORS.zip MARKET.zip

The design is that of `plan3.txt`. The program prints the answers to its three questions.

## Data and licences

| File | Source | Licence |
|---|---|---|
| `global_factor_data_compact.npz.xz` | Global Factor Data, all factors, all countries (Jensen, Kelly and Pedersen 2023), file of 14 April 2026. Same content as the original in a smaller format; `restore_data.py` rebuilds the original file byte for byte | CC BY-NC 4.0 |
| `[all_countries]_[mkt]_...zip` | Global Factor Data, market returns, unchanged | CC BY-NC 4.0 |
| `jpn.parquet`, `GB_*.parquet`, `CA_*.parquet` | Global Factor Data, country files | CC BY-NC 4.0 |
| `PredictorLSretWide.parquet` | Open Source Asset Pricing, October 2026 (Chen and Zimmermann 2022) | CC BY 4.0 |
| `french.zip`, `japan.zip`, `12_Industry_Portfolios_CSV.zip` | Kenneth R. French Data Library | See the Data Library |
| `industries_2017_vintage.csv`, `v3_reference.csv` | Output of earlier revisions | |

The package may be passed on for non-commercial purposes with this attribution. Code: MIT.

## What was computed twice

Two machines were used: ARM (Python 3.10, numpy 2.2, pandas 2.3, scipy 1.15, scikit-learn 1.7) and x86 (Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9).

- On both, with agreement to eight digits: `second_*.csv`, `panels_*.csv`, `realtime_entry.csv`, that is, all forecasts and results on actual data.
- `exact_summary.csv`, `monitor_summary.csv`, `centre_exact.csv`: all 2,400 runs on the ARM machine; 48 of them, with the same seeds, on the x86 machine, with agreement to eight digits. The run-level files (`exact_runs.csv`, `monitor_rule.csv`) are written when `exact_panel.py` and `monitor_rule.py` are run and are not in the package.
- Everything else: x86 only, with fixed seeds.
