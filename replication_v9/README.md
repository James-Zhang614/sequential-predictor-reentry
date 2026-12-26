# When should dropped predictors return to market forecasts?

Replication package for revision 9 (25 December 2026). Wencheng Zhang, UC San Diego.

All programs, results, analysis plans, seeds and checksums of the paper are in this folder. The input files are not redistributed here; [data/README.md](data/README.md) lists their sources and checksums. With them in `data/`, the following commands rebuild every number, table and figure.

    pip install -r requirements.txt
    sh code/run_all.sh quick     # empirical results, tables, figures, number check: about six minutes
    sh code/run_all.sh           # the same with all simulations: about two and a half hours on two cores

Python 3.10 or later and a C compiler (`gcc`) on Linux, or on macOS with OpenMP. `quick` uses the simulation results in `out/` and `runs/`.

## What changed since revision 8

- **Table 4 and Figure 1** were recomputed. In revision 8 the size of the correction was drawn from a normal law, so that an active month brought 0.1 units of information only on average, while the note of the table described a constant amount. `code/cost_v8.py` is the old program and `out/cost_v8.csv` its result. `code/cost.py` uses exactly 0.1 units and keeps one record per history (`runs/cost_paths.npz`, 50,000 histories). `code/check_table4.py` compares both with the public reimplementation and with a separate AI-assisted check, history by history. Table S15 shows the values side by side.
- **Theorem 4** now has a condition for each bound, allows a centre that follows the record, and gives a sharper error bound when the envelope is exceeded. `check_proofs.py` checks the new steps.
- **New results:** `centre_grid.py` (centre and envelope, Panel B of Table 5 and Table S16), `breakdown.py` (Table S7 and the law of the damage in Corollary 4), `why_mean.py` (Panel B of Table 10, Table S17 and the values of Section 7.2), `cost_monthly.py` (Panel B of Table S15).
- **Unchanged:** all forecasts, all results on actual data and every program that was hashed with a plan. Tables 1, 2, 6, 7, 9 and 11 and Panel A of Tables 5 and 10 have the values of revision 8. Table 8 has three new columns.

[replication_v8](../replication_v8/) holds the programs, results, plans, paper and supplement of revision 8.

## What is here

| Folder or file | Content |
|---|---|
| [../manuscript.pdf](../manuscript.pdf), [../supplement.pdf](../supplement.pdf) | The article and the supplement |
| `code/` | All programs. The forecasting engine is `engine.c`; the rest is Python |
| `data/` | Sources and checksums of the input files |
| `out/`, `out5/` | Every result file; `out5/` holds the results of revision 5 that are quoted |
| `runs/` | `cost_paths.npz`: for each of the 100,000 histories behind Table 4, Figure 1 and Table S15 the month in which every ledger and bound first reaches its threshold |
| `tex/`, `figures/` | Tables and figures, built from `out/` |
| `SEEDS.md` | The seeds of all simulations |
| `SHA256SUMS.txt` | Checksums of all files of this folder: `sha256sum -c SHA256SUMS.txt` |
| `plan.txt`, `deviations.txt`, `plan.sha256` | First plan (nineteen developed markets, 22 December 2026) |
| `plan2.txt`, `plan2.sha256`, `plan2.sha256.ots` | Second plan (emerging markets, 23 December 2026) with its time stamp |
| `plan3.txt`, `plan3.sha256`, `plan3.sha256.ots` | Third plan: a test on data from January 2026 on, with its time stamp |
| `registration_osf.md` | Text for a public registration of the third plan. It has not been submitted |
| `sources_read.md` | For every reference: whether the full text, the published abstract or only the bibliographic record was read |

## Which program makes what

| Step | Program | Results | Time, two cores |
|---|---|---|---|
| Frozen files unchanged | `verify_plans.sh` | | 1 s |
| Input files checked | `restore_data.py`, `verify_data.sh` | `data/` | 10 s |
| Second set of markets, frozen program | `second_set.py` | `second_*.csv` | 1 min |
| All panels, baselines, targets, entry in real time | `all_panels.py` | `panels_*.csv`, `realtime_entry.csv` | 2 min |
| Horizons, bandwidths, centre, single markets | `design.py` | `design.csv`, `hac.csv`, `centre.csv`, `market_gates.csv`, `bounds_monthly.csv` | 5 s |
| What the records could have shown | `record_power.py` | `record_power.csv`, `levels.csv` | 4 min |
| Information a decision takes: Table 4, Figure 1 | `cost.py`, `cost_monthly.py` | `cost.csv`, `cost_curves.csv`, `cost_errors.csv`, `cost_monthly.csv`, `runs/cost_paths.npz` | 15 min |
| Table 4 against revision 8, the public code and a separate AI-assisted check | `check_table4.py` with `cost_v8.py`, `table4_first_cell_check.py` | `check_table4.csv`, `check_table4_readings.csv` | 40 s |
| Stress tests, moving alignment, crises | `stress.py` | `stress_*.csv`, `varying.csv`, `crisis.csv` | 25 min |
| Whole procedure with a known conditional mean | `exact_panel.py` | `exact_runs.csv`, `exact_monthly.npz` | 75 min |
| Monitoring rule, centres and envelopes on these runs | `monitor_rule.py`, `centre_check.py`, `centre_grid.py`, `summarise_exact.py` | `monitor_summary.csv`, `centre_exact.csv`, `centre_grid.csv`, `centre_moments.csv`, `exact_summary.csv` | 7 min |
| Largest envelope constants, law of the damage before an exit | `breakdown.py` | `breakdown.csv`, `exit_law.csv` | 10 s |
| Why the mean is hard to beat, break-even beliefs | `why_mean.py` | `decomposition.csv`, `waiting.csv` | 5 s |
| Checks of the derivations | `check_proofs.py` | `check_proofs.csv` | 4 min |
| Stand-alone tool against the analysis | `test_tool.py` | | 15 s |
| Tables, figures, numbers quoted in the text | `tables.py`, `figures.py`, `check_text.py` | `tex/`, `figures/` | 10 s |

`run_revision5.sh` recomputes the quoted results of revision 5 (placebo runs, planted signals, two data vintages, simulated predictors) into `rev5/out`, for comparison with `out5/`.

`out/public_table4.csv` is the file `reproduction/results/table4_simulation.csv` of the public repository <https://github.com/James-Zhang614/sequential-predictor-reentry>, commit 4c3cf4f of 25 December 2026.

## Use the tests on your own forecast

`code/evidence_gate.py` needs only numpy. Record every month the baseline error `e`, the proposed correction `q` (0 if none) and a variance `s2` known before the month.

    from evidence_gate import EvidenceGate, AverageGain, Monitor, design_check, pool_month

    print(design_check(q, s2))            # before any outcome: size, weight cap, time a decision will take
    gate, average = EvidenceGate(), AverageGain(centre="running")
    for e_t, q_t, s2_t in history:
        gate.update(e_t, q_t, s2_t)       # claims about every month so far
        average.update(e_t, q_t, s2_t)    # claims about the average so far
    print(gate.lower, gate.upper, average.bounds(), average.gain(0.5))

`AverageGain()` without a centre gives the bounds of the reference design (centre zero). `Monitor` is the complete rule with watching, exposure, expiry, closing and stopping; its first gate runs at 2.5% and each later one at half the level of the one before, whereas `EvidenceGate()` alone is a single test at 5%. `pool_month` turns one month of several series into a portfolio. `python code/evidence_gate.py ledger.csv` runs everything on a file with the columns `e,q,s2`.

## The prospective test

Global Factor Data ended in December 2025 when this was written. After a release that contains later months, download "All factors" and "Market" for region "All countries", monthly, capped value weights, from <https://jkpfactors.com> and run

    python code/prospective.py FACTORS.zip MARKET.zip

The design is that of `plan3.txt`, with the centre 1/4 for the average bounds. The program prints the answers to its three questions.

## Data and licences

| File | Source | Licence |
|---|---|---|
| `[all_countries]_[all_factors]_...zip` | Global Factor Data, all factors, all countries (Jensen, Kelly and Pedersen 2023), file of 14 April 2026 | CC BY-NC 4.0 |
| `[all_countries]_[mkt]_...zip` | Global Factor Data, market returns, unchanged | CC BY-NC 4.0 |
| `jpn.parquet`, `GB_*.parquet`, `CA_*.parquet` | Global Factor Data, country files | CC BY-NC 4.0 |
| `PredictorLSretWide.parquet` | Open Source Asset Pricing, October 2026 (Chen and Zimmermann 2022) | CC BY 4.0 |
| `french.zip`, `japan.zip`, `12_Industry_Portfolios_CSV.zip` | Kenneth R. French Data Library | See the Data Library |
| `industries_2017_vintage.csv`, `v3_reference.csv` | Output of earlier revisions | |

Results may be used for non-commercial purposes with this attribution. Code: MIT.

## Use of AI

The author conducted the research independently and wrote the manuscript as its sole author. The author used Claude (Anthropic) only to check mathematical derivations, code and experimental results and to assist with typesetting. The separate verification scripts and public replication of selected results were prepared with AI assistance, as documented in Appendix C and the accompanying code.

## What was computed twice

Two machines were used: ARM (Python 3.10, numpy 2.2, pandas 2.3, scipy 1.15, scikit-learn 1.7) and x86 (Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9).

- On both, with agreement to eight digits: `second_*.csv`, `panels_*.csv`, `realtime_entry.csv`, that is, all forecasts and results on actual data.
- `exact_summary.csv`, `monitor_summary.csv`, `centre_exact.csv`, `centre_grid.csv`, `centre_moments.csv`: all 2,400 runs on the ARM machine; 48 of the runs, with the same seeds, on the x86 machine, with agreement to eight digits. The run-level files (`exact_runs.csv`, `exact_monthly.npz`, `monitor_rule.csv`) are written when `exact_panel.py` and `monitor_rule.py` are run. They are not in this folder but in a separate archive of run records (18 MB). To use them, put the three files into `out/`.
- Everything else: x86 only, with fixed seeds.
