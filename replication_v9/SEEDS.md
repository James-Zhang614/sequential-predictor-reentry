# Random seeds

Seeds of numpy's `default_rng`. The argument may be a sequence of integers, written here in brackets. The experiments of `stress.py` and `simulations.py` run in C (`engine.c`, `dropped.c`) with one generator for each history, seeded by the number shown and the number of the history.

| Result | Program | Seeds |
|---|---|---|
| Table 4 and Figure 1, 50,000 histories | `cost.py` | 20261224, 20261225, 20261226, 20261227, 20261228, with 10,000 histories each |
| Table S15, Panel A, size varies | `cost.py` | (20261224, 1) to (20261228, 1) |
| Table S15, Panel A, earlier version | `cost_v8.py` | 100 to 104, one for each question |
| Table S15, Panel A, public code | public repository, `reproduction/simulation.py` | 20261224 |
| Table S15, Panel B | `cost_monthly.py` | (20261225, 10101), (20261225, 100000), (20261225, 900000) |
| Other readings of the first cell of Table 4 | `check_table4.py` | (20261224, 9) to (20261228, 9) |
| Tables 5, 6 and S16 | `exact_panel.py` | 1000 i + s for experiment i = 0, ..., 5 in the order of the table and run s = 0, 1, ... (500 runs for i = 0, 1, 2 and 300 for i = 3, 4, 5) |
| Table 7 | `stress.py varying` | 23 |
| Table 8 | `stress.py single` | 11 |
| Table S11 | `stress.py grid` | 11; 0 for the skewness of the law |
| Table S12 | `stress.py crisis` | 7 |
| Table S5 | `record_power.py` | (6, number of the row) |
| Table S14 | `simulations.py D` | 4000 + 100 i for the first seven scenarios, 6000 + 100 i for the two with a common factor |
| Table S13, placebo runs and planted signals | `run_truth.py` | none; 200 lags, evenly spaced between 60 months and the length of the calendar minus 60 |
| Bootstrap intervals | `panel.py`, `block_ci` | 0 |
| Checks of the derivations | `check_proofs.py` | 1 to 6, 10, 12, 13, 14 |
| Law of the damage before an exit, check by simulation | `breakdown.py` | 20261225 |
| Test of the stand-alone tool | `test_tool.py` | 0 |
