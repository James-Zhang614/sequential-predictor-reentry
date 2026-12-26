#!/bin/sh
# Rebuilds every number, table and figure of revision 9. Run from the folder that holds code/, data/, out/ and runs/.
#   sh code/run_all.sh          everything, about two and a half hours on two cores
#   sh code/run_all.sh quick    without the simulations, whose results are read from out/ and runs/: about six minutes
set -e
mkdir -p out runs tex figures
export OPENBLAS_NUM_THREADS=1
sh code/verify_plans.sh
python3 code/restore_data.py
sh code/verify_data.sh
python3 code/second_set.py            # second set of markets, the program frozen with the second plan
python3 code/all_panels.py            # all panels, targets, baselines, sensitivity, entry in real time
python3 code/design.py                # size, timing, horizons, bandwidths, centre, single markets
if [ "$1" != "quick" ]; then
  python3 code/record_power.py        # what the two records could have shown
  python3 code/cost.py                # Table 4 and Figure 1: information that a decision takes, one record per history
  python3 code/cost_monthly.py        # the same for other amounts of information a month
  python3 code/stress.py              # broken assumptions, moving alignment, crises
  python3 code/exact_panel.py 500     # the whole procedure with a known conditional mean
  python3 code/monitor_rule.py        # the monitoring rule on these runs
  python3 code/centre_check.py        # the centre of the average bounds on these runs
  python3 code/centre_grid.py         # centres and envelopes on these runs, noise and signal
  python3 code/summarise_exact.py     # one line per case for tables and text
  python3 code/check_proofs.py        # derivations
fi
python3 code/check_table4.py          # Table 4 against revision 8, the public code and the author's check
python3 code/breakdown.py             # largest envelope constants, law of the damage before an exit
python3 code/why_mean.py              # variability and covariance of the forecasts, break-even beliefs
python3 code/test_tool.py             # stand-alone tool against the analysis
python3 code/tables.py                # LaTeX tables into tex/
python3 code/figures.py               # figures into figures/
if [ -d paper/source ]; then python3 code/check_text.py paper/source; fi        # numbers quoted in the text
