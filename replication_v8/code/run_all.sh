#!/bin/sh
# Rebuilds every number, table and figure of revision 8. Run from the folder that holds code/, data/ and out/.
#   sh code/run_all.sh          everything, about two hours on two cores
#   sh code/run_all.sh quick    without the simulations, whose results are read from out/: about five minutes
set -e
mkdir -p out tex figures
export OPENBLAS_NUM_THREADS=1
sh code/verify_plans.sh
python3 code/restore_data.py
sh code/verify_data.sh
python3 code/second_set.py            # second set of markets, the program frozen with the second plan
python3 code/all_panels.py            # all panels, targets, baselines, sensitivity, entry in real time
python3 code/design.py                # size, timing, horizons, bandwidths, centre, single markets
if [ "$1" != "quick" ]; then
  python3 code/record_power.py        # what the two records could have shown
  python3 code/cost.py                # information that a decision takes
  python3 code/stress.py              # broken assumptions, moving alignment, crises
  python3 code/exact_panel.py 500     # the whole procedure with a known conditional mean
  python3 code/monitor_rule.py        # the monitoring rule on these runs
  python3 code/centre_check.py        # the centre of the average bounds on these runs
  python3 code/summarise_exact.py     # one line per case for tables and text
  python3 code/check_proofs.py        # derivations
fi
python3 code/test_tool.py             # stand-alone tool against the analysis
python3 code/tables.py                # LaTeX tables into tex/
python3 code/figures.py               # figures into figures/
python3 code/check_text.py paper/source
