#!/bin/sh
# Recomputes the results of revision 5 that revision 6 quotes, into rev5/out, for comparison with out5/. About one hour on two cores.
set -e
export OPENBLAS_NUM_THREADS=1
python3 code/restore_data.py
mkdir -p rev5/out; [ -e rev5/code ] || ln -s ../code rev5/code; [ -e rev5/data ] || ln -s ../data rev5/data
cd rev5
python3 code/run_panels.py       # the panels with the entry rule of the first plan
python3 code/vintages.py         # the industry ledger on two data vintages
python3 code/run_truth.py        # placebo runs and planted signals in actual returns
python3 code/simulations.py D    # simulated predictors
python3 code/referee_checks.py   # derivations of the information bounds and of the cost theorem
