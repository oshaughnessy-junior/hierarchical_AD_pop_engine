#!/bin/bash
# chain9d_b.sh: 4D regression on the pre-phase-2 tree, timing breakdown at n_seed 8000, NULL smoke MAP (32 nodes).
source $HOME/20261120-hier-reassess/native9d-scratch/env9d.sh
R=$S/runs9d; G=$E/demo/inference/native9d/gates9d.py; H=$E/demo/inference/hier_map_laplace.py
cd $R
tree=$S/engine-pre9d
PYTHONPATH=$tree:$tree/src:$tree/demo/inference:$B/gwkokab-sampled/src:$B/runs/B_stubs \
  taskset -c 0-8 $PY $tree/demo/inference/hier_map_laplace.py --mode smoke --likelihood native4d --model NULL \
     --n-seed 500 --n-b 500 --f-dep 0.4 --native4d-window > $R/reg4d_engine-pre9d.log 2>&1; echo "REG_EXIT $?"
taskset -c 0-8 $PY $G --gates gt --n-seed 8000 --out $R/gates.json > $R/gates_gt.log 2>&1; echo "GT_EXIT $?"
taskset -c 0-8 $PY $H --mode fit --likelihood native9d --model NULL --n-seed 3000 --n-b 3000 --f-dep 0.4 \
   --native9d-nodes 32 --adam-steps 30 --adam-steps-rc 20 --n-recentre 1 --lbfgs-iters 15 --heldout-keys 202 \
   --outdir $R/smoke_map_NULL > $R/smoke_map.log 2>&1; echo "MAP_EXIT $?"
