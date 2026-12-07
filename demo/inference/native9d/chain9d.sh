#!/bin/bash
# chain9d.sh: G2 + quadrature ladder, G4 timing at n_seed 8000, 4D regression, NULL smoke MAP.
source $HOME/20261120-hier-reassess/native9d-scratch/env9d.sh
R=$S/runs9d; G=$E/demo/inference/native9d/gates9d.py; H=$E/demo/inference/hier_map_laplace.py
cd $R
taskset -c 0-8 $PY $G --gates gq --n-seed 3000 --nodes 16 --out $R/gates.json > $R/gates_gq.log 2>&1; echo "GQ_EXIT $?"
taskset -c 0-8 $PY $G --gates g4 --n-seed 8000 --nodes 16 --out $R/gates.json > $R/gates_g4.log 2>&1; echo "G4_EXIT $?"
for tree in $E $S/engine-pre9d; do
  PYTHONPATH=$tree:$tree/src:$tree/demo/inference:$B/gwkokab-sampled/src:$B/runs/B_stubs \
  taskset -c 0-8 $PY $tree/demo/inference/hier_map_laplace.py --mode smoke --likelihood native4d --model NULL \
     --n-seed 500 --n-b 500 --f-dep 0.4 --native4d-window > $R/reg4d_$(basename $tree).log 2>&1; echo "REG_EXIT $tree $?"
done
taskset -c 0-8 $PY $H --mode fit --likelihood native9d --model NULL --n-seed 3000 --n-b 3000 --f-dep 0.4 \
   --native9d-nodes 16 --adam-steps 30 --adam-steps-rc 20 --n-recentre 1 --lbfgs-iters 15 --heldout-keys 202 \
   --outdir $R/smoke_map_NULL > $R/smoke_map.log 2>&1; echo "MAP_EXIT $?"
