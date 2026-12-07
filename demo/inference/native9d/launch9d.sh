#!/bin/bash
# launch9d.sh LOGFILE ARGS... : run hier_map_laplace (native9d env) detached, pinned to cores 0-8
source $HOME/20261120-hier-reassess/native9d-scratch/env9d.sh
log=$1; shift
mkdir -p "$(dirname "$log")"
nohup taskset -c 0-8 $PY "$@" > "$log" 2>&1 &
echo $! > "$log.pid"
echo "pid $(cat $log.pid)"
