#!/bin/sh
# Runs a runsdb script with a Python that has its packages (wandb, duckdb, pyarrow, pandas), so the scripts can be
# called directly on every machine. Each script's first two lines call this:  sh python.sh <script> [args]
# The first that exists: $RUNSDB_PYTHON, Jupiter's megatron-submit env, ~/miniforge3/envs/megatron (Technion login
# node); else python3 from PATH.
script=$1
shift
for p in "$RUNSDB_PYTHON" /e/data1/mmlaion/shechter1/miniforge3/envs/megatron-submit/bin/python \
         "$HOME/miniforge3/envs/megatron/bin/python"; do
  [ -n "$p" ] && [ -x "$p" ] && exec "$p" "$script" "$@"
done
exec python3 "$script" "$@"
