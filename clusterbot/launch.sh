#!/bin/bash
# Run a Python script on every GPU of every node of a ClusterBot job:
#   bash clusterbot/launch.sh <script.py> [script args...]
# ClusterBot runs the job command once per node (with "distributed" for multi-node); each copy of this
# script starts torchrun for its own node's GPUs, and all copies meet at the first node.

source clusterbot/env.sh
trap 'rm -rf -- "$TMPDIR"' EXIT

echo "[launch.sh] node $CB_NODE/$CB_NNODES $(hostname): $GPUS_PER_NODE GPUs, master $MASTER_ADDR:$MASTER_PORT, world $CB_WORLD_SIZE: $*"
python -m torch.distributed.run \
  --nnodes="$CB_NNODES" \
  --nproc-per-node="$GPUS_PER_NODE" \
  --node-rank="$CB_NODE" \
  --master-addr="$MASTER_ADDR" \
  --master-port="$MASTER_PORT" \
  "$@"
