#!/bin/bash
# Megatron training on ClusterBot: DCLM data from HF, checkpoint continuation, final weights export.
#   bash clusterbot/train.sh <config.yaml> [Megatron args that override the config]
# Slack (one node of 8 B200; with "checkpoint" ClusterBot continues the run in a new allocation after exit 75;
# multi-node also works, with "distributed" and a matching EP and micro-batch):
#   run https://github.com/MikeyShechter/Megatron-LM.git main 8g 8h checkpoint gpu-model B200 cpus 32 mem 256G -- bash clusterbot/train.sh clusterbot/configs/2048_experts_every2.yaml
#
# Every attempt (the first and each continuation) runs this same command on every node:
# 1. Node 0 downloads the data once per request (clusterbot/prepare_dclm.py); the other nodes wait for it.
# 2. Megatron trains, saving to and resuming from $CLUSTERBOT_CHECKPOINT_DIR. Slurm's SIGUSR1 before the time
#    limit makes it save and exit (as do --exit-interval and --exit-duration-in-mins). Node 0 also keeps
#    ClusterBot's manifest at the latest saved iteration, so a TIMEOUT continues from there too.
# 3. Node 0 decides and the other nodes exit with the same code (Slurm cancels the step when one node fails):
#    training finished ("done" marker) -> 0, after exporting the final weights to $CKPT/final_weights and
#    uploading them with the logs and offline wandb to the private HF bucket MikeyShechter/clusterbot-runs,
#    folder <date>-<config>-<first Slurm job> (clusterbot/upload.sh);
#    a newer checkpoint than at the start of this attempt -> 75 (continue); otherwise -> 1.
# 4. At a final exit (0, or 1 without a finished run) node 0 deletes the checkpoints, data and caches: nothing but
#    outputs/ can be reached once the request ends, and the storage is the advisor's (advisor, 2026-12-21: clean up).
#    When training finished but the export or upload failed, it keeps them: the checkpoint is the run's only copy.
# Logs: outputs/train/attempt<N>_node<M>.log (full) and outputs/train/wandb (offline). The job's stdout shows
# iteration, validation, checkpoint and error lines.

CONFIG=$1; shift
source clusterbot/env.sh
CKPT=${CLUSTERBOT_CHECKPOINT_DIR:-/checkpoint}
ATTEMPT=${CLUSTERBOT_ATTEMPT:-1}
DATA=$CB_DIR/dclm
LOGS=$CB_OUT/train
DECISION=$CB_DIR/decision.attempt$ATTEMPT
mkdir -p "$LOGS" "$CKPT"
log() { echo "[train.sh node $CB_NODE $(date +%H:%M:%S)] $*"; }
latest() { cat "$CKPT/latest_checkpointed_iteration.txt" 2>/dev/null || echo -1; }
manifest_progress() { python -c 'import json, sys; print(json.load(open(sys.argv[1]))["progress"])' "$CKPT/checkpoint.json" 2>/dev/null || echo -1; }
write_manifest() {  # $1 = iteration
  echo "{\"path\": \"latest_checkpointed_iteration.txt\", \"progress\": $1}" > "$CKPT/checkpoint.json.tmp"
  mv "$CKPT/checkpoint.json.tmp" "$CKPT/checkpoint.json"
}
exit_all() {  # node 0: publish the decision for the other nodes
  echo "$1" > "$DECISION.tmp" && mv "$DECISION.tmp" "$DECISION"
}
cleanup() {  # node 0, at a final exit: everything but outputs/ and the decision files (other nodes may still read them)
  log "deleting checkpoints, data and caches: $(du -sh "$CKPT" "$CB_DIR" 2>/dev/null | awk '{printf "%s %s  ", $2, $1}')"
  rm -rf "${CKPT:?}"/*
  find "${CB_DIR:?}" -mindepth 1 -maxdepth 1 ! -name 'decision.*' -exec rm -rf {} +
}

log "attempt $ATTEMPT, resume=${CLUSTERBOT_RESUME:-0}, job ${SLURM_JOB_ID:-?} on ${SLURM_CLUSTER_NAME:-?} $(hostname), config $CONFIG $*"

# ── 1. Data ──────────────────────────────────────────────────────────────────────────────────────
if [[ $CB_NODE == 0 ]]; then
  # The run's folder name in the HF bucket, fixed by the first attempt: <date>-<config>-<first Slurm job>.
  [[ -f $CB_DIR/run_name ]] || echo "$(date -u +%y-%m-%d)-$(basename "$CONFIG" .yaml)-${SLURM_JOB_ID:-0}" > "$CB_DIR/run_name"
  if [[ ! -f $DATA/train_paths.txt ]]; then
    python clusterbot/prepare_dclm.py "$DATA" "$CONFIG" "$@" || { log "data preparation FAILED"; exit_all 1; cleanup; exit 1; }
  fi
else
  until [[ -f $DATA/train_paths.txt || -f $DECISION ]]; do sleep 10; done
  [[ -f $DECISION ]] && exit "$(cat "$DECISION")"
fi

# ── 2. Train ─────────────────────────────────────────────────────────────────────────────────────
# Hang and crash records (user, 2026-12-21). On an NCCL timeout the ranks dump PyTorch's flight recorder (their last
# 2000 collectives, each with the Python stack that launched it) to outputs/train/flight_recorder/attempt<N>_rank_<R>
# (ClusterBot can send them, and the upload includes them; read them with torch's fr_trace / torchfrtrace). Setting
# TORCH_FR_DUMP_TEMP_FILE makes Megatron fill in the other TORCH_* variables (megatron/training/initialize.py); the
# two below override its defaults (no stack traces, only unfinished collectives). PYTHONFAULTHANDLER prints every
# thread's Python stack to the log when a rank dies of SIGSEGV, SIGBUS or SIGABRT.
mkdir -p "$LOGS/flight_recorder"
export TORCH_FR_DUMP_TEMP_FILE=$LOGS/flight_recorder/attempt${ATTEMPT}_rank_
export TORCH_INCLUDE_STACK_TRACE=1
export TORCH_INCLUDE_ONLY_ACTIVE=0
export PYTHONFAULTHANDLER=1
start_it=$(latest)
if [[ $CB_NODE == 0 ]]; then  # keep the manifest at the latest saved iteration
  ( trap '' USR1; while sleep 60; do it=$(latest); (( it > $(manifest_progress) )) && write_manifest "$it"; done ) &
  watcher=$!
fi
# Forward SIGUSR1 to the Megatron processes, in case Slurm signals only this script. Everything started below
# ignores it (torchrun, launch.sh, the log pipe) except Megatron, which installs its own handler.
trap 'log "SIGUSR1: passing it to Megatron"; pkill -USR1 -f pretrain_gpt.py' USR1
SHOW='iteration +[0-9]+/|validation loss|saved checkpoint|successfully saved|exiting program|Error|error:|Traceback|out of memory|Fatal Python error|Flight recorder|flight recorder'
(
  trap '' USR1
  exec bash clusterbot/launch.sh pretrain_gpt.py --config "$CONFIG" \
    --train-data-path $(cat "$DATA/train_paths.txt") --valid-data-path "$DATA/val" \
    --data-cache-path "$CB_DIR/data_cache" \
    --save "$CKPT" --load "$CKPT" \
    --exit-signal-handler --exit-signal SIGUSR1 \
    --wandb-save-dir "$LOGS/wandb" --wandb-exp-name "$(cat "$CB_DIR/run_name")" \
    "$@"
) > >(trap '' USR1; tee -a "$LOGS/attempt${ATTEMPT}_node$CB_NODE.log" | grep --line-buffered -E "$SHOW") 2>&1 &
pid=$!
while true; do wait $pid; rc=$?; kill -0 $pid 2>/dev/null || break; done
log "Megatron exited with code $rc; latest checkpoint: iteration $(latest) (at start: $start_it)"

# ── 3. Decide, export, exit together ─────────────────────────────────────────────────────────────
if [[ $CB_NODE != 0 ]]; then
  for i in $(seq 180); do [[ -f $DECISION ]] && break; sleep 5; done
  code=$(cat "$DECISION" 2>/dev/null || echo 1)
  log "exit $code"
  exit "$code"
fi
kill $watcher 2>/dev/null
it=$(latest)
if [[ -f $CKPT/done ]]; then
  log "training finished at iteration $it"
  exit_all 0
  python clusterbot/export_weights.py "$CKPT" "$CKPT/final_weights" || { log "export FAILED: keeping $CKPT"; exit 1; }
  bash clusterbot/upload.sh "$(cat "$CB_DIR/run_name")" "$CONFIG" "$CKPT/final_weights" "$LOGS" "$@" \
    || { rc=$?; log "upload FAILED: keeping $CKPT"; exit $rc; }
  cleanup
  exit 0
elif (( it > start_it )); then
  write_manifest "$it"
  log "checkpoint at iteration $it: exit 75, ClusterBot continues in a new allocation if the run has \"checkpoint\""
  exit_all 75
  exit 75
else
  log "no new checkpoint in this attempt: exit 1"
  exit_all 1
  cleanup
  exit 1
fi
