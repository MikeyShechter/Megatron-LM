#!/bin/bash
# Checks of the QB per-step refit code (commit 690cea313: moe_qb_layerwise_refit, moe_qb_refit_extra_batches,
# moe_qb_stored_inputs), which was written on Jupiter and never ran on a GPU, before its every1 runs (user,
# 2026-12-21). One request, the training setup (2 x 4 GB200), no checkpoint continuation:
#   run https://github.com/MikeyShechter/Megatron-LM.git main 8g 2h distributed gpu-model GB200 cpus 32 mem 256G -- bash clusterbot/qb_refit_check.sh
#
# 1. Node 0: tools/qb_refit_checks: the GPU kernel check (one GPU; expect "ALL OK", plus timings in
#    outputs/qb_refit_check/gpu_kernel_check.json) and the two CPU tests (MEGATRON_QC_KERNELS=0).
# 2. Node 0 downloads the real data as train.sh does (same config, so the same data and order as the real runs).
# 3. Five 100-iteration runs of clusterbot/configs/2048_experts_every1_qb_eqb.yaml (--exit-interval 100, then the
#    final save; Megatron exits there without an eval), one after the other on both nodes:
#      A1   the config as it is (flags off, 1 dual step): its lm loss and grad norm must equal the first 100
#           iterations of the GB200 run yfytf8yy (same config on the code before the merge, deterministic)
#      A3   moe_quantile_bias_iterations 3: the reference of the refit runs
#      B    A3 + moe_qb_layerwise_refit (iteration 1's loss must equal A3's)
#      E    B + moe_qb_refit_extra_batches 3 (data wait, memory of the 4x pass, no hang in the final validation)
#      F20  A3 + moe_qb_stored_inputs 20 (memory, refit time, iteration 2's loss must equal A3's)
#    Each run saves its checkpoint at 100 to a scratch dir, deleted right after.
# 4. Node 0 uploads outputs/qb_refit_check (logs, offline wandb; no weights) to the HF bucket as
#    <date>-qb_refit_check-<Slurm job>, then deletes .cb/. A test run: download it, compare, then delete it from the
#    bucket and locally; never sync it to wandb or runsdb.
# Always exits 0 (Slurm would cancel the other node's step otherwise); results are in the logs.

source clusterbot/env.sh
CONFIG=clusterbot/configs/2048_experts_every1_qb_eqb.yaml
OUT=$CB_OUT/qb_refit_check
DATA=$CB_DIR/dclm
mkdir -p "$OUT"
log() { echo "[qb_refit_check node $CB_NODE $(date +%H:%M:%S)] $*"; }

if [[ $CB_NODE == 0 ]]; then
  log "GPU kernel check"
  CUDA_VISIBLE_DEVICES=0 python tools/qb_refit_checks/gpu_kernel_check.py "$CB_REPO" "$OUT/gpu_kernel_check.json" \
    > "$OUT/gpu_kernel_check.log" 2>&1
  log "gpu_kernel_check exit $?"; tail -n 40 "$OUT/gpu_kernel_check.log"
  for t in test_refit_cpu test_router_cpu; do
    MEGATRON_QC_KERNELS=0 CUDA_VISIBLE_DEVICES= python tools/qb_refit_checks/$t.py "$CB_REPO" > "$OUT/$t.log" 2>&1
    log "$t exit $?"; tail -n 15 "$OUT/$t.log"
  done
  python clusterbot/prepare_dclm.py "$DATA" "$CONFIG" || log "data preparation FAILED"
  touch "$CB_DIR/data_ready"
else
  until [[ -f $CB_DIR/data_ready ]]; do sleep 10; done
fi

SHOW='iteration +[0-9]+/|validation loss|exiting program|Error|error:|Traceback|out of memory|Fatal Python error'
run() {  # $1 = name, $2 = port offset, then Megatron args added to the config
  local name=$1 off=$2; shift 2
  local t0=$(date +%s)
  log "run $name: $*"
  MASTER_PORT=$((MASTER_PORT + off)) bash clusterbot/launch.sh pretrain_gpt.py --config "$CONFIG" \
    --train-data-path $(cat "$DATA/train_paths.txt") --valid-data-path "$DATA/val" \
    --data-cache-path "$CB_DIR/data_cache" --save "$CB_DIR/ckpt_$name" \
    --exit-interval 100 --distributed-timeout-minutes 5 \
    --wandb-save-dir "$OUT/wandb_$name" --wandb-exp-name "qb_refit_check_$name" "$@" \
    > >(tee "$OUT/${name}_node$CB_NODE.log" | grep --line-buffered -E "$SHOW") 2>&1
  local rc=$?
  log "run $name: exit $rc after $(( $(date +%s) - t0 )) s"
  echo "$name $rc" >> "$OUT/exit_codes_node$CB_NODE.txt"
  [[ $CB_NODE == 0 ]] && rm -rf "${CB_DIR:?}/ckpt_$name"
  sleep 20  # both nodes' ranks gone before the next rendezvous
}
run A1 10
run A3 20 --moe-quantile-bias-iterations 3
run B 30 --moe-quantile-bias-iterations 3 --moe-qb-layerwise-refit
run E 40 --moe-quantile-bias-iterations 3 --moe-qb-layerwise-refit --moe-qb-refit-extra-batches 3
run F20 50 --moe-quantile-bias-iterations 3 --moe-qb-stored-inputs 20

if [[ $CB_NODE == 0 ]]; then
  mkdir -p "$CB_DIR/no_weights"
  bash clusterbot/upload.sh "$(date -u +%y-%m-%d)-qb_refit_check-${SLURM_JOB_ID:-0}" "$CONFIG" "$CB_DIR/no_weights" "$OUT" \
    --qb-refit-check || log "upload FAILED"
  rm -rf "${CB_DIR:?}"
fi
log "done: $(cat "$OUT/exit_codes_node$CB_NODE.txt" | tr '\n' ' ')"
exit 0
