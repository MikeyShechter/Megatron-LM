#!/bin/bash
# Environment check for ClusterBot: what a job gets, whether the Python setup, NCCL and a tiny
# Megatron MoE run with checkpoint save/resume work, and how fast data comes from Hugging Face.
# Works for one GPU or several nodes; with several nodes ClusterBot runs it once per node.
#
# Slack (the second form tests multi-node):
#   run https://github.com/MikeyShechter/Megatron-LM.git main 1g 1h gpu-model B200 -- bash clusterbot/env_check.sh
#   run https://github.com/MikeyShechter/Megatron-LM.git main 16g 1h distributed gpu-model B200 cpus 32 mem 256G -- bash clusterbot/env_check.sh
# To also test ClusterBot's continuation, add the "checkpoint" option AND the argument "continuation":
#   run ... main 1g 1h checkpoint gpu-model B200 -- bash clusterbot/env_check.sh continuation
# The first attempt then writes a checkpoint manifest and exits 75; the second (CLUSTERBOT_RESUME=1) reports.
# (CLUSTERBOT_CHECKPOINT_DIR is set with or without "checkpoint", so the script can't tell by itself.)
# To test only the upload to the HF bucket (a dummy run of 256 MiB, through clusterbot/upload.sh as train.sh does):
#   run ... main 1g 1h gpu-model B200 -- bash clusterbot/env_check.sh upload
# Its folder in the bucket is <date>-upload_check-<Slurm job>; download and delete it with clusterbot/hf_runs.py.
# To test the training base config's run-time settings (stacked experts, fused chunk sort, batched Muon, async saves)
# on mock data, at the config's micro-batch per GPU, EP = number of GPUs (at most 8), straight vs 20 + resume to 30.
# Needs at most 1024 local experts per GPU (torch._grouped_mm's limit), so for E=2048 at least 2 GPUs; 8 = the real run:
#   run ... main 8g 1h gpu-model B200 cpus 32 mem 256G -- bash clusterbot/env_check.sh base
# Logs of the Megatron runs: outputs/env_check/ (ClusterBot can send them; it refuses files under .cb/).
#
# Node 0 prints the full report; the other nodes join the setup, NCCL and Megatron steps.
# At the end node 0 deletes .cb/ (packages, caches, checkpoints; not in the continuation test's first attempt):
# only outputs/ can be reached after the request, and the storage is the advisor's (advisor, 2026-12-21: clean up).
# Never prints token values, and never lists $HOME or shared storage (jobs run under a lab account).

NODE=${SLURM_NODEID:-0}
sec() { echo; echo "===== $* ====="; }
t_start=$(date +%s)

# Megatron smoke runs (need clusterbot/env.sh sourced and EP, SMOKE, LOGS set).
SMOKE_CONFIG=clusterbot/configs/smoke_moe.yaml
smoke() {  # $1 = run name, $2 = port offset, then extra Megatron args; every node writes its own log
  local name=$1 off=$2 rc t0=$(date +%s); shift 2
  MASTER_PORT=$((MASTER_PORT + off)) bash clusterbot/launch.sh pretrain_gpt.py --config "$SMOKE_CONFIG" \
    --expert-model-parallel-size "$EP" --train-iters 30 --wandb-save-dir "$SMOKE/wandb" --distributed-timeout-minutes 4 "$@" \
    > "$LOGS/smoke_${name}_node$NODE.log" 2>&1
  rc=$?
  echo $rc > "$LOGS/smoke_${name}_node$NODE.rc"
  echo "[node $NODE] smoke $name: exit $rc after $(( $(date +%s) - t0 )) s"
  # Every node shows its own errors right away, so a failure on any node is visible in the job's stdout.
  [[ $rc != 0 ]] && grep -E 'Error|error|Traceback' "$LOGS/smoke_${name}_node$NODE.log" | grep -v Warning \
    | awk '!seen[$0]++' | tail -15 | sed "s/^/[node $NODE]   /"
}
smoke_all() {  # 30 iterations straight vs 20 + resume to 30, then node 0 reports; args go to all three runs
  local t0=$(date +%s)
  smoke straight 2 "$@"
  smoke first20 3 --save "$SMOKE/ckpt" --load "$SMOKE/ckpt" --exit-interval 20 "$@"
  smoke resumed 4 --save "$SMOKE/ckpt" --load "$SMOKE/ckpt" "$@"
  if [[ $NODE == 0 ]]; then
    # Megatron logs iterations on the last rank, which is on the last node: wait for every node's logs.
    for i in $(seq 60); do (( $(ls "$LOGS"/smoke_resumed_node*.rc 2>/dev/null | wc -l) >= CB_NNODES )) && break; sleep 2; done
    echo "EP=$EP, world $CB_WORLD_SIZE, 3 runs in $(( $(date +%s) - t0 )) s"
    python clusterbot/smoke_report.py straight first20 resumed
    find "$SMOKE/wandb" -maxdepth 3 -name 'offline-run-*' 2>/dev/null | head -1 | sed 's/^/offline wandb run, e.g.: /'
  fi
}

if [[ ${CLUSTERBOT_RESUME:-} == 1 ]]; then
  if [[ $NODE == 0 ]]; then
    sec "continuation attempt (CLUSTERBOT_RESUME=1)"
    echo "now: job ${SLURM_JOB_ID:-?} on ${SLURM_CLUSTER_NAME:-?} $(hostname) $(date -Is)"
    echo "before: $(cat .cb/continuation_marker 2>/dev/null || echo 'marker from attempt 1 MISSING')"
    printenv | grep -E '^CLUSTERBOT_' | sort
    echo "manifest: $(cat "${CLUSTERBOT_CHECKPOINT_DIR:-/checkpoint}/checkpoint.json" 2>/dev/null || echo MISSING)"
    ls -la "${CLUSTERBOT_CHECKPOINT_DIR:-/checkpoint}"
    echo "packages from attempt 1 still installed: $(ls .cb/pyuser/.installed-* 2>/dev/null || echo no)"
  fi
  exit 0
fi

if [[ ${1:-} == upload ]]; then
  source clusterbot/env.sh
  run=$(date -u +%y-%m-%d)-upload_check-${SLURM_JOB_ID:-0}
  d=$CB_DIR/upload_check
  mkdir -p "$d/final_weights/iter_0000001" "$d/train/wandb/offline-run-upload-check"
  head -c 256M /dev/urandom > "$d/final_weights/iter_0000001/__0_0.distcp"  # random: HF can't deduplicate it
  echo 1 > "$d/final_weights/latest_checkpointed_iteration.txt"
  echo "upload check on job ${SLURM_JOB_ID:-?}, ${SLURM_CLUSTER_NAME:-?} $(hostname)" > "$d/train/attempt1_node0.log"
  echo "upload check" > "$d/train/wandb/offline-run-upload-check/run-upload-check.wandb"
  sec "upload check: dummy run of 256 MiB to the HF bucket, folder $run"
  bash clusterbot/upload.sh "$run" clusterbot/configs/smoke_moe.yaml "$d/final_weights" "$d/train" --upload-check
  rc=$?
  echo "upload exit $rc, $(( $(date +%s) - t_start )) s in all"
  rm -rf "${CB_DIR:?}"
  exit $rc
fi

if [[ ${1:-} == base ]]; then
  source clusterbot/env.sh
  SMOKE_CONFIG=clusterbot/configs/2048_experts_every2.yaml
  EP=$(( CB_WORLD_SIZE < 8 ? CB_WORLD_SIZE : 8 ))
  MB=$(awk '/^micro_batch_size:/ {print $2}' "$SMOKE_CONFIG")
  SMOKE=$CB_DIR/smoke
  LOGS=$CB_OUT/env_check
  mkdir -p "$LOGS"
  [[ $NODE == 0 ]] && sec "base config on mock data: micro-batch $MB, global $(( MB * CB_WORLD_SIZE )), EP $EP; 30 iters straight vs 20 + resume to 30"
  # WSD decay over the last 5 iterations: the pre-decay checkpoint (iteration 25) is saved as in a real run.
  smoke_all --mock-data --split 98,1,1 --global-batch-size $(( MB * CB_WORLD_SIZE )) --lr-wsd-decay-iters 5 \
    --eval-interval 10 --eval-iters 2 --log-interval 1 --wandb-project clusterbot-smoke --wandb-exp-name base \
    --distributed-timeout-minutes 10
  if [[ $NODE == 0 ]]; then
    grep -h -m1 "max allocated" "$LOGS"/smoke_straight_node*.log
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
    ls "$SMOKE/ckpt"
    rm -rf "${CB_DIR:?}"
    echo "===== done in $(( $(date +%s) - t_start )) s ====="
  fi
  exit 0
fi

if [[ $NODE == 0 ]]; then
  sec "1. job"
  echo "host=$(hostname)  id: $(id)  pwd=$(pwd)  arch=$(uname -m)  date=$(date -Is)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'no .git')   pretrain_gpt.py: $([[ -f pretrain_gpt.py ]] && echo yes || echo NO)"
  echo "scontrol in container: $(command -v scontrol || echo no)   srun: $(command -v srun || echo no)"
  printenv | grep -E '^(SLURM_(JOB_ID|JOB_NODELIST|NODELIST|NNODES|JOB_NUM_NODES|NODEID|PROCID|LOCALID|NTASKS|NTASKS_PER_NODE|GPUS_ON_NODE|CPUS_ON_NODE|JOB_PARTITION|CLUSTER_NAME|TIMELIMIT|JOB_END_TIME)|CLUSTERBOT_[A-Z_]*|CUDA_VISIBLE_DEVICES|NVIDIA_VISIBLE_DEVICES|PIP_[A-Z_]*|HOME|TMPDIR)=' \
    | sed -E 's/^([A-Z_]*(TOKEN|KEY|SECRET|PASS)[A-Z_]*)=.*/\1=<set>/' | sort

  sec "2. hardware"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv,noheader || echo "nvidia-smi failed"
  nvidia-smi | grep -m1 "CUDA Version"
  nvidia-smi topo -m 2>/dev/null | head -12
  echo "CPUs: $(nproc)   cgroup memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo unknown)"
  free -g | head -2
  ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ' | sed 's/^/InfiniBand devices: /'; echo

  sec "3. mounts, writability, disk speed"
  for d in /work /checkpoint /tmp /dev/shm ${TMPDIR:+"$TMPDIR"}; do
    m=$(findmnt -T "$d" -no TARGET,FSTYPE,SIZE,AVAIL,OPTIONS 2>/dev/null | head -1)
    echo "$d -> $(echo "$m" | awk '{print $1, $2, $3, "avail", $4}') $(echo "$m" | grep -qw noexec && echo NOEXEC)"
  done
  for d in /work /checkpoint /tmp /dev/shm ${TMPDIR:+"$TMPDIR"} "$HOME"; do
    f="$d/.cb_write_test_$$"
    if [[ -d $d ]] && touch "$f" 2>/dev/null; then rm -f "$f"; echo "$d: writable"; else echo "$d: NOT writable or missing"; fi
  done
  mkdir -p .cb
  dd if=/dev/zero of=.cb/ddtest bs=16M count=128 conv=fdatasync 2>&1 | tail -1 | sed 's/^/write 2 GiB to \/work: /'
  rm -f .cb/ddtest

  sec "4. software in the image"
  python --version; python -m pip --version
  for c in gcc g++ make git nvcc ninja; do printf '%-5s %s\n' "$c:" "$( (command -v $c >/dev/null && $c --version 2>&1 | head -1) || echo 'not found')"; done
  ls /usr/lib/python3*/EXTERNALLY-MANAGED 2>/dev/null | sed 's/^/pip marker: /'
  python - <<'EOF'
import importlib.metadata as md
import torch
print(f"torch {torch.__version__}  cuda {torch.version.cuda}  cudnn {torch.backends.cudnn.version()}  "
      f"nccl {'.'.join(map(str, torch.cuda.nccl.version()))}  gpus {torch.cuda.device_count()}  "
      f"bf16 {torch.cuda.is_available() and torch.cuda.is_bf16_supported()}")
for d in ["transformer_engine", "transformer_engine_torch", "apex", "flash_attn", "flash_attn_3", "triton", "numpy",
          "pybind11", "einops", "wandb", "huggingface_hub", "transformers", "datasets", "tensorstore",
          "nvidia_resiliency_ext", "emerging_optimizers", "absl-py", "megatron-core"]:
    try:
        v = md.version(d)
    except md.PackageNotFoundError:
        v = "-"
    print(f"  {d:24s} {v}")
EOF

  sec "5. internet"
  for u in https://pypi.org/simple/ https://github.com https://huggingface.co https://api.wandb.ai https://download.pytorch.org/whl/; do
    echo "$u -> HTTP $(curl -s -o /dev/null -m 15 -w '%{http_code}' "$u")   (000 = unreachable)"
  done

  sec "6. tokens (set or not, never the value)"
  for v in HF_TOKEN WANDB_API_KEY; do echo "$v: $([[ -n ${!v} ]] && echo set || echo 'not set')"; done
fi

# ── All nodes from here ──────────────────────────────────────────────────────────────────────────
[[ $NODE == 0 ]] && sec "7. python setup (clusterbot/env.sh)"
source clusterbot/env.sh
echo "node $NODE: $(hostname), $GPUS_PER_NODE GPUs, master $MASTER_ADDR:$MASTER_PORT, world $CB_WORLD_SIZE"
if [[ $NODE == 0 ]]; then
  python -m pip list --user 2>/dev/null | tail -n +3 | awk '{printf "  %s %s\n", $1, $2}'
  python -c "import megatron.core, emerging_optimizers, wandb, einops; print('imports ok: megatron.core, emerging_optimizers, wandb, einops')"
fi

[[ $NODE == 0 ]] && sec "8. NCCL"
# Node 0 shows the results and NCCL's network choice; other nodes show only errors.
[[ $NODE == 0 ]] && keep='^\[nccl_test\]|^\[launch|NCCL INFO (NET/IB : Using|Using network|NCCL version)|Error|error' \
                 || keep='Error|error'
MASTER_PORT=$((MASTER_PORT + 1)) NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET bash clusterbot/launch.sh clusterbot/nccl_test.py 2>&1 \
  | grep -E "$keep" | grep -v ibv_query_port_speed \
  | sed -E "s/^[^ ]+ \[[0-9]+\] NCCL INFO/NCCL INFO/; s/^/[node $NODE] /" | awk '!seen[$0]++' | head -60

[[ $NODE == 0 ]] && sec "9. Megatron smoke: tiny MoE on mock data; 30 iters straight vs 20 + resume to 30"
EP=$(( CB_WORLD_SIZE < 8 ? CB_WORLD_SIZE : 8 ))
SMOKE=$CB_DIR/smoke
LOGS=$CB_OUT/env_check
mkdir -p "$LOGS"
smoke_all

if [[ $NODE == 0 ]]; then
  sec "10. Hugging Face: token account, anonymous download speed (one 1 GiB DCLM shard)"
  python - <<'EOF'
import json, os, time
from huggingface_hub import HfApi, hf_hub_download
try:
    print("HF account:", HfApi().whoami()["name"])
except Exception as e:
    print("HF whoami failed:", type(e).__name__, str(e)[:200])
repo, d = "a9lim/dclm-100b-neox", os.path.join(os.environ["CB_DIR"], "data")
# Anonymous download (token=False): public data, and HF counts egress against the token's account.
t = time.time()
p = hf_hub_download(repo, "train.0000.bin", repo_type="dataset", local_dir=d, token=False)
dt = time.time() - t
print(f"train.0000.bin: {os.path.getsize(p) / 2**30:.2f} GiB in {dt:.1f} s = {os.path.getsize(p) / 2**20 / dt:.0f} MiB/s")
EOF
  rm -rf "$CB_DIR/data"
  [[ ${1:-} != continuation ]] && rm -rf "${CB_DIR:?}"
  echo
  echo "===== done in $(( $(date +%s) - t_start )) s ====="
fi

# Continuation test (argument "continuation", run with the "checkpoint" option): hand over to a second attempt.
if [[ ${1:-} == continuation ]]; then
  if [[ $NODE == 0 ]]; then
    sec "11. continuation test: manifest written, exiting 75"
    echo "attempt 1: job ${SLURM_JOB_ID:-?} on ${SLURM_CLUSTER_NAME:-?} $(hostname) $(date -Is)" > .cb/continuation_marker
    echo 1 > "$CLUSTERBOT_CHECKPOINT_DIR/progress.txt"
    echo '{"path": "progress.txt", "progress": 1}' > "$CLUSTERBOT_CHECKPOINT_DIR/checkpoint.json.tmp"
    mv "$CLUSTERBOT_CHECKPOINT_DIR/checkpoint.json.tmp" "$CLUSTERBOT_CHECKPOINT_DIR/checkpoint.json"
    cat "$CLUSTERBOT_CHECKPOINT_DIR/checkpoint.json"
  fi
  exit 75
fi
[[ $NODE != 0 ]] && echo "[node $NODE] env check finished"
exit 0
