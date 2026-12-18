#!/bin/bash
# Environment check for ClusterBot: what a job gets, whether the Python setup, NCCL and a tiny
# Megatron MoE run with checkpoint save/resume work, and how fast data comes from Hugging Face.
# Works for one GPU or several nodes; with several nodes ClusterBot runs it once per node.
#
# Slack (the second form tests multi-node):
#   run https://github.com/MikeyShechter/Megatron-LM.git main 1g 1h -- bash clusterbot/env_check.sh
#   run https://github.com/MikeyShechter/Megatron-LM.git main 16g 1h distributed -- bash clusterbot/env_check.sh
# With the "checkpoint" option it also tests ClusterBot's continuation: the first attempt writes a
# checkpoint manifest and exits 75, and the second attempt (CLUSTERBOT_RESUME=1) reports what it finds.
#
# Node 0 prints the full report; the other nodes join the setup, NCCL and Megatron steps.
# Never prints token values, and never lists $HOME or shared storage (jobs run under a lab account).

NODE=${SLURM_NODEID:-0}
sec() { echo; echo "===== $* ====="; }
t_start=$(date +%s)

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

if [[ $NODE == 0 ]]; then
  sec "1. job"
  echo "host=$(hostname)  id: $(id)  pwd=$(pwd)  arch=$(uname -m)  date=$(date -Is)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'no .git')   pretrain_gpt.py: $([[ -f pretrain_gpt.py ]] && echo yes || echo NO)"
  echo "scontrol in container: $(command -v scontrol || echo no)   srun: $(command -v srun || echo no)"
  printenv | grep -E '^(SLURM_(JOB_ID|JOB_NODELIST|NODELIST|NNODES|JOB_NUM_NODES|NODEID|PROCID|LOCALID|NTASKS|NTASKS_PER_NODE|GPUS_ON_NODE|CPUS_ON_NODE|JOB_PARTITION|CLUSTER_NAME|TIMELIMIT|JOB_END_TIME)|CLUSTERBOT_|CUDA_VISIBLE_DEVICES|NVIDIA_VISIBLE_DEVICES|PIP_|HOME|TMPDIR)=' \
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
MASTER_PORT=$((MASTER_PORT + 1)) NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET bash clusterbot/launch.sh clusterbot/nccl_test.py 2>&1 \
  | grep -E '^\[nccl_test\]|^\[launch|NCCL INFO (NET/|Using network|NCCL version|Init COMPLETE)|Error|error' | awk '!seen[$0]++' | head -60

[[ $NODE == 0 ]] && sec "9. Megatron smoke: tiny MoE, mock data, 20 iters, save, then resume to 30"
EP=$(( CB_WORLD_SIZE < 8 ? CB_WORLD_SIZE : 8 ))
SMOKE=$CB_DIR/smoke
smoke() {  # $1 = train iters, $2 = port offset
  MASTER_PORT=$((MASTER_PORT + $2)) bash clusterbot/launch.sh pretrain_gpt.py --config clusterbot/configs/smoke_moe.yaml \
    --expert-model-parallel-size "$EP" --train-iters "$1" \
    --save "$SMOKE/ckpt" --load "$SMOKE/ckpt" --wandb-save-dir "$SMOKE/wandb" 2>&1
}
for run in "20 2" "30 3"; do
  set -- $run
  [[ $NODE == 0 ]] && echo "--- train_iters=$1 (EP=$EP) ---"
  t0=$(date +%s)
  smoke "$1" "$2" > "$CB_DIR/smoke_$1_node$NODE.log"
  echo $? > "$CB_DIR/smoke_$1_node$NODE.rc"
  if [[ $NODE == 0 ]]; then
    # Megatron logs iterations on the last rank, which is on the last node: read every node's log.
    for i in $(seq 60); do (( $(ls "$CB_DIR"/smoke_$1_node*.rc | wc -l) >= CB_NNODES )) && break; sleep 2; done
    cat "$CB_DIR"/smoke_$1_node*.log \
      | grep -E 'iteration +[0-9]+/|loading checkpoint|loaded checkpoint|saving checkpoint|successfully saved|validation loss|Traceback|Error|error:' \
      | grep -vE 'UserWarning|FutureWarning' | head -60
    echo "exit codes per node: $(cat "$CB_DIR"/smoke_$1_node*.rc | tr '\n' ' '), $(( $(date +%s) - t0 )) s"
    grep -qv '^0$' "$CB_DIR"/smoke_$1_node*.rc && { echo "--- last 60 lines of node 0 ---"; tail -60 "$CB_DIR/smoke_$1_node0.log"; }
  fi
done
[[ $NODE == 0 ]] && find "$SMOKE/wandb" -maxdepth 3 -name 'offline-run-*' 2>/dev/null | head -3 | sed 's/^/offline wandb run: /'

if [[ $NODE == 0 ]]; then
  sec "10. Hugging Face: account and download speed (one 1 GiB DCLM shard)"
  python - <<'EOF'
import json, os, time
from huggingface_hub import HfApi, hf_hub_download
try:
    print("HF account:", HfApi().whoami()["name"])
except Exception as e:
    print("HF whoami failed:", type(e).__name__, str(e)[:200])
repo, d = "a9lim/dclm-100b-neox", os.path.join(os.environ["CB_DIR"], "data")
print("meta.json:", json.dumps(json.load(open(hf_hub_download(repo, "meta.json", repo_type="dataset", local_dir=d)))))
t = time.time()
p = hf_hub_download(repo, "train.0000.bin", repo_type="dataset", local_dir=d)
dt = time.time() - t
print(f"train.0000.bin: {os.path.getsize(p) / 2**30:.2f} GiB in {dt:.1f} s = {os.path.getsize(p) / 2**20 / dt:.0f} MiB/s")
EOF
  rm -rf "$CB_DIR/data"
  echo
  echo "===== done in $(( $(date +%s) - t_start )) s ====="
fi

# With the "checkpoint" option: hand over to a second attempt to test continuation.
if [[ -n ${CLUSTERBOT_CHECKPOINT_DIR:-} ]]; then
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
