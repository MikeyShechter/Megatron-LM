#!/bin/bash
# Sourced by every ClusterBot job script, from the repo root (/work in the GPU container).
#   source clusterbot/env.sh
# - Installs clusterbot/requirements.txt on top of the image, under the request's directory: once per
#   request (checkpoint continuations reuse it), by node 0 while the other nodes wait.
# - Puts caches on the request's directory (shared by all nodes) and temp files in /dev/shm (per node).
# - Sets the variables clusterbot/launch.sh needs to start torchrun on every node.
# - Uses the same determinism and wandb settings as run_megatron.sh on JSC.

export CB_REPO=$PWD
export CB_DIR=$CB_REPO/.cb                       # packages, caches, data: everything internal
export CB_OUT=$CB_REPO/outputs                   # logs and results: ClusterBot can send files from here
                                                 # (it refuses paths inside dot-directories such as .cb)
export CB_NODE=${SLURM_NODEID:-0}
export CB_NNODES=${SLURM_NNODES:-${SLURM_JOB_NUM_NODES:-1}}
mkdir -p "$CB_DIR" "$CB_OUT"

# ── Python packages: user site under the request dir; the image's packages stay visible ──────────
export PYTHONUSERBASE=$CB_DIR/pyuser
export PATH=$PYTHONUSERBASE/bin:$PATH
export PYTHONPATH=$CB_REPO${PYTHONPATH:+:$PYTHONPATH}
export PIP_CONSTRAINT=""                         # same as docker/Dockerfile.ci.dev
export PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_ROOT_USER_ACTION=ignore             # jobs run as root in the container

cb_marker=$PYTHONUSERBASE/.installed-$(md5sum clusterbot/requirements.txt | cut -c1-12)
if [[ ! -f $cb_marker ]]; then
  if [[ $CB_NODE == 0 ]]; then
    echo "[env.sh] installing clusterbot/requirements.txt into $PYTHONUSERBASE"
    cb_t0=$(date +%s)
    mkdir -p "$PYTHONUSERBASE"
    if python -m pip install --user -q -r clusterbot/requirements.txt; then
      touch "$cb_marker"
      echo "[env.sh] installed in $(( $(date +%s) - cb_t0 )) s"
    else
      touch "$cb_marker.failed"
      echo "[env.sh] pip install FAILED"
    fi
  else
    until [[ -f $cb_marker || -f $cb_marker.failed ]]; do sleep 5; done
  fi
fi

# ── Caches (shared, persist across continuations) and temp files (per node, local disk) ──────────
export HF_HOME=$CB_DIR/hf
export XDG_CACHE_HOME=$CB_DIR/cache
export WANDB_MODE=offline
export WANDB_CACHE_DIR=$CB_DIR/cache/wandb
export WANDB_CONFIG_DIR=$CB_DIR/config/wandb
# Not /dev/shm: it is mounted noexec in the container, and Triton loads compiled .so files from its cache.
export TMPDIR=/tmp/cb-${SLURM_JOB_ID:-$$}-$CB_NODE
export TRITON_CACHE_DIR=$TMPDIR/triton
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/torchinductor
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

# ── Determinism, as on JSC (run_megatron.sh) ──────────────────────────────────────────────────────
export NCCL_ALGO=Ring
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

# ── Multi-node launch: first host of the allocation is the torchrun master ────────────────────────
cb_first_host() {
  if command -v scontrol >/dev/null 2>&1; then
    scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1
  else
    # Expand the first entry of a Slurm host list such as "gpu[012-015,020],gpu100" -> gpu012.
    python - <<'EOF'
import os, re
s = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST") or "localhost"
first, depth = "", 0
for ch in s:
    if ch == "," and depth == 0:
        break
    depth += (ch == "[") - (ch == "]")
    first += ch
m = re.match(r"^(.*?)\[([^\]]+)\](.*)$", first)
print(m.group(1) + m.group(2).split(",")[0].split("-")[0] + m.group(3) if m else first)
EOF
  fi
}
export MASTER_ADDR=${MASTER_ADDR:-$(cb_first_host)}
export MASTER_PORT=${MASTER_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
export GPUS_PER_NODE=${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}
export CB_WORLD_SIZE=$((CB_NNODES * GPUS_PER_NODE))
