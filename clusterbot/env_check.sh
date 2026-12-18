#!/bin/bash
# First ClusterBot job for this repo: no installs, no data, no training.
# Reports what the job got (GPUs, driver, memory, disk), which container runtimes and
# Python/CUDA tools the cluster has, and which sites a job can reach. The answers decide
# how the Megatron training job builds its environment and gets its data on that cluster.
#
# Slack:
#   run https://github.com/MikeyShechter/Megatron-LM.git main 1g 1h -- bash clusterbot/env_check.sh

echo "===== 1. job and repo ====="
echo "host=$(hostname -f)  user=$(whoami)  pwd=$(pwd)  date=$(date -Is)"
echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo 'no .git (archive checkout)')"
echo "pretrain_gpt.py present: $([ -f pretrain_gpt.py ] && echo yes || echo NO)"
echo "slurm: job=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-?} nodes=${SLURM_JOB_NUM_NODES:-?} gpus_on_node=${SLURM_GPUS_ON_NODE:-?} cpus_on_node=${SLURM_CPUS_ON_NODE:-?}"
scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -oE '(TimeLimit|MinMemoryNode|TRES|Partition|NodeList)=[^ ]+'

echo "===== 2. hardware ====="
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || echo "nvidia-smi failed"
echo "compute capability: $(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
nvidia-smi | grep -m1 "CUDA Version"
nvidia-smi topo -m 2>/dev/null | head -12
echo "CPU arch: $(uname -m)   CPUs visible: $(nproc)"
echo "memory limit (cgroup): $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo unknown)"
free -g | head -2
df -h /dev/shm /tmp "$HOME" ${TMPDIR:+"$TMPDIR"} 2>/dev/null

echo "===== 3. containers, python, CUDA ====="
for c in apptainer singularity enroot docker podman nvcc python3 python3.12 python3.11 conda mamba uv module git curl; do
  p=$(command -v "$c" 2>/dev/null) && echo "$c: $p" || echo "$c: not found"
done
apptainer --version 2>/dev/null
enroot version 2>/dev/null
srun --help 2>/dev/null | grep -q container-image && echo "pyxis: yes (srun --container-image)" || echo "pyxis: no"
python3 --version
python3 -c "import torch; print('system torch', torch.__version__)" 2>/dev/null || echo "system torch: none"
nvcc --version 2>/dev/null | tail -1

echo "===== 4. internet ====="
for u in https://pypi.org/simple/ https://download.pytorch.org/whl/ https://huggingface.co https://api.wandb.ai https://nvcr.io/v2/ https://github.com; do
  echo "$u -> HTTP $(curl -s -o /dev/null -m 15 -w '%{http_code}' "$u")   (000 = unreachable)"
done
# Download speed decides whether large datasets (100-200B tokens = 200-400 GB) can be fetched per job.
curl -sL -o /dev/null -m 180 -w '%{size_download} %{time_total}\n' \
  https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors \
  | awk '{printf "HF download test: %.0f MB in %.1f s = %.0f MB/s\n", $1/1e6, $2, ($2 > 0 ? $1/1e6/$2 : 0)}'

echo "===== 5. tokens given to jobs (set or not, never the value) ====="
for v in HF_TOKEN WANDB_API_KEY; do
  echo "$v: $([ -n "${!v}" ] && echo set || echo 'not set')"
done

echo "===== 6. storage: persistent dirs, shared filesystems, existing datasets ====="
echo "HOME=$HOME   TMPDIR=${TMPDIR:-unset}   HF_HOME=${HF_HOME:-unset}"
ls -la "$HOME" | head -40
echo "network filesystems:"
mount | grep -E ' type (nfs4?|lustre|gpfs|beegfs|wekafs|ceph|cifs) ' | awk '{print "  " $1 " on " $3 " (" $5 ")"}' | sort -u | head -30
echo "node-local disks:"
df -h -l -x tmpfs -x devtmpfs -x overlay -x squashfs 2>/dev/null
for d in /datasets /data /shared /scratch /lustre /gpfs /mnt /raid; do
  [ -d "$d" ] && echo "$d: $(ls "$d" 2>/dev/null | head -15 | tr '\n' ' ')"
done
echo "DCLM or tokenized-data folders (depth 4, at most 2 min):"
timeout 120 find /datasets /data /shared /scratch /lustre /gpfs /mnt /raid -maxdepth 4 \
  \( -iname '*dclm*' -o -iname '*tokenized*' \) 2>/dev/null | head -20

echo "===== done ====="
