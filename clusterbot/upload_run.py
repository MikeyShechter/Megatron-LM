"""Upload a finished ClusterBot run to the private HF bucket. Run by clusterbot/train.sh on node 0, inside the job:

    python clusterbot/upload_run.py <run name> <config.yaml> <final weights dir> <train logs dir> [train.sh args]

Needs huggingface_hub 2.6 (buckets); the image has 1.33, so train.sh installs 2.6 into a separate --target dir and
puts it first on PYTHONPATH for this script only. Authenticates with the job's HF_TOKEN (ClusterBot's per-user
token file).

Bucket MikeyShechter/clusterbot-runs (private; created if missing), one folder per run:
    <run>/final_weights/   weights-only checkpoint (clusterbot/export_weights.py), ~4 GB for the base config
    <run>/train/           Megatron logs per attempt and node, offline wandb runs
    <run>/config.yaml      the config file; <run>/command.txt: train.sh arguments and Slurm jobs
Download and delete runs with clusterbot/hf_runs.py (skill download-checkpoints-and-clean-hf). Buckets are not
versioned, so a deleted file frees its storage at once.
"""

import os
import sys
import time

import huggingface_hub as hf

BUCKET = "MikeyShechter/clusterbot-runs"


def main():
    run, config, weights, logs = sys.argv[1:5]
    args = " ".join(sys.argv[5:])
    print(f"[upload_run] HF account {hf.whoami()['name']}, bucket {BUCKET}, folder {run}", flush=True)
    hf.create_bucket(BUCKET, private=True, exist_ok=True)

    t0 = time.time()
    dest = f"hf://buckets/{BUCKET}/{run}"
    hf.sync_bucket(weights, f"{dest}/final_weights", quiet=True)
    hf.sync_bucket(logs, f"{dest}/train", quiet=True)
    command = (f"config: {config}\nargs: {args}\ncluster: {os.environ.get('SLURM_CLUSTER_NAME', '?')}\n"
               f"last attempt: {os.environ.get('CLUSTERBOT_ATTEMPT', '?')}, Slurm job {os.environ.get('SLURM_JOB_ID', '?')}\n")
    hf.batch_bucket_files(BUCKET, add=[(config, f"{run}/config.yaml"), (command.encode(), f"{run}/command.txt")])

    files = [f for f in hf.list_bucket_tree(BUCKET, prefix=run + "/", recursive=True) if isinstance(f, hf.BucketFile)]
    size = sum(f.size for f in files) / 2**30
    print(f"[upload_run] {len(files)} files, {size:.2f} GiB in {time.time() - t0:.0f} s: "
          f"https://huggingface.co/buckets/{BUCKET} (folder {run})", flush=True)


if __name__ == "__main__":
    main()
