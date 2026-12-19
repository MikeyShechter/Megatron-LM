"""Download ClusterBot runs from the private HF bucket and delete them there, to stay under the HF storage limit.

Runs on the Technion login node with the tools env (huggingface_hub 2.6, which has buckets) and the locally saved
HF login (`~/hf_tools/bin/hf auth login`, done by the user):

    ~/hf_tools/bin/python clusterbot/hf_runs.py list
    ~/hf_tools/bin/python clusterbot/hf_runs.py download RUN [RUN ...] | --all
    ~/hf_tools/bin/python clusterbot/hf_runs.py clean RUN [RUN ...] | --all

list      bucket size, and per run folder: size, number of files, whether the local copy is complete
download  copies each run folder to <dest>/<run> (only new or changed files), then compares sizes file by file
clean     deletes run folders from the bucket, but only runs whose local copy has every file at the same size;
          --all = every run that is fully downloaded. Buckets are not versioned: the storage is freed at once.
--dest    local root, default ~/research/clusterbot-runs

Bucket layout (clusterbot/upload_run.py): <run>/final_weights/, <run>/train/ (logs, offline wandb),
<run>/config.yaml, <run>/command.txt.
"""

import argparse
import os
from collections import defaultdict

import huggingface_hub as hf

BUCKET = "MikeyShechter/clusterbot-runs"
DEFAULT_DEST = os.path.expanduser("~/research/clusterbot-runs")


def remote_runs():
    """Run folder -> its files in the bucket."""
    runs = defaultdict(list)
    for f in hf.list_bucket_tree(BUCKET, recursive=True):
        if isinstance(f, hf.BucketFile):
            runs[f.path.split("/")[0]].append(f)
    return runs


def not_local(dest, files):
    """Bucket files that are missing locally or have a different size."""
    out = []
    for f in files:
        p = os.path.join(dest, f.path)
        if not os.path.isfile(p) or os.path.getsize(p) != f.size:
            out.append(f.path)
    return out


def gib(files):
    return sum(f.size for f in files) / 2**30


def print_bucket():
    info = hf.bucket_info(BUCKET)
    print(f"bucket {BUCKET}: {info.size / 2**30:.2f} GiB in {info.total_files} files")


def cmd_list(a, runs):
    print_bucket()
    for run, files in sorted(runs.items()):
        missing = not_local(a.dest, files)
        state = ("local copy complete" if not missing else "not downloaded" if len(missing) == len(files)
                 else f"{len(missing)} of {len(files)} files missing locally")
        print(f"  {run}  {gib(files):8.2f} GiB  {len(files):6d} files  {state}")


def cmd_download(a, runs):
    for run in sorted(runs) if a.all else a.runs:
        if run not in runs:
            print(f"{run}: not in the bucket")
            continue
        hf.sync_bucket(f"hf://buckets/{BUCKET}/{run}", os.path.join(a.dest, run), quiet=True)
        missing = not_local(a.dest, runs[run])
        print(f"{run}: {gib(runs[run]):.2f} GiB -> {os.path.join(a.dest, run)}: "
              + ("complete" if not missing else f"{len(missing)} files missing or different: {missing[:5]}"))


def cmd_clean(a, runs):
    for run in sorted(runs) if a.all else a.runs:
        if run not in runs:
            print(f"{run}: not in the bucket")
            continue
        missing = not_local(a.dest, runs[run])
        if missing:
            if not a.all:
                print(f"{run}: NOT deleted, {len(missing)} files missing or different locally (download it first)")
            continue
        paths = [f.path for f in runs[run]]
        for i in range(0, len(paths), 1000):
            hf.batch_bucket_files(BUCKET, delete=paths[i : i + 1000])
        print(f"{run}: deleted {len(paths)} files, {gib(runs[run]):.2f} GiB, from the bucket "
              f"(local copy: {os.path.join(a.dest, run)})")
    print_bucket()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list", "download", "clean"])
    p.add_argument("runs", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--dest", default=DEFAULT_DEST)
    a = p.parse_args()
    if a.command != "list" and not (a.runs or a.all):
        p.error(f"{a.command} needs run names or --all")
    runs = remote_runs()
    {"list": cmd_list, "download": cmd_download, "clean": cmd_clean}[a.command](a, runs)


if __name__ == "__main__":
    main()
