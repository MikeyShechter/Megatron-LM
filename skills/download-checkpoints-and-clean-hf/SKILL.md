---
name: download-checkpoints-and-clean-hf
description: Download finished ClusterBot runs (final weights, Megatron logs, offline wandb) from the user's private Hugging Face bucket MikeyShechter/clusterbot-runs to the Technion login node, then delete them from the bucket so HF storage stays under its limit. One script, clusterbot/hf_runs.py (list, download, clean). Use it whenever the user asks to download, fetch or pull ClusterBot runs, checkpoints or weights, to clean, free or empty HF storage or the bucket, asks how full HF is, or a ClusterBot training run has just uploaded its results.
---

# download-checkpoints-and-clean-hf: HF bucket → local copy → delete from HF

Every ClusterBot training run that finishes uploads one folder to the private HF bucket
`MikeyShechter/clusterbot-runs` (`clusterbot/train.sh` → `clusterbot/upload_run.py`):

| Path in the bucket | What |
|---|---|
| `<run>/final_weights/` | weights-only Megatron checkpoint of the last iteration (~4 GB for the base config) |
| `<run>/train/` | Megatron logs per attempt and node (`attempt<N>_node<M>.log`), offline wandb runs (`wandb/`) |
| `<run>/config.yaml`, `<run>/command.txt` | the config, train.sh's arguments, cluster and last Slurm job |

`<run>` is `<YY-MM-DD>-<config name>-<first Slurm job ID>`. HF storage is limited (user, 2026-12-19), so runs
should not stay in the bucket: download them here, then delete them there. The bucket is not versioned, so a
deleted file frees its storage at once.

## Setup (once)

- The script needs `huggingface_hub` 2.6 (buckets), installed in `~/hf_tools` (venv on this machine, created
  2026-12-19). The repo's other Pythons here don't have it.
- It uses the locally saved HF login. If a command fails with an authentication or 401 error, ask the user to run
  `~/hf_tools/bin/hf auth login` themselves (with a token that can write to their buckets). Never ask for the token,
  print it or put it in a file yourself.
- Verified 2026-12-21 with the user's login: list, download and clean of a dummy run. Right after `clean`, the
  bucket size it prints can still include the deleted files; it drops to the true size within a minute.

## Commands (from the repo root)

```bash
P=~/hf_tools/bin/python
$P clusterbot/hf_runs.py list                     # bucket size; each run: size, files, local copy complete or not
$P clusterbot/hf_runs.py download <run> [<run>]   # or --all; to ~/research/clusterbot-runs/<run>
$P clusterbot/hf_runs.py clean <run> [<run>]      # or --all; deletes from the bucket
```

- `download` copies only new or changed files, then compares every file's size with the bucket's. A ~4 GB run
  takes a few minutes; run several runs in the background if needed.
- `clean` deletes a run from the bucket only when its local copy has every file at the bucket's size; otherwise it
  says so and leaves the run. `clean --all` deletes every fully downloaded run and skips the rest silently.
- `--dest DIR` changes the local root (default `~/research/clusterbot-runs`). `clean` must get the same `--dest`
  as `download`, since that is where it looks for the local copy.

## Workflow

1. `list`. Show the user the bucket size and the runs.
2. `download` the runs the user wants (all of them, unless they say otherwise). Check that each one says
   `complete`.
3. `clean` every run whose local copy is complete, without asking: always delete a run from HF once its local
   copy is complete (user, 2026-12-21). `clean` itself refuses runs whose local copy is incomplete.
4. Report: runs downloaded (local path), runs deleted, bucket size before and after.

## After downloading: wandb and runsdb (user, 2026-12-21)

- Real runs: upload the offline wandb runs in `<run>/train/wandb/` with `wandb sync`
  (`~/miniforge3/envs/megatron/bin/wandb`, logged in) to the wandb project `megatron-moe-clusterbot`, never to
  `megatron-moe`. ClusterBot runs (NVIDIA clusters, other container and data pipeline) are not comparable with the
  Jupiter runs in `megatron-moe`. The ClusterBot configs already set `wandb_project: megatron-moe-clusterbot`; pass
  `--entity mikeyshechter --project megatron-moe-clusterbot` anyway. Then mirror that project in its own runsdb,
  never in the `megatron-moe` mirror (Claude's choice between a separate mirror and a source column, 2026-12-21):
  `RUNSDB_PROJECT=megatron-moe-clusterbot tools/runsdb/sync.py`. wandb needs a minute or two after `wandb sync` to
  serve the whole history: a mirror built right away can stop halfway (the first run showed 3450 of 6000 steps).
  Check `steps` with `q.py runs`, and if it is short, wait and run `sync.py --force`.
- A run that continued (exit 75, another allocation) has one offline wandb run per attempt in `train/wandb/wandb/`.
  Sync them into ONE wandb run, in order, one call each: `wandb sync --id <attempt 1's run id> -e mikeyshechter -p
  megatron-moe-clusterbot <offline-run dir>`, first attempt 1's dir, then attempt 2's, ... (passing several dirs
  in one call stops at the first error). A killed attempt's file ends with "an incomplete record": wandb says so,
  and still uploads everything before it. Then `sync.py --force --runs <id>` and check steps = 6000 and 40 evals
  (DeepSeek GB200, 2026-12-21: her995tv + cgvu3axb).
- Run names: train.sh names the wandb run like its bucket folder, `<YY-MM-DD>-<config>-<first Slurm job>`, which
  runsdb takes as the sweep name. The first run (26-12-21, request c284bf8572c3) still logged the bare config name
  (runsdb would read `2048_...` as run index 2048); it was renamed on wandb after the sync.
- Test and smoke runs (env checks, upload checks, short pipeline tests): never to wandb or runsdb. Write what they
  showed in the clusterbot skill, then delete them, checkpoints included: the bucket folder (`clean`) and the local
  copy.

Never delete a run that is still being uploaded (a job that just finished may take a few minutes): when a run's
ClusterBot request has not reported COMPLETED yet, leave it.
