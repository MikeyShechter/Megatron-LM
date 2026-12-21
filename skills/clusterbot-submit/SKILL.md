---
name: clusterbot-submit
description: The rules for submitting a GPU job to ClusterBot (training run, rerun, env check) - no permission prompt, at most 5 of our jobs queued or running, submit only when the target cluster has at least 10 idle GPU nodes (except one job when none of ours is queued or running), otherwise check again every 30 minutes - and the ledger of our requests that tracks them. Use it every time you are about to post a run request to ClusterBot, when one of our ClusterBot jobs ends while planned runs wait, and when a 30-minute recheck fires.
---

# clusterbot-submit: when a ClusterBot job may be submitted

The user's rules (2026-12-21). Command format, configs and how to follow a request are in the clusterbot skill.

1. **No permission needed.** Submit the runs the user asked for, and the reruns the failure rule allows (cause known,
   fix simple), without showing the command or waiting for a yes. `ask_clusterbot` no longer prompts (it moved from
   `ask` to `allow` in `~/.claude/settings.json`). Runs the user did not ask for are still not submitted.
2. **At most 5 concurrent jobs**: our ClusterBot `run` requests that are queued, pending or running, including one
   waiting for its next continuation allocation. Questions, status checks and output fetches are not jobs.
3. **At least 10 idle nodes.** Right before submitting, ask ClusterBot how many whole GPU nodes are idle on the cluster
   the job asks for (GB200: hsg-vs-1, 4-GPU nodes). Fewer than 10, or no answer: don't submit yet.
4. **Recheck in 30 minutes** when rule 3 held a run back, and keep rechecking every 30 minutes until it is submitted.
5. **One job is always allowed** (user, 2026-12-21): when none of our jobs is queued, pending or running, submit one
   job whatever the number of idle nodes. Rule 3 applies again to the next one.

## Ledger: the permanent record of current and planned runs

`~/research/clusterbot-runs/requests.tsv` on the login node is the only record that outlives a session (user,
2026-12-21: sessions crash). Background waits and recheck timers die with their session, so a new session that
finds `queued`, `running` or `planned` lines resumes from it: confirm each active request's status
(`check_clusterbot_request`), restart its background wait, process requests that ended meanwhile (download skill),
then continue the planned ones in file order with this procedure. One tab-separated line per request:
`request_id  request_ts  posted  machine  job  state  note`.
- `posted`: Israel time. `job`: the config path (plus overrides) or the script. The run line of a config is
  `run https://github.com/MikeyShechter/Megatron-LM.git main 8g 3h distributed checkpoint gpu-model GB200 cpus 32 mem 256G -- bash clusterbot/train.sh <config>`;
  a script's line is in its header.
- Planned runs are in submission order; a `note` like "only after X passed" holds a run back until then.
- `state`: planned | queued | running | done | failed | cancelled. A planned run has `-` as ID and ts.
- Update it when you submit and whenever a background wait reports a status change or the end of a request.

## Procedure

1. **Count.** Active = ledger lines in `queued` or `running`. If a line's state may be stale, confirm it with
   `check_clusterbot_request(<ID>, "status")`. At 5 or more, submit nothing: the next job end (its background wait
   exits) brings you back here.
2. **None active?** At 0, submit the next planned run as in step 4 without asking for idle nodes (rule 5), then go
   on to step 3 for the runs after it.
3. **Idle nodes.** `ask_clusterbot`: "How many whole 4-GPU GB200 nodes are idle right now on hsg-vs-1, and how many
   GB200 GPUs are free? Just the two numbers." (B200: whole 8-GPU nodes on svg-1.) The inventory query sometimes
   fails: ask once more, then count it as fewer than 10.
4. **Submit** when at least 10 nodes are idle: post the `run` line, record its ID and ts in the ledger, start its
   background wait (clusterbot skill, "Following a request"). One count may cover the next runs of the same batch
   if it is under 10 minutes old and the idle nodes minus those the batch already took (2 per 8-GPU GB200 run) are
   still at least 10 before each one.
5. **Hold** when fewer than 10 are idle: mark the runs `planned`, tell the user in one line, and start
   `sleep 1800` with the Bash tool's `run_in_background` (description "Recheck ClusterBot idle nodes in 30 min").
   When it exits, start again at step 1. Keep at most one recheck timer running.
