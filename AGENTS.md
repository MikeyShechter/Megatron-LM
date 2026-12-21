# Repository Guidelines

This is a research fork of Megatron-LM, not an upstream contribution workflow.
Treat the repository as an active experiment workspace.

## General Instructions

- When I ask you to do something, do that and nothing else. If you believe you
  should do something else as well, ask first.
- Do not add checks, preflights, guards, validation steps, or similar launch
  logic unless I specifically ask for it or specifically approve it after you
  ask.
- Sometimes I will ask you to run things yourself, or to iterate, make changes,
  and test until it works. That is a very strong tool when requested. If I do not ask for
  that, do not use that style because it uses too many tokens: make the requested change, and if you think you need to test things to make it work, tell me. The thing is, simply running a small test run is often much cheaper and faster for me than waiting for you to cover all the test cases. 
- Take your time and think about the correct solution before implementing. The instructions above do not mean you should rush. 
- If something is unclear, you have two options: either ask about it before implementing or if you believe you know what to do, simply do it and mention the decision you made at the end.

## Runtime Environment

- Runs target an offline GPU node.
- The container used by `run_megatron.sh` is:
  `/e/data1/mmlaion/shechter1/containers/megatron-lm-dev.sif`.
- The main entry point for training runs is:
  `run_megatron.sh`.

## Submitting Runs

- I use the conda environment `megatron-submit` to submit runs to SLURM.
- Submissions are done with the `submit_multiple.py` script. You don't have to read it unless we change something in the submission.
- You are not expected to submit jobs with this workflow unless I explicitly ask,
  but this context should guide changes related to configs or launch behavior.
- An example of a valid config file for `submit_multiple.py` is:
  `configs/test_JSC.yaml`.

## Research Context

The current research focus is load balancing loss.

Relevant arguments:

- `moe_router_load_balancing_type`
- `load_balance_ste_width`
- `moe_aux_loss_coeff`

Known bugs in past runs (do not use their results):

- QC + QB routing (`quantile_correction_qb_routing`), fixed 2026-12-09. Before that date the routing bias was set
  to QC's delta_b of the router's own, unbiased scores, which is not QB's bias update (QB takes each token's
  competitor with its current bias). Every run with this flag that started before 2026-12-09 used the buggy bias:
  `26-11-10-experts2048_every2_qc_qb_routing` (runs 000–002), `26-12-07-experts2048_every2_bias_split_s1002` run 004
  and `26-12-07-experts2048_every2_qc_qb_routing_s1002`. Do not use them. Do not bring the old update back as an
  option either: when code deviates from a method's definition, that is a bug to fix, not a variant to keep
  (user, 2026-12-09).

## Paper

- The paper ("Direct Load Balancing", NeurIPS 2026 template) is an Overleaf
  project synced through git (`https://git@git.overleaf.com/69e605251838c6ba1aa83140`), cloned at
  `/e/data1/mmlaion/shechter1/repos/69e605251838c6ba1aa83140` on Jupiter and at `~/repos/lb-paper` on the
  Technion login node. Overleaf's git asks for the user's Overleaf git token: the user clones, pulls and
  pushes with it; never ask for the token.
- Entry point: `main.tex`. Sections are in `sections/`, tables in `tables/`,
  macros in `macros.tex`, bibliography in `bib.bib`. `neurips_2026.tex` is the
  NeurIPS template sample and is not included by `main.tex`.
- Whenever I ask about the paper, start by reading `PAPER.md` in the root of
  this repository. It holds my rules and preferences for working on the paper.
