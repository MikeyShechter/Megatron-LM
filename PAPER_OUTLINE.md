# Paper Outline

A map of the paper: what each section is for, what it holds now, and what is
still open. It is the map for stage 1 and the checklist for stage 1.5 (see
`PAPER.md`).

Claude drafted it on 2026-11-18 from the tex files. The user corrects it. The
user also edits the paper directly, so this file can fall behind. Check it
against the tex before relying on it. Update it when the structure changes.

Marks:

- (note): taken from a `\mikey{}` note or an outline item in the tex.
- (confirm): Claude's reading. The user has not confirmed it. Do not treat it
  as decided. The "For" lines are also Claude's reading.

## Story

From the introduction outline (the user's items, shortened):

1. MoE is important.
2. Load balancing (LB) is important. Loss-free methods are motivated by not
   interfering with the LM loss.
3. The aux loss is a naive STE of the LB objective. We propose an STE designed
   for LB: Quantile Correction (QC).
4. Treating the aux loss as the objective itself is incorrect. Optimizing the
   aux loss with an STE gives bad balance.
5. We get good performance.
6. Variants? (MaxVio objective, separate router weighter.) The question mark is
   the user's.

Main motivation for QC (the user, 2026-11-19): no interference with the LM
loss, while still being gradient-based optimization and not a hand-crafted
rule.

## Front matter (`main.tex`)

- Title: "Direct Load Balancing". Abstract: placeholder.
- Template: NeurIPS 2026. The target is ICML, and arXiv comes first.
- Order: Introduction, Related Work, Preliminaries and notation, Method,
  Experiments, Discussion. Appendix: Hyperparameter Sweep Results, Mass
  normalization, NeurIPS checklist.
- Open (confirm): the name. The title says "Direct Load Balancing". The Method
  builds up to "Quantile Correction (QC)". A note asks about "Quantile rect-STE
  (QRSTE)".

## 1. Introduction (`sections/introduction.tex`)

- For: the motivation, the idea, the claims.
- Now: the six-item outline above. No prose yet.

## 2. Related Work (`sections/related-work.tex`)

- For: place the work among MoE load-balancing methods and STE work.
- Now: reading notes in lists, not prose. The groups:
  - STE papers, with Daniel's notes (Bengio et al. is the identity STE, BNN is
    the rect STE, Quest).
  - The four Shazeer papers: sparsely-gated MoE, GShard, Switch, ST-MoE.
  - LB alternatives to the aux loss: DeepSeek loss-free, global LB ("Demons in
    the Detail"), BASE layers.
  - Big-model papers: Qwen2.5, OLMoE, DeepSeekMoE.
  - Perfect balance: expert choice routing, hash layers.
  - STE in MoE training: "Bridging Discrete and Backpropagation", sparse
    backpropagation for MoE, GRIN, unbiased gradient estimation with balanced
    assignments.
  - Orthogonal-expert methods, and a list of other papers to cite.
  - Unsure: ReMoE. Reading notes on MoE sparsity for reasoning tasks and on
    Skywork-MoE.
- Open:
  - (note, in the Method) Earlier work that used the identity STE still needs
    organizing.
  - (confirm) QB is used in the Method but has no entry in these notes. LongCat,
    ZAYA1 and the prior art from the literature searches are not in the notes
    either.

## 3. Preliminaries and notation (`sections/preliminaries.tex`), 4. Method (`sections/method.tex`)

The user asked for this split on 2026-11-19: the preliminaries are their own
section in their own file, and Method comes after.

- Section 3, Preliminaries and notation:
  - MoE layer: router, logits, probabilities (softmax or normalized sigmoid),
    top-K, gate, output.
  - Auxiliary LB loss: f_e, P_e, the loss.
  - QB bias computation. It stays here. The user: it is a preliminary.
- Section 4, Method. For: derive QC as an STE of the squared load objective.
  The aux loss appears as the identity-STE case. Claude wrote the first draft
  of this structure on 2026-11-19, on the user's request.
  - Opening: the squared load balance objective, its gradient, and the flow of
    the section. The old opening paragraph (DLB) is commented out under the
    heading.
  - 4.1 The auxiliary loss is an identity STE. It comes before the kernel form.
    The user does not want to treat the threshold m(p) as a constant without
    justification, and the justification is too much detail for this place.
  - 4.2 STE through indicators: margin, indicator form, Dirac delta, the kernel
    form, and one sentence that places the aux loss in it. Then the rect STE
    paragraph.
  - 4.3 Quantile Correction: the bias, the window, the kernel. Then a mass
    normalization paragraph that points to the appendix
    (`sections/mass_normalization.tex`).
  - 4.4 Comparing the kernels: the figure (`figures/kernels.tex`), then
    identity, rect and QC. It ends with the motivation: gradient-based, acts on
    each token, not a coarse hand-crafted rule per expert.
  - The user's wishes for 4.4 (2026-11-19):
    - The figure follows the "Rect STE vs Quantile Correction" page
      (https://claude.ai/artifact/JEaqH8C8gzWRKVGGm2WEo4): one very overloaded
      expert, one slightly underloaded expert, with identity (aux) too.
    - Token counts are empirical, not analytical, because rect has no
      analytical count. Point to the section that analyses the one-batch
      experiment ("One-Batch Balancing Cost",
      https://claude.ai/artifact/NZnaoeRuPMgJFktecj3AeP). That section is not
      written yet.
- Commented out in the file: the old opening paragraph, the old identity
  paragraph, the old DLB derivation, the DLB variants (MaxVio, uncentered,
  total violation, squared MaxVio), the specialization subsection.
- Open (note):
  - An appendix on optimizing the aux loss with a better STE: results and an
    explanation.
  - How to describe the weakness of the identity STE: "estimation error",
    "noise", or only the MoE intuition.
  - The identity STE through the indicator differs from the one through top-K
    (note in 4.2).
  - Rect STE: where to discuss the probability spread. Show empirically that the
    spread changes during training.
  - The name of QC.
  - QC and LM interference: cite the batch results. Maybe add runs with a 4x and
    a 16x bias.
- Open (confirm): choices that the runs fix and the text does not state yet.
  - Where the LB gradient enters (post or full post).
  - Detaching the threshold.
  - Mass normalization.
  - Attached or detached.
  - The half-token fix.
  - The number of bias iterations.
  - The final loss with its coefficient.

## 5. Experiments (`sections/experiments.tex`)

- For: the setting, the baselines, the results.
- Now: old text and old tables (modded-nanogpt, E=64, K=2 and 16). They will be
  replaced. Only Megatron results go in the paper.
- The user is reorganizing this section paragraph by paragraph (from
  2026-11-19). The small-scale settings are E=2048 K=2, E=768 K=3 and E=64 K=8.
  - Paragraph 1 (general setup, only what the three settings share) is updated
    to the Megatron details. The user's phrasing was kept. The claims about
    following a repository's defaults were removed on request.
  - Paragraph 2 (the three settings: hardware, layers, latent, router
    activation, parameter counts, training length) is updated too. E=2048 K=2
    is the main setting, because its sparsity makes LB harder. The facts are in
    the memory note `paper-small-scale-settings`.
  - The rest of the section is still old.
- Needed for stage 1.5 (confirm):
  - Setting: code base, model, MoE configuration (E, K, which layers, router
    activation), data, steps and tokens, batch size, optimizer, hardware,
    parameter counts.
  - Metrics: validation loss, MaxVio (end of run and whole run), local
    (dispatch) MaxVio. How the reported run of each method is chosen.
  - Baselines: aux loss, DeepSeek loss-free, QB, LongCat, ZAYA1, ID balancing.
  - Settings with runs (checked in runsdb on 2026-11-18): E=2048 K=2, which has
    almost all the runs, and E=64 K=8. Planned: E=768 K=3, and a large run with
    about 1B active parameters.
- Result groups on the results pages (confirm which go in):
  - Baselines, and the best run per method.
  - QC design choices: margin, normalization, activation, pre or post, detach,
    kernel (identity, rect, QC), half-token fix, attach, bias iterations.
  - Local against pooled balance.
  - Single-batch experiment: the LM cost of balancing with QC and with aux.
  - Bias and variance of the STE kernels (Monte Carlo).
  - Dead experts. Training MaxVio curves.
  - Other groups: split router-weighter, QB estimators, QB with the LM STE,
    balanced init, QC with QB routing, squared QC.
- Tables: the user adds them, or asks Claude to build them from the logs.

## 6. Discussion (`sections/discussion.tex`)

- Now: a three-item outline.
  1. Token dropping is not covered. Using an STE with such a practical metric
     would be interesting.
  2. Even the large runs are not that large.
  3. There may be better STE estimators.

## Appendix

- Hyperparameter Sweep Results (`sections/hyperparameter_sweep_results.tex`,
  `tables/`): old modded-nanogpt sweeps.
- Checklist (`sections/checklist.tex`): the NeurIPS template.
- Planned (note): the appendix on optimizing the aux loss with an STE.
- Planned (the user, 2026-11-19): an appendix that compares mass normalization
  with the 1/b height. Facts for it are in the memory note
  `mass-norm-vs-inv-b-e2048`.
- Planned (the user, 2026-11-19): the runtime of QC against the aux loss. A
  short statement in the experiments, and an appendix paragraph on the
  implementation. The material is in the last section of this file.

## Runtime of QC: material for the paper (2026-11-19)

Claude wrote this section on the user's request. Nothing here is in the tex
yet. Part A is a draft statement for the experiments. Part B is a draft
paragraph for the appendix. Part C lists the caveats that go with any runtime
number. Part D is the experiment on load imbalance and step time. Part E
holds all the details of the speed-up work.

### A. Statement for the experiments (draft)

Draft text.

With our implementation, QC costs about 30 ms more per iteration than the aux
loss on the same batch in the E=2048 setting (16 GPUs, 6 MoE layers). With a
batched Newton-Schulz the iteration takes 0.55 to 0.8 s, depending on the
nodes, so this is 3.5 to 6%. Balance gives part of it back. The model trained
with the aux loss is less balanced (train MaxVio 2.5 against 1.0), and that
alone costs it about 19 ms per iteration. At their own balance QC is about
11 ms slower per iteration, which is 1 to 2%. Full training runs on the same
nodes agree: QC took 948 ms per iteration and aux 918 and 930 ms in two
identical runs. So the two methods train at the same speed, within the
variation between two runs. In the E=768 setting QC is 2% slower (616 against
604 ms).

Numbers behind the draft (16 GPUs, same nodes, back to back, median step time,
44 to 54 iterations from iteration 4286, batched Newton-Schulz):

- QC against aux from the same checkpoint. Fast node set: 577 against 545 ms
  (+30 to +34 ms, about 6%). Slow node set: 824 against 796 ms (+27 ms, 3.4%).
- QC post (windows on the logits) against aux from its checkpoint, slow node
  set: 828 against 796 ms (+30 ms, 3.8%). Post and full post cost the same.
- Aux code on the aux-trained checkpoint against aux code on the QC-trained
  checkpoint: +17 to +19 ms on the fast node set and +20 ms on the slow one.
- With the per-matrix Newton-Schulz of the reported E=2048 runs the iteration
  is 2.7 s. The same 30 ms is then about 1%, below the noise between two runs
  (2,645 ms for QC and 2,719 ms for aux in single runs).
- Full runs on the same four nodes (job 3015680, part D): logged iteration
  time over iterations 301 to 3,900, aux 918 and 930 ms, QC 948 ms. Wall time
  for 3,900 iterations with evaluation and checkpoints: aux 1:10:02, QC
  1:11:44.

### B. Appendix paragraph on the implementation (draft)

QC adds two computations to the router. The first is the bias correction. For
every expert it needs a quantile of the margins over all tokens of the global
batch. We compute it exactly with a two-pass radix select on the bit pattern
of the margins. Each GPU counts its own tokens, and only per-expert counts are
communicated. The second is the surrogate loss. It is an elementwise window
over the token-by-expert margin matrix. We implement both as small CUDA
kernels. We also remove the points where the router waits for the GPU, and we
batch the communication of the logged statistics. These two changes speed up
every balancing method, not only QC. The optimized implementation gives
bit-identical training results to the reference implementation. The remaining
cost of QC over the aux loss is about 1 ms per MoE layer at E=768 and about
5 ms per MoE layer at E=2048.

### C. Caveats for any runtime number

- Deterministic mode. All our runs use Megatron's deterministic mode. It
  forces deterministic CUDA algorithms and the ring algorithm for the
  collectives. It costs about 9% of the iteration (measured 2026-11-19, 16
  GPUs, same nodes, QC, batched Muon): 568 against 520 ms at E=2048, and 614
  against 557 ms at E=768. The cost is in the deterministic algorithms. The
  ring algorithm alone changes nothing.
- The optimizer at E=2048. Those runs use Muon with one Newton-Schulz loop per
  expert matrix, 1,536 matrices per GPU. This loop is about 80% of the
  iteration: 2.65 s per iteration, against 0.58 s with the Newton-Schulz
  batched (QC, same nodes). So a difference between balancing methods looks
  small in percent there. The E=768 runs batch the Newton-Schulz, and the
  iteration is about 0.6 s.
- Node placement. The same run takes a different time on another set of
  nodes. In the 11-01 sweep, eight aux runs that differ only in a small
  deadband setting took 3.12 to 3.63 s per iteration. With the batched
  Newton-Schulz the same short benchmark took 545 ms on one node set and
  796 ms on another, which is 46% more. Two methods can only be compared on
  the same nodes in the same job.
- Iteration time excludes evaluation and checkpointing.
- Data loading. The data is 7.7 TB of tokens read by random access, with 2
  loader workers per GPU. A batch that was never read takes about 3.6 s per
  worker. So on cold data a run cannot go faster than about 1.5 s per
  iteration with 2 workers. Runs with the per-matrix Newton-Schulz (2.7 s) are
  not affected. Runs with a 0.55 s step are. Measured with cold data: 2
  workers about 1,500 ms per iteration, 4 workers 565 ms with stalls, 8
  workers 600 ms, 16 workers 650 ms. More workers take CPU from the training
  process (12 cores per GPU). Benchmarks read data that an earlier pass has
  already read. This is also why the first run of a benchmark job was slow.

### D. Load imbalance and step time

We ran the model trained with QC and the model trained with the aux loss with
the same code, the aux loss, from their checkpoints at iteration 4286. So only
the routing differs. E=2048 setting, 16 GPUs, 128 experts per GPU, batched
Newton-Schulz, on two node sets (jobs 3015658 and 3016608).

- QC-trained state: MaxVio 1.03, CV 0.18, top-10% share 0.135, busiest GPU
  +2.8%. Aux-trained state: MaxVio 2.5, CV 0.29, top-10% share 0.158, busiest
  GPU +4.6%.
- "Busiest GPU" is the load of the GPU with the most tokens over the mean
  load, averaged over the MoE layers.
- The aux-trained state costs 17 to 20 ms more per iteration than the
  QC-trained state, with the same code. This holds on both node sets.

Prediction for the full runs, written on 2026-11-19 before they ran:

- From the real checkpoints: balance gives QC about 19 ms back. This predicts
  QC about 11 ms slower per iteration (1 to 2%).

Actual full runs (job 3015680, 2026-11-20): QC, aux, aux, QC back to back on
the same four nodes. Batched Newton-Schulz, 8 loader workers, the code after
the speed-up. The first two runs are full runs. The two repeats stop at
iteration 3,900, because the job's time limit was too short for four full
runs.

| Run | Wall time | Iterations | Iteration time, 301 to 3,900 |
|---|---|---|---|
| QC, first run of the job | 2:00:03 | 6,000 | 1,037 ms |
| aux | 1:48:04 | 6,000 | 918 ms |
| aux, repeat | 1:10:02 | 3,900 | 930 ms |
| QC, repeat | 1:11:44 | 3,900 | 948 ms |

- Iteration time is the median of the logged time per iteration. It excludes
  evaluation.
- At the same iterations the second QC run is 10 ms slower than the aux run
  before it (1.1%). The two aux runs are identical runs, and the second is
  13 ms slower than the first (1.5%). So the difference between the methods
  is as large as the difference between two identical runs.
- The prediction from the real checkpoints (QC 11 ms slower) holds.
- The first run of the job cannot be compared. It was 89 ms per iteration
  slower than its identical repeat (9.4%). It read data that nothing had read
  before. So never-read data costs about 9% even with 8 loader workers.
- Identical runs gave the same loss and the same train MaxVio on all 3,900
  iterations.
- Balance in these runs: train MaxVio 1.16 for QC and 2.22 for aux over
  iterations 1,001 to 3,900. Val loss 3.2113 for QC and 3.2218 for aux. Test
  loss 3.2198 and 3.2309.
- The iteration time grows by about 4% during a run. For aux it is 904 ms
  over iterations 301 to 1,000 and 944 ms over 3,901 to 6,000. We do not know
  why. Balance improves over that span.
- The iteration time here is about 0.93 s. The benchmark gave 0.55 to 0.8 s.
  Possible reasons, not separated: the full runs log to wandb, they use 8
  loader workers, and they ran on another node set.

### E. Details of the speed-up work

All measurements below are ours, on JUPITER (GH200 GPUs). "Per layer" means per
MoE layer and per micro-batch of T = 32,768 tokens on one GPU.

How it was measured:

- A launcher wraps the training script and patches functions in memory. It
  records CUDA-synchronized time per function, the collectives, and every
  synchronizing CUDA call. The repo code is not changed by it.
- One-GPU runs use a tiny model (hidden 96) that keeps the real T and E. The
  router and the LB code work on [T, E] tensors, so their cost is the real one.
- 16-GPU runs use the real configs. They resume a trained run at iteration
  4286 and run 24 to 44 iterations. Old and new code run back to back on the
  same four nodes, interleaved, after a warm-up run.
- Every code version runs from a frozen snapshot, so numbers of different
  versions come from the same job.

Where the time went in the old code (E=768, K=3, one GPU):

- Router, per layer: 20.8 ms with QC and 10.4 ms with aux.
- QC only: the bias correction took 6.7 ms. Of that, 5.7 ms was the exact
  global quantile, mostly its two histogram passes. The QC loss took 3.4 ms.
- Shared by every method: the router metrics took 6.5 ms. The dispatch top-K
  took 1.7 ms. The second score pass and top-K for the LB loss took 1.4 ms.
- About 35 calls per layer forced the GPU to wait for the CPU. Most of them
  copied a Python scalar to the GPU.
- Between iterations, summing the logged metrics over the GPUs took 176
  collectives and about 36 ms.

Changes that leave the training bit-identical (losses, gradients, weights).
They are always on. A few logged diagnostics move in the last digit, as noted.

1. Exact margin. The old code also built an int64 [T, E] tensor with the index
   of the competing expert. Nothing used it on this path. It is gone.
2. Exact global quantile (the bias correction, and QB with EQB). It is a
   two-pass radix select on the bfloat16 bit pattern of the margins. Each pass
   counts one byte per expert, and only the [E, 256] counts are summed over
   the GPUs.
   - The values are rounded to bfloat16 once and read as bytes. The old code
     built a 16-bit order key with integer arithmetic for each pass.
   - The counts travel as int32 instead of int64.
   - Each pass is one CUDA kernel. One thread owns one expert column of a tile
     of rows. It counts into a private histogram in shared memory and merges
     with atomic adds. The counts are integers, so the result does not depend
     on the order.
   - The two bin selections are one small kernel each. They replaced about 25
     tiny tensor operations (cumulative sum, search, gathers).
3. Valid tokens. Without padding and token dropping every token is valid. The
   code now knows this and skips a check that waited for the GPU.
4. QC loss.
   - The STE window is built once in the forward pass, by a kernel that also
     counts the tokens in each expert's window. The backward pass reuses it.
     The old backward pass built the window again.
   - With a detached threshold, the margin on the normalized scores only
     passes the gradient through. It is no longer computed.
   - The loss needs the tokens per expert, summed over the GPUs. They now ride
     on the first all-reduce of the quantile. This saves one collective per
     layer.
5. Scalars. Constants live on the GPU and are reused. This removed about 22
   CPU-to-GPU copies per layer.
6. Router metrics (shared by all methods).
   - They run without autograd.
   - Without token dropping, the drop statistics are zero and are not computed.
   - The two largest gate values per token are read from the K selected
     entries. The old code ran a top-2 over [T, E].
   - The entropy and the probability sums are one pass each, in a kernel that
     adds in float64. Only logged values move, by about 1e-7 relative:
     `router_entropy`, `router_values/f_p_l1` and the logged aux loss value of
     aux runs.
7. Metric tracker. All logged router metrics sit in four buffers. One
   all-reduce per buffer replaces two per metric. Between iterations this is
   12 collectives instead of 176. On several GPUs a few logged values move in
   the last digit, for example `avg_1_2_coef_diff`.
8. The kernels are compiled with nvcc on first use and called through ctypes.
   Every kernel has a PyTorch path with the same result. It is used when the
   kernels cannot be built.

One optional change that is not bit-identical. It is off by default.

- Shared top-K (`moe_router_shared_lb_topk`). One score pass and one
  top-(K+1) serve the dispatch, the LB loss and the metrics. The two paths
  differ only on exact score ties and in the rounding of the router gradient.
  That is enough for a run to drift from its twin, as another seed would.
- On 16 GPUs it gave no gain at E=768 and about 1% at E=2048. So the default
  is the bit-identical path.

Checks:

- A test dumps 8,128 tensors of the LB functions and of the router (outputs,
  gradients, tracked and logged values) for old and new code. With the float64
  metric sums switched off there are 0 differences.
- Same seed, real E=768 config, 16 GPUs: old and new code give identical
  losses and gradient norms on all 704 rank-iterations. This holds for QC and
  for aux, in two runs each. At E=2048 the check ran on the version before the
  last three changes (bin-selection kernels, folded all-reduce, metric sums).
  It matched on all 24 iterations.
- The kernels have a self-test against the PyTorch path (32 inputs with ties,
  infinities, denormals and several ranks).

Results, old code against final code:

- Router on one GPU, per layer: QC 20.8 to 8.7 ms at E=768 and 34.4 to 12.7 ms
  at E=2048. Aux 10.4 to 5.6 ms at E=768.
- Kernels alone, E=768 and E=2048: exact quantile 1.43 to 0.49 ms and 2.47 to
  1.14 ms. Window with sizes 0.24 to 0.15 ms and 0.61 to 0.18 ms. Window
  backward 0.23 to 0.10 ms and 0.60 to 0.13 ms. Metric sums 0.31 to 0.12 ms
  and 0.71 to 0.20 ms.
- No call in the router waits for the GPU any more (was about 35 per layer).
- Real E=768 config, 16 GPUs, median per iteration: QC 766 to 616 ms. Aux 682
  to 604 ms. The gap between QC and aux went from 84 ms to 12 ms. That is 2%
  of the iteration, or about 1 ms per MoE layer.
- Real E=2048 config, 16 GPUs: QC 2.83 to 2.71 s per iteration. Most of this
  iteration is the optimizer (Muon, one Newton-Schulz loop per expert matrix).

What we learned:

- One-GPU timings with synchronization overstate the gain. The last round of
  changes saved 1.7 ms per layer there and about 0.5 ms per layer on 16 GPUs.
- The first run of a job is slow. Benchmarks need a warm-up run.
- Absolute times depend on the setup and on the nodes. In the E=768 sweep (old
  code, full runs) aux took 832 ms per iteration and QC 925 ms. The same two
  configs took 682 and 766 ms in the benchmark. So two methods must be
  compared on the same nodes in the same job.
