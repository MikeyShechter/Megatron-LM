"""Forced quantile-balancing (QB) calibration (TrainingConfig.qb_force_*).

A refit sets every QB router's bias with the current weights:
  1. a forward pass over calibration batches, routing with the current bias, keeps each router's
     QB scores (`TopKRouter.qb_force_mode = "record"`);
  2. QB dual steps on the scores pooled over the data-parallel group, from the current bias, as
     finalize_model_grads does with moe_quantile_bias_iterations; the result is centered and set
     as `qb_beta`;
  3. a second pass over the same batches with the new bias (with the same dropout masks in train
     mode) counts the selections: the "train" MaxVio, the balance of the batches the bias was
     fitted on.

The calibration batches are a separate stream: the train split built with qb_force_data_seed. The
calibration passes draw their dropout masks from an RNG seeded for the refit, and the RNG states are
restored afterwards, so a refit changes nothing in training except the bias: the training and
validation data, the dropout masks and the logged router metrics stay the same.

MaxVio here is MaxVioGlobal as in the runs: per MoE layer E * max_e f_e - 1 on the loads of all
the batches, then the mean over layers. Besides "train" (the fitted batches, measured by the
second pass), a refit reports "start" (the same batches under the bias before the refit) and "fit"
(the batches re-routed with the new bias from the kept scores: no interaction between layers).
"""

import json
import os
import time

import torch

from megatron.core import mpu, tensor_parallel
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine
from megatron.core.transformer.moe.moe_utils import (
    get_moe_router_metrics_tracker,
    qb_global_beta,
)
from megatron.core.transformer.moe.router import TopKRouter
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.global_vars import get_args, get_wandb_writer
from megatron.training.utils import print_rank_0, unwrap_model

# Rows per chunk when re-routing kept scores ([rows, experts] fp32 temporaries of ~0.5 GB).
_CHUNK_ROWS = 1 << 16

_STATE = {
    "provider": None,  # train_valid_test_dataset_provider from pretrain()
    "train_iter": None,  # calibration stream of the training-step refits
    "eval_batches": None,  # fixed calibration batches of the eval-mode refits
    "eval_forced_at": None,  # iteration of the last eval-mode refit
}


def setup(train_valid_test_dataset_provider):
    """Remember the dataset provider; the calibration stream is built on first use."""
    _STATE["provider"] = train_valid_test_dataset_provider


# ----------------------------------------------------------------------------- data


def _build_split(split, seed, num_samples):
    """One split of the training data blend, with dataset shuffle seed `seed` (the others empty)."""
    args = get_args()
    sizes = [0, 0, 0]
    sizes[split] = num_samples
    saved_seed = args.data_seed
    args.data_seed = seed
    try:
        datasets = _STATE["provider"](sizes)
    finally:
        args.data_seed = saved_seed
    dataset = datasets[split]
    return dataset[0] if isinstance(dataset, list) else dataset


def _calibration_loader(offset):
    """Calibration stream from sample `offset`: the train split shuffled with qb_force_data_seed,
    in micro-batches of micro_batch_size per data-parallel rank."""
    args = get_args()
    dataset = _build_split(0, args.qb_force_data_seed, args.train_iters * args.global_batch_size)
    saved_workers = args.num_workers
    args.num_workers = args.qb_force_num_workers
    try:
        loader = build_pretraining_data_loader(dataset, offset)
    finally:
        args.num_workers = saved_workers
    return loader


def _num_microbatches(num_batches):
    """Micro-batches per rank in `num_batches` batches of global_batch_size sequences."""
    args = get_args()
    return num_batches * args.global_batch_size // (args.micro_batch_size * args.data_parallel_size)


def _take(iterator, n):
    """The next n batches. Kept batches share one attention mask when the masks are equal (the
    causal mask, 32 MB per micro-batch), so that 100+ cached batches stay small."""
    batches = []
    for _ in range(n):
        batch = next(iterator)
        mask = batch.get("attention_mask") if isinstance(batch, dict) else None
        first = batches[0].get("attention_mask") if batches else None
        if mask is not None and first is not None and torch.equal(first, mask):
            batch["attention_mask"] = first
        batches.append(batch)
    return batches


def _eval_batches(num_batches):
    """The first `num_batches` calibration batches at qb_force_eval_data_offset (cached)."""
    args = get_args()
    need = _num_microbatches(num_batches)
    cached = _STATE["eval_batches"]
    if cached is None or len(cached) < need:
        loader = _calibration_loader(args.qb_force_eval_data_offset)
        cached = _take(iter(loader), need)
        del loader
        _STATE["eval_batches"] = cached
    return cached[:need]


# ----------------------------------------------------------------------------- model passes


def _qb_routers(model):
    return [
        m
        for chunk in model
        for m in unwrap_model(chunk).modules()
        if isinstance(m, TopKRouter) and getattr(m, "qb_beta", None) is not None
    ]


def _rng_state():
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
        tensor_parallel.get_cuda_rng_tracker().get_states(),
    )


def _set_rng_state(state):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])
    # set_states adopts the dict it gets, and later forks replace its entries: pass a copy.
    tensor_parallel.get_cuda_rng_tracker().set_states(dict(state[2]))


def _seed_calibration_rng(key):
    """Seed the CUDA generator and the RNG tracker like initialization does, with a seed of its own
    per `key` (the refit), so calibration passes draw dropout masks independent of training's."""
    args = get_args()
    seed = args.seed + 100 * mpu.get_pipeline_model_parallel_rank() + 99991 * (key + 11)
    if args.data_parallel_random_init:
        seed += 10 * mpu.get_data_parallel_rank()
    tensor_parallel.model_parallel_cuda_manual_seed(
        seed,
        args.te_rng_tracker,
        args.inference_rng_tracker,
        use_cudagraphable_rng=args.cuda_graph_impl != "none",
    )


def _forward(model, forward_step_func, config, batches, train_mode):
    """Forward-only pass over `batches` (micro-batches of this rank) without gradients."""
    args = get_args()
    was_training = model[0].training
    for module in model:
        module.train(train_mode)
    rerun_state_machine = get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)
    timers = config.timers
    config.timers = None
    try:
        with torch.no_grad():
            get_forward_backward_func()(
                forward_step_func=forward_step_func,
                data_iterator=iter(batches),
                model=model,
                num_microbatches=len(batches),
                seq_length=args.seq_length,
                micro_batch_size=args.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
            )
    finally:
        config.timers = timers
        rerun_state_machine.set_mode(rerun_mode)
        for module in model:
            module.train(was_training)


def _maxvio(counts):
    """MaxVio of a load vector: E * max f - 1."""
    counts = counts.double()
    return (counts.max() / counts.mean() - 1.0).item()


def _summary(per_layer):
    return {
        "maxvio": sum(per_layer) / len(per_layer),
        "worst": max(per_layer),
        "layers": [round(v, 4) for v in per_layer],
    }


def _count_selections(scores_list, beta, topk):
    """Selections per expert of the kept scores routed with `beta`, summed over the data-parallel
    group: the same top-k as the router's (`qb_dual_update`)."""
    counts = torch.zeros(beta.numel(), dtype=torch.long, device=beta.device)
    for scores in scores_list:
        for chunk in scores.split(_CHUNK_ROWS):
            indices = (chunk - beta).topk(topk + 1, dim=1).indices[:, :-1]
            selected = torch.zeros(chunk.shape, dtype=torch.bool, device=chunk.device)
            counts += selected.scatter_(1, indices, True).sum(dim=0)
    torch.distributed.all_reduce(counts, group=mpu.get_data_parallel_group(with_context_parallel=True))
    return counts


def _qb_fit(router, scores_list, beta0, iterations, config):
    """`iterations` QB dual steps on the kept scores from `beta0`; the same steps as
    `_update_router_qb_beta` (uncentered)."""
    estimator = config.moe_quantile_estimator
    num_rows = sum(scores.shape[0] for scores in scores_list)
    margins = torch.empty(
        (num_rows, config.num_moe_experts), dtype=torch.float32, device=beta0.device
    )
    beta = beta0
    for _ in range(iterations):
        row = 0
        for scores in scores_list:
            for chunk in scores.split(_CHUNK_ROWS):
                alpha = (chunk - beta).topk(router.topk + 1, dim=1).values[:, -1:]
                torch.sub(chunk, alpha, out=margins[row : row + chunk.shape[0]])
                row += chunk.shape[0]
        beta = qb_global_beta(
            margins,
            router.topk,
            config.num_moe_experts,
            mpu.get_data_parallel_group(with_context_parallel=True),
            estimator,
            num_bins=config.moe_quantile_histogram_bins,
            value_range=(
                router.qb_histogram_value_range(beta) if estimator == "histogram" else None
            ),
        )
    del margins
    return beta


def _set_fitted_biases(routers, scores_lists, beta0s, iterations, config):
    """Fit and set every router's bias; centered per layer like finalize_model_grads.
    0 iterations sets the starting biases unchanged."""
    if iterations == 0:
        for router, beta0 in zip(routers, beta0s):
            router.qb_beta.copy_(beta0)
        return
    betas = torch.stack(
        [
            _qb_fit(router, scores_list, beta0, iterations, config)
            for router, scores_list, beta0 in zip(routers, scores_lists, beta0s)
        ]
    )
    betas = betas - betas.mean(dim=-1, keepdim=True)
    for router, beta in zip(routers, betas):
        router.qb_beta.copy_(beta)


def _record_pass(model, forward_step_func, config, routers, batches, train_mode):
    """Forward over `batches` keeping every router's QB scores (one tensor per micro-batch)."""
    for router in routers:
        router.qb_force_mode = "record"
        router.qb_force_buffer = []
    try:
        _forward(model, forward_step_func, config, batches, train_mode)
    finally:
        for router in routers:
            router.qb_force_mode = None
    scores_lists = [router.qb_force_buffer for router in routers]
    for router in routers:
        router.qb_force_buffer = []
    return scores_lists


def _count_pass(model, forward_step_func, config, routers, batches, train_mode):
    """Forward over `batches` with the current biases; per-layer MaxVio of the selections."""
    for router in routers:
        router.qb_force_mode = "count"
        router.qb_force_counts = torch.zeros(
            config.num_moe_experts, dtype=torch.long, device=torch.cuda.current_device()
        )
    try:
        _forward(model, forward_step_func, config, batches, train_mode)
    finally:
        for router in routers:
            router.qb_force_mode = None
    counts = torch.stack([router.qb_force_counts for router in routers])
    for router in routers:
        router.qb_force_counts = None
    torch.distributed.all_reduce(
        counts, group=mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
    )
    return [_maxvio(c) for c in counts]


def refit(model, forward_step_func, config, batches, iterations, train_mode, key):
    """Refit every QB router's bias on `batches` from its current bias (see the module docstring).
    Both passes draw the same dropout masks, from an RNG seeded with `key`; the RNG states are
    restored afterwards. Returns the start, fit and train MaxVio summaries."""
    routers = _qb_routers(model)
    rng = _rng_state()
    torch.cuda.empty_cache()  # the kept scores take ~1.6 GB per batch; free the training step's cache
    try:
        _seed_calibration_rng(key)
        scores_lists = _record_pass(model, forward_step_func, config, routers, batches, train_mode)
        beta0s = [router.qb_beta.detach().clone() for router in routers]
        start = [
            _maxvio(_count_selections(s, b, r.topk))
            for r, s, b in zip(routers, scores_lists, beta0s)
        ]
        _set_fitted_biases(routers, scores_lists, beta0s, iterations, config)
        fit = [
            _maxvio(_count_selections(s, r.qb_beta, r.topk)) for r, s in zip(routers, scores_lists)
        ]
        del scores_lists
        torch.cuda.empty_cache()
        _seed_calibration_rng(key)
        train = _count_pass(model, forward_step_func, config, routers, batches, train_mode)
    finally:
        _set_rng_state(rng)
    torch.cuda.empty_cache()
    return {"start": _summary(start), "fit": _summary(fit), "train": _summary(train)}


# ----------------------------------------------------------------------------- training hooks


def _log(prefix, iteration, result, seconds):
    metrics = {
        f"{prefix}/start_MaxVioGlobal": result["start"]["maxvio"],
        f"{prefix}/fit_MaxVioGlobal": result["fit"]["maxvio"],
        f"{prefix}/train_MaxVioGlobal": result["train"]["maxvio"],
        f"{prefix}/train_MaxVioGlobalWorstLayer": result["train"]["worst"],
        f"{prefix}/seconds": seconds,
    }
    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.log(metrics, iteration)
    print_rank_0(
        f" {prefix} at iteration {iteration} | MaxVioGlobal start {result['start']['maxvio']:.4f}"
        f" | fit {result['fit']['maxvio']:.4f} | train {result['train']['maxvio']:.4f}"
        f" (layers {result['train']['layers']}) | {seconds:.1f} s"
    )


def force_training_step(model, forward_step_func, config, step):
    """Refit before training step `step` (1-indexed) when it is in the forcing range."""
    args = get_args()
    if args.qb_force_start_iter is None or not (
        args.qb_force_start_iter <= step <= args.qb_force_end_iter
    ):
        return
    start_time = time.time()
    if _STATE["train_iter"] is None:
        _STATE["train_iter"] = iter(_calibration_loader(args.qb_force_data_offset))
    batches = _take(_STATE["train_iter"], _num_microbatches(args.qb_force_batches))
    result = refit(
        model, forward_step_func, config, batches, args.qb_force_bias_iterations, train_mode=True,
        key=step,
    )
    if step == args.qb_force_end_iter:
        _STATE["train_iter"] = None  # stops the loader's workers
    _log("qb_force", step, result, time.time() - start_time)


def force_before_eval(model, forward_step_func, config, iteration):
    """With qb_force_eval: refit in eval mode on the fixed calibration batches before an evaluation
    at an iteration in the forcing range (once per iteration)."""
    args = get_args()
    if not (
        args.qb_force_eval
        and args.qb_force_start_iter is not None
        and args.qb_force_start_iter <= iteration <= args.qb_force_end_iter
        and _STATE["eval_forced_at"] != iteration
    ):
        return
    start_time = time.time()
    batches = _eval_batches(args.qb_force_batches)
    result = refit(
        model, forward_step_func, config, batches, args.qb_force_bias_iterations, train_mode=False,
        key=1_000_000 + iteration,
    )
    _STATE["eval_forced_at"] = iteration
    _log("qb_force_eval", iteration, result, time.time() - start_time)


# ----------------------------------------------------------------------------- eval-only sweep


def _eval_iters():
    """eval_iters of the regular validation set (a list when task-loss sets are configured)."""
    eval_iters = get_args().eval_iters
    return eval_iters[0] if isinstance(eval_iters, list) else eval_iters


def _validation_batches():
    """eval_iters validation batches from qb_force_sweep_val_offset (micro-batches of this rank)."""
    args = get_args()
    offset = args.qb_force_sweep_val_offset
    per_batch = args.eval_global_batch_size
    dataset = _build_split(1, args.data_seed, offset + _eval_iters() * per_batch)
    loader = build_pretraining_data_loader(dataset, offset)
    n = _eval_iters() * per_batch // (args.eval_micro_batch_size * args.data_parallel_size)
    batches = _take(iter(loader), n)
    del loader
    return batches


def _validate(model, forward_step_func, config, val_batches):
    """Validation loss and per-layer MaxVio (loads pooled over the batches) with the current biases."""
    from megatron.training.training import evaluate

    args = get_args()
    consumed_valid_samples = args.consumed_valid_samples
    loss_dict, _, _ = evaluate(
        forward_step_func, iter(val_batches), model, None, config, verbose=False,
        eval_iters=_eval_iters(),
    )
    args.consumed_valid_samples = consumed_valid_samples
    counts = get_moe_router_metrics_tracker()["tokens_per_expert"].round().to(torch.int64)
    torch.distributed.all_reduce(counts, group=mpu.get_pipeline_model_parallel_group())
    torch.distributed.all_reduce(
        counts, group=mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
    )
    per_layer = [_maxvio(c) for c in counts if c.sum() > 0]
    loss = loss_dict["lm loss"].item() if "lm loss" in loss_dict else None
    return loss, per_layer


def _write_sweep(rows, layer_numbers):
    args = get_args()
    if torch.distributed.get_rank() != 0 or not args.qb_force_sweep_out:
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.qb_force_sweep_out)), exist_ok=True)
    with open(args.qb_force_sweep_out, "w") as f:
        json.dump(
            {
                "load": args.load,
                "iteration": args.iteration,
                "train_mode": args.qb_force_sweep_train_mode,
                "data_seed": args.qb_force_data_seed,
                "data_offset": args.qb_force_eval_data_offset,
                "val_offset": args.qb_force_sweep_val_offset,
                "eval_iters": _eval_iters(),
                "global_batch_size": args.global_batch_size,
                "layer_numbers": layer_numbers,
                "rows": rows,
            },
            f,
            indent=1,
        )


def run_sweep(model, forward_step_func, config):
    """Eval-only sweep over calibration batch counts x QB step counts (qb_force_sweep_*).
    Rewrites qb_force_sweep_out after every setting."""
    args = get_args()
    batch_counts = sorted(int(b) for b in args.qb_force_sweep_batches.split(","))
    step_counts = [int(i) for i in args.qb_force_sweep_iterations.split(",")]
    train_mode = args.qb_force_sweep_train_mode
    routers = _qb_routers(model)
    layer_numbers = [router.layer_number for router in routers]
    beta0s = [router.qb_beta.detach().clone() for router in routers]

    calibration = _eval_batches(batch_counts[-1])
    val_batches = _validation_batches()
    rng = _rng_state()

    rows = []
    loss, val = _validate(model, forward_step_func, config, val_batches)
    rows.append({"batches": 0, "iterations": 0, "val_loss": loss, "val": _summary(val)})
    _write_sweep(rows, layer_numbers)
    print_rank_0(f" qb_force sweep: starting bias | val loss {loss:.5f} | val MaxVioGlobal "
                 f"{rows[-1]['val']['maxvio']:.4f}")

    _seed_calibration_rng(0)
    scores_lists = _record_pass(model, forward_step_func, config, routers, calibration, train_mode)
    for num_batches in batch_counts:
        n = _num_microbatches(num_batches)
        prefix = [scores[:n] for scores in scores_lists]
        start = [
            _maxvio(_count_selections(s, b, r.topk)) for r, s, b in zip(routers, prefix, beta0s)
        ]
        for iterations in step_counts:
            start_time = time.time()
            _set_fitted_biases(routers, prefix, beta0s, iterations, config)
            fit = [_maxvio(_count_selections(s, r.qb_beta, r.topk)) for r, s in zip(routers, prefix)]
            _seed_calibration_rng(0)
            train = _count_pass(model, forward_step_func, config, routers, calibration[:n], train_mode)
            _set_rng_state(rng)
            loss, val = _validate(model, forward_step_func, config, val_batches)
            rows.append(
                {
                    "batches": num_batches,
                    "iterations": iterations,
                    "start": _summary(start),
                    "fit": _summary(fit),
                    "train": _summary(train),
                    "val_loss": loss,
                    "val": _summary(val),
                    "seconds": time.time() - start_time,
                }
            )
            _write_sweep(rows, layer_numbers)
            r = rows[-1]
            print_rank_0(
                f" qb_force sweep: {num_batches} batches x {iterations} iterations | MaxVioGlobal "
                f"start {r['start']['maxvio']:.4f} fit {r['fit']['maxvio']:.4f} "
                f"train {r['train']['maxvio']:.4f} val {r['val']['maxvio']:.4f} | val loss "
                f"{loss:.5f} | {r['seconds']:.1f} s"
            )
    del scores_lists, prefix
    for router, beta0 in zip(routers, beta0s):
        router.qb_beta.copy_(beta0)
    print_rank_0(f" qb_force sweep: wrote {args.qb_force_sweep_out}")


# ----------------------------------------------------------------------------- IQB sweep (per layer)

# Bins of a token's extra selected-mass loss against the starting bias (mean over MoE layers of
# r_start - r, r = selected softmax mass / top-k softmax mass): below, at and above zero.
_MASS_BINS = [-1.0, -1e-6, 1e-6, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0]


def _qb_fit_snapshots(router, scores_list, beta0, step_counts, config):
    """QB dual steps from `beta0` up to max(step_counts) (the same steps as `_qb_fit`), keeping the
    bias after each count in `step_counts`, the RMS change of every step (common shift removed), and
    the MaxVio of the kept scores after every step (index 0: at `beta0`)."""
    estimator = config.moe_quantile_estimator
    num_rows = sum(scores.shape[0] for scores in scores_list)
    margins = torch.empty(
        (num_rows, config.num_moe_experts), dtype=torch.float32, device=beta0.device
    )
    wanted = set(step_counts)
    beta, snaps, trace, mvs = beta0, {}, [], []
    group = mpu.get_data_parallel_group(with_context_parallel=True)
    tol, quiet = get_args().qb_force_sweep_stop_tol, 0
    for step in range(1, max(step_counts) + 1):
        shift = get_args().qb_force_sweep_shifted_quantile
        row = 0
        counts = torch.zeros(beta.numel(), dtype=torch.long, device=beta.device)
        for scores in scores_list:
            for chunk in scores.split(_CHUNK_ROWS):
                top = (chunk - beta).topk(router.topk + 1, dim=1)
                alpha = top.values[:, -1:]
                # The selections at the current bias (the same top-k as `_count_selections`).
                selected = torch.zeros(chunk.shape, dtype=torch.bool, device=chunk.device)
                counts += selected.scatter_(1, top.indices[:, :-1], True).sum(dim=0)
                del selected, top
                out = margins[row : row + chunk.shape[0]]
                torch.sub(chunk, alpha, out=out)
                if shift:
                    out.sub_(beta)
                row += chunk.shape[0]
        torch.distributed.all_reduce(counts, group=group)
        mvs.append(_maxvio(counts))
        new = qb_global_beta(
            margins,
            router.topk,
            config.num_moe_experts,
            group,
            estimator,
            num_bins=config.moe_quantile_histogram_bins,
            value_range=(
                router.qb_histogram_value_range(beta) if estimator == "histogram" else None
            ),
        )
        if shift:
            # The same quantile, taken on margins - beta: near convergence the values are near 0,
            # where the bf16 rounding of the exact estimator is fine.
            new = new + beta
        d = new - beta
        trace.append((d - d.mean()).pow(2).mean().sqrt().item())
        beta = new
        if step in wanted:
            snaps[step] = beta.clone()
        if tol > 0:
            # The same on every rank: the bias comes from the pooled quantile.
            quiet = quiet + 1 if trace[-1] < tol else 0
            if quiet >= 10:
                for count in step_counts:
                    if count > step:
                        snaps[count] = beta.clone()
                break
    del margins
    mvs.append(_maxvio(_count_selections(scores_list, beta, router.topk)))
    return snaps, trace, mvs


def _capture_losses(forward_step_func, store):
    """forward_step_func whose loss function also appends the micro-batch's per-token losses."""

    def step(data_iterator, model, *args, **kwargs):
        output, loss_fn = forward_step_func(data_iterator, model, *args, **kwargs)

        def wrapped(output_tensor, *a, **kw):
            store.append(output_tensor.detach().float().reshape(-1).clone())
            return loss_fn(output_tensor, *a, **kw)

        return output, wrapped

    return step


def _validate_iqb(model, forward_step_func, config, val_batches, routers, start=None):
    """Validation with the current biases: loss, per-layer MaxVio, each token's selected mass ratio r
    per layer, and with `start` (this function's result for the starting bias) the token-level
    loss change against it, binned by the extra mass lost."""
    from megatron.training.training import evaluate

    args = get_args()
    losses = []
    for router in routers:
        router.qb_mass_record = []
    consumed_valid_samples = args.consumed_valid_samples
    try:
        loss_dict, _, _ = evaluate(
            _capture_losses(forward_step_func, losses), iter(val_batches), model, None, config,
            verbose=False, eval_iters=_eval_iters(),
        )
    finally:
        records = [router.qb_mass_record for router in routers]
        for router in routers:
            router.qb_mass_record = None
    args.consumed_valid_samples = consumed_valid_samples
    counts = get_moe_router_metrics_tracker()["tokens_per_expert"].round().to(torch.int64)
    torch.distributed.all_reduce(counts, group=mpu.get_pipeline_model_parallel_group())
    group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
    torch.distributed.all_reduce(counts, group=group)
    out = {
        "loss": loss_dict["lm loss"].item(),
        "maxvio": [_maxvio(c) for c in counts if c.sum() > 0],
        "tok_loss": torch.cat(losses),
        "tok_r": torch.stack([torch.cat(r) for r in records]),  # [layers, tokens]
    }
    r = out["tok_r"]
    # Per layer: mean r, share of tokens re-routed away from their own top-k, and r's histogram.
    # One-hot sums instead of histc / index_add_, which are not deterministic on CUDA.
    sums = torch.stack([r.sum(dim=1), (r < 1 - 1e-6).sum(dim=1).float()]).double()
    bins20 = torch.arange(20, device=r.device)
    hist = torch.stack([
        ((x * 20).floor().clamp(0, 19).long().unsqueeze(1) == bins20).sum(dim=0) for x in r
    ]).double()
    n = torch.tensor([float(r.shape[1])], dtype=torch.float64, device=r.device)
    for t in (sums, hist, n):
        torch.distributed.all_reduce(t, group=group)
    out["mass"] = {
        "mean_r": (sums[0] / n).tolist(),
        "rerouted": (sums[1] / n).tolist(),
        "hist": (hist / n).tolist(),
    }
    if start is not None:
        dl = (out["tok_loss"] - start["tok_loss"]).double()
        lost = (start["tok_r"] - r).mean(dim=0).double()  # extra mass lost, mean over layers
        edges = torch.tensor(_MASS_BINS, dtype=torch.float64, device=dl.device)
        idx = torch.bucketize(lost.clamp(-1.0, 1.0), edges[1:-1])
        nb = len(_MASS_BINS) - 1
        onehot = (idx.unsqueeze(1) == torch.arange(nb, device=idx.device)).double()
        bins = torch.stack([onehot.sum(dim=0), (onehot * dl.unsqueeze(1)).sum(dim=0)])
        del onehot
        mom = torch.stack([
            n[0], lost.sum(), dl.sum(), (lost * dl).sum(), (lost * lost).sum(), (dl * dl).sum()
        ])
        for t in (bins, mom):
            torch.distributed.all_reduce(t, group=group)
        nn_, sx, sy, sxy, sxx, syy = mom.tolist()
        cov = sxy / nn_ - (sx / nn_) * (sy / nn_)
        vx, vy = sxx / nn_ - (sx / nn_) ** 2, syy / nn_ - (sy / nn_) ** 2
        out["vs_start"] = {
            "mass_lost": sx / nn_,
            "corr": cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else None,
            "bins": _MASS_BINS,
            "count": bins[0].tolist(),
            "mean_dloss": [s / c if c else None for s, c in zip(bins[1].tolist(), bins[0].tolist())],
        }
    return out


def _write_json(path, payload):
    if torch.distributed.get_rank() != 0 or not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(payload, f, indent=1)
    os.replace(path + ".tmp", path)


def _tie_report(scores_list, beta, topk):
    """The most loaded expert under `beta` on the kept scores (summed over the data-parallel group):
    its selections against the mean, and the tokens whose margin has the same bf16 key as its
    threshold (the exact estimator cannot split those): how many, how many of them are selected,
    how many equal the threshold exactly in fp32, and how many repeat another token's fp32 margin
    (counted per rank, so a lower bound)."""
    group = mpu.get_data_parallel_group(with_context_parallel=True)
    counts = _count_selections(scores_list, beta, topk)
    e = int(counts.argmax().item())
    key = beta[e].to(torch.bfloat16)
    stats = torch.zeros(4, dtype=torch.long, device=beta.device)
    for scores in scores_list:
        for chunk in scores.split(_CHUNK_ROWS):
            alpha = (chunk - beta).topk(topk + 1, dim=1).values[:, -1]
            m = chunk[:, e] - alpha
            tied = m.to(torch.bfloat16) == key
            mt = m[tied]
            stats[0] += tied.sum()
            stats[1] += (mt > beta[e]).sum()
            stats[2] += (mt == beta[e]).sum()
            stats[3] += mt.numel() - torch.unique(mt).numel()
    torch.distributed.all_reduce(stats, group=group)
    return {"expert": e, "selected": int(counts[e].item()), "mean": counts.double().mean().item(),
            "threshold": beta[e].item(), "key_tied": int(stats[0].item()), "key_tied_selected": int(stats[1].item()),
            "exact_threshold": int(stats[2].item()), "repeated_fp32": int(stats[3].item())}


def _sequential_setting(model, forward_step_func, config, routers, beta0s, batches, steps, train_mode):
    """One layer-by-layer refit: every router starts at its starting bias; each layer's scores are
    recorded with the earlier layers at their new bias, fit `steps` QB steps, and its new bias set
    (centered) before the next layer is recorded. Returns per layer: bias, start / fit MaxVio, RMS
    change and fit MaxVio traces, tie report."""
    for router, beta0 in zip(routers, beta0s):
        router.qb_beta.copy_(beta0)
    out = []
    for li, router in enumerate(routers):
        _seed_calibration_rng(0)
        scores = _record_pass(model, forward_step_func, config, [router], batches, train_mode)[0]
        start = _maxvio(_count_selections(scores, beta0s[li], router.topk))
        snaps, trace, mvs = _qb_fit_snapshots(router, scores, beta0s[li], [steps], config)
        beta = snaps[steps]
        out.append({"beta": beta, "start": start, "fit": _maxvio(_count_selections(scores, beta, router.topk)),
                    "trace": trace, "mvs": mvs, "ties": _tie_report(scores, beta, router.topk)})
        router.qb_beta.copy_(beta - beta.mean())
        del scores
        torch.cuda.empty_cache()
    return out


def run_iqb_sweep(model, forward_step_func, config):
    """IQB sweep (qb_force_sweep_per_layer): refit every router's QB bias at the loaded checkpoint
    from the starting bias, for each calibration batch count x QB step count, and evaluate each.
    The calibration scores are kept for one layer at a time: every layer's scores come from a pass
    with every router at its starting bias, so each layer's fit is the one the all-layer pass gives.
    Writes qb_force_sweep_out (JSON, rewritten after every setting) and <out>.biases.pt."""
    args = get_args()
    batch_counts = sorted(int(b) for b in args.qb_force_sweep_batches.split(","))
    step_counts = sorted(int(i) for i in args.qb_force_sweep_iterations.split(","))
    train_mode = args.qb_force_sweep_train_mode
    routers = _qb_routers(model)
    layer_numbers = [router.layer_number for router in routers]
    if args.qb_force_sweep_beta_from_expert_bias:
        # Centered: the routing ignores a common shift, but a loss-free bias drifts by one (DeepSeek's
        # ~75 logits), and the exact quantile works on bf16-rounded margins (0.5 apart at 75).
        for router in routers:
            bias = router.expert_bias.float()
            router.qb_beta.copy_(-(bias - bias.mean()))
    beta0s = [router.qb_beta.detach().clone() for router in routers]
    b_max = batch_counts[-1]
    half = _num_microbatches(b_max) // 2
    calibration = _eval_batches(b_max)
    val_batches = _validation_batches()
    rng = _rng_state()
    t0 = time.time()

    meta = {
        "load": args.load, "iteration": args.iteration, "train_mode": train_mode,
        "beta_from_expert_bias": args.qb_force_sweep_beta_from_expert_bias,
        "on_scores": bool(routers[0].qb_on_scores), "data_seed": args.qb_force_data_seed,
        "data_offset": args.qb_force_eval_data_offset, "val_offset": args.qb_force_sweep_val_offset,
        "eval_iters": _eval_iters(), "global_batch_size": args.global_batch_size,
        "layer_numbers": layer_numbers, "batch_counts": batch_counts, "step_counts": step_counts,
    }
    start = _validate_iqb(model, forward_step_func, config, val_batches, routers)
    rows = [{"batches": 0, "iterations": 0, "val_loss": start["loss"], "val": _summary(start["maxvio"]),
             "mass": start["mass"]}]
    out = dict(meta, rows=rows, convergence={}, noise={}, no_bias=None)
    _write_json(args.qb_force_sweep_out, out)
    print_rank_0(f" iqb sweep: starting bias | val loss {start['loss']:.5f} | val MaxVioGlobal "
                 f"{rows[0]['val']['maxvio']:.4f} | {time.time() - t0:.0f} s")
    # The trained model without its bias: every token takes the router's own top-k.
    if any(beta0.abs().max().item() > 0 for beta0 in beta0s):
        for router in routers:
            router.qb_beta.zero_()
        res = _validate_iqb(model, forward_step_func, config, val_batches, routers, start=start)
        for router, beta0 in zip(routers, beta0s):
            router.qb_beta.copy_(beta0)
        out["no_bias"] = {"val_loss": res["loss"], "val": _summary(res["maxvio"]), "mass": res["mass"],
                          "vs_start": res["vs_start"]}
        _write_json(args.qb_force_sweep_out, out)
        print_rank_0(f" iqb sweep: no bias | val loss {res['loss']:.5f} | val MaxVioGlobal "
                     f"{out['no_bias']['val']['maxvio']:.4f} | {time.time() - t0:.0f} s")

    if args.qb_force_sweep_sequential:
        _run_sequential(model, forward_step_func, config, routers, beta0s, batch_counts, step_counts,
                        calibration, val_batches, start, out, rng, t0)
        return

    # Fits, one layer at a time.
    fits, fit_mv, start_mv, conv, noise, fit_trace = {}, {}, {}, {}, {}, {}
    for li, router in enumerate(routers):
        _seed_calibration_rng(0)
        torch.cuda.empty_cache()
        scores = _record_pass(model, forward_step_func, config, [router], calibration, train_mode)[0]
        for b in batch_counts:
            n = _num_microbatches(b)
            prefix = scores[:n]
            start_mv[(li, b)] = _maxvio(_count_selections(prefix, beta0s[li], router.topk))
            snaps, trace, mvs = _qb_fit_snapshots(router, prefix, beta0s[li], step_counts, config)
            for it, beta in snaps.items():
                fits[(li, b, it)] = beta
                fit_mv[(li, b, it)] = _maxvio(_count_selections(prefix, beta, router.topk))
            conv[(li, b)] = trace
            fit_trace[(li, b)] = mvs
            if args.qb_force_sweep_noise and n <= half:
                other, _, _ = _qb_fit_snapshots(router, scores[half : half + n], beta0s[li],
                                             [step_counts[-1]], config)
                d = snaps[step_counts[-1]] - other[step_counts[-1]]
                noise[(li, b)] = (d - d.mean()).pow(2).mean().sqrt().item()
        del scores, prefix
        torch.cuda.empty_cache()
        print_rank_0(f" iqb sweep: layer {router.layer_number} fitted | {time.time() - t0:.0f} s")
    _set_rng_state(rng)
    num_layers = len(routers)
    out["convergence"] = {str(b): [sum(conv[(li, b)][i] for li in range(num_layers)) / num_layers
                                   for i in range(step_counts[-1])] for b in batch_counts}
    out["noise"] = {str(b): sum(noise[(li, b)] for li in range(num_layers)) / num_layers
                    for b in batch_counts if (0, b) in noise}
    # Per layer: the RMS bias change of every step and the MaxVio of the calibration batches after
    # every step (index 0: the starting bias).
    out["convergence_layers"] = {str(b): [[round(x, 7) for x in conv[(li, b)]] for li in range(num_layers)]
                                 for b in batch_counts}
    out["fit_trace"] = {str(b): [[round(x, 5) for x in fit_trace[(li, b)]] for li in range(num_layers)]
                        for b in batch_counts}

    for b in batch_counts:
        n = _num_microbatches(b)
        for it in step_counts:
            t1 = time.time()
            betas = torch.stack([fits[(li, b, it)] for li in range(num_layers)])
            betas = betas - betas.mean(dim=-1, keepdim=True)
            for router, beta in zip(routers, betas):
                router.qb_beta.copy_(beta)
            train = None
            if b <= args.qb_force_sweep_train_max_batches:
                _seed_calibration_rng(0)
                train = _count_pass(model, forward_step_func, config, routers, calibration[:n],
                                    train_mode)
                _set_rng_state(rng)
            res = _validate_iqb(model, forward_step_func, config, val_batches, routers, start=start)
            rows.append({
                "batches": b, "iterations": it,
                "start": _summary([start_mv[(li, b)] for li in range(num_layers)]),
                "fit": _summary([fit_mv[(li, b, it)] for li in range(num_layers)]),
                "train": _summary(train) if train else None,
                "val_loss": res["loss"], "val": _summary(res["maxvio"]),
                "mass": res["mass"], "vs_start": res["vs_start"],
                "seconds": time.time() - t1,
            })
            _write_json(args.qb_force_sweep_out, out)
            r = rows[-1]
            print_rank_0(
                f" iqb sweep: {b} batches x {it} iterations | MaxVioGlobal fit {r['fit']['maxvio']:.4f}"
                f" val {r['val']['maxvio']:.4f} | val loss {res['loss']:.5f} | mass lost "
                f"{res['vs_start']['mass_lost']:.4f} | {time.time() - t0:.0f} s"
            )
    if torch.distributed.get_rank() == 0 and args.qb_force_sweep_out:
        torch.save({"layer_numbers": layer_numbers, "beta0": torch.stack(beta0s).cpu(),
                    "fits": {f"{b}x{it}": torch.stack([fits[(li, b, it)] for li in range(num_layers)]).cpu()
                             for b in batch_counts for it in step_counts}},
                   args.qb_force_sweep_out + ".biases.pt")
    for router, beta0 in zip(routers, beta0s):
        router.qb_beta.copy_(beta0)
    print_rank_0(f" iqb sweep: done, wrote {args.qb_force_sweep_out} | {time.time() - t0:.0f} s")


def _run_sequential(model, forward_step_func, config, routers, beta0s, batch_counts, step_counts,
                    calibration, val_batches, start, out, rng, t0):
    """run_iqb_sweep with qb_force_sweep_sequential: a layer-by-layer refit per setting, then the
    same evaluation as the one-pass sweep, plus the tie report of every layer."""
    args = get_args()
    rows, num_layers, train_mode = out["rows"], len(routers), args.qb_force_sweep_train_mode
    out["sequential"] = True
    out["fit_trace"], out["convergence_layers"], fits = {}, {}, {}
    for b in batch_counts:
        n = _num_microbatches(b)
        for it in step_counts:
            t1 = time.time()
            layers = _sequential_setting(model, forward_step_func, config, routers, beta0s,
                                         calibration[:n], it, train_mode)
            fits[f"{b}x{it}"] = torch.stack([x["beta"] for x in layers]).cpu()
            if it == step_counts[-1]:
                out["fit_trace"][str(b)] = [[round(v, 5) for v in x["mvs"]] for x in layers]
                out["convergence_layers"][str(b)] = [[round(v, 7) for v in x["trace"]] for x in layers]
            train = None
            if b <= args.qb_force_sweep_train_max_batches:
                _seed_calibration_rng(0)
                train = _count_pass(model, forward_step_func, config, routers, calibration[:n], train_mode)
            _set_rng_state(rng)
            res = _validate_iqb(model, forward_step_func, config, val_batches, routers, start=start)
            rows.append({
                "batches": b, "iterations": it,
                "start": _summary([x["start"] for x in layers]),
                "fit": _summary([x["fit"] for x in layers]),
                "train": _summary(train) if train else None,
                "val_loss": res["loss"], "val": _summary(res["maxvio"]),
                "mass": res["mass"], "vs_start": res["vs_start"],
                "ties": [x["ties"] for x in layers],
                "seconds": time.time() - t1,
            })
            _write_json(args.qb_force_sweep_out, out)
            r, t = rows[-1], layers[0]["ties"]
            print_rank_0(
                f" iqb sweep (sequential): {b} batches x {it} iterations | MaxVioGlobal fit {r['fit']['maxvio']:.4f}"
                f" train {r['train']['maxvio'] if train else float('nan'):.4f} val {r['val']['maxvio']:.4f}"
                f" | val loss {res['loss']:.5f} | first layer: expert {t['expert']} selected {t['selected']}"
                f" (mean {t['mean']:.0f}), key-tied {t['key_tied']} ({t['key_tied_selected']} selected,"
                f" {t['exact_threshold']} exact, {t['repeated_fp32']} repeated) | {time.time() - t0:.0f} s"
            )
    if torch.distributed.get_rank() == 0 and args.qb_force_sweep_out:
        torch.save({"layer_numbers": out["layer_numbers"], "beta0": torch.stack(beta0s).cpu(), "fits": fits},
                   args.qb_force_sweep_out + ".biases.pt")
    for router, beta0 in zip(routers, beta0s):
        router.qb_beta.copy_(beta0)
    print_rank_0(f" iqb sweep: done, wrote {args.qb_force_sweep_out} | {time.time() - t0:.0f} s")


def dump_beta(model, iteration):
    """qb_beta_dump_dir: every quantile-balancing router's qb_beta after this training step."""
    args = get_args()
    if not args.qb_beta_dump_dir or torch.distributed.get_rank() != 0:
        return
    routers = _qb_routers(model)
    os.makedirs(args.qb_beta_dump_dir, exist_ok=True)
    torch.save({"iteration": iteration, "layer_numbers": [r.layer_number for r in routers],
                "qb_beta": torch.stack([r.qb_beta.detach().float().cpu() for r in routers])},
               os.path.join(args.qb_beta_dump_dir, f"beta_iter{iteration:07d}.pt"))
