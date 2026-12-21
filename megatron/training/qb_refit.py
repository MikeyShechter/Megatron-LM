"""Per-step refits of the quantile-balancing (QB) bias during training.

Two ways to set each step's bias other than QB's update on the forward's scores
(finalize_model_grads._update_router_qb_beta); both run where that update runs, after the step's
backward pass and before the optimizer step, so with the weights the step's batch was routed with,
and the new biases route the next step:

- `moe_qb_layerwise_refit` (this module): a forward pass without gradients over the step's batch
  (this rank's micro-batches, concatenated into one batch, followed by `moe_qb_refit_extra_batches`
  global batches from a separate stream) that stops after the last QB router. Each QB router, in
  layer order, takes QB's update on the pass's scores at its layer (moe_utils.qb_refit_bias), sets
  the new bias and routes the pass with it, so every layer's scores come from inputs routed with
  the earlier layers' new biases. The update on the forward's scores takes every layer's scores
  from the forward, whose inputs were routed with the old biases.
- `moe_qb_stored_inputs` (TopKRouter.qb_refit_from_stored_inputs, called by finalize_model_grads):
  QB's update on the router inputs of the last N training micro-batches, scored with the current
  router weights. This module only logs it.

The pass starts from the RNG state the step's forward started from, so the step's own batch gets
the training forward's dropout masks (exactly, when nothing else is in the pass), and the RNG state
after the step is restored afterwards. The extra batches come from the train split shuffled with
qb_force_data_seed, read in order from qb_force_data_offset + (step - 1) * extra * global_batch_size
(a resumed run reads the same batches); their loader is created with the RNG states saved and
restored. The training data and its order, the dropout masks and the router metrics logged by
training stay those of the same run without the refit.

Logged every step (wandb, prefix qb_refit/), from the selections per expert pooled over the
data-parallel group: MaxVio of the refit's batches under the bias before and after the refit, of
the step's own batch under the new bias, the RMS bias change of the first and the last dual step,
and the time taken.
"""

import time

import torch

from megatron.core import mpu
from megatron.core.transformer.moe.router import QBRefitPassDone
from megatron.training import qb_force
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.global_vars import get_args, get_wandb_writer
from megatron.training.utils import print_rank_0

_STATE = {
    "batches": [],  # the step's micro-batches, as the training forward read them
    "rng": None,  # the RNG states before the step's forward
    "extra_iter": None,  # the stream of extra batches
}


class _KeepBatches:
    """Data iterator that also keeps every micro-batch it hands out in _STATE["batches"]."""

    def __init__(self, iterator):
        self.iterator = iterator

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.iterator)
        _STATE["batches"].append(batch)
        return batch


def wrap_forward_step(forward_step_func, config):
    """Called by train_step before each forward-backward pass. With `moe_qb_layerwise_refit`,
    records the RNG states and returns a forward_step_func that keeps the micro-batches it
    reads; otherwise returns forward_step_func unchanged."""
    if not getattr(config, "moe_qb_layerwise_refit", False):
        return forward_step_func
    _STATE["batches"] = []
    _STATE["rng"] = qb_force._rng_state()

    def step(data_iterator, model, *args, **kwargs):
        return forward_step_func(_KeepBatches(data_iterator), model, *args, **kwargs)

    return step


def _extra_batches(config, step, num_microbatches):
    """The step's extra batches: `moe_qb_refit_extra_batches` global batches of the calibration
    stream, as num_microbatches micro-batches of this rank per global batch."""
    args = get_args()
    extra = config.moe_qb_refit_extra_batches
    if _STATE["extra_iter"] is None:
        per_step = extra * args.global_batch_size
        offset = args.qb_force_data_offset + (step - 1) * per_step
        rng = qb_force._rng_state()
        saved_workers = args.num_workers
        args.num_workers = args.qb_force_num_workers
        try:
            dataset = qb_force._build_split(
                0, args.qb_force_data_seed, args.qb_force_data_offset + args.train_iters * per_step
            )
            _STATE["extra_iter"] = iter(build_pretraining_data_loader(dataset, offset))
        finally:
            args.num_workers = saved_workers
            qb_force._set_rng_state(rng)
    batches = [next(_STATE["extra_iter"]) for _ in range(extra * num_microbatches)]
    if step >= args.train_iters or (args.exit_interval and step % args.exit_interval == 0):
        # Last step: stop the loader's workers before the final evaluations start their own.
        _STATE["extra_iter"] = None
    return batches


def _concat(batches, key):
    if key not in batches[0] or batches[0][key] is None:
        return None
    return torch.cat([b[key] for b in batches]).cuda(non_blocking=True)


def _layerwise_pass(model, config, routers, step):
    """The layer-by-layer refit pass (see the module docstring). Returns the seconds spent
    waiting for the extra batches."""
    own = _STATE["batches"]
    _STATE["batches"] = []
    data_start = time.time()
    extra = _extra_batches(config, step, len(own)) if config.moe_qb_refit_extra_batches > 0 else []
    data_seconds = time.time() - data_start
    batches = own + extra
    tokens = _concat(batches, "tokens")
    position_ids = _concat(batches, "position_ids")
    attention_mask = _concat(batches, "attention_mask")
    group = mpu.get_data_parallel_group(with_context_parallel=True)
    for router in routers:
        router.qb_force_mode = "refit"
        router.qb_refit_pass = {
            "group": group,
            "sequences": tokens.size(0),
            "own_sequences": sum(b["tokens"].size(0) for b in own),
            "last": router is routers[-1],
        }
    rng_after_step = qb_force._rng_state()
    qb_force._set_rng_state(_STATE["rng"])
    try:
        with torch.no_grad():
            model[0](tokens, position_ids, attention_mask)
    except QBRefitPassDone:
        pass
    finally:
        for router in routers:
            router.qb_force_mode = None
            router.qb_refit_pass = None
        qb_force._set_rng_state(rng_after_step)
    return data_seconds


def after_forward_backward(model, config, step):
    """Called by train_step after the step's forward-backward passes, before the optimizer step
    (`step`: the 1-indexed step being trained). Runs the layer-by-layer refit pass
    (`moe_qb_layerwise_refit`) and logs the step's refit (also `moe_qb_stored_inputs`)."""
    layerwise = getattr(config, "moe_qb_layerwise_refit", False)
    if not (layerwise or getattr(config, "moe_qb_stored_inputs", 0) > 0):
        return
    routers = sorted(qb_force._qb_routers(model), key=lambda router: router.layer_number)
    if not routers:
        return
    data_seconds = None
    if layerwise:
        torch.cuda.synchronize()
        start_time = time.time()
        data_seconds = _layerwise_pass(model, config, routers, step)
        torch.cuda.synchronize()
        seconds = time.time() - start_time
        kinds = ["start", "fit", "fit_step_batch"]
        pool = 1 + config.moe_qb_refit_extra_batches
    else:
        seconds = max(router.qb_refit_stats.get("seconds", 0.0) for router in routers)
        kinds = ["start", "fit", "fit_step_batch", "fit_oldest_batch"]
        pool = routers[0].qb_refit_stats["batches"]
    _log(routers, kinds, step, seconds, data_seconds, pool)
    for router in routers:
        router.qb_refit_stats = None


def _log(routers, kinds, step, seconds, data_seconds, pool):
    """Per layer and mean over layers: MaxVio (E * max_e f_e - 1) of each kind of selections,
    pooled over the data-parallel group; the RMS bias change of the first and the last dual
    step. One all-reduce and one host copy."""
    args = get_args()
    counts = torch.stack([router.qb_refit_stats["counts"] for router in routers])  # [L, kinds, E]
    torch.distributed.all_reduce(
        counts, group=mpu.get_data_parallel_group(with_context_parallel=True)
    )
    counts = counts.double()
    maxvio = counts.max(dim=-1).values / counts.mean(dim=-1) - 1.0  # [L, kinds]
    rms = torch.stack([router.qb_refit_stats["rms"] for router in routers]).double()  # [L, steps]
    values = torch.cat([maxvio.reshape(-1), rms[:, 0], rms[:, -1]]).tolist()
    num_layers = len(routers)
    maxvio_values = values[: num_layers * len(kinds)]
    first_rms = values[num_layers * len(kinds) : num_layers * (len(kinds) + 1)]
    last_rms = values[num_layers * (len(kinds) + 1) :]
    metrics = {}
    for i, kind in enumerate(kinds):
        per_layer = maxvio_values[i :: len(kinds)]
        metrics[f"qb_refit/{kind}_MaxVio"] = sum(per_layer) / num_layers
        for router, value in zip(routers, per_layer):
            metrics[f"qb_refit/{kind}_MaxVio/Layer {router.layer_number - 1}"] = value
    metrics["qb_refit/first_step_rms"] = sum(first_rms) / num_layers
    metrics["qb_refit/last_step_rms"] = sum(last_rms) / num_layers
    metrics["qb_refit/pool_batches"] = pool
    if seconds is not None:
        metrics["qb_refit/seconds"] = seconds
    if data_seconds is not None:
        metrics["qb_refit/data_seconds"] = data_seconds
    metrics["qb_refit/max_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.log(metrics, step)
    if step % args.log_interval == 0:
        line = " | ".join(
            f"{kind} {metrics[f'qb_refit/{kind}_MaxVio']:.3f}" for kind in kinds
        )
        timing = "" if seconds is None else f" | {seconds:.3f} s"
        if data_seconds is not None:
            timing += f" (data {data_seconds:.3f} s)"
        print_rank_0(
            f" qb refit at iteration {step} | {pool} batches | MaxVio {line} | RMS bias change "
            f"first {metrics['qb_refit/first_step_rms']:.4f} last "
            f"{metrics['qb_refit/last_step_rms']:.4f}{timing}"
        )
