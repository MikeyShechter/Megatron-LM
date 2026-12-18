# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Emerging optimizer registry.

To add a new emerging optimizer:
  1. Define its optimizer class (or import it).
  2. Write its ``_<name>_init_state_fn`` and ``_<name>_config_to_kwargs``.
  3. Add an ``EmergingOptimizerEntry`` to ``_EMERGING_OPTIMIZERS`` at the bottom.
"""

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, get_args

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_size, log_single_rank

from .optimizer_config import ParamKey, ParamPredicate

try:
    from emerging_optimizers import registry
    from emerging_optimizers.orthogonalized_optimizers import (
        AdaptiveMuon,
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import (
        _COEFFICIENT_SETS,
        NSCoeffT,
        get_coefficient_iterator,
        newton_schulz_tp,
    )
    from emerging_optimizers.utils import fp32_matmul_precision

    # It is necessary to import optimizers for the registry to work.
    from emerging_optimizers.scalar_optimizers import Lion  # pylint: disable=unused-import
    from emerging_optimizers.soap import SOAP  # pylint: disable=unused-import

    HAVE_EMERGING_OPTIMIZERS = True
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    OrthogonalizedOptimizer = object
    AdaptiveMuon = object


logger = logging.getLogger(__name__)


def get_supported_coefficient_types() -> tuple[str, ...]:
    """Return the coefficient types supported by the installed emerging_optimizers.

    Reads the members of the ``NSCoeffT`` Literal type so that new types
    added upstream are automatically available without code changes here.
    """
    assert (
        HAVE_EMERGING_OPTIMIZERS
    ), "emerging_optimizers >= 0.2 is required for NSCoeffT. Please install or upgrade it."
    return get_args(NSCoeffT)


def validate_coefficient_type(coefficient_type: str) -> None:
    """Raise ``ValueError`` if *coefficient_type* is not supported."""
    supported = get_supported_coefficient_types()
    if coefficient_type not in supported:
        raise ValueError(
            f"Unsupported muon coefficient type '{coefficient_type}'. "
            f"Supported types: {supported}"
        )


# ===========================================================================
# Registry dataclass and public API
# ===========================================================================


def _eopt_init_state_fn(opt, config=None):
    """Initialize emerging optimizer state for torch_dist checkpoint format."""
    for group in opt.param_groups:
        # Checkpoint init needs state for all parameters, including those without grads yet.
        opt._init_group(group, skip_non_grad_params=False)


def _default_param_overrides_factory() -> Dict[ParamKey, Dict[str, Any]]:
    """Default param overrides: route non-linear/embedding params to Adam."""
    return {
        ParamKey(
            predicate=ParamPredicate(name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding)
        ): {'optimizer': 'adam'}
    }


@dataclass
class EmergingOptimizerEntry:
    """Everything needed to create and configure an emerging optimizer.

    Attributes:
        optimizer_cls: The torch optimizer class.
        init_state_fn: Lazily initialises optimizer state (needed for checkpoint formats).
        config_to_kwargs: ``(config, model_chunks, pg_collection) -> dict`` of constructor kwargs.
        default_param_overrides: Per-parameter config overrides applied automatically
            (e.g. route non-linear params to Adam).
    """

    optimizer_cls: type
    init_state_fn: Callable = _eopt_init_state_fn
    config_to_kwargs: Callable | None = None
    default_param_overrides: Dict[ParamKey, Dict[str, Any]] = field(
        default_factory=_default_param_overrides_factory
    )


def _create_emerging_optimizer(config, param_groups, eopt_name, model_chunks, pg_collection):
    """Instantiate an emerging optimizer and return it with its init_state_fn."""
    entry = _EMERGING_OPTIMIZERS[eopt_name]
    if entry.config_to_kwargs is not None:
        eopt_kwargs = entry.config_to_kwargs(config, model_chunks, pg_collection)
    else:
        eopt_kwargs = _default_adam_based_eopt_config_to_kwargs(
            eopt_name, config, model_chunks, pg_collection
        )
    optimizer = entry.optimizer_cls(param_groups, **eopt_kwargs)
    return optimizer, entry.init_state_fn


# ===========================================================================
# Shared helpers
# ===========================================================================


def _is_nonlinear_or_embedding(param):
    """True for parameters that should NOT use the emerging optimizer."""
    if getattr(param, 'moe_learnable_bias_use_sgd_optimizer', False):
        return False
    if getattr(param, 'stacked_experts', False):
        # moe_stacked_experts: a [local experts, out, in] stack of expert matrices. Muon, per matrix.
        return False
    return getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2


def _get_qkv_split_shapes(model_cfg) -> List[int]:
    """Compute QKV split shapes from model config."""
    return [
        model_cfg.num_attention_heads // model_cfg.num_query_groups * model_cfg.kv_channels,
        model_cfg.kv_channels,
        model_cfg.kv_channels,
    ]


# ===========================================================================
# Registry – populated below only when emerging_optimizers is installed.
# ===========================================================================

_EMERGING_OPTIMIZERS: Dict[str, EmergingOptimizerEntry] = {}


# ===========================================================================
# Muon
# ===========================================================================


def _batched_newton_schulz_step(X: torch.Tensor, a: float, b: float, c: float) -> torch.Tensor:
    """One Newton-Schulz step on a batched (B, M, N) input.

    Copied from emerging-optimizers 0.3.0 (``batched_newton_schulz_step``, PR #170), without
    its TP all-reduce: the installed 0.2.0 only has the 2D ``torch.addmm`` step. It applies the
    iteration to each batch element via :func:`torch.baddbmm`, which may not select the same
    kernel as :func:`torch.addmm` does for one matrix, so results differ from the per-matrix
    step by kernel-level rounding.
    """
    A = X @ X.mT
    B = torch.baddbmm(A, A, A, alpha=c, beta=b)
    X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)
    return X


def _batched_newton_schulz(
    x: torch.Tensor, steps: int, coefficient_type: str, eps: float = 1e-7
) -> torch.Tensor:
    """emerging-optimizers 0.3.0's ``newton_schulz`` for a batched (B, M, N) input.

    The same normalization, transpose, coefficient iterator and BF16 compute (under the
    "medium" fp32 matmul precision) as the installed per-matrix ``newton_schulz``, with the
    batched step. No TP and no SYRK, as upstream Megatron-LM's single-rank batched path.
    """
    if x.ndim != 3:
        raise TypeError(f"Input tensor x must be 3d (batched 2d), got {x.ndim}d")
    if x.dtype != torch.float32:
        raise TypeError(f"Input tensor x must be in float32, got {x.dtype}")
    # transpose tensor to perform whitening on the smaller dimension
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    # Ensure spectral norm is at most 1
    X = torch.nn.functional.normalize(x, p=2, dim=(-2, -1), eps=eps)
    # The installed version's coefficients and iteration mode, as the per-matrix path uses.
    iter_mode = "cycle" if coefficient_type != "polar_express" else "repeat_last"
    coeff_iter = get_coefficient_iterator(steps, _COEFFICIENT_SETS[coefficient_type], mode=iter_mode)
    if torch.get_float32_matmul_precision() == "medium":
        X = X.to(torch.bfloat16)
    for a, b, c in coeff_iter:
        X = _batched_newton_schulz_step(X, a, b, c)
    # Convert back to FP32. This is a noop if X is already in FP32.
    X = X.to(torch.float32)
    # undo transpose if necessary
    if transpose:
        X = X.mT
    return X


class TensorParallelMuon(OrthogonalizedOptimizer):
    """Tensor Parallel Muon optimizer.

    With ``ns_batch_size > 1``, the Newton-Schulz of same-shape matrices runs batched, as in
    upstream Megatron-LM's ``LayerShardedMuon`` on a single-rank domain: under MoE a rank holds
    hundreds of identically shaped expert weights, and the per-matrix loop is bound by kernel
    launches. ``ns_batch_size=1`` (the default) keeps the per-matrix path bit for bit.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: tuple[int, int, int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
        ns_batch_size: int = 1,
    ) -> None:
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")

        def scaled_orthogonalize_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
        ) -> torch.Tensor:
            log_single_rank(
                logger,
                logging.DEBUG,
                f'Orthogonalizing grad with {num_ns_steps} steps, '
                f'{coefficient_type} coefficient, '
                f'{scale_mode} scale mode, extra_scale_factor={extra_scale_factor}',
            )
            size = [grad.size(-2), grad.size(-1)]
            if partition_dim is not None:
                size[partition_dim] *= get_pg_size(tp_group)
            orth_grad = newton_schulz_tp(
                grad,
                steps=num_ns_steps,
                coefficient_type=coefficient_type,
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode="duplicated" if tp_mode == "blockwise" else tp_mode,
            )
            scale_factor = get_muon_scale_factor(size[0], size[1], mode=scale_mode)
            return orth_grad * scale_factor * extra_scale_factor

        self.pg_collection = pg_collection
        self.tp_mode = tp_mode
        self.split_qkv = split_qkv
        self.is_qkv_fn = is_qkv_fn
        self.qkv_split_shapes = qkv_split_shapes
        # The batched path (step with ns_batch_size > 1) reads these off self, as upstream's
        # LayerShardedMuon does; the per-matrix path keeps them in its closure above.
        self.ns_batch_size = ns_batch_size
        self.num_ns_steps = num_ns_steps
        self.coefficient_type = coefficient_type
        self.scale_mode = scale_mode
        self.extra_scale_factor = extra_scale_factor

        weight_decay_method = "decoupled" if use_decoupled_weight_decay else "l2"
        # Use explicit class call instead of super() so that subclasses with
        # multiple inheritance (e.g. TensorParallelAdaptiveMuon) don't route
        # through an intermediate class that doesn't accept scaled_orthogonalize_fn.
        OrthogonalizedOptimizer.__init__(
            self,
            params,
            lr,
            momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
            scaled_orthogonalize_fn=scaled_orthogonalize_fn,
        )
        # Stacked expert weights (moe_stacked_experts) are the only 3D params routed to Muon.
        self._has_stacked = any(p.ndim == 3 for group in self.param_groups for p in group["params"])

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Orthogonalize the momentum.

        Args:
            p: The parameter tensor. i is necessary to pass param tensor in addition to
                momentum because a lot of information is only available in the param tensor,
                attributes for example.
            grad: The momentum tensor.

        Returns:
            The orthogonalized gradient tensor.
        """
        # TODO(deyuf): switch to group
        if self.pg_collection:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, 'expert_tp', False)
                else self.pg_collection.tp
            )
        else:
            tp_group = None
        partition_dim = None if self.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None

        if self.split_qkv and self.is_qkv_fn(p):  # type: ignore[misc]
            grad_shape = grad.shape
            log_single_rank(
                logger,
                logging.DEBUG,
                f'qkv split grad shape {grad_shape}, ' f'split shapes {self.qkv_split_shapes}',
            )
            num_query_groups = grad_shape[0] // sum(self.qkv_split_shapes)
            qkv_grads = torch.split(
                grad.view(num_query_groups, sum(self.qkv_split_shapes), -1),
                self.qkv_split_shapes,
                dim=1,
            )
            qkv_grads = [g.reshape(-1, grad_shape[-1]) for g in qkv_grads]

            qkv_grads = [
                self.scaled_orthogonalize_fn(g, tp_group, partition_dim).view(
                    num_query_groups, -1, grad_shape[-1]
                )
                for g in qkv_grads
            ]
            grad = torch.cat(qkv_grads, dim=1).view(grad_shape)
        else:
            grad = self.scaled_orthogonalize_fn(grad, tp_group, partition_dim)
        return grad

    def _batchable(self, p: torch.Tensor) -> bool:
        """True when orthogonalize(p) is one plain Newton-Schulz on the local matrix, which the
        batched path reproduces: not a split QKV weight, and no TP partition (as orthogonalize
        resolves it)."""
        if self.split_qkv and self.is_qkv_fn(p):  # type: ignore[misc]
            return False
        partition_dim = None if self.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
        return partition_dim is None or partition_dim == -1

    def _apply_update(self, p: torch.Tensor, update: torch.Tensor, lr: float) -> None:
        """The base step's weight update with its pre/post hooks (upstream LayerShardedMuon's
        _apply_update)."""
        self.pre_weight_update_fn_inplace(p, update)
        p.add_(update, alpha=-lr)
        self.post_weight_update_fn_inplace(p)

    def _iter_ns(self, params: List[torch.Tensor], load: Callable, group_kwargs: Dict[str, Any]):
        """Newton-Schulz per matrix, batched by shape (upstream LayerShardedMuon._iter_ns).

        Same-shape matrices are stacked into chunks of at most ``ns_batch_size``; yields
        ``(p, update)`` one chunk at a time. ``load`` maps a param to its NS input. A chunk of
        one goes through orthogonalize(), so it stays bit-exact with the per-matrix path.
        """
        by_shape: Dict[tuple, List[torch.Tensor]] = {}
        for p in params:
            by_shape.setdefault(tuple(p.shape), []).append(p)

        for ps in by_shape.values():
            for start in range(0, len(ps), self.ns_batch_size):
                chunk = ps[start : start + self.ns_batch_size]
                if len(chunk) == 1:
                    yield chunk[0], self.orthogonalize(chunk[0], load(chunk[0]), **group_kwargs)
                    continue
                orth = _batched_newton_schulz(
                    torch.stack([load(p).float() for p in chunk]),
                    steps=self.num_ns_steps,
                    coefficient_type=self.coefficient_type,
                )
                scale = get_muon_scale_factor(orth.size(-2), orth.size(-1), mode=self.scale_mode)
                # Two sequential multiplies, as the per-matrix path's orth * scale * extra.
                orth.mul_(scale).mul_(self.extra_scale_factor)
                yield from zip(chunk, orth.unbind(0))
                del orth

    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """One optimizer step.

        ``ns_batch_size <= 1`` (and no stacked expert weights): the per-matrix base step.
        Otherwise upstream LayerShardedMuon's single-rank path: the momentum update of every
        param, then Newton-Schulz batched by shape and the weight updates. Split QKV and
        TP-partitioned weights keep the per-matrix orthogonalize. Stacked expert weights
        (moe_stacked_experts, the 3D params) get the Newton-Schulz of each expert matrix as
        separate expert weights would (_orthogonalize_stacked).
        """
        if self.ns_batch_size <= 1 and not self._has_stacked:
            return OrthogonalizedOptimizer.step(self, closure)

        loss = None if closure is None else closure()
        for group in self.param_groups:
            self._init_group(group)
            lr = group["lr"]
            beta = group["momentum"]
            params = [p for p in group["params"] if p.grad is not None]

            # 1. Momentum update, as in the base step.
            for p in params:
                grad = p.grad
                self._apply_weight_decay_inplace(p, grad, lr, group["weight_decay"])
                self.state[p]["momentum_buffer"].lerp_(grad, 1 - beta)

            def ns_input(p):
                buf = self.state[p]["momentum_buffer"]
                return p.grad.lerp(buf, beta) if self.nesterov else buf

            group_kwargs = {k: v for k, v in group.items() if k != "params"}
            with fp32_matmul_precision(self.fp32_matmul_prec):
                # Only reachable with ns_batch_size <= 1 when stacked weights are present: the 2D
                # params then all take the per-matrix path, as in the base step.
                per_matrix = self.ns_batch_size <= 1
                # 2. Split QKV and TP-partitioned weights: the per-matrix path.
                for p in params:
                    if p.ndim == 2 and (per_matrix or not self._batchable(p)):
                        self._apply_update(p, self.orthogonalize(p, ns_input(p), **group_kwargs), lr)
                # 3. Everything else: Newton-Schulz batched by shape.
                batched = [p for p in params if p.ndim == 2 and not per_matrix and self._batchable(p)]
                for p, update in self._iter_ns(batched, ns_input, group_kwargs):
                    self._apply_update(p, update, lr)
                    del update
                # 4. Stacked expert weights (moe_stacked_experts): each expert matrix as in 3.
                for p in params:
                    if p.ndim == 3:
                        update = self._orthogonalize_stacked(p, ns_input(p), group_kwargs)
                        self._apply_update(p, update, lr)
                        del update
        return loss

    def _orthogonalize_stacked(
        self, p: torch.Tensor, x: torch.Tensor, group_kwargs: Dict[str, Any]
    ) -> torch.Tensor:
        """Newton-Schulz of each expert matrix of a stacked [experts, out, in] weight, as step 3
        runs it for separate expert weights: chunks of at most ``ns_batch_size`` matrices batched,
        and a chunk of one through orthogonalize() (bit-exact with the per-matrix path)."""
        size = max(self.ns_batch_size, 1)
        chunks = []
        for start in range(0, x.size(0), size):
            chunk = x[start : start + size]
            if chunk.size(0) == 1:
                chunks.append(self.orthogonalize(p[start], chunk[0], **group_kwargs).unsqueeze(0))
                continue
            orth = _batched_newton_schulz(
                chunk.float(), steps=self.num_ns_steps, coefficient_type=self.coefficient_type
            )
            scale = get_muon_scale_factor(orth.size(-2), orth.size(-1), mode=self.scale_mode)
            # Two sequential multiplies, as the per-matrix path's orth * scale * extra.
            orth.mul_(scale).mul_(self.extra_scale_factor)
            chunks.append(orth)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class TensorParallelAdaptiveMuon(TensorParallelMuon, AdaptiveMuon):
    """Tensor Parallel Adaptive Muon optimizer.

    This class extends Muon by adding AdamW-style or NorMuon-style second moment
    accumulation after orthogonalization. This idea was first explored in D.E. Carlson,
    E. Collins, Ya-Ping Hsieh, L. Carin, and V. Cevher. *Preconditioned spectral
    descent for deep learning.* In Advances in neural information processing systems 28 (2015).
    The step() method is overridden to include second moment normalization logic.

    Args:
        params: Iterable of parameters to optimize or dicts defining parameter groups.
        lr: Learning rate.
        momentum: The exponential decay rate for momentum.
        nesterov: Whether to use Nesterov momentum.
        weight_decay: Weight decay coefficient.
        use_decoupled_weight_decay: Whether to use decoupled weight decay.
        split_qkv: Whether to split QKV weights for orthogonalization.
        is_qkv_fn: Function to determine if a tensor is a QKV weight.
        qkv_split_shapes: Shapes for splitting QKV weights.
        fp32_matmul_prec: Precision for FP32 matrix multiplication.
        coefficient_type: The type of coefficient set to use for the Newton-Schulz iteration.
        num_ns_steps: The number of iteration steps to use in the Newton-Schulz iteration.
        scale_mode: The type of scale factor to use for the update.
        extra_scale_factor: The additional scale factor to use for the update.
        pg_collection: Process group collection for distributed training.
        tp_mode: Tensor parallel mode ("blockwise", "duplicated", or "distributed").
        moment2_method: Method for second moment accumulation ("adamuon" or "normuon").
        beta2: The exponential decay rate for second moment.
        eps: Small constant for numerical stability.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: tuple[int, int, int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
        moment2_method: Literal["adamuon", "normuon"] = "adamuon",
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_batch_size: int = 1,
    ) -> None:
        # ns_batch_size is accepted because the Muon kwargs carry it; this class steps with
        # AdaptiveMuon.step, which orthogonalizes per matrix.
        TensorParallelMuon.__init__(
            self,
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            is_qkv_fn=is_qkv_fn,
            qkv_split_shapes=qkv_split_shapes,
            fp32_matmul_prec=fp32_matmul_prec,
            coefficient_type=coefficient_type,
            num_ns_steps=num_ns_steps,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
            pg_collection=pg_collection,
            tp_mode=tp_mode,
        )
        self.moment2_method = moment2_method

        for group in self.param_groups:
            group.setdefault("beta2", beta2)
            group.setdefault("eps", eps)

    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Step function"""
        return AdaptiveMuon.step(self, closure)


def _kwargs_from_config(optimizer_cls: type, prefix: str, config) -> Dict[str, Any]:
    """Match ``optimizer_cls.__init__`` parameters to config attributes.

    For each init parameter, looks for ``{prefix}_{name}`` on *config* first,
    then falls back to ``{name}`` (unprefixed).  ``self`` and ``params`` are
    always skipped.
    """
    skip_params = {"self", "params"}
    sig = inspect.signature(optimizer_cls.__init__)
    kwargs: Dict[str, Any] = {}
    for name in sig.parameters:
        if name in skip_params:
            continue
        prefixed = f"{prefix}_{name}"
        if hasattr(config, prefixed):
            kwargs[name] = getattr(config, prefixed)
        elif hasattr(config, name):
            kwargs[name] = getattr(config, name)
    return kwargs


def _muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelMuon constructor kwargs."""
    kwargs = _kwargs_from_config(TensorParallelMuon, "muon", config)
    kwargs["is_qkv_fn"] = lambda p: getattr(p, "is_qkv", False)
    kwargs["qkv_split_shapes"] = _get_qkv_split_shapes(model_chunks[0].config)
    kwargs["pg_collection"] = pg_collection
    return kwargs


def _adaptive_muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelAdaptiveMuon constructor kwargs."""
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    kwargs.update(_kwargs_from_config(TensorParallelAdaptiveMuon, "adaptive_muon", config))
    return kwargs


def _default_adam_based_eopt_config_to_kwargs(
    eopt_name, config, model_chunks, pg_collection
) -> Dict[str, Any]:
    """Convert OptimizerConfig to default emerging optimizer constructor kwargs."""
    kwargs = _kwargs_from_config(registry.get_optimizer_cls(eopt_name), eopt_name, config)
    kwargs["betas"] = (config.adam_beta1, config.adam_beta2)
    return kwargs


# -----------------------------------------------------------------------
# Register emerging optimizers
# -----------------------------------------------------------------------
_EMERGING_OPTIMIZERS.update(
    {
        'muon': EmergingOptimizerEntry(
            optimizer_cls=TensorParallelMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(
                    predicate=ParamPredicate(
                        name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding
                    )
                ): {'optimizer': 'adam'}
            },
        ),
        "adaptive_muon": EmergingOptimizerEntry(
            optimizer_cls=TensorParallelAdaptiveMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_adaptive_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(
                    predicate=ParamPredicate(
                        name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding
                    )
                ): {'optimizer': 'adam'}
            },
        ),
    }
)

# Register soap with default config
# TODO(skyw): register all emerging optimizers.
if HAVE_EMERGING_OPTIMIZERS:
    for eopt_name in registry.get_optimizer_name_list():
        if eopt_name in _EMERGING_OPTIMIZERS:
            # skip already registered local versions, e.g. TensorParallel versions.
            continue
        _EMERGING_OPTIMIZERS[eopt_name] = EmergingOptimizerEntry(
            optimizer_cls=registry.get_optimizer_cls(eopt_name)
        )
