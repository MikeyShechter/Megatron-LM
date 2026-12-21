# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import functools
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch

from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp4_utils import get_fp4_align_size
from megatron.core.fp8_utils import get_fp8_align_size
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import (
    get_cuda_rng_tracker,
    get_data_parallel_rng_tracker_name,
    get_expert_parallel_rng_tracker_name,
)
from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
from megatron.core.transformer.cuda_graphs import is_graph_capturing
from megatron.core.transformer.enums import CudaGraphScope
from megatron.core.transformer.moe import qc_kernels
from megatron.core.transformer.moe.router_replay import RouterReplay
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import internal_api, is_te_min_version

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        fused_compute_score_for_moe_aux_loss,
        fused_moe_aux_loss,
        fused_permute,
        fused_permute_and_pad_with_probs,
        fused_permute_with_probs,
        fused_sort_chunks_by_index,
        fused_sort_chunks_by_index_with_probs,
        fused_topk_with_score_function,
        fused_unpermute,
        te_general_gemm,
    )
else:
    (
        fused_compute_score_for_moe_aux_loss,
        fused_moe_aux_loss,
        fused_permute,
        fused_permute_and_pad_with_probs,
        fused_permute_with_probs,
        fused_sort_chunks_by_index,
        fused_sort_chunks_by_index_with_probs,
        fused_topk_with_score_function,
        fused_unpermute,
        te_general_gemm,
    ) = (None, None, None, None, None, None, None, None, None, None)


# MOE logging
_MOE_LAYER_WISE_LOGGING_TRACKER: dict = {}
_MOE_ROUTER_METRICS_TRACKER: dict = {}
_MOE_ROUTER_REGULAR_VALIDATION_DIAGNOSTICS_ENABLED = False
_MOE_WEIGHTER_ROUTING_EVAL_ENABLED = False
_MOE_ROUTER_WEIGHTING_EVAL_ENABLED = False
_MOE_ROUTER_EVAL_SELECTION_RANKS: Optional[Tuple[int, ...]] = None
_MOE_METAGRAD_LOSSES: dict[str, list[torch.Tensor]] = {}
_MOE_METAGRAD_STATE: dict = {
    "raw": {},
    "prev": {},
    "trainable_params_by_model": {},
    "scalar_params": {},
    "scalar_optimizer": None,
    "pending_scalar_optimizer_state": None,
}
MOE_ROUTER_CURRENT_MAX_VIO_GLOBAL_KEY = "_current/MaxVioGlobal"

_MOE_ROUTER_METRIC_SPECS = {
    "tokens_per_expert": "expert",
    "accepted_tokens_per_expert": "expert",
    "prob_sum": "expert",
    "token_count": "scalar",
    "entropy_sum": "scalar",
    "avg_1_2_coef_diff_sum": "scalar",
    "ste_in_rect_count": "scalar",
    "ste_all_experts_in_rect_count": "scalar",
    "ste_selected_count": "scalar",
    "ste_over_rect_count": "expert",
    "ste_window_call_count": "scalar",
    "ste_window_count_half_r": "scalar",
    "ste_window_count_1r": "scalar",
    "ste_window_count_2r": "scalar",
    "ste_window_count_4r": "scalar",
    "ste_window_expert_count": "expert",
    "ste_window_selected_expert_count": "expert",
    "qb_shift_sum": "expert",
    "qb_shift_count": "scalar",
    "router_logit_std_sum": "scalar",
    "quantile_delta_bias_sum": "expert",
    "quantile_delta_bias_count": "scalar",
    "quantile_affected_entry_count": "scalar",
    "quantile_mirror_entry_count": "scalar",
    "quantile_inv_window_width_max": "scalar",
    "expert_bias_update_count": "scalar",
    "expert_bias_abs_delta_sum": "scalar",
    "expert_bias_std_sum": "scalar",
    "expert_bias_range_sum": "scalar",
    "id_balancing_gate_open_count": "scalar",
    "id_balancing_update_count": "scalar",
    "dispatch_count": "scalar",
    "dispatch_max_vio_sum": "scalar",
    "dispatch_max_vio_max": "scalar",
    "dispatch_min_vio_sum": "scalar",
    "accepted_dispatch_max_vio_sum": "scalar",
    "accepted_dispatch_max_vio_max": "scalar",
    "sequence_count": "scalar",
    "sequence_max_vio_sum": "scalar",
    "sequence_max_vio_max": "scalar",
    "sequence_min_vio_sum": "scalar",
    "sequence_assignment_drop_fraction_sum": "scalar",
    "sequence_assignment_drop_fraction_max": "scalar",
    "sequences_with_any_drop_count": "scalar",
    "attempted_assignment_count": "scalar",
    "accepted_assignment_count": "scalar",
    "dropped_assignment_count": "scalar",
    "tokens_with_any_drop_count": "scalar",
    "fully_dropped_token_count": "scalar",
    "attempted_routing_weight_sum": "scalar",
    "dropped_routing_weight_sum": "scalar",
    "capacity_slot_count": "scalar",
    "capacity_call_count": "scalar",
    "capacity_max_load_ratio_sum": "scalar",
    "capacity_max_load_ratio_max": "scalar",
    "overflowed_expert_fraction_sum": "scalar",
    "lm_ste_extras_better_count": "scalar",
    "lm_ste_extras_token_count": "scalar",
}

# Per-batch summary of the shift to balance (`qb_shift_batch_stats`): one tracker entry per
# statistic, so that every rank pre-allocates the same names.
QB_SHIFT_BATCH_STATS = (
    "abs_mean",
    "abs_p10",
    "abs_p25",
    "abs_p50",
    "abs_p75",
    "abs_p90",
    "abs_p99",
    "abs_max",
    "under_abs_mean",
    "over_abs_mean",
    "over_frac",
)
_MOE_ROUTER_METRIC_SPECS.update(
    {f"qb_shift_batch_{name}_sum": "scalar" for name in QB_SHIFT_BATCH_STATS}
)
_MOE_ROUTER_METRIC_SPECS["qb_shift_batch_count"] = "scalar"

_MOE_ROUTER_MAX_METRICS = {
    "dispatch_max_vio_max",
    "accepted_dispatch_max_vio_max",
    "sequence_max_vio_max",
    "sequence_assignment_drop_fraction_max",
    "capacity_max_load_ratio_max",
    "quantile_inv_window_width_max",
}

for _pre_activation_metric_name in (
    "router_logits",
    "learnable_expert_bias",
    "learnable_token_bias",
    "learnable_both_bias",
):
    _MOE_ROUTER_METRIC_SPECS.update(
        {
            f"{_pre_activation_metric_name}_top1_pre_activation_sum": "scalar",
            f"{_pre_activation_metric_name}_top2_pre_activation_sum": "scalar",
            f"{_pre_activation_metric_name}_pre_activation_sum": "scalar",
            f"{_pre_activation_metric_name}_top_count": "scalar",
            f"{_pre_activation_metric_name}_value_count": "scalar",
        }
    )

_MOE_WEIGHTER_DIAGNOSTIC_METRIC_SPECS = {
    "weighter_diag_token_count": "scalar",
    "weighter_entropy_sum": "scalar",
    "weighter_effective_k_sum": "scalar",
    "weighter_top1_sum": "scalar",
    "weighter_weight_sum": "expert",
    "weighter_logits_top1_pre_activation_sum": "scalar",
    "weighter_logits_top2_pre_activation_sum": "scalar",
    "weighter_logits_pre_activation_sum": "scalar",
    "weighter_logits_top_count": "scalar",
    "weighter_logits_value_count": "scalar",
}
_MOE_WEIGHTER_DIAGNOSTIC_METRIC_NAMES = frozenset(_MOE_WEIGHTER_DIAGNOSTIC_METRIC_SPECS)

_PRE_ACTIVATION_METRIC_LOG_NAMES = {
    "router_logits": "router_logits",
    "weighter_logits": "weighter_logits",
    "learnable_expert_bias": "router_bias/expert",
    "learnable_token_bias": "router_bias/token",
    "learnable_both_bias": "router_bias/both",
}


_SCALAR_CONSTANTS: dict = {}


def scalar_constant(value: float, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """A cached 0-dim tensor holding `value`. Do not modify it in place.

    `tensor.new_tensor(python_number)` copies host memory to the GPU, which waits for all queued
    GPU work; this fills the value on the device, once per (value, device, dtype).
    """
    key = (float(value), device, dtype)
    constant = _SCALAR_CONSTANTS.get(key)
    if constant is None:
        constant = torch.full((), float(value), device=device, dtype=dtype)
        _SCALAR_CONSTANTS[key] = constant
    return constant


def _float32_scalar(value, device: torch.device) -> torch.Tensor:
    """`torch.as_tensor(value, device=device, dtype=torch.float32)`, cached for Python numbers."""
    if isinstance(value, (int, float)):
        return scalar_constant(value, device, torch.float32)
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def set_moe_router_regular_validation_diagnostics_enabled(enabled: bool) -> None:
    """Enable split-router diagnostics only while evaluating regular validation data."""
    global _MOE_ROUTER_REGULAR_VALIDATION_DIAGNOSTICS_ENABLED
    _MOE_ROUTER_REGULAR_VALIDATION_DIAGNOSTICS_ENABLED = bool(enabled)


def moe_router_regular_validation_diagnostics_enabled() -> bool:
    """Return whether regular-validation-only split-router diagnostics are active."""
    return _MOE_ROUTER_REGULAR_VALIDATION_DIAGNOSTICS_ENABLED


def set_moe_weighter_routing_eval_enabled(enabled: bool) -> None:
    """Use split-weighter scores for hard routing during an alternate eval pass."""
    global _MOE_WEIGHTER_ROUTING_EVAL_ENABLED
    _MOE_WEIGHTER_ROUTING_EVAL_ENABLED = bool(enabled)


def moe_weighter_routing_eval_enabled() -> bool:
    """Return whether split-weighter scores currently determine expert selection."""
    return _MOE_WEIGHTER_ROUTING_EVAL_ENABLED


def set_moe_router_weighting_eval_enabled(enabled: bool) -> None:
    """Use split-router logits for combine weights during an alternate eval pass."""
    global _MOE_ROUTER_WEIGHTING_EVAL_ENABLED
    _MOE_ROUTER_WEIGHTING_EVAL_ENABLED = bool(enabled)


def moe_router_weighting_eval_enabled() -> bool:
    """Return whether split-router logits currently determine combine weights."""
    return _MOE_ROUTER_WEIGHTING_EVAL_ENABLED


def set_moe_router_eval_selection_ranks(ranks: Optional[Tuple[int, ...]]) -> None:
    """Route every token to the experts at these 1-based router-score ranks in an eval pass."""
    global _MOE_ROUTER_EVAL_SELECTION_RANKS
    _MOE_ROUTER_EVAL_SELECTION_RANKS = None if ranks is None else tuple(ranks)


def moe_router_eval_selection_ranks() -> Optional[Tuple[int, ...]]:
    """Return the router-score ranks that replace the top-k in the current eval pass, if any."""
    return _MOE_ROUTER_EVAL_SELECTION_RANKS


def switch_load_balancing_loss_func(
    probs: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    total_num_tokens: int,
    topk: int,
    num_experts: int,
    moe_aux_loss_coeff: float,
    fused: bool = False,
    padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Calculate the auxiliary loss for load balancing.
    Refer to the Switch Transformer (https://arxiv.org/abs/2101.03961)
    and Global Load Balancing Loss(https://arxiv.org/abs/2501.11873) for details.

    Detailed explanation of the auxiliary loss:

    The formula for the auxiliary loss is:
        loss = E * Σ_{i=1}^{E} (f_i * P_i)
    where:
        f_i = 1 / (T * topk) * Σ_{x∈B} routing_map(x, i)
             (fraction of tokens dispatched to expert i)
        P_i = 1 / T * Σ_{x∈B} probs(x, i)
             (averaged router probability allocated for expert i)
        E is the number of experts
        T is the total number of tokens in the batch B

    For distributed training with sequence or context parallelism, each rank can
    process a subset of the batch.
        loss = E * Σ_{i=1}^{E} (f_i * Σ_{j=1}^{N} P_ij)
             = E * Σ_{i=1}^{E} Σ_{j=1}^{N} (f_i * P_ij)
             = Σ_{j=1}^{N} E * (Σ_{i=1}^{E} f_i * P_ij)

    where:
        f_i = 1 / (T * topk) * Σ_{x∈B} routing_map(x, i)
             (fraction of tokens dispatched to expert i in the global batch)
        P_ij = 1 / T * Σ_{x∈B_j} probs(x, i)
              (averaged router probability allocated for expert i in local batch of the j-th rank)
        N is the number of ranks
        B_j is the batch of tokens in the j-th rank
        T is the total number of tokens in the global batch B

    Note:
    To calculate the auxiliary loss at different levels (micro-batch or global batch):
    - probs: Should always be from the local batch being processed
    - tokens_per_expert: Should represent token counts at the desired level
      (either micro-batch or global batch)
    - total_num_tokens: Should match the total token count at the same level as tokens_per_expert

    Args:
        probs (torch.Tensor): Softmax probabilities output by the router for each token.
                              Shape in [num_tokens, num_experts].
        tokens_per_expert (torch.Tensor): Number of tokens assigned to each expert in the batch.
                                          Shape in [num_experts]
        total_num_tokens (int): Total number of tokens in the batch.
        topk (int): The number of experts selected for each token.
        num_experts (int): The number of experts.
        moe_aux_loss_coeff (float): The coefficient for the auxiliary loss.
        fused (bool): Whether to use the fused version of the auxiliary loss.
        padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                               Shape in [num_tokens]. True for valid tokens,
                                               False for padding tokens. Defaults to None.

    Returns:
        torch.Tensor: The auxiliary loss for load balancing.
    """
    # Apply padding mask to probs if provided
    if padding_mask is not None:
        # padding_mask: [num_tokens], probs: [num_tokens, num_experts]
        mask_expanded = padding_mask.unsqueeze(-1)
        probs = probs * mask_expanded

    if fused:
        if not HAVE_TE or fused_moe_aux_loss is None:
            raise ValueError("fused_moe_aux_loss is not available. Please install TE >= 2.7.0.")
        return fused_moe_aux_loss(
            probs=probs,
            tokens_per_expert=tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=topk,
            num_experts=num_experts,
            coeff=moe_aux_loss_coeff,
        )

    aggregated_probs_per_expert = probs.sum(dim=0)
    aux_loss = torch.sum(aggregated_probs_per_expert * tokens_per_expert) * (
        num_experts * moe_aux_loss_coeff / (topk * total_num_tokens * total_num_tokens)
    )
    return aux_loss


def switch_load_balancing_load_ste_term(
    probs: torch.Tensor,
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    total_num_tokens: Union[int, torch.Tensor],
    topk: int,
    num_experts: int,
    moe_aux_loss_coeff: float,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    load_balance_ste_type: str,
    load_balance_ste_width: float,
    load_balance_tanh_ste_slope: float,
    load_balance_ste_rect_poistion: str = "topk",
    detach_threshold: bool = False,
    post_scores: Optional[torch.Tensor] = None,
    mass_normalized: bool = False,
) -> torch.Tensor:
    """Zero-valued term that differentiates the Switch aux loss through its load f_i.

    `switch_load_balancing_loss_func` treats the hard load f_i in E * Σ_i f_i * P_i as a
    constant, so its gradient goes only through P_i. Adding this term keeps the loss value and
    adds the gradient E * Σ_i P_i * ∂f_i, where ∂f_i is the routed-load STE of the direct
    load-balancing losses (`_load_balance_ste_load_surrogate`) on the `logits` margins. P_i is
    summed over `reduce_group`, the same level as `tokens_per_expert`, so each rank's tokens get
    the gradient of the group's loss, as they do through P_i.

    Args:
        probs (torch.Tensor): The aux-loss scores of the local tokens. Shape [num_tokens, num_experts].
        logits (torch.Tensor): The logits `probs` and `routing_map` come from; the STE margins.
        routing_map (torch.Tensor): The aux-loss routing map of the local tokens.
        tokens_per_expert (torch.Tensor): Token counts per expert over `reduce_group`.
        total_num_tokens (int or torch.Tensor): Tokens over `reduce_group`.
        topk, num_experts, moe_aux_loss_coeff: As in `switch_load_balancing_loss_func`.
        reduce_group: The load-balancing group of `tokens_per_expert`.
        load_balance_ste_type, load_balance_ste_width, load_balance_tanh_ste_slope,
        load_balance_ste_rect_poistion, detach_threshold, post_scores, mass_normalized: The STE
            options of `direct_load_balancing_loss_func`.
    """
    ste_rect_poistion = (
        load_balance_ste_rect_poistion
        if load_balance_ste_type in ("rect", "higher_order_rect", "triangle")
        else "topk"
    )
    total_num_tokens_tensor = torch.as_tensor(
        total_num_tokens, device=tokens_per_expert.device, dtype=torch.float32
    )
    ste_tokens_per_expert, _, _ = _load_balance_ste_load_surrogate(
        logits,
        routing_map,
        tokens_per_expert,
        load_balance_ste_type,
        load_balance_ste_width,
        load_balance_tanh_ste_slope,
        ste_rect_poistion,
        detach_threshold=detach_threshold,
        post_scores=post_scores,
        mass_normalized=mass_normalized,
        mass_tokens=total_num_tokens_tensor,
        reduce_group=reduce_group,
    )
    aggregated_probs_per_expert = reduce_from_tensor_model_parallel_region(
        probs.detach().float().sum(dim=0), reduce_group
    )
    load_ste = ste_tokens_per_expert - ste_tokens_per_expert.detach()
    return torch.sum(aggregated_probs_per_expert * load_ste) * (
        num_experts * moe_aux_loss_coeff / (topk * total_num_tokens * total_num_tokens)
    )


class _RectangularIndicatorSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, margin: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.bandwidth = float(bandwidth)
        ctx.save_for_backward(margin)
        return (margin >= 0).to(dtype=margin.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (margin,) = ctx.saved_tensors
        half_width = ctx.bandwidth * 0.5
        window = (margin.float().abs() < half_width).to(dtype=torch.float32)
        grad_margin = grad_output.float() * window / ctx.bandwidth
        return grad_margin.to(dtype=margin.dtype), None


def _higher_order_rect_ste_grad(margin: torch.Tensor, bandwidth: float) -> torch.Tensor:
    abs_margin = margin.abs()
    inner_window = (abs_margin < bandwidth * 0.5).to(dtype=torch.float32)
    outer_window = (abs_margin < bandwidth).to(dtype=torch.float32)
    return (8.0 * inner_window - outer_window) / (6.0 * bandwidth)


class _HigherOrderRectangularIndicatorSTE(torch.autograd.Function):
    """Hard indicator with a fourth-order central-difference backward kernel."""

    @staticmethod
    def forward(ctx, margin: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.bandwidth = float(bandwidth)
        ctx.save_for_backward(margin)
        return (margin >= 0).to(dtype=margin.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (margin,) = ctx.saved_tensors
        grad_margin = grad_output.float() * _higher_order_rect_ste_grad(
            margin.float(), ctx.bandwidth
        )
        return grad_margin.to(dtype=margin.dtype), None


def _triangle_ste_grad(margin: torch.Tensor, bandwidth: float) -> torch.Tensor:
    normalized_margin = margin / bandwidth
    return torch.clamp(1.0 - normalized_margin.abs(), min=0.0) / bandwidth


def _triangle_ste_width_grad(margin: torch.Tensor, bandwidth: float) -> torch.Tensor:
    abs_margin = margin.abs()
    in_window = (abs_margin < bandwidth).to(dtype=torch.float32)
    return (2.0 * abs_margin - bandwidth) * in_window / (bandwidth * bandwidth * bandwidth)


class _TriangleSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, margin: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.bandwidth = float(bandwidth)
        ctx.save_for_backward(margin)
        return (margin >= 0).to(dtype=margin.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (margin,) = ctx.saved_tensors
        grad_margin = grad_output.float() * _triangle_ste_grad(
            margin.float(), ctx.bandwidth
        )
        return grad_margin.to(dtype=margin.dtype), None


def _load_balance_ste_kernel(
    margin_float: torch.Tensor,
    valid_mask: torch.Tensor,
    ste_type: str,
    bandwidth: float,
    tanh_slope: float,
) -> torch.Tensor:
    """Surrogate derivative of the hard assignment for each (token, expert) margin."""
    if ste_type == "full":
        return valid_mask.expand_as(margin_float).to(dtype=torch.float32)
    if ste_type == "tanh":
        slope = tanh_slope
        k = max(1.0 / slope, 1.0)
        tanh_value = torch.tanh(slope * margin_float)
        ste_grad = k * slope * (1.0 - tanh_value.square())
        return ste_grad * valid_mask.to(dtype=ste_grad.dtype)
    if ste_type == "triangle":
        ste_grad = _triangle_ste_grad(margin_float, bandwidth)
        return ste_grad * valid_mask.to(dtype=ste_grad.dtype)
    if ste_type == "triangle_width_sensitivity":
        ste_grad = _triangle_ste_width_grad(margin_float, bandwidth)
        return ste_grad * valid_mask.to(dtype=ste_grad.dtype)
    if ste_type == "higher_order_rect":
        ste_grad = _higher_order_rect_ste_grad(margin_float, bandwidth)
        return ste_grad * valid_mask.to(dtype=ste_grad.dtype)
    half_width = bandwidth * 0.5
    ste_grad = ((margin_float.abs() < half_width) & valid_mask).to(dtype=torch.float32)
    return ste_grad / bandwidth


class _LoadBalanceLoadSTE(torch.autograd.Function):
    """Hard routed load; the backward puts the STE kernel of each margin on the router scores.

    By default the gradient goes to `margin` itself. With `grad_target` (same shape) the margin only
    selects the kernel, and the gradient goes to `grad_target` instead (the post-activation path).
    `expert_scale` multiplies each expert's kernel (mass normalization).
    """

    @staticmethod
    def forward(
        ctx,
        margin: torch.Tensor,
        valid_tokens: torch.Tensor,
        forward_load: torch.Tensor,
        ste_type: str,
        bandwidth: float,
        tanh_slope: float,
        grad_target: Optional[torch.Tensor] = None,
        expert_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx.ste_type = ste_type
        ctx.bandwidth = float(bandwidth)
        ctx.tanh_slope = float(tanh_slope)
        ctx.has_grad_target = grad_target is not None
        ctx.grad_dtype = grad_target.dtype if grad_target is not None else margin.dtype
        ctx.has_expert_scale = expert_scale is not None
        saved = [margin, valid_tokens]
        if expert_scale is not None:
            saved.append(expert_scale)
        ctx.save_for_backward(*saved)
        return forward_load

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], None, None, None, None, None, Optional[torch.Tensor], None]:
        saved = ctx.saved_tensors
        margin, valid_tokens = saved[0], saved[1]
        ste_grad = _load_balance_ste_kernel(
            margin.float(), valid_tokens.unsqueeze(-1), ctx.ste_type, ctx.bandwidth, ctx.tanh_slope
        )
        if ctx.has_expert_scale:
            ste_grad = ste_grad * saved[2].float().unsqueeze(0)
        grad = (grad_output.unsqueeze(0).float() * ste_grad).to(dtype=ctx.grad_dtype)
        if ctx.has_grad_target:
            return None, None, None, None, None, None, grad, None
        return grad, None, None, None, None, None, None, None


class _TanhSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, margin: torch.Tensor, slope: float) -> torch.Tensor:
        ctx.slope = float(slope)
        ctx.save_for_backward(margin)
        return (margin >= 0).to(dtype=margin.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (margin,) = ctx.saved_tensors
        slope = ctx.slope
        k = max(1.0 / slope, 1.0)
        tanh_value = torch.tanh(slope * margin.float())
        grad_margin = grad_output.float() * k * slope * (1.0 - tanh_value.square())
        return grad_margin.to(dtype=margin.dtype), None


DIRECT_LOAD_BALANCING_LOSS_TYPES = (
    "fsq",
    "centered_fsq",
    "exact_jump_ste",
    "coordinate_perturbation_ste",
    "quantile_correction_ste",
    "fixed_number_boundary_ste",
    "centered_fsq_and_var",
    "noisy_centered_fsq",
    "maxvio",
    "maxviosq",
    "totalvio",
)


def _get_load_balance_ste_schedule_progress(curr_iteration: int, train_iters: Optional[int]) -> float:
    if train_iters is None or train_iters <= 1:
        return 0.0
    progress = float(curr_iteration) / float(train_iters - 1)
    return min(max(progress, 0.0), 1.0)


def _get_scheduled_load_balance_ste_value(
    constant_value: float,
    start_value: Optional[float],
    end_value: Optional[float],
    schedule: str,
    curr_iteration: int,
    train_iters: Optional[int],
) -> float:
    if schedule == "constant":
        return constant_value

    start = constant_value if start_value is None else start_value
    end = constant_value if end_value is None else end_value
    progress = _get_load_balance_ste_schedule_progress(curr_iteration, train_iters)

    if schedule == "linear":
        return start + (end - start) * progress
    if schedule == "cosine":
        return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))
    if schedule == "exponential":
        return start * ((end / start) ** progress)
    return constant_value


def get_load_balance_ste_params(config: object) -> tuple[str, float, float]:
    """Resolve the active routed-load STE type and scheduled control value."""
    ste_type = getattr(config, "moe_load_balance_ste_type", "rect")
    if ste_type == "full":
        return ste_type, 0.0, 1.0

    schedule = getattr(config, "moe_load_balance_ste_schedule", "constant")
    curr_iteration = getattr(config, "curr_iteration", 0)
    train_iters = getattr(config, "train_iters", None)
    ste_width = getattr(config, "moe_load_balance_ste_width", 0.0)
    ste_width_end = getattr(config, "moe_load_balance_ste_width_end", 1e-3)

    rect_bandwidth = _get_scheduled_load_balance_ste_value(
        constant_value=ste_width,
        start_value=None,
        end_value=ste_width_end,
        schedule=schedule,
        curr_iteration=curr_iteration,
        train_iters=train_iters,
    )
    tanh_bandwidth = _get_scheduled_load_balance_ste_value(
        constant_value=ste_width,
        start_value=None,
        end_value=ste_width_end,
        schedule=schedule,
        curr_iteration=curr_iteration,
        train_iters=train_iters,
    )
    ste_bandwidth = tanh_bandwidth if ste_type == "tanh" else rect_bandwidth
    tanh_slope = 1.0 / ste_bandwidth if ste_type == "tanh" else 1.0
    return ste_type, ste_bandwidth, tanh_slope


def _direct_load_balance_from_load(
    load_frac: torch.Tensor, num_experts: int, load_balancing_type: str
) -> torch.Tensor:
    expected_frac = scalar_constant(1.0 / num_experts, load_frac.device, load_frac.dtype)
    num_experts_tensor = scalar_constant(float(num_experts), load_frac.device, load_frac.dtype)

    if load_balancing_type == "fsq":
        return num_experts_tensor * torch.square(load_frac).sum(dim=-1)
    if load_balancing_type in (
        "centered_fsq",
        "exact_jump_ste",
        "coordinate_perturbation_ste",
        "quantile_correction_ste",
        "fixed_number_boundary_ste",
        "centered_fsq_and_var",
        "noisy_centered_fsq",
    ):
        return 1.0 + num_experts_tensor * torch.square(load_frac - expected_frac).sum(dim=-1)
    if load_balancing_type == "maxvio":
        return 1.0 + (torch.amax(load_frac, dim=-1) - expected_frac) / expected_frac
    if load_balancing_type == "maxviosq":
        raw_penalty = (torch.amax(load_frac, dim=-1) - expected_frac) / expected_frac
        max_penalty = max(num_experts - 1.0, 1.0)
        return 1.0 + torch.square(raw_penalty) / max_penalty
    if load_balancing_type == "totalvio":
        raw_penalty = torch.abs(load_frac - expected_frac).sum(dim=-1) / expected_frac
        return 1.0 + 0.5 * raw_penalty
    raise ValueError(f"Unsupported direct load balancing type: {load_balancing_type}")


def _direct_load_balance_gate(
    hard_load_frac: torch.Tensor,
    num_experts: int,
    load_balance_gate_metric: str,
    load_balance_gate_threshold: float,
) -> torch.Tensor:
    if load_balance_gate_metric == "none":
        return scalar_constant(1.0, hard_load_frac.device, hard_load_frac.dtype)

    expected_frac = hard_load_frac.new_tensor(1.0 / num_experts)
    if load_balance_gate_metric == "maxvio":
        gate_metric = (torch.amax(hard_load_frac.detach(), dim=-1) - expected_frac) / expected_frac
    elif load_balance_gate_metric == "totalvio":
        gate_metric = (
            torch.abs(hard_load_frac.detach() - expected_frac).sum(dim=-1) / expected_frac
        )
    else:
        raise ValueError(f"Unsupported direct load balance gate metric: {load_balance_gate_metric}")

    threshold = hard_load_frac.new_tensor(float(load_balance_gate_threshold))
    return (gate_metric > threshold).to(dtype=hard_load_frac.dtype)


def _load_balance_exact_margin_and_competitor(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
    return_competitor: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Return leave-one-out Top-K margins and the competing expert indices.

    With `return_competitor` False the [tokens, experts] competitor indices are not built (None is
    returned in their place); the margins are the same.
    """
    routing_map = routing_map.bool()
    valid_tokens = routing_map.any(dim=-1)
    logits = logits.float()

    topk_boundary_indices = None
    if topk_indices is not None:
        selected_logits = torch.gather(logits, dim=-1, index=topk_indices)
        topk_offset = selected_logits.argmin(dim=-1, keepdim=True)
        topk_threshold = torch.gather(selected_logits, dim=-1, index=topk_offset)
        if return_competitor:
            topk_boundary_indices = torch.gather(topk_indices, dim=-1, index=topk_offset)
    elif return_competitor:
        selected_logits = logits.masked_fill(~routing_map, float('inf'))
        topk_result = selected_logits.min(dim=-1, keepdim=True)
        topk_threshold = topk_result.values
        topk_boundary_indices = topk_result.indices
    else:
        topk_threshold = logits.masked_fill(~routing_map, float('inf')).amin(dim=-1, keepdim=True)
    topk_threshold = torch.where(
        valid_tokens.unsqueeze(-1), topk_threshold, torch.zeros_like(topk_threshold)
    )

    if topk_plus_one_indices is not None:
        topk_plus_one_boundary_indices = topk_plus_one_indices
        topk_plus_one_threshold = torch.gather(
            logits, dim=-1, index=topk_plus_one_boundary_indices
        )
    elif return_competitor:
        unselected_logits = logits.masked_fill(routing_map, float('-inf'))
        topk_plus_one_result = unselected_logits.max(dim=-1, keepdim=True)
        topk_plus_one_threshold = topk_plus_one_result.values
        topk_plus_one_boundary_indices = topk_plus_one_result.indices
    else:
        topk_plus_one_threshold = logits.masked_fill(routing_map, float('-inf')).amax(
            dim=-1, keepdim=True
        )

    threshold = torch.where(routing_map, topk_plus_one_threshold, topk_threshold)
    competitor_indices = None
    if return_competitor:
        competitor_indices = torch.where(
            routing_map,
            topk_plus_one_boundary_indices.expand_as(routing_map),
            topk_boundary_indices.expand_as(routing_map),
        )
    if detach_threshold:
        threshold = threshold.detach()
    return logits - threshold, valid_tokens, competitor_indices


def _load_balance_margin(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    ste_rect_poistion: str = "topk",
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if ste_rect_poistion == "exact_margin":
        margin, valid_tokens, _ = _load_balance_exact_margin_and_competitor(
            logits,
            routing_map,
            topk_indices=topk_indices,
            topk_plus_one_indices=topk_plus_one_indices,
            detach_threshold=detach_threshold,
            return_competitor=False,
        )
        return margin, valid_tokens

    routing_map = routing_map.bool()
    valid_tokens = routing_map.any(dim=-1)
    logits = logits.float()

    if ste_rect_poistion in ("topk", "midpoint"):
        if topk_indices is not None:
            selected_logits = torch.gather(logits, dim=-1, index=topk_indices)
        else:
            selected_logits = logits.masked_fill(~routing_map, float('inf'))
        topk_threshold = selected_logits.min(dim=-1, keepdim=True).values
        topk_threshold = torch.where(
            valid_tokens.unsqueeze(-1), topk_threshold, torch.zeros_like(topk_threshold)
        )
    if ste_rect_poistion in ("topk_plus_one", "midpoint"):
        if topk_plus_one_indices is not None:
            topk_plus_one_threshold = torch.gather(
                logits, dim=-1, index=topk_plus_one_indices
            )
        else:
            unselected_logits = logits.masked_fill(routing_map, float('-inf'))
            topk_plus_one_threshold = unselected_logits.max(dim=-1, keepdim=True).values

    if ste_rect_poistion == "topk":
        threshold = topk_threshold
    elif ste_rect_poistion == "topk_plus_one":
        threshold = topk_plus_one_threshold
    elif ste_rect_poistion == "midpoint":
        threshold = 0.5 * (topk_threshold + topk_plus_one_threshold)
    else:
        raise ValueError(f"Unsupported STE rect position: {ste_rect_poistion}")

    if detach_threshold:
        threshold = threshold.detach()
    return logits.float() - threshold, valid_tokens


def _load_balance_ste_post_target(
    post_scores: Optional[torch.Tensor],
    routing_map: torch.Tensor,
    ste_rect_poistion: Optional[str],
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
) -> Optional[torch.Tensor]:
    """What the STE gradient flows into on the post-activation path; None means pre-activation.

    The kernel (which tokens, which height) still comes from the logit-space margins. Here the
    gradient enters at the normalized scores instead: the scores themselves for the identity
    kernel (`ste_rect_poistion` None), otherwise the score margin against the same threshold
    expert(s), whose reference is detached with `detach_threshold`.
    """
    if post_scores is None:
        return None
    if ste_rect_poistion is None:
        return post_scores.float()
    target, _ = _load_balance_margin(
        post_scores,
        routing_map,
        ste_rect_poistion,
        topk_indices=topk_indices,
        topk_plus_one_indices=topk_plus_one_indices,
        detach_threshold=detach_threshold,
    )
    return target


def _mass_normalization_scale(
    local_mass: torch.Tensor,
    mass_tokens: Union[int, float, torch.Tensor],
    reduce_group: Optional[torch.distributed.ProcessGroup],
) -> torch.Tensor:
    """Per-expert factor that gives each expert's STE kernel a total mass of `mass_tokens` (T).

    `local_mass` is each expert's kernel summed over this rank's tokens; it is summed over the
    load-balancing group. Experts with an empty kernel get 0.
    """
    with torch.no_grad():
        mass = local_mass.detach().float().clone()
        if reduce_group is not None and reduce_group.size() > 1:
            torch.distributed.all_reduce(mass, group=reduce_group)
        tokens = torch.as_tensor(mass_tokens, device=mass.device, dtype=torch.float32)
        return torch.where(mass > 0.0, tokens / mass.clamp(min=1e-12), torch.zeros_like(mass))


def load_balance_ste_soft_mask(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    load_balance_ste_type: str,
    load_balance_ste_width: float,
    load_balance_tanh_ste_slope: float,
    ste_rect_poistion: str,
    detach_threshold: bool = False,
) -> torch.Tensor:
    """Per-token soft selection mask from the load-balance STE.

    The forward value matches the hard ``routing_map`` while the backward pass
    routes gradient through the selection margin. Shape [num_tokens, num_experts].
    """
    if load_balance_ste_type == "full":
        valid_tokens = routing_map.bool().any(dim=-1)
        hard_mask = routing_map.to(dtype=logits.dtype)
        soft_mask = hard_mask + logits - logits.detach()
        return soft_mask * valid_tokens.unsqueeze(-1).to(dtype=soft_mask.dtype)

    margin, valid_tokens = _load_balance_margin(
        logits,
        routing_map,
        ste_rect_poistion,
        detach_threshold=detach_threshold,
    )
    if load_balance_ste_type == "tanh":
        soft_mask = _TanhSTE.apply(margin, load_balance_tanh_ste_slope)
    elif load_balance_ste_type == "triangle":
        soft_mask = _TriangleSTE.apply(margin, load_balance_ste_width)
    elif load_balance_ste_type == "higher_order_rect":
        soft_mask = _HigherOrderRectangularIndicatorSTE.apply(
            margin, load_balance_ste_width
        )
    else:
        soft_mask = _RectangularIndicatorSTE.apply(margin, load_balance_ste_width)
    return soft_mask * valid_tokens.unsqueeze(-1).to(dtype=soft_mask.dtype)


def _load_balance_ste_tokens_per_expert(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    load_balance_ste_type: str,
    load_balance_ste_width: float,
    load_balance_tanh_ste_slope: float,
    ste_rect_poistion: str,
    detach_threshold: bool = False,
) -> torch.Tensor:
    soft_mask = load_balance_ste_soft_mask(
        logits,
        routing_map,
        load_balance_ste_type,
        load_balance_ste_width,
        load_balance_tanh_ste_slope,
        ste_rect_poistion,
        detach_threshold=detach_threshold,
    )
    return soft_mask.sum(dim=0)


def _load_balance_ste_load_surrogate(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    forward_load: torch.Tensor,
    load_balance_ste_type: str,
    load_balance_ste_width: float,
    load_balance_tanh_ste_slope: float,
    ste_rect_poistion: str,
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
    post_scores: Optional[torch.Tensor] = None,
    mass_normalized: bool = False,
    mass_tokens: Optional[Union[int, torch.Tensor]] = None,
    reduce_group: Optional[torch.distributed.ProcessGroup] = None,
    full_attach_threshold: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if load_balance_ste_type == "full":
        # A regular full STE differentiates the hard assignment directly with
        # respect to every router score. It therefore does not use a top-k
        # boundary or backpropagate through a token-dependent threshold.
        # With `full_attach_threshold` it differentiates the exact leave-one-out
        # margin instead, with the gradient through the threshold; the kernel is
        # still 1 on every token.
        target_position = "exact_margin" if full_attach_threshold else None
        target_detach_threshold = False
        if full_attach_threshold and post_scores is None:
            margin, valid_tokens = _load_balance_margin(
                logits,
                routing_map,
                "exact_margin",
                topk_indices=topk_indices,
                topk_plus_one_indices=topk_plus_one_indices,
            )
        else:
            margin = logits.float()
            valid_tokens = routing_map.bool().any(dim=-1)
    else:
        target_position = ste_rect_poistion
        target_detach_threshold = detach_threshold
        margin, valid_tokens = _load_balance_margin(
            logits,
            routing_map,
            ste_rect_poistion,
            topk_indices=topk_indices,
            topk_plus_one_indices=topk_plus_one_indices,
            detach_threshold=detach_threshold,
        )
    grad_target = _load_balance_ste_post_target(
        post_scores,
        routing_map,
        target_position,
        topk_indices,
        topk_plus_one_indices,
        target_detach_threshold,
    )
    expert_scale = None
    if mass_normalized and load_balance_ste_type != "full":
        # The full STE already has mass T per expert (every valid token at height 1).
        with torch.no_grad():
            kernel_mass = _load_balance_ste_kernel(
                margin.detach().float(),
                valid_tokens.unsqueeze(-1),
                load_balance_ste_type,
                float(load_balance_ste_width),
                float(load_balance_tanh_ste_slope),
            ).sum(dim=0)
            expert_scale = _mass_normalization_scale(kernel_mass, mass_tokens, reduce_group)
    forward_load = forward_load.to(device=margin.device, dtype=margin.dtype)
    ste_tokens_per_expert = _LoadBalanceLoadSTE.apply(
        margin if grad_target is None else margin.detach(),
        valid_tokens,
        forward_load,
        load_balance_ste_type,
        load_balance_ste_width,
        load_balance_tanh_ste_slope,
        grad_target,
        expert_scale,
    )
    return ste_tokens_per_expert, margin, valid_tokens


def _gather_valid_load_balance_margins(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
) -> torch.Tensor:
    """Gather valid stopped-gradient margins over the load-balancing group."""
    with torch.no_grad():
        gathered_margin = margin.detach().float()
        gathered_valid_tokens = valid_tokens.detach()
        gather_size = reduce_group.size() if reduce_group is not None else 1
        if gather_size > 1:
            local_num_tokens = gathered_margin.size(0)
            full_margin = torch.empty(
                (local_num_tokens * gather_size, num_experts),
                device=gathered_margin.device,
                dtype=gathered_margin.dtype,
            )
            torch.distributed.all_gather_into_tensor(
                full_margin, gathered_margin.contiguous(), group=reduce_group
            )
            full_valid_tokens = torch.empty(
                local_num_tokens * gather_size,
                device=gathered_valid_tokens.device,
                dtype=torch.uint8,
            )
            torch.distributed.all_gather_into_tensor(
                full_valid_tokens,
                gathered_valid_tokens.to(dtype=torch.uint8).contiguous(),
                group=reduce_group,
            )
            gathered_margin = full_margin
            gathered_valid_tokens = full_valid_tokens.bool()

        return gathered_margin[gathered_valid_tokens]


# Rows per chunk when counting histograms, so that the int64 bin ids of a [tokens, experts]
# matrix are never materialized at once (about 16M entries per chunk).
_HISTOGRAM_CHUNK_ENTRIES = 1 << 24


def _bf16_order_key(values: torch.Tensor) -> torch.Tensor:
    """Order-preserving 16-bit key (as int32 in [0, 65535]) of each value rounded to bfloat16."""
    bits = values.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)


def _bf16_from_order_key(key: torch.Tensor) -> torch.Tensor:
    """Inverse of `_bf16_order_key`, returned as float32."""
    bits = torch.where(key >= 0x8000, key - 0x8000, 0xFFFF - key)
    bits = torch.where(bits >= 0x8000, bits - 0x10000, bits)
    return bits.to(torch.int16).view(torch.bfloat16).float()


def _per_expert_histogram(
    values: torch.Tensor, num_bins: int, bin_fn, keep_fn=None
) -> torch.Tensor:
    """Counts [num_experts, num_bins] (int64) of `bin_fn(chunk)` over the rows of `values`.

    `bin_fn` maps a [rows, experts] chunk to int64 bin ids in [0, num_bins); `keep_fn`, if given,
    maps it to a bool mask of the entries to count. Uses bincount without weights, which is
    deterministic on CUDA (histc is not allowed in deterministic mode).
    """
    num_rows, num_experts = values.shape
    counts = torch.zeros(num_experts * num_bins, dtype=torch.int64, device=values.device)
    offsets = torch.arange(num_experts, device=values.device, dtype=torch.int64) * num_bins
    rows_per_chunk = max(1, _HISTOGRAM_CHUNK_ENTRIES // max(num_experts, 1))
    for start in range(0, num_rows, rows_per_chunk):
        chunk = values[start : start + rows_per_chunk]
        flat = bin_fn(chunk) + offsets
        if keep_fn is not None:
            flat = flat[keep_fn(chunk)]
        counts += torch.bincount(flat.reshape(-1), minlength=num_experts * num_bins)
    return counts.view(num_experts, num_bins)


# Entries per chunk of the exact radix select (int32 bin ids; one chunk up to 32,768 x 2048).
_BF16_HISTOGRAM_CHUNK_ENTRIES = 1 << 26


def _bf16_bytes(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Low and high byte (uint8 views, shape of `values`) of each value rounded to bfloat16."""
    bits = values.to(torch.bfloat16).contiguous()
    raw = bits.view(torch.uint8).view(*bits.shape, 2)
    return raw[..., 0], raw[..., 1]


def _bf16_key_high_to_raw(device: torch.device) -> torch.Tensor:
    """[256] int64: the raw high byte of the bfloat16 bit pattern for each order-key high byte.

    `_bf16_order_key` maps bits u to 0xFFFF - u if the sign bit is set, else u + 0x8000: key high
    bytes 0..127 are the negative values (raw high byte 255 - key, and the low byte reversed too),
    128..255 the non-negative ones (raw high byte key - 128).
    """
    key = torch.arange(256, device=device, dtype=torch.int64)
    return torch.where(key < 128, 255 - key, key - 128)


def _bf16_high_byte_counts(values: torch.Tensor) -> torch.Tensor:
    """[experts, 256] int64 counts of the order key's high byte, for [rows, experts] float32 values.

    The same counts as `_per_expert_histogram(values, 256, key >> 8)`: the bfloat16 rounding is
    done once and its raw high byte is counted, then the bins are put in key order.
    """
    num_rows, num_experts = values.shape
    counts = torch.zeros(num_experts * 256, dtype=torch.int64, device=values.device)
    offsets = torch.arange(num_experts, device=values.device, dtype=torch.int32) * 256
    rows_per_chunk = max(1, _BF16_HISTOGRAM_CHUNK_ENTRIES // max(num_experts, 1))
    for start in range(0, num_rows, rows_per_chunk):
        _, high = _bf16_bytes(values[start : start + rows_per_chunk])
        flat = high.to(torch.int32) + offsets
        counts += torch.bincount(flat.reshape(-1), minlength=num_experts * 256)
    return counts.view(num_experts, 256).index_select(1, _bf16_key_high_to_raw(values.device))


def _bf16_low_byte_counts(values: torch.Tensor, key_high_byte: torch.Tensor) -> torch.Tensor:
    """[experts, 256] int64 counts of the order key's low byte among the values whose key high
    byte is `key_high_byte` ([experts]). The same counts as `_per_expert_histogram` with
    key & 0xFF and that filter."""
    num_rows, num_experts = values.shape
    raw_high = _bf16_key_high_to_raw(values.device)[key_high_byte].to(torch.uint8)
    counts = torch.zeros(num_experts * 256, dtype=torch.int64, device=values.device)
    rows_per_chunk = max(1, _BF16_HISTOGRAM_CHUNK_ENTRIES // max(num_experts, 1))
    for start in range(0, num_rows, rows_per_chunk):
        low, high = _bf16_bytes(values[start : start + rows_per_chunk])
        rows, experts = (high == raw_high).nonzero(as_tuple=True)
        flat = experts * 256 + low[rows, experts]
        counts += torch.bincount(flat, minlength=num_experts * 256)
    counts = counts.view(num_experts, 256)
    # Negative values (key high byte < 128) have the key's low byte reversed.
    return torch.where((key_high_byte < 128).unsqueeze(1), counts.flip(1), counts)


def _select_bin(counts: torch.Tensor, kth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For each expert, the bin holding its kth-smallest value (1-based) and the rank inside it."""
    cumulative = counts.cumsum(dim=1)
    bin_index = torch.searchsorted(cumulative, kth.unsqueeze(1)).squeeze(1)
    bin_index = bin_index.clamp(max=counts.size(1) - 1)
    before = cumulative.gather(1, bin_index.unsqueeze(1)).squeeze(1) - counts.gather(
        1, bin_index.unsqueeze(1)
    ).squeeze(1)
    return bin_index, kth - before


def _global_expert_kth_smallest(
    values: torch.Tensor,
    valid_tokens: Optional[torch.Tensor],
    kth_smallest,
    group: Optional[torch.distributed.ProcessGroup],
    method: str,
    num_bins: int = 1000,
    value_range: Optional[tuple] = None,
    extra_sum: Optional[torch.Tensor] = None,
    row_offset: Optional[torch.Tensor] = None,
):
    """Each expert's kth-smallest value over the valid tokens of every rank in `group`.

    Only per-expert histograms are all-reduced; no values are gathered.

    `row_offset`: a [tokens] float32 tensor; the values are then values[t, e] - row_offset[t]
    (quantile balancing's margins scores - alpha). The "exact" kernels count them without
    materializing them; otherwise they are computed first. The result is the same either way.

    `extra_sum`: an integer tensor to sum over `group` as well, e.g. this rank's tokens per expert;
    the function then returns (values, summed tensor). With method "exact" it rides on the first
    histogram all-reduce instead of costing a collective of its own.

    Args:
        values: [tokens, experts] local values (e.g. routing margins).
        valid_tokens: [tokens] bool mask of the rows to count, or None for all rows.
        kth_smallest: maps the global number of valid tokens N (int64 tensor) to the 1-based
            rank k (int64 tensor, scalar or [experts]).
        group: process group whose tokens form the batch; None for this rank only.
        method: "exact" or "histogram".
            - "exact" (EQB, Neitemeier et al. 2026): two-pass radix select over the bfloat16
              bit pattern (256 high-byte bins, then 256 low-byte bins inside the selected
              one). The result is the exact kth-smallest of the bfloat16-rounded values.
            - "histogram" (Kimi K3, App. D): `num_bins` uniform bins over `value_range`
              (default: each expert's global min/max), then linear interpolation inside the
              selected bin. The error is at most one bin width.
        value_range: (low, high) for "histogram", scalars or [experts] tensors.

    Returns:
        [experts] float32.
    """
    with torch.no_grad():
        values = values.detach().float()
        if row_offset is not None:
            row_offset = row_offset.detach().float().reshape(-1)
        if valid_tokens is not None and not bool(valid_tokens.all()):
            keep = valid_tokens.detach().bool()
            values = values[keep]
            if row_offset is not None:
                row_offset = row_offset[keep]
        if row_offset is not None and method != "exact":
            values = values - row_offset.unsqueeze(1)
            row_offset = None
        num_experts = values.size(1)
        distributed = group is not None and group.size() > 1

        def all_reduce(tensor, op=torch.distributed.ReduceOp.SUM):
            if distributed:
                torch.distributed.all_reduce(tensor, op=op, group=group)

        def target_rank(counts):
            # Every valid token contributes one value to every expert, so any row of the
            # pooled counts gives the global token count N.
            num_tokens = counts[0].sum()
            kth = torch.as_tensor(kth_smallest(num_tokens), device=counts.device)
            kth = kth.to(torch.int64).reshape(-1).expand(num_experts).contiguous()
            return torch.minimum(kth.clamp(min=1), num_tokens)

        def all_reduce_counts(counts, extra=None):
            # The bin counts (and `extra`) travel as int32, half the bytes of int64; none of them
            # reaches 2^31, so the sums are the same. Returns the counts in their own dtype and
            # the summed `extra` in its own.
            if not distributed:
                return counts, extra
            wire = counts.to(torch.int32).reshape(-1)
            if extra is not None:
                wire = torch.cat([wire, extra.to(torch.int32).reshape(-1)])
            torch.distributed.all_reduce(wire, group=group)
            summed = wire[: counts.numel()].view_as(counts).to(counts.dtype)
            if extra is not None:
                extra = wire[counts.numel() :].view_as(extra).to(extra.dtype)
            return summed, extra

        if method == "exact":
            # With the kernels: raw-order byte counts, and the two bin selections in one launch
            # each. The values are the same as on the PyTorch path below.
            raw_counts = qc_kernels.bf16_byte_counts(
                values, dtype=torch.int32, row_offset=row_offset
            )
            if raw_counts is None and row_offset is not None:
                values = values - row_offset.unsqueeze(1)
                row_offset = None
            if raw_counts is not None:
                raw_counts, extra_sum = all_reduce_counts(raw_counts, extra_sum)
                selected = qc_kernels.select_high_byte(raw_counts, target_rank(raw_counts))
                raw_high_byte, kth_in_bin = selected
                raw_low_counts, _ = all_reduce_counts(
                    qc_kernels.bf16_byte_counts(
                        values, raw_high_byte, dtype=torch.int32, row_offset=row_offset
                    )
                )
                result = qc_kernels.select_low_value(raw_low_counts, raw_high_byte, kth_in_bin)
            else:
                high_counts, extra_sum = all_reduce_counts(
                    _bf16_high_byte_counts(values), extra_sum
                )
                kth = target_rank(high_counts)
                high_byte, kth_in_bin = _select_bin(high_counts, kth)
                low_counts, _ = all_reduce_counts(_bf16_low_byte_counts(values, high_byte))
                low_byte, _ = _select_bin(low_counts, kth_in_bin)
                result = _bf16_from_order_key(high_byte * 256 + low_byte)
            return result if extra_sum is None else (result, extra_sum)

        if method == "histogram":
            if value_range is None:
                if values.size(0) > 0:
                    low = values.min(dim=0).values
                    high = values.max(dim=0).values
                else:
                    low = values.new_full((num_experts,), float("inf"))
                    high = values.new_full((num_experts,), float("-inf"))
                all_reduce(low, op=torch.distributed.ReduceOp.MIN)
                all_reduce(high, op=torch.distributed.ReduceOp.MAX)
            else:
                low = torch.as_tensor(value_range[0], device=values.device, dtype=torch.float32)
                high = torch.as_tensor(value_range[1], device=values.device, dtype=torch.float32)
                low = low.expand(num_experts)
                high = high.expand(num_experts)
            bin_width = ((high - low) / num_bins).clamp(min=1e-12)
            counts = _per_expert_histogram(
                values,
                num_bins,
                lambda chunk: ((chunk - low) / bin_width)
                .floor()
                .clamp(0, num_bins - 1)
                .to(torch.int64),
            )
            all_reduce(counts)
            kth = target_rank(counts)
            bin_index, kth_in_bin = _select_bin(counts, kth)
            bin_count = counts.gather(1, bin_index.unsqueeze(1)).squeeze(1)
            fraction = (kth_in_bin.double() / bin_count.clamp(min=1).double()).clamp(0.0, 1.0)
            result = (low.double() + (bin_index.double() + fraction) * bin_width.double()).float()
            if extra_sum is None:
                return result
            extra_sum = extra_sum.clone()
            all_reduce(extra_sum)
            return result, extra_sum

        raise ValueError(f"Unsupported quantile estimator: {method}")


def _quantile_correction_delta_bias(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    mean_local: bool = False,
    estimator: str = "legacy",
    num_bins: int = 1000,
    extra_sum: Optional[torch.Tensor] = None,
):
    """Return the stopped-gradient QB correction for each expert.

    With `estimator` "histogram" or "exact" the target boundary is the global quantile of the
    load-balancing group (`_global_expert_kth_smallest`); "legacy" gathers every margin, or
    averages per-rank quantiles with `mean_local`.

    `extra_sum` (not with "legacy") is summed over the group too, with "exact" on the quantile's
    first all-reduce; the function then returns (correction, summed tensor).
    """
    if estimator != "legacy":
        target_boundary = _global_expert_kth_smallest(
            margin,
            valid_tokens,
            lambda num_tokens: num_tokens - num_tokens * topk // num_experts,
            reduce_group,
            estimator,
            num_bins=num_bins,
            extra_sum=extra_sum,
        )
        if extra_sum is not None:
            return -target_boundary[0], target_boundary[1]
        return -target_boundary
    with torch.no_grad():
        if mean_local:
            quantile_margin = margin.detach().float()[valid_tokens.detach()]
        else:
            quantile_margin = _gather_valid_load_balance_margins(
                margin, valid_tokens, num_experts, reduce_group
            )

        num_valid_tokens = quantile_margin.size(0)
        target_assignments = num_valid_tokens * topk // num_experts
        kth_smallest = num_valid_tokens - target_assignments
        target_boundary = torch.kthvalue(
            quantile_margin, kth_smallest, dim=0
        ).values
        delta_bias = -target_boundary
        if mean_local and reduce_group is not None and reduce_group.size() > 1:
            torch.distributed.all_reduce(
                delta_bias, op=torch.distributed.ReduceOp.AVG, group=reduce_group
            )
        return delta_bias


class QuantileCorrectionMicrobatchPool:
    """One router's quantile-correction pool over the micro-batches of the current step
    (`quantile_correction_microbatch_pool`). The router empties it after every step."""

    def __init__(self):
        self.reset()

    def reset(self):
        # Per earlier micro-batch: this rank's top margins of each expert, [rows, experts] bf16.
        self.top_margins = []
        # Valid tokens and tokens per expert of the earlier micro-batches, over the group.
        self.tokens = 0
        self.tokens_per_expert = None
        self.microbatches = 0


def quantile_correction_pooled_delta_bias(
    margin: torch.Tensor,
    valid_tokens: Optional[torch.Tensor],
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    pool: QuantileCorrectionMicrobatchPool,
    num_microbatches: int,
    local_tokens_per_expert: Optional[torch.Tensor] = None,
    all_tokens_valid: bool = False,
):
    """Quantile correction's delta_b over this micro-batch and the earlier ones of the step.

    The same exact quantile as `_quantile_correction_delta_bias` with estimator "exact", taken
    over the valid tokens of every micro-batch in `pool` and of this one, on every rank of
    `reduce_group`: delta_b_e = -(the (T+1)-th largest margin of expert e), T = N * topk //
    num_experts for the pooled token count N. It is found as the (T+1)-th smallest negated
    margin, so an earlier micro-batch only needs each expert's top T_step + 1 margins on each
    rank (T_step: T of the whole step). The pool keeps those in bfloat16, the precision the
    estimator selects in, so the result equals delta_b of one micro-batch holding the whole pool.

    `local_tokens_per_expert` (this rank's tokens per expert of the loss's routing map) is summed
    over the group on the quantile's first all-reduce and added to the pool.

    Returns (delta_b [experts] float32, the pool's mean tokens per expert per micro-batch
    [experts] float32, or None without `local_tokens_per_expert`), and adds this micro-batch to
    `pool`.
    """
    with torch.no_grad():
        values = margin.detach().float()
        rows_per_rank = values.size(0)
        group_size = reduce_group.size() if reduce_group is not None else 1
        if all_tokens_valid or valid_tokens is None:
            tokens = rows_per_rank * group_size
        else:
            values = values[valid_tokens.detach().bool().reshape(-1)]
            count = torch.tensor([values.size(0)], device=values.device, dtype=torch.int64)
            if group_size > 1:
                torch.distributed.all_reduce(count, group=reduce_group)
            tokens = int(count.item())
        pooled_tokens = pool.tokens + tokens
        kth = torch.tensor(
            pooled_tokens * topk // num_experts + 1, device=values.device, dtype=torch.int64
        )
        pooled = torch.cat([m.float() for m in pool.top_margins] + [values], dim=0)
        result = _global_expert_kth_smallest(
            -pooled,
            None,
            lambda _num_rows: kth,
            reduce_group,
            "exact",
            extra_sum=local_tokens_per_expert,
        )
        delta_bias, tokens_per_expert = (
            result if local_tokens_per_expert is not None else (result, None)
        )

        pool.microbatches += 1
        pool.tokens = pooled_tokens
        mean_tokens_per_expert = None
        if tokens_per_expert is not None:
            tokens_per_expert = tokens_per_expert.to(torch.int64)
            pool.tokens_per_expert = (
                tokens_per_expert
                if pool.tokens_per_expert is None
                else pool.tokens_per_expert + tokens_per_expert
            )
            mean_tokens_per_expert = pool.tokens_per_expert.float() / pool.microbatches
        if pool.microbatches < num_microbatches:
            # A later micro-batch of the step pools this one: keep each expert's top margins,
            # enough for T of the whole step (micro-batches have the same number of rows).
            step_target = rows_per_rank * group_size * num_microbatches * topk // num_experts
            keep = min(values.size(0), step_target + 1)
            pool.top_margins.append(values.topk(keep, dim=0).values.to(torch.bfloat16))
        return delta_bias, mean_tokens_per_expert


def _quantile_correction_refined_delta_bias(
    scores: torch.Tensor,
    routing_map: torch.Tensor,
    delta_bias: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    iterations: int,
    margin_position: str,
    mean_local: bool = False,
    estimator: str = "legacy",
    num_bins: int = 1000,
) -> torch.Tensor:
    """QC's correction after `iterations` dual steps (`moe_quantile_bias_iterations`).

    `delta_bias` is step 1: the correction from the margins of `routing_map` on `scores` (the
    margin input). Each further step routes every valid token to its top-k of
    `scores + correction`, takes the margins of that routing at `margin_position`, and adds
    their per-expert correction (`_quantile_correction_delta_bias`).
    """
    if iterations <= 1:
        return delta_bias
    with torch.no_grad():
        scores = scores.detach().float()
        valid_tokens = routing_map.bool().any(dim=-1, keepdim=True)
        correction = delta_bias.float()
        for _ in range(iterations - 1):
            biased = scores + correction.unsqueeze(0)
            step_indices = biased.topk(topk, dim=-1).indices
            step_map = torch.zeros_like(biased, dtype=torch.bool).scatter_(1, step_indices, True)
            step_margin, step_valid_tokens = _load_balance_margin(
                biased, step_map & valid_tokens, margin_position
            )
            correction = correction + _quantile_correction_delta_bias(
                step_margin,
                step_valid_tokens,
                topk,
                num_experts,
                reduce_group,
                mean_local=mean_local,
                estimator=estimator,
                num_bins=num_bins,
            )
        return correction


def _fixed_boundary_radius(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    boundary_fraction: float,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    estimator: str = "legacy",
    num_bins: int = 1000,
) -> torch.Tensor:
    """Return each expert's M-th margin radius."""
    if estimator != "legacy":
        return _global_expert_kth_smallest(
            margin.detach().abs(),
            valid_tokens,
            lambda num_tokens: torch.ceil(num_tokens.double() * boundary_fraction).to(torch.int64),
            reduce_group,
            estimator,
            num_bins=num_bins,
        )
    with torch.no_grad():
        absolute_margin = _gather_valid_load_balance_margins(
            margin, valid_tokens, num_experts, reduce_group
        ).abs()
        boundary_tokens = math.ceil(boundary_fraction * absolute_margin.size(0))
        return torch.kthvalue(absolute_margin, boundary_tokens, dim=0).values


class _FixedBoundaryLoadSTE(torch.autograd.Function):
    """Hard routed load with a fixed-number boundary derivative.

    `grad_target` and `expert_scale` work as in `_LoadBalanceLoadSTE`.
    """

    @staticmethod
    def forward(
        ctx,
        margin: torch.Tensor,
        valid_tokens: torch.Tensor,
        forward_load: torch.Tensor,
        radius: torch.Tensor,
        grad_target: Optional[torch.Tensor] = None,
        expert_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx.has_grad_target = grad_target is not None
        ctx.grad_dtype = grad_target.dtype if grad_target is not None else margin.dtype
        ctx.has_expert_scale = expert_scale is not None
        saved = [margin, valid_tokens, radius]
        if expert_scale is not None:
            saved.append(expert_scale)
        ctx.save_for_backward(*saved)
        return forward_load

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], None, None, None, Optional[torch.Tensor], None]:
        saved = ctx.saved_tensors
        margin, valid_tokens, radius = saved[0], saved[1], saved[2]
        boundary_mask = margin.float().abs() <= radius.float().unsqueeze(0)
        boundary_mask = boundary_mask & valid_tokens.unsqueeze(-1)
        ste_grad = boundary_mask.float()
        if ctx.has_expert_scale:
            ste_grad = ste_grad * saved[3].float().unsqueeze(0)
        grad = (grad_output.unsqueeze(0).float() * ste_grad).to(dtype=ctx.grad_dtype)
        if ctx.has_grad_target:
            return None, None, None, None, grad, None
        return grad, None, None, None, None, None


def _fixed_boundary_load_surrogate(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    forward_load: torch.Tensor,
    boundary_fraction: float,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    ste_rect_poistion: str,
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
    estimator: str = "legacy",
    num_bins: int = 1000,
    post_scores: Optional[torch.Tensor] = None,
    mass_normalized: bool = False,
    mass_tokens: Optional[Union[int, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the hard-load surrogate using the M closest tokens per expert."""
    margin, valid_tokens = _load_balance_margin(
        logits,
        routing_map,
        ste_rect_poistion,
        topk_indices=topk_indices,
        topk_plus_one_indices=topk_plus_one_indices,
        detach_threshold=detach_threshold,
    )
    radius = _fixed_boundary_radius(
        margin,
        valid_tokens,
        boundary_fraction,
        num_experts,
        reduce_group,
        estimator=estimator,
        num_bins=num_bins,
    )
    grad_target = _load_balance_ste_post_target(
        post_scores,
        routing_map,
        ste_rect_poistion,
        topk_indices,
        topk_plus_one_indices,
        detach_threshold,
    )
    expert_scale = None
    if mass_normalized:
        with torch.no_grad():
            window = (margin.detach().float().abs() <= radius.float().unsqueeze(0)) & (
                valid_tokens.unsqueeze(-1)
            )
            expert_scale = _mass_normalization_scale(
                window.float().sum(dim=0), mass_tokens, reduce_group
            )
    forward_load = forward_load.to(device=margin.device, dtype=margin.dtype)
    ste_tokens_per_expert = _FixedBoundaryLoadSTE.apply(
        margin if grad_target is None else margin.detach(),
        valid_tokens,
        forward_load,
        radius,
        grad_target,
        expert_scale,
    )
    return ste_tokens_per_expert, margin, valid_tokens


def _quantile_correction_mirror_band(
    margin: torch.Tensor, delta_bias: torch.Tensor
) -> torch.Tensor:
    """The flip band's mirror image across the current boundary.

    These are the tokens within |delta_b| on the other side of the boundary, whose assignment
    already agrees with the correction: selected ones for underloaded experts (delta_b > 0),
    unselected ones for overloaded experts (delta_b < 0).
    """
    current_assignment = margin > 0.0
    return torch.where(
        delta_bias > 0.0,
        current_assignment & (margin < delta_bias),
        ~current_assignment & (margin >= delta_bias) & (delta_bias < 0.0),
    )


def _quantile_correction_window(
    margin: torch.Tensor,
    delta_bias: torch.Tensor,
    extended_window: bool,
    symmetric_window: bool = False,
    window_radius: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The (token, expert) pairs in each expert's quantile-correction STE window.

    With `window_radius` (`quantile_correction_window_scale`), the window is instead every pair
    whose margin lies within that radius of the flip band's middle, -delta_b / 2, comparing
    bfloat16-rounded distances as the exact radius selection does.
    """
    if window_radius is not None:
        distance = (margin + 0.5 * delta_bias).abs().to(torch.bfloat16).float()
        return distance <= window_radius
    corrected_assignment = margin + delta_bias > 0.0
    if extended_window:
        # Every token on the far side of the QB-corrected boundary: all tokens selected after
        # the correction for underloaded experts (delta_b > 0), all tokens unselected after it
        # for overloaded experts (delta_b < 0).
        return torch.where(delta_bias > 0.0, corrected_assignment, ~corrected_assignment)
    # Only the tokens whose assignment the QB correction flips.
    window = corrected_assignment != (margin > 0.0)
    if symmetric_window:
        window = window | _quantile_correction_mirror_band(margin, delta_bias)
    return window


class _QuantileCorrectionLoadSTE(torch.autograd.Function):
    """Hard routed load; the backward puts each expert's height on the tokens in its window.

    With `grad_target` the margin only selects the window and the gradient goes to `grad_target`
    (the post-activation path), as in `_LoadBalanceLoadSTE`. `window_radius` replaces the window
    as in `_quantile_correction_window`.
    """

    @staticmethod
    def forward(
        ctx,
        margin: torch.Tensor,
        valid_tokens: torch.Tensor,
        forward_load: torch.Tensor,
        delta_bias: torch.Tensor,
        expert_height: torch.Tensor,
        extended_window: bool = False,
        symmetric_window: bool = False,
        grad_target: Optional[torch.Tensor] = None,
        window_radius: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(margin, valid_tokens, delta_bias, expert_height)
        ctx.extended_window = bool(extended_window)
        ctx.symmetric_window = bool(symmetric_window)
        ctx.window_radius = None if window_radius is None else window_radius.detach()
        ctx.has_grad_target = grad_target is not None
        ctx.grad_dtype = grad_target.dtype if grad_target is not None else margin.dtype
        return forward_load

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[
        Optional[torch.Tensor], None, None, None, None, None, None, Optional[torch.Tensor], None
    ]:
        margin, valid_tokens, delta_bias, expert_height = ctx.saved_tensors
        delta_bias_float = delta_bias.float().unsqueeze(0)
        window_radius = (
            None if ctx.window_radius is None else ctx.window_radius.float().unsqueeze(0)
        )
        window = _quantile_correction_window(
            margin.float(),
            delta_bias_float,
            ctx.extended_window,
            ctx.symmetric_window,
            window_radius=window_radius,
        )
        window = window & (delta_bias_float != 0.0) & valid_tokens.unsqueeze(-1).bool()
        ste_grad = window.to(dtype=torch.float32) * expert_height.float().unsqueeze(0)
        grad = (grad_output.unsqueeze(0).float() * ste_grad).to(dtype=ctx.grad_dtype)
        if ctx.has_grad_target:
            return None, None, None, None, None, None, None, grad, None
        return grad, None, None, None, None, None, None, None, None


class _QuantileCorrectionWindowSTE(torch.autograd.Function):
    """`_QuantileCorrectionLoadSTE` with the window already built: the forward is the hard routed
    load, the backward puts each expert's height on the window's pairs, at `carrier` (the margins,
    or the post-activation target). The gradient is the same; the window is not rebuilt in the
    backward and the margins are not kept for it.
    """

    @staticmethod
    def forward(
        ctx,
        carrier: torch.Tensor,
        window: torch.Tensor,
        forward_load: torch.Tensor,
        expert_height: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(window, expert_height)
        ctx.grad_dtype = carrier.dtype
        return forward_load

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[Optional[torch.Tensor], None, None, None]:
        window, expert_height = ctx.saved_tensors
        grad = None
        if ctx.grad_dtype == torch.float32:
            # The same two float32 products per pair, in one pass.
            grad = qc_kernels.qc_window_grad(window, grad_output.float(), expert_height.float())
        if grad is None:
            ste_grad = window.to(dtype=torch.float32) * expert_height.float().unsqueeze(0)
            grad = (grad_output.unsqueeze(0).float() * ste_grad).to(dtype=ctx.grad_dtype)
        return grad, None, None, None


def _quantile_correction_ste_window(
    margin: torch.Tensor,
    valid_tokens: Optional[torch.Tensor],
    delta_bias: torch.Tensor,
    extended_window: bool,
    symmetric_window: bool,
    window_radius: Optional[torch.Tensor],
    return_size: bool = False,
):
    """The pairs that get STE gradient: each expert's window, without the experts whose delta_b
    is 0 and without invalid tokens (`valid_tokens` None: every token is valid).

    With `return_size` it returns (window, size): each expert's window size on this rank ([experts]
    int64) if it came for free with the window, else None.
    """
    with torch.no_grad():
        if (
            valid_tokens is None
            and not extended_window
            and not symmetric_window
            and window_radius is None
        ):
            fast = qc_kernels.qc_window(margin.detach().float(), delta_bias.detach().float())
            if fast is not None:
                return fast if return_size else fast[0]
        delta_bias_row = delta_bias.detach().float().unsqueeze(0)
        window = _quantile_correction_window(
            margin.detach().float(),
            delta_bias_row,
            extended_window,
            symmetric_window,
            window_radius=None if window_radius is None else window_radius.detach().float().unsqueeze(0),
        )
        window = window & (delta_bias_row != 0.0)
        if valid_tokens is not None:
            window = window & valid_tokens.unsqueeze(-1).bool()
        return (window, None) if return_size else window


def _quantile_correction_extended_width(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    delta_bias: torch.Tensor,
    reduce_group: Optional[torch.distributed.ProcessGroup],
) -> torch.Tensor:
    """Width of each expert's extended quantile-correction window.

    The window runs from the QB-corrected boundary (margin -delta_b) to the farthest valid
    token on its far side, over the whole load-balancing batch: the largest margin for
    underloaded experts, the smallest for overloaded ones.
    """
    with torch.no_grad():
        values = margin.detach().float()
        if bool(valid_tokens.all()):
            margin_min = values.min(dim=0).values
            margin_max = values.max(dim=0).values
        else:
            valid = valid_tokens.detach().unsqueeze(-1)
            largest = torch.finfo(values.dtype).max
            margin_min = values.masked_fill(~valid, largest).min(dim=0).values
            margin_max = values.masked_fill(~valid, -largest).max(dim=0).values
        if reduce_group is not None and reduce_group.size() > 1:
            torch.distributed.all_reduce(
                margin_min, op=torch.distributed.ReduceOp.MIN, group=reduce_group
            )
            torch.distributed.all_reduce(
                margin_max, op=torch.distributed.ReduceOp.MAX, group=reduce_group
            )
        boundary = -delta_bias.detach().float()
        width = torch.where(
            delta_bias.detach() > 0.0, margin_max - boundary, boundary - margin_min
        )
        return width.clamp(min=1e-6)


def _quantile_correction_expert_height(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    forward_load: torch.Tensor,
    delta_bias: torch.Tensor,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    unnormalized: bool,
    extended_window: bool,
    count_normalized: bool,
    mass_normalized: bool = False,
    mass_tokens: Optional[Union[int, torch.Tensor]] = None,
    symmetric_window: bool = False,
    squared_loss: bool = False,
    window_radius: Optional[torch.Tensor] = None,
    ste_window: Optional[torch.Tensor] = None,
    ste_window_size: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-expert STE height inside each expert's quantile-correction window.

    `ste_window` is `_quantile_correction_ste_window` for the same arguments, if the caller has
    it; mass normalization then counts it instead of building the window again
    (`ste_window_size`: its per-expert sizes on this rank, if the caller has those too).

    With `squared_loss` the height is T / q in every window (T = `mass_tokens`, q the fair share
    sum(forward_load) / num_experts), so each window pair's push is proportional to its expert's
    load error n_e - q; it replaces all other height options, mass normalization included.

    With `mass_normalized` the height is T / (tokens in the window), with T = `mass_tokens`, so
    every expert's window carries the identity kernel's mass T; the other height options then
    have no effect, because the height is constant inside a window. With `symmetric_window`
    the window spans both sides of the boundary: its width is 2|delta_b|, and the token counts
    include both halves. `window_radius` replaces the window in the token counts, as in
    `_quantile_correction_window`.
    """
    with torch.no_grad():
        if squared_loss:
            fair_share = forward_load.detach().float().sum() / num_experts
            tokens = torch.as_tensor(mass_tokens, device=fair_share.device, dtype=torch.float32)
            return torch.ones_like(delta_bias, dtype=torch.float32) * (
                tokens / fair_share.clamp(min=1e-12)
            )
        if mass_normalized:
            if ste_window is None:
                ste_window = _quantile_correction_ste_window(
                    margin, valid_tokens, delta_bias, extended_window, symmetric_window, window_radius
                )
            # Counts are whole numbers below 2^24, so the int64 sum equals the float32 sum of 0/1.
            if ste_window_size is None:
                ste_window_size = ste_window.sum(dim=0)
            return _mass_normalization_scale(ste_window_size, mass_tokens, reduce_group)
        if extended_window:
            width = _quantile_correction_extended_width(
                margin, valid_tokens, delta_bias, reduce_group
            )
        else:
            # The flip window runs from the current boundary to the corrected one: |delta_b|.
            # The symmetric window adds its mirror image on the other side: 2|delta_b|.
            width = delta_bias.detach().float().abs()
            if symmetric_window:
                width = 2.0 * width
        if unnormalized:
            height = torch.ones_like(width)
        else:
            # Rect height 1/width (experts with delta_b = 0 have no window).
            height = torch.where(width > 0.0, 1.0 / width, torch.zeros_like(width))
        if count_normalized:
            # Give each expert's window a total weight of q, its fair share of the
            # load-balancing batch: scale the height by q / (tokens in its window).
            window = _quantile_correction_window(
                margin.detach().float(),
                delta_bias.detach().float().unsqueeze(0),
                extended_window,
                symmetric_window,
            )
            window_count = (window & valid_tokens.unsqueeze(-1).bool()).float().sum(dim=0)
            if reduce_group is not None and reduce_group.size() > 1:
                torch.distributed.all_reduce(window_count, group=reduce_group)
            fair_share = forward_load.float().sum() / num_experts
            height = height * fair_share / window_count.clamp(min=1.0)
        return height


# Single-batch experiments: when True (set by --routing-dump-dir), the QC surrogate leaves this
# rank's (token, expert) window pairs and distinct window tokens of its last call in
# _LAST_QC_WINDOW_PAIRS.
_RECORD_QC_WINDOW = False
_LAST_QC_WINDOW_PAIRS = None


def _quantile_correction_window_radius(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    delta_bias: torch.Tensor,
    window_scale: float,
    reduce_group: Optional[torch.distributed.ProcessGroup],
) -> torch.Tensor:
    """Per-expert radius around the flip band's middle (-delta_b / 2) that holds
    round(window_scale * |W_e|) of the load-balancing batch's tokens, |W_e| being the expert's
    usual window. Experts whose target count rounds to 0 get radius -1 (an empty window).
    """
    with torch.no_grad():
        values = margin.detach().float()
        shift = delta_bias.detach().float().unsqueeze(0)
        window = (
            _quantile_correction_window(values, shift, False)
            & (shift != 0.0)
            & valid_tokens.unsqueeze(-1).bool()
        )
        count = window.float().sum(dim=0)
        if reduce_group is not None and reduce_group.size() > 1:
            torch.distributed.all_reduce(count, group=reduce_group)
        target = torch.round(count * window_scale).to(torch.int64)
        distance = (values + 0.5 * shift).abs()
        radius = _global_expert_kth_smallest(
            distance, valid_tokens, lambda num_tokens: target, reduce_group, "exact"
        )
        return torch.where(target > 0, radius, torch.full_like(radius, -1.0))


def _quantile_correction_biased_routing_map(
    margin_scores: torch.Tensor, delta_bias: torch.Tensor, topk: int
) -> torch.Tensor:
    """Every token's top-k of `margin_scores` + delta_b, with all experts' shifts applied at once."""
    with torch.no_grad():
        biased = margin_scores.detach().float() + delta_bias.detach().float().unsqueeze(0)
        indices = biased.topk(topk, dim=-1).indices
        return torch.zeros_like(biased, dtype=torch.bool).scatter_(1, indices, True)


def _quantile_correction_all_biases_window(
    margin_scores: torch.Tensor,
    routing_map: torch.Tensor,
    delta_bias: torch.Tensor,
    topk: int,
    valid_tokens: Optional[torch.Tensor],
) -> torch.Tensor:
    """The window with all biases: the pairs whose assignment differs between `routing_map` and the
    top-k of `margin_scores` + delta_b (`valid_tokens` None: every token is valid). QC's usual
    window holds the pairs that each expert's own shift would flip with the other experts unshifted.
    """
    with torch.no_grad():
        window = routing_map.bool() != _quantile_correction_biased_routing_map(
            margin_scores, delta_bias, topk
        )
        if valid_tokens is not None:
            window = window & valid_tokens.unsqueeze(-1).bool()
        return window


def _quantile_correction_diff_from_biased_surrogate(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    delta_bias: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    mean_local: bool = False,
    topk_indices: Optional[torch.Tensor] = None,
    exact_margin: bool = False,
    estimator: str = "legacy",
    num_bins: int = 1000,
    post_scores: Optional[torch.Tensor] = None,
    post_margin: bool = False,
) -> torch.Tensor:
    """Diff from biased (`quantile_correction_diff_from_biased`): the sum over pairs (t, e) of
    (A_e^t - B_e^t) * entry_te. A is `routing_map`, B the top-k of the margin scores + delta_b
    with every expert's shift applied at once. The margin scores are the logits, or `post_scores`
    with `post_margin`. The entry is where the gradient enters: `post_scores` if given, else the
    logits. Only its gradient is used.
    """
    margin_scores = post_scores if post_margin else logits
    if delta_bias is None:
        with torch.no_grad():
            margin, valid_tokens = _load_balance_margin(
                margin_scores.detach(),
                routing_map,
                quantile_correction_margin_position(exact_margin),
                topk_indices=topk_indices,
                topk_plus_one_indices=topk_plus_one_indices,
            )
            delta_bias = _quantile_correction_delta_bias(
                margin,
                valid_tokens,
                topk,
                num_experts,
                reduce_group,
                mean_local=mean_local,
                estimator=estimator,
                num_bins=num_bins,
            )
    entry = post_scores if post_scores is not None else logits
    with torch.no_grad():
        valid = routing_map.bool().any(dim=-1, keepdim=True)
        biased_map = _quantile_correction_biased_routing_map(margin_scores, delta_bias, topk) & valid
        weight = routing_map.float() - biased_map.float()
    return (weight * entry.float()).sum()


def _quantile_correction_load_surrogate(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    forward_load: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    delta_bias: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
    mean_local: bool = False,
    unnormalized: bool = False,
    extended_window: bool = False,
    symmetric_window: bool = False,
    count_normalized: bool = False,
    topk_indices: Optional[torch.Tensor] = None,
    exact_margin: bool = False,
    estimator: str = "legacy",
    num_bins: int = 1000,
    post_scores: Optional[torch.Tensor] = None,
    mass_normalized: bool = False,
    mass_tokens: Optional[Union[int, torch.Tensor]] = None,
    post_margin: bool = False,
    midpoint_coefficient: bool = False,
    squared_loss: bool = False,
    window_scale: float = 1.0,
    all_tokens_valid: bool = False,
    precomputed_margin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    window_all_biases: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Build the hard-load surrogate and its per-expert QB correction.

    `window_all_biases` (`quantile_correction_window_all_biases`): each expert's window is the
    pairs where the routing map and the top-k of the margin scores + delta_b differ, with every
    expert's shift applied at once (`_quantile_correction_all_biases_window`), instead of the
    pairs its own shift alone would flip.

    `precomputed_margin`: (margin, valid_tokens) for the same margin input, routing map and top-k
    indices, without gradient, if the caller has them (delta_b was computed from them). They are
    used on the post-activation path, where the margins only select the windows.

    `all_tokens_valid`: the caller knows every row of `routing_map` selects an expert (no padding),
    so the valid-token mask is not applied to the window; the result is the same.

    `window_scale` != 1 (`quantile_correction_window_scale`, with mass normalization) replaces
    every expert's window by the round(window_scale * |W_e|) pairs nearest the middle of its flip
    band (`_quantile_correction_window_radius`).

    Margins are taken against the token's runner-up (`topk_plus_one`), or with `exact_margin`
    against the expert each pair would actually swap with: the runner-up for selected pairs and
    the token's weakest selected expert for unselected ones. Only the exact margin makes each
    window the set of tokens that a bias on that one expert would flip. With `post_margin` the
    margins (and so delta_b and the windows) are taken on `post_scores` instead of the logits.

    With `midpoint_coefficient` the last return value is the sum over window pairs (t, e) of
    (1/2 - A_e^t) * height_e * entry_te, A_e^t = routing_map; only its gradient is used. At the
    loss's scale it turns each pair's coefficient n_e - 1/a into n_e^{-t} + 1/2 - 1/a. Otherwise
    it is None.
    """
    margin_position = quantile_correction_margin_position(exact_margin)
    if precomputed_margin is not None and post_scores is not None:
        margin, valid_tokens = precomputed_margin
    else:
        margin, valid_tokens = _load_balance_margin(
            post_scores if post_margin else logits,
            routing_map,
            margin_position,
            topk_indices=topk_indices,
            topk_plus_one_indices=topk_plus_one_indices,
            detach_threshold=detach_threshold,
        )
    if delta_bias is None:
        delta_bias = _quantile_correction_delta_bias(
            margin,
            valid_tokens,
            topk,
            num_experts,
            reduce_group,
            mean_local=mean_local,
            estimator=estimator,
            num_bins=num_bins,
        )
    if post_scores is not None and detach_threshold and not midpoint_coefficient:
        # The target is the post-score margin against a detached threshold. Only its gradient is
        # used, and that passes through to the post scores unchanged, so the margin is not built.
        grad_target = post_scores.float()
    else:
        grad_target = _load_balance_ste_post_target(
            post_scores,
            routing_map,
            margin_position,
            topk_indices,
            topk_plus_one_indices,
            detach_threshold,
        )
    forward_load = forward_load.to(device=margin.device, dtype=margin.dtype)
    window_radius = None
    if window_scale != 1.0:
        window_radius = _quantile_correction_window_radius(
            margin, valid_tokens, delta_bias, window_scale, reduce_group
        )
    # The window is built once: mass normalization counts it and the STE's backward uses it.
    if window_all_biases:
        ste_window = _quantile_correction_all_biases_window(
            post_scores if post_margin else logits,
            routing_map,
            delta_bias,
            topk,
            None if all_tokens_valid else valid_tokens,
        )
        ste_window_size = None
    else:
        ste_window, ste_window_size = _quantile_correction_ste_window(
            margin,
            None if all_tokens_valid else valid_tokens,
            delta_bias,
            extended_window,
            symmetric_window,
            window_radius,
            return_size=True,
        )
    expert_height = _quantile_correction_expert_height(
        margin,
        valid_tokens,
        forward_load,
        delta_bias,
        num_experts,
        reduce_group,
        unnormalized=unnormalized,
        extended_window=extended_window,
        count_normalized=count_normalized,
        mass_normalized=mass_normalized,
        mass_tokens=mass_tokens,
        symmetric_window=symmetric_window,
        squared_loss=squared_loss,
        window_radius=window_radius,
        ste_window=ste_window,
        ste_window_size=ste_window_size,
    )
    ste_tokens_per_expert = _QuantileCorrectionWindowSTE.apply(
        margin if grad_target is None else grad_target,
        ste_window,
        forward_load,
        expert_height,
    )
    if _RECORD_QC_WINDOW:
        global _LAST_QC_WINDOW_PAIRS
        with torch.no_grad():
            # (token, expert) pairs and distinct tokens in this rank's windows.
            _LAST_QC_WINDOW_PAIRS = torch.stack([ste_window.sum(), ste_window.any(dim=1).sum()])
    midpoint_surrogate = None
    if midpoint_coefficient:
        with torch.no_grad():
            weight = (
                (0.5 - routing_map.float())
                * ste_window.float()
                * expert_height.float().unsqueeze(0)
            )
        entry = margin if grad_target is None else grad_target
        midpoint_surrogate = (weight * entry.float()).sum()
    return ste_tokens_per_expert, margin, valid_tokens, delta_bias, midpoint_surrogate


def _quantile_correction_coordinate_surrogate(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    forward_load: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    delta_bias: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
    mean_local: bool = False,
    unnormalized: bool = False,
    extended_window: bool = False,
    symmetric_window: bool = False,
    count_normalized: bool = False,
    topk_indices: Optional[torch.Tensor] = None,
    estimator: str = "legacy",
    num_bins: int = 1000,
    post_scores: Optional[torch.Tensor] = None,
    mass_normalized: bool = False,
    mass_tokens: Optional[Union[int, torch.Tensor]] = None,
    post_margin: bool = False,
) -> torch.Tensor:
    """Quantile correction's windows and heights with the coordinate estimator's coefficient.

    Returns sum over window pairs (t, e) of (n_e^{-t} - n_m^{-t}) * height_e * entry_te, where m is
    the pair's threshold expert (the expert it would swap with), n^{-t} the global load without
    token t, and the entry is where the gradient enters: the post-activation target with
    `post_scores`, otherwise the margin. Only its gradient is used. The margins are exact, since
    they define the threshold expert, so `delta_bias` must come from exact margins too.
    """
    margin, valid_tokens, competitor_indices = _load_balance_exact_margin_and_competitor(
        post_scores if post_margin else logits,
        routing_map,
        topk_indices=topk_indices,
        topk_plus_one_indices=topk_plus_one_indices,
        detach_threshold=detach_threshold,
    )
    if delta_bias is None:
        delta_bias = _quantile_correction_delta_bias(
            margin,
            valid_tokens,
            topk,
            num_experts,
            reduce_group,
            mean_local=mean_local,
            estimator=estimator,
            num_bins=num_bins,
        )
    entry = _load_balance_ste_post_target(
        post_scores,
        routing_map,
        "exact_margin",
        topk_indices,
        topk_plus_one_indices,
        detach_threshold,
    )
    if entry is None:
        entry = margin
    expert_height = _quantile_correction_expert_height(
        margin,
        valid_tokens,
        forward_load,
        delta_bias,
        num_experts,
        reduce_group,
        unnormalized=unnormalized,
        extended_window=extended_window,
        count_normalized=count_normalized,
        mass_normalized=mass_normalized,
        mass_tokens=mass_tokens,
        symmetric_window=symmetric_window,
    )
    with torch.no_grad():
        delta_bias_float = delta_bias.detach().float().unsqueeze(0)
        window = _quantile_correction_window(
            margin.detach().float(), delta_bias_float, extended_window, symmetric_window
        )
        window = window & (delta_bias_float != 0.0) & valid_tokens.unsqueeze(-1).bool()
        routing_float = routing_map.float()
        counts = forward_load.float()
        own_other_counts = counts.unsqueeze(0) - routing_float
        competitor_other_counts = counts[competitor_indices] - torch.gather(
            routing_float, dim=-1, index=competitor_indices
        )
        weight = (
            (own_other_counts - competitor_other_counts)
            * window.float()
            * expert_height.float().unsqueeze(0)
        )
    return (weight * entry.float()).sum()


def _quantile_correction_logistic_surrogate(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    tau: float,
    delta_bias: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
    mean_local: bool = False,
    topk_indices: Optional[torch.Tensor] = None,
    exact_margin: bool = False,
    estimator: str = "legacy",
    num_bins: int = 1000,
    post_scores: Optional[torch.Tensor] = None,
    post_margin: bool = False,
) -> torch.Tensor:
    """Logistic margin loss around each expert's QB-corrected boundary z = -delta_b.

    Every valid pair (t, e) is pushed away from that boundary: up when z_e^t + delta_b_e > 0 (the
    N*K/E tokens QB would give expert e), down otherwise, with weight
    2 * sigmoid(-|z_e^t + delta_b_e| / tau), the push of 2 * tau * log(1 + exp(-|z + delta_b| / tau)).
    The weight is 1 at the boundary. Returns sum over pairs of the signed weight times entry_te,
    where the entry is the post-activation target with `post_scores`, otherwise the margin; only
    its gradient is used.
    """
    margin_position = quantile_correction_margin_position(exact_margin)
    margin, valid_tokens = _load_balance_margin(
        post_scores if post_margin else logits,
        routing_map,
        margin_position,
        topk_indices=topk_indices,
        topk_plus_one_indices=topk_plus_one_indices,
        detach_threshold=detach_threshold,
    )
    if delta_bias is None:
        delta_bias = _quantile_correction_delta_bias(
            margin,
            valid_tokens,
            topk,
            num_experts,
            reduce_group,
            mean_local=mean_local,
            estimator=estimator,
            num_bins=num_bins,
        )
    entry = _load_balance_ste_post_target(
        post_scores,
        routing_map,
        margin_position,
        topk_indices,
        topk_plus_one_indices,
        detach_threshold,
    )
    if entry is None:
        entry = margin
    with torch.no_grad():
        shifted = margin.detach().float() + delta_bias.detach().float().unsqueeze(0)
        # Minus the push, so that gradient descent moves pairs above the boundary up.
        weight = torch.sigmoid(shifted.abs().div_(-tau)).mul_(-2.0)
        weight = torch.where(shifted > 0.0, weight, -weight)
        weight.mul_(valid_tokens.unsqueeze(-1).to(weight.dtype))
    return (weight * entry.float()).sum()


def quantile_correction_margin_position(exact_margin: bool) -> str:
    """Margin position used by quantile correction (`quantile_correction_exact_margin`)."""
    return "exact_margin" if exact_margin else "topk_plus_one"


def qb_shift_batch_stats(shift: torch.Tensor) -> torch.Tensor:
    """Summarize one batch's shift to balance for one layer, in the order of `QB_SHIFT_BATCH_STATS`.

    `shift` is δb_e: the shift that would give each expert exactly its fair share (> 0 for an
    underloaded expert, < 0 for an overloaded one). Returns the mean, quantiles and max of |δb_e|
    over experts, the mean |δb_e| over underloaded and over overloaded experts, and the fraction of
    overloaded experts.
    """
    with torch.no_grad():
        shift = shift.detach().float().flatten()
        magnitude = shift.abs()
        levels = magnitude.new_tensor([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        quantiles = torch.quantile(magnitude, levels)
        under = (shift > 0).float()
        over = (shift < 0).float()
        under_mean = (magnitude * under).sum() / under.sum().clamp(min=1.0)
        over_mean = (magnitude * over).sum() / over.sum().clamp(min=1.0)
        return torch.cat(
            [
                magnitude.mean().view(1),
                quantiles,
                magnitude.max().view(1),
                under_mean.view(1),
                over_mean.view(1),
                over.mean().view(1),
            ]
        )


def _qb_projection_target(
    logits: torch.Tensor,
    topk: int,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build a stopped-gradient QB-corrected Top-K target from raw router logits."""
    with torch.no_grad():
        raw_scores = logits.detach().float()
        current_topk = torch.topk(raw_scores, k=topk + 1, dim=-1)
        current_indices = current_topk.indices[:, :topk]
        routing_map = torch.zeros_like(raw_scores, dtype=torch.bool)
        routing_map.scatter_(1, current_indices, True)
        valid_tokens = torch.ones(
            raw_scores.size(0), device=raw_scores.device, dtype=torch.bool
        )
        if padding_mask is not None:
            valid_tokens = ~padding_mask
            routing_map = routing_map & valid_tokens.unsqueeze(-1)

        margin = raw_scores - current_topk.values[:, topk : topk + 1]
        delta_bias = _quantile_correction_delta_bias(
            margin,
            valid_tokens,
            topk,
            num_experts,
            reduce_group,
        )
        target_indices = torch.topk(
            raw_scores + delta_bias.unsqueeze(0), k=topk, dim=-1
        ).indices
        target = torch.zeros_like(raw_scores)
        target.scatter_(1, target_indices, 1.0)
        return target * valid_tokens.unsqueeze(-1).float()


def qb_projection_distillation_loss_func(
    logits: torch.Tensor,
    topk: int,
    num_experts: int,
    moe_aux_loss_coeff: float,
    temperature: float,
    projection_score_function: str,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Distill a QB-corrected target into the raw router logits."""
    target = _qb_projection_target(
        logits,
        topk,
        num_experts,
        reduce_group,
        padding_mask=padding_mask,
    )
    scaled_logits = logits.float() / temperature
    if projection_score_function == "softmax":
        log_prob = torch.log_softmax(scaled_logits, dim=-1)
    else:
        if projection_score_function == "sigmoid":
            log_positive_scores = torch.nn.functional.logsigmoid(scaled_logits)
        elif projection_score_function == "sqrtsoftplus":
            log_positive_scores = 0.5 * torch.log(
                torch.nn.functional.softplus(scaled_logits)
            )
        else:
            raise ValueError(
                f"Unsupported QB projection score function: {projection_score_function}"
            )
        log_prob = log_positive_scores - torch.logsumexp(
            log_positive_scores, dim=-1, keepdim=True
        )

    local_loss_sum = -(target * log_prob).sum()
    local_valid_tokens = target.any(dim=-1).sum().float()
    if reduce_group is not None:
        total_valid_tokens = reduce_from_tensor_model_parallel_region(
            local_valid_tokens, reduce_group
        )
    else:
        total_valid_tokens = local_valid_tokens
    return (
        local_loss_sum
        * local_loss_sum.new_tensor(float(moe_aux_loss_coeff))
        / (total_valid_tokens * float(topk))
    )


def _centered_fsq_expected_indicator(
    margin: torch.Tensor,
    valid_tokens: torch.Tensor,
    load_balance_ste_width: float,
) -> torch.Tensor:
    half_width = load_balance_ste_width * 0.5
    expected_indicator = torch.clamp((margin + half_width) / load_balance_ste_width, 0.0, 1.0)
    return expected_indicator * valid_tokens.unsqueeze(-1).to(dtype=expected_indicator.dtype)


def _centered_fsq_variance_loss_from_expected_indicator(
    expected_indicator: torch.Tensor,
    denom: torch.Tensor,
    num_experts: int,
    reduce_group: Optional[torch.distributed.ProcessGroup],
) -> torch.Tensor:
    variance_sum = (expected_indicator * (1.0 - expected_indicator)).sum()
    if reduce_group is not None:
        variance_sum = reduce_from_tensor_model_parallel_region(variance_sum, reduce_group)
    return expected_indicator.new_tensor(float(num_experts)) * variance_sum / torch.square(denom)


def _centered_fsq_variance_loss(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    denom: torch.Tensor,
    num_experts: int,
    load_balance_ste_width: float,
    ste_rect_poistion: str,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    margin: Optional[torch.Tensor] = None,
    valid_tokens: Optional[torch.Tensor] = None,
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
) -> torch.Tensor:
    """Variance term from the uniformly noised centered-logit DLB objective."""
    if load_balance_ste_width <= 0.0:
        return logits.new_tensor(0.0)

    if margin is None or valid_tokens is None:
        margin, valid_tokens = _load_balance_margin(
            logits,
            routing_map,
            ste_rect_poistion,
            topk_indices=topk_indices,
            topk_plus_one_indices=topk_plus_one_indices,
            detach_threshold=detach_threshold,
        )
    expected_indicator = _centered_fsq_expected_indicator(
        margin,
        valid_tokens,
        load_balance_ste_width,
    )
    return _centered_fsq_variance_loss_from_expected_indicator(
        expected_indicator,
        denom,
        num_experts,
        reduce_group,
    )


def _noisy_centered_fsq_loss(
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    denom: torch.Tensor,
    num_experts: int,
    load_balance_ste_width: float,
    ste_rect_poistion: str,
    reduce_group: Optional[torch.distributed.ProcessGroup],
    topk_indices: Optional[torch.Tensor] = None,
    topk_plus_one_indices: Optional[torch.Tensor] = None,
    detach_threshold: bool = False,
) -> torch.Tensor:
    """Analytic uniformly noised centered-FSQ objective."""
    margin, valid_tokens = _load_balance_margin(
        logits,
        routing_map,
        ste_rect_poistion,
        topk_indices=topk_indices,
        topk_plus_one_indices=topk_plus_one_indices,
        detach_threshold=detach_threshold,
    )
    expected_indicator = _centered_fsq_expected_indicator(
        margin,
        valid_tokens,
        load_balance_ste_width,
    )
    expected_tokens_per_expert = expected_indicator.sum(dim=0)
    if reduce_group is not None:
        expected_tokens_per_expert = reduce_from_tensor_model_parallel_region(
            expected_tokens_per_expert, reduce_group
        )
    expected_load_frac = expected_tokens_per_expert.float() / denom
    loss = _direct_load_balance_from_load(expected_load_frac, num_experts, "centered_fsq")
    return loss + _centered_fsq_variance_loss_from_expected_indicator(
        expected_indicator,
        denom,
        num_experts,
        reduce_group,
    )


def _load_balance_ste_mask_from_margin(
    margin: torch.Tensor,
    routing_map: torch.Tensor,
    valid_tokens: torch.Tensor,
    load_balance_ste_type: str,
    load_balance_ste_width: float,
    load_balance_tanh_ste_slope: float,
) -> torch.Tensor:
    """Apply a load-balancing STE to a precomputed routing margin."""
    if load_balance_ste_type == "full":
        hard_mask = routing_map.to(dtype=margin.dtype)
        soft_mask = hard_mask + margin - margin.detach()
    elif load_balance_ste_type == "tanh":
        soft_mask = _TanhSTE.apply(margin, load_balance_tanh_ste_slope)
    elif load_balance_ste_type == "triangle":
        soft_mask = _TriangleSTE.apply(margin, load_balance_ste_width)
    elif load_balance_ste_type == "higher_order_rect":
        soft_mask = _HigherOrderRectangularIndicatorSTE.apply(
            margin, load_balance_ste_width
        )
    else:
        soft_mask = _RectangularIndicatorSTE.apply(margin, load_balance_ste_width)
    return soft_mask * valid_tokens.unsqueeze(-1).to(dtype=soft_mask.dtype)


def _exact_squared_load_ste_loss(
    load_balancing_type: str,
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    hard_load_frac: torch.Tensor,
    denom: torch.Tensor,
    num_experts: int,
    load_balance_ste_width: float,
    load_balance_ste_type: str,
    load_balance_tanh_ste_slope: float,
    ste_rect_poistion: str,
    topk_indices: Optional[torch.Tensor],
    topk_plus_one_indices: Optional[torch.Tensor],
    detach_threshold: bool,
) -> torch.Tensor:
    """Hard centered-FSQ forward with an exact discrete-jump STE backward."""
    hard_loss = _direct_load_balance_from_load(
        hard_load_frac, num_experts, "centered_fsq"
    )
    ste_enabled = (
        load_balance_ste_type in ("full", "tanh") or load_balance_ste_width > 0.0
    )
    if not ste_enabled:
        return hard_loss

    coordinate_perturbation = load_balancing_type == "coordinate_perturbation_ste"
    if coordinate_perturbation and ste_rect_poistion != "exact_margin":
        raise ValueError(
            "coordinate_perturbation_ste requires moe_ste_rect_poistion=exact_margin"
        )

    competitor_indices = None
    if coordinate_perturbation:
        margin, valid_tokens, competitor_indices = (
            _load_balance_exact_margin_and_competitor(
                logits,
                routing_map,
                topk_indices=topk_indices,
                topk_plus_one_indices=topk_plus_one_indices,
                detach_threshold=True,
            )
        )
    else:
        margin, valid_tokens = _load_balance_margin(
            logits,
            routing_map,
            ste_rect_poistion,
            topk_indices=topk_indices,
            topk_plus_one_indices=topk_plus_one_indices,
            detach_threshold=detach_threshold,
        )

    ste_mask = _load_balance_ste_mask_from_margin(
        margin,
        routing_map,
        valid_tokens,
        load_balance_ste_type,
        load_balance_ste_width,
        load_balance_tanh_ste_slope,
    )
    routing_float = routing_map.to(dtype=torch.float32)
    global_counts = tokens_per_expert.float()
    other_token_counts = global_counts.unsqueeze(0) - routing_float
    jump_weight = other_token_counts
    if coordinate_perturbation:
        competitor_counts = global_counts[competitor_indices]
        competitor_assignments = torch.gather(
            routing_float, dim=-1, index=competitor_indices
        )
        competitor_other_token_counts = competitor_counts - competitor_assignments
        jump_weight = other_token_counts - competitor_other_token_counts

    scale = hard_load_frac.new_tensor(2.0 * float(num_experts)) / torch.square(denom)
    surrogate = scale * (jump_weight.detach() * ste_mask.float()).sum()
    return hard_loss + surrogate - surrogate.detach()


def direct_load_balancing_loss_func(
    load_balancing_type: str,
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    total_num_tokens: Union[int, torch.Tensor],
    topk: int,
    num_experts: int,
    moe_aux_loss_coeff: float,
    load_balance_ste_width: float = 0.0,
    load_balance_ste_type: str = "rect",
    load_balance_tanh_ste_slope: float = 1.0,
    load_balance_ste_rect_poistion: str = "topk",
    load_balance_gate_metric: str = "none",
    load_balance_gate_threshold: float = 0.0,
    reduce_group: Optional[torch.distributed.ProcessGroup] = None,
    load_balance_topk_indices: Optional[torch.Tensor] = None,
    load_balance_topk_plus_one_indices: Optional[torch.Tensor] = None,
    quantile_correction_delta_bias: Optional[torch.Tensor] = None,
    quantile_correction_mean_local: bool = False,
    load_balance_ste_boundary_fraction: float = 0.0,
    load_balance_ste_detach_threshold: bool = False,
    quantile_correction_unnormalized: bool = False,
    quantile_correction_extended_window: bool = False,
    quantile_correction_symmetric_window: bool = False,
    quantile_correction_count_normalized: bool = False,
    quantile_correction_exact_margin: bool = False,
    quantile_estimator: str = "legacy",
    quantile_histogram_bins: int = 1000,
    load_balance_ste_post_scores: Optional[torch.Tensor] = None,
    load_balance_ste_mass_normalized: bool = False,
    quantile_correction_post_margin: bool = False,
    quantile_correction_coordinate_coefficient: bool = False,
    quantile_correction_midpoint_coefficient: bool = False,
    quantile_correction_logistic_tau: float = 0.0,
    quantile_correction_squared_loss: bool = False,
    load_balance_expert_weights: Optional[torch.Tensor] = None,
    load_balance_ste_full_attach_threshold: bool = False,
    quantile_correction_window_scale: float = 1.0,
    all_tokens_valid: bool = False,
    quantile_correction_margin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    quantile_correction_window_all_biases: bool = False,
    quantile_correction_diff_from_biased: bool = False,
) -> torch.Tensor:
    """Calculate direct routed-load balance loss with optional STE.

    `quantile_correction_margin`: the (margin, valid_tokens) quantile correction's delta_b was
    computed from, when they are the margins this loss would build (same input, map and indices).

    `all_tokens_valid`: every row of `routing_map` selects an expert (no padding); quantile
    correction then skips its valid-token mask.

    STE options of `quantile_correction_ste`, `fixed_number_boundary_ste` and the `centered_fsq`
    family (rect, triangle, tanh, higher_order_rect, full):
    - `load_balance_ste_post_scores`: the normalized router scores (the aux-loss scores). The
      kernel still comes from the logit margins, but the gradient enters at these scores
      (post-activation) instead of the logits. With the full STE this is exactly the aux loss.
    - `load_balance_ste_mass_normalized`: scale each expert's kernel to a total mass of
      `total_num_tokens`, the mass of the full STE, so that every kernel gives each expert the
      same total push for the same load error.
    - `quantile_correction_coordinate_coefficient` (quantile correction only): weight each window
      pair by the coordinate estimator's coefficient n_e^{-t} - n_m^{-t} (m: the expert the pair
      would swap with) instead of n_e - 1/a, at the same scale.
    - `quantile_correction_midpoint_coefficient` (quantile correction with the default
      coefficient only): add 1/2 - A_e^t to each window pair's coefficient n_e - 1/a, making it
      n_e^{-t} + 1/2 - 1/a.
    - `quantile_correction_logistic_tau` > 0 (quantile correction only): replace the window push
      by a logistic margin loss around each expert's QB-corrected boundary
      (`_quantile_correction_logistic_surrogate`). A pair at the boundary gets 2E*T/denom^2, the
      push of a mass-normalized quantile-correction window pair, so lambda keeps its scale.
    - `quantile_correction_squared_loss` (quantile correction with the default coefficient only):
      height T/q in every window instead of T/|W_e|, so each window pair's push is proportional
      to its expert's load error: the selected STE of the squared load error instead of the L1
      error. Equal to the mass-normalized push at |n_e - q| = q.
    - `load_balance_expert_weights` ([num_experts], the load-balancing deadband): scales each
      expert's own push through the gradient of its load; 0 silences the expert. The loss value
      is unchanged.
      Not applied to the coordinate, midpoint or logistic quantile-correction terms, nor to the
      exact_jump, coordinate_perturbation and noisy losses.
    - `load_balance_ste_full_attach_threshold` (full STE only): the gradient enters at the exact
      leave-one-out margin u_e - m(u_{-e}), with the threshold attached, instead of at u_e.
    - `quantile_correction_window_all_biases` (quantile correction only): each expert's window is
      the pairs where the routing map and the top-k of the margin scores + delta_b differ, with
      every expert's shift applied at once.
    - `quantile_correction_diff_from_biased` (quantile correction only): the gradient is
      2E*T/denom^2 * (A - B), A the routing map and B that top-k, instead of the window push
      (`_quantile_correction_diff_from_biased_surrogate`). The loss value is unchanged.
    """
    total_num_tokens_tensor = _float32_scalar(total_num_tokens, tokens_per_expert.device)
    denom = torch.clamp(total_num_tokens_tensor * float(topk), min=1.0)
    hard_load_frac = tokens_per_expert.float() / denom
    load_frac = hard_load_frac
    ste_margin = None
    ste_valid_tokens = None
    ste_rect_poistion = (
        load_balance_ste_rect_poistion
        if load_balance_ste_type in ("rect", "higher_order_rect", "triangle")
        else "topk"
    )

    if load_balancing_type in ("exact_jump_ste", "coordinate_perturbation_ste"):
        loss = _exact_squared_load_ste_loss(
            load_balancing_type,
            logits,
            routing_map,
            tokens_per_expert,
            hard_load_frac,
            denom,
            num_experts,
            load_balance_ste_width,
            load_balance_ste_type,
            load_balance_tanh_ste_slope,
            load_balance_ste_rect_poistion,
            load_balance_topk_indices,
            load_balance_topk_plus_one_indices,
            load_balance_ste_detach_threshold,
        )
    elif load_balancing_type == "noisy_centered_fsq":
        loss = _noisy_centered_fsq_loss(
            logits,
            routing_map,
            denom,
            num_experts,
            load_balance_ste_width,
            load_balance_ste_rect_poistion,
            reduce_group,
            topk_indices=load_balance_topk_indices,
            topk_plus_one_indices=load_balance_topk_plus_one_indices,
            detach_threshold=load_balance_ste_detach_threshold,
        )
    else:
        coordinate_surrogate = None
        midpoint_surrogate = None
        logistic_surrogate = None
        diff_surrogate = None
        if load_balancing_type == "quantile_correction_ste" and quantile_correction_diff_from_biased:
            diff_surrogate = _quantile_correction_diff_from_biased_surrogate(
                logits,
                routing_map,
                topk,
                num_experts,
                reduce_group,
                delta_bias=quantile_correction_delta_bias,
                topk_plus_one_indices=load_balance_topk_plus_one_indices,
                mean_local=quantile_correction_mean_local,
                topk_indices=load_balance_topk_indices,
                exact_margin=quantile_correction_exact_margin,
                estimator=quantile_estimator,
                num_bins=quantile_histogram_bins,
                post_scores=load_balance_ste_post_scores,
                post_margin=quantile_correction_post_margin,
            )
        elif load_balancing_type == "quantile_correction_ste" and quantile_correction_logistic_tau > 0.0:
            logistic_surrogate = _quantile_correction_logistic_surrogate(
                logits,
                routing_map,
                topk,
                num_experts,
                reduce_group,
                quantile_correction_logistic_tau,
                delta_bias=quantile_correction_delta_bias,
                topk_plus_one_indices=load_balance_topk_plus_one_indices,
                detach_threshold=load_balance_ste_detach_threshold,
                mean_local=quantile_correction_mean_local,
                topk_indices=load_balance_topk_indices,
                exact_margin=quantile_correction_exact_margin,
                estimator=quantile_estimator,
                num_bins=quantile_histogram_bins,
                post_scores=load_balance_ste_post_scores,
                post_margin=quantile_correction_post_margin,
            )
        elif load_balancing_type == "quantile_correction_ste" and (
            quantile_correction_coordinate_coefficient
        ):
            ste_forward_load = (
                tokens_per_expert if reduce_group is not None else routing_map.sum(dim=0)
            )
            coordinate_surrogate = _quantile_correction_coordinate_surrogate(
                logits,
                routing_map,
                ste_forward_load,
                topk,
                num_experts,
                reduce_group,
                delta_bias=quantile_correction_delta_bias,
                topk_plus_one_indices=load_balance_topk_plus_one_indices,
                detach_threshold=load_balance_ste_detach_threshold,
                mean_local=quantile_correction_mean_local,
                unnormalized=quantile_correction_unnormalized,
                extended_window=quantile_correction_extended_window,
                symmetric_window=quantile_correction_symmetric_window,
                count_normalized=quantile_correction_count_normalized,
                topk_indices=load_balance_topk_indices,
                estimator=quantile_estimator,
                num_bins=quantile_histogram_bins,
                post_scores=load_balance_ste_post_scores,
                mass_normalized=load_balance_ste_mass_normalized,
                mass_tokens=total_num_tokens_tensor,
                post_margin=quantile_correction_post_margin,
            )
        elif load_balancing_type == "quantile_correction_ste":
            ste_forward_load = (
                tokens_per_expert if reduce_group is not None else routing_map.sum(dim=0)
            )
            ste_tokens_per_expert, ste_margin, ste_valid_tokens, _, midpoint_surrogate = (
                _quantile_correction_load_surrogate(
                    logits,
                    routing_map,
                    ste_forward_load,
                    topk,
                    num_experts,
                    reduce_group,
                    delta_bias=quantile_correction_delta_bias,
                    topk_plus_one_indices=load_balance_topk_plus_one_indices,
                    detach_threshold=load_balance_ste_detach_threshold,
                    mean_local=quantile_correction_mean_local,
                    unnormalized=quantile_correction_unnormalized,
                    extended_window=quantile_correction_extended_window,
                    symmetric_window=quantile_correction_symmetric_window,
                    count_normalized=quantile_correction_count_normalized,
                    topk_indices=load_balance_topk_indices,
                    exact_margin=quantile_correction_exact_margin,
                    estimator=quantile_estimator,
                    num_bins=quantile_histogram_bins,
                    post_scores=load_balance_ste_post_scores,
                    mass_normalized=load_balance_ste_mass_normalized,
                    mass_tokens=total_num_tokens_tensor,
                    post_margin=quantile_correction_post_margin,
                    midpoint_coefficient=quantile_correction_midpoint_coefficient,
                    squared_loss=quantile_correction_squared_loss,
                    window_scale=quantile_correction_window_scale,
                    all_tokens_valid=all_tokens_valid,
                    precomputed_margin=quantile_correction_margin,
                    window_all_biases=quantile_correction_window_all_biases,
                )
            )
            ste_load_frac = ste_tokens_per_expert.float() / denom
            load_frac = hard_load_frac + ste_load_frac - ste_load_frac.detach()
        elif load_balancing_type == "fixed_number_boundary_ste":
            ste_forward_load = (
                tokens_per_expert if reduce_group is not None else routing_map.sum(dim=0)
            )
            ste_tokens_per_expert, ste_margin, ste_valid_tokens = (
                _fixed_boundary_load_surrogate(
                    logits,
                    routing_map,
                    ste_forward_load,
                    load_balance_ste_boundary_fraction,
                    num_experts,
                    reduce_group,
                    load_balance_ste_rect_poistion,
                    topk_indices=load_balance_topk_indices,
                    topk_plus_one_indices=load_balance_topk_plus_one_indices,
                    detach_threshold=load_balance_ste_detach_threshold,
                    estimator=quantile_estimator,
                    num_bins=quantile_histogram_bins,
                    post_scores=load_balance_ste_post_scores,
                    mass_normalized=load_balance_ste_mass_normalized,
                    mass_tokens=total_num_tokens_tensor,
                )
            )
            ste_load_frac = ste_tokens_per_expert.float() / denom
            load_frac = hard_load_frac + ste_load_frac - ste_load_frac.detach()
        elif (
            load_balance_ste_type in ("full", "tanh")
            or load_balance_ste_width > 0.0
        ):
            ste_forward_load = (
                tokens_per_expert if reduce_group is not None else routing_map.sum(dim=0)
            )
            ste_tokens_per_expert, ste_margin, ste_valid_tokens = (
                _load_balance_ste_load_surrogate(
                    logits,
                    routing_map,
                    ste_forward_load,
                    load_balance_ste_type,
                    load_balance_ste_width,
                    load_balance_tanh_ste_slope,
                    ste_rect_poistion,
                    load_balance_topk_indices,
                    load_balance_topk_plus_one_indices,
                    detach_threshold=load_balance_ste_detach_threshold,
                    post_scores=load_balance_ste_post_scores,
                    mass_normalized=load_balance_ste_mass_normalized,
                    mass_tokens=total_num_tokens_tensor,
                    reduce_group=reduce_group,
                    full_attach_threshold=load_balance_ste_full_attach_threshold,
                )
            )
            ste_load_frac = ste_tokens_per_expert.float() / denom
            load_frac = hard_load_frac + ste_load_frac - ste_load_frac.detach()

        if load_balance_expert_weights is not None:
            load_frac = load_frac.detach() + load_balance_expert_weights * (
                load_frac - load_frac.detach()
            )
        loss = _direct_load_balance_from_load(load_frac, num_experts, load_balancing_type)
        if coordinate_surrogate is not None:
            # The centered loss's derivative in the loads is 2E/denom^2 * (n_e - 1/a); the
            # coordinate coefficient replaces n_e - 1/a at the same scale.
            coordinate_surrogate = (
                hard_load_frac.new_tensor(2.0 * float(num_experts))
                / torch.square(denom)
                * coordinate_surrogate
            )
            loss = loss + coordinate_surrogate - coordinate_surrogate.detach()
        if midpoint_surrogate is not None:
            # 1/2 - A_e^t at the same scale as the centered loss's coefficient n_e - 1/a.
            midpoint_surrogate = (
                hard_load_frac.new_tensor(2.0 * float(num_experts))
                / torch.square(denom)
                * midpoint_surrogate
            )
            loss = loss + midpoint_surrogate - midpoint_surrogate.detach()
        if logistic_surrogate is not None:
            # 2E*T/denom^2 per unit weight: a mass-normalized window pair's push.
            logistic_surrogate = (
                hard_load_frac.new_tensor(2.0 * float(num_experts))
                * total_num_tokens_tensor
                / torch.square(denom)
                * logistic_surrogate
            )
            loss = loss + logistic_surrogate - logistic_surrogate.detach()
        if diff_surrogate is not None:
            # 2E*T/denom^2 per pair that B moves: a mass-normalized quantile-correction window
            # pair's push.
            diff_surrogate = (
                hard_load_frac.new_tensor(2.0 * float(num_experts))
                * total_num_tokens_tensor
                / torch.square(denom)
                * diff_surrogate
            )
            loss = loss + diff_surrogate - diff_surrogate.detach()
        if load_balancing_type == "centered_fsq_and_var":
            reusable_margin = (
                ste_margin if ste_rect_poistion == load_balance_ste_rect_poistion else None
            )
            reusable_valid_tokens = (
                ste_valid_tokens if ste_rect_poistion == load_balance_ste_rect_poistion else None
            )
            loss = loss + _centered_fsq_variance_loss(
                logits,
                routing_map,
                denom,
                num_experts,
                load_balance_ste_width,
                load_balance_ste_rect_poistion,
                reduce_group,
                margin=reusable_margin,
                valid_tokens=reusable_valid_tokens,
                topk_indices=load_balance_topk_indices,
                topk_plus_one_indices=load_balance_topk_plus_one_indices,
                detach_threshold=load_balance_ste_detach_threshold,
            )

    gate = _direct_load_balance_gate(
        hard_load_frac,
        num_experts,
        load_balance_gate_metric,
        load_balance_gate_threshold,
    )
    loss = loss.detach() + gate * (loss - loss.detach())
    return loss * moe_aux_loss_coeff


def direct_load_balancing_width_sensitivity_loss_func(
    load_balancing_type: str,
    logits: torch.Tensor,
    routing_map: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    total_num_tokens: Union[int, torch.Tensor],
    topk: int,
    num_experts: int,
    moe_aux_loss_coeff: float,
    load_balance_ste_width: float = 0.0,
    load_balance_ste_type: str = "rect",
    load_balance_tanh_ste_slope: float = 1.0,
    load_balance_ste_rect_poistion: str = "topk",
    load_balance_gate_metric: str = "none",
    load_balance_gate_threshold: float = 0.0,
    reduce_group: Optional[torch.distributed.ProcessGroup] = None,
    load_balance_topk_indices: Optional[torch.Tensor] = None,
    load_balance_topk_plus_one_indices: Optional[torch.Tensor] = None,
    load_balance_ste_detach_threshold: bool = False,
) -> torch.Tensor:
    """Auxiliary scalar whose parameter gradient is d/d width of triangle-STE DLB grads."""
    total_num_tokens_tensor = torch.as_tensor(
        total_num_tokens, device=tokens_per_expert.device, dtype=torch.float32
    )
    denom = torch.clamp(total_num_tokens_tensor * float(topk), min=1.0)
    hard_load_frac = tokens_per_expert.float() / denom
    ste_forward_load = tokens_per_expert if reduce_group is not None else routing_map.sum(dim=0)
    ste_tokens_per_expert, _, _ = _load_balance_ste_load_surrogate(
        logits,
        routing_map,
        ste_forward_load,
        "triangle_width_sensitivity",
        load_balance_ste_width,
        load_balance_tanh_ste_slope,
        load_balance_ste_rect_poistion,
        load_balance_topk_indices,
        load_balance_topk_plus_one_indices,
        detach_threshold=load_balance_ste_detach_threshold,
    )
    ste_load_frac = ste_tokens_per_expert.float() / denom
    load_frac = hard_load_frac + ste_load_frac - ste_load_frac.detach()

    loss = _direct_load_balance_from_load(load_frac, num_experts, load_balancing_type)
    gate = _direct_load_balance_gate(
        hard_load_frac,
        num_experts,
        load_balance_gate_metric,
        load_balance_gate_threshold,
    )
    loss = loss.detach() + gate * (loss - loss.detach())
    return loss * moe_aux_loss_coeff


def z_loss_func(
    logits: torch.Tensor, z_loss_coeff: float, padding_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Encourages the router's logits to remain small to enhance stability.
    Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

    Args:
        logits (torch.Tensor): The logits of the router.
        z_loss_coeff (float): The coefficient for the z-loss.
        padding_mask (torch.Tensor, optional): Boolean mask indicating padding positions.
                                               Shape [num_tokens]. True = padding (exclude),
                                               False = valid (include). Defaults to None.

    Returns:
        torch.Tensor: The logits after applying the z-loss.
    """
    logsum = torch.logsumexp(logits, dim=-1)
    z_loss_values = torch.square(logsum)

    if padding_mask is not None:
        # Invert padding_mask: True (padding) -> 0, False (valid) -> 1
        valid_mask = ~padding_mask
        # Only compute z_loss for valid (non-padding) tokens
        z_loss_values = z_loss_values * valid_mask
        # Compute mean over valid tokens only
        num_valid_tokens = valid_mask.sum()
        z_loss = z_loss_values.sum() / torch.clamp(num_valid_tokens, min=1.0) * z_loss_coeff
    else:
        z_loss = torch.mean(z_loss_values) * z_loss_coeff
    return z_loss


def sinkhorn(cost: torch.Tensor, tol: float = 0.0001) -> torch.Tensor:
    """Sinkhorn based MoE routing function.

    Args:
        cost (torch.Tensor): The cost tensor.
        tol (float): The tolerance for the Sinkhorn algorithm.

    Returns:
        torch.Tensor: The routing probabilities.
    """
    cost = torch.exp(cost)
    d0 = torch.ones(cost.size(0), device=cost.device, dtype=cost.dtype)
    d1 = torch.ones(cost.size(1), device=cost.device, dtype=cost.dtype)

    eps = 0.00000001
    error = 1e9
    d1_old = d1
    while error > tol:
        d0 = (1 / d0.size(0)) * 1 / (torch.sum(d1 * cost, 1) + eps)
        d1 = (1 / d1.size(0)) * 1 / (torch.sum(d0.unsqueeze(1) * cost, 0) + eps)
        error = torch.mean(torch.abs(d1_old - d1))
        d1_old = d1
    return d1 * cost * d0.unsqueeze(1)


def qb_dual_update(
    scores: torch.Tensor,
    k: int,
    beta: torch.Tensor,
    update_beta: bool = True,
    return_margins: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dual coordinate-descent quantile-balancing routing assignment.

    Picks the top-k experts per token from ``scores - beta``. When ``update_beta`` is
    True, also returns the raw column quantile of ``scores`` that drives each expert
    toward ``m * k / n`` tokens. With ``return_margins`` it returns instead the margins
    ``scores - alpha`` (alpha: each token's (k+1)-th largest biased score), whose global
    (q+1)-th largest value per expert is the new bias; the caller pools them over ranks.
    """
    num_tokens, num_experts = scores.shape

    topk_result = (scores - beta).topk(k + 1, dim=1)
    indices = topk_result.indices[:, :-1]

    if not update_beta:
        return indices, beta

    alpha = topk_result.values[:, -1:]
    if return_margins:
        return indices, scores - alpha

    assert (num_tokens * k) % num_experts == 0, (
        "Quantile balancing requires the number of routed assignments "
        f"({num_tokens} tokens * top-{k}) to be divisible by {num_experts} experts."
    )
    col_target = num_tokens * k // num_experts
    beta_local = (scores - alpha).topk(col_target + 1, dim=0).values[-1].contiguous()
    return indices, beta_local


def qb_global_beta(
    margins: torch.Tensor,
    k: int,
    num_experts: int,
    group: Optional[torch.distributed.ProcessGroup],
    estimator: str,
    num_bins: int = 1000,
    value_range: Optional[tuple] = None,
    row_offset: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantile-balancing bias from margins pooled over `group` (see `qb_dual_update`).

    Each expert gets the (q+1)-th largest margin of the global batch, q = N * k / num_experts,
    the same target the per-rank update uses on its local batch. With `row_offset` ([tokens]),
    the margins are margins[t, e] - row_offset[t]: pass the scores and alpha to take the
    quantile of scores - alpha without materializing it.
    """
    return _global_expert_kth_smallest(
        margins,
        None,
        lambda num_tokens: num_tokens - num_tokens * k // num_experts,
        group,
        estimator,
        num_bins=num_bins,
        value_range=value_range,
        row_offset=row_offset,
    )


# Rows per chunk of the PyTorch fallback of `qb_dual_step_alpha` ([rows, experts] float32
# temporaries of ~0.5 GB at 2048 experts).
_QB_ALPHA_CHUNK_ROWS = 1 << 16


def qb_dual_step_alpha(
    scores: torch.Tensor, beta: torch.Tensor, k: int, with_indices: bool = False
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Each row's (k+1)-th largest biased score alpha = (scores - beta).topk(k + 1).values[:, -1]
    ([rows] float32) and, with `with_indices`, its top-k under the bias ([rows, k] int64): the
    selection of `qb_dual_update`, up to the order of exactly equal values. One read of `scores`
    with the CUDA kernel; otherwise torch in row chunks."""
    result = qc_kernels.qb_alpha(scores, beta, k + 1, with_indices)
    if result is not None:
        return result
    alphas, indices = [], []
    for chunk in scores.split(_QB_ALPHA_CHUNK_ROWS):
        top = (chunk - beta).topk(k + 1, dim=1)
        alphas.append(top.values[:, -1])
        if with_indices:
            indices.append(top.indices[:, :-1])
        del top
    return torch.cat(alphas), (torch.cat(indices) if with_indices else None)


def qb_refit_bias(
    scores: torch.Tensor,
    beta0: torch.Tensor,
    k: int,
    group: Optional[torch.distributed.ProcessGroup],
    estimator: str,
    iterations: int,
    ema: float = 0.0,
    num_bins: int = 1000,
    value_range_fn=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantile balancing's per-step bias update on pooled scores, as `_update_router_qb_beta`
    (finalize_model_grads) does it on a step's scores with `moe_quantile_bias_iterations`.

    `scores` are this rank's rows ([tokens, experts] float32); every quantile pools the rows of
    all ranks of `group`. `iterations` dual steps from `beta0`: each takes the margins
    scores - alpha under the bias so far (alpha: each token's (k+1)-th largest biased score) and
    sets the bias to every expert's global (q+1)-th largest margin (`qb_global_beta`). Then the
    EMA with `beta0` and centering. With the CUDA kernels the margins are never materialized: the
    dual steps cost three reads of `scores` each and no [tokens, experts] temporaries.
    `value_range_fn(beta)` gives the "histogram" estimator's range (`qb_histogram_value_range`).

    Returns (new bias [experts] float32, this rank's selections per expert under `beta0`
    [experts] int64, the RMS change of the bias in each dual step with the common shift removed
    [iterations] float32).
    """
    num_experts = scores.size(1)
    beta = beta0
    start_counts = None
    rms = []
    for step in range(iterations):
        alpha, top = qb_dual_step_alpha(scores, beta, k, with_indices=step == 0)
        if top is not None:
            start_counts = torch.bincount(top.reshape(-1), minlength=num_experts)
            del top
        new = qb_global_beta(
            scores,
            k,
            num_experts,
            group,
            estimator,
            num_bins=num_bins,
            value_range=(
                value_range_fn(beta)
                if estimator == "histogram" and value_range_fn is not None
                else None
            ),
            row_offset=alpha,
        )
        del alpha
        delta = new - beta
        rms.append((delta - delta.mean()).pow(2).mean().sqrt())
        beta = new
    new_beta = ema * beta0 + (1.0 - ema) * beta
    new_beta = new_beta - new_beta.mean()
    return new_beta, start_counts, torch.stack(rms)


class _QBSelectionLMSTE(torch.autograd.Function):
    """Identity on the routing probs; the backward adds the LM-loss gradient through QB's selection.

    The routing push of a selected pair is c = -dL/dA = -g (dL/dg - sum_j g_j dL/dg_j). Window pairs
    get -height * (c - c_bar) on their margin with `edge` None (grad b = -mean grad z over the
    window), or -height * c plus +height * (window sum of c) on each expert's edge token (grad b =
    -grad z of the edge token). A margin is the selected score minus the token's (k+1)-th biased
    score, so its gradient goes to the score with + and to that competitor's score with -.
    """

    @staticmethod
    def forward(ctx, probs, scores, window, competitor, edge, height, group):
        ctx.save_for_backward(probs, window, competitor, edge if edge is not None else window)
        ctx.has_edge = edge is not None
        ctx.height = height
        ctx.group = group
        ctx.scores_dtype = scores.dtype
        return probs.view_as(probs)

    @staticmethod
    def backward(ctx, grad_probs):
        probs, window, competitor, edge = ctx.saved_tensors
        g = probs.float()
        grad_g = grad_probs.float()
        push = -g * (grad_g - (g * grad_g).sum(dim=-1, keepdim=True))
        window = window.float()
        push = push * window
        totals = torch.stack([push.sum(dim=0), window.sum(dim=0)])
        if ctx.group is not None and ctx.group.size() > 1:
            torch.distributed.all_reduce(totals, group=ctx.group)
        if ctx.has_edge:
            push = push - edge.float() * totals[0].unsqueeze(0)
        else:
            push = push - window * (totals[0] / totals[1].clamp(min=1.0)).unsqueeze(0)
        grad_margin = -ctx.height * push
        grad_scores = grad_margin.scatter_add(
            1, competitor.unsqueeze(1), -grad_margin.sum(dim=1, keepdim=True)
        )
        return grad_probs, grad_scores.to(ctx.scores_dtype), None, None, None, None, None


def qb_selection_lm_ste(
    probs: torch.Tensor,
    scores: torch.Tensor,
    beta: torch.Tensor,
    k: int,
    width: float,
    bias_grad: str,
    group: Optional[torch.distributed.ProcessGroup],
) -> torch.Tensor:
    """Pass the LM-loss gradient through QB's hard top-k on `scores - beta` (see `_QBSelectionLMSTE`).

    The STE is a one-sided rect of height 1/width over the selected pairs whose margin is below
    `width`. `bias_grad` "window_mean" differentiates the bias by the implicit function theorem,
    "edge_token" through the expert's edge token: its selected pair with the smallest margin over
    `group`.
    """
    with torch.no_grad():
        biased = scores.detach().float() - beta.float()
        values, indices = biased.topk(k + 1, dim=-1)
        selected_indices = indices[:, :k]
        margin = torch.zeros_like(biased).scatter_(
            1, selected_indices, values[:, :k] - values[:, k:]
        )
        selected = torch.zeros_like(biased, dtype=torch.bool).scatter_(1, selected_indices, True)
        window = selected & (margin < width)
        competitor = indices[:, k]
        edge = None
        if bias_grad == "edge_token":
            local_min, local_index = margin.masked_fill(~selected, float("inf")).min(dim=0)
            global_min = local_min.clone()
            owner = torch.isfinite(local_min)
            if group is not None and group.size() > 1:
                torch.distributed.all_reduce(
                    global_min, op=torch.distributed.ReduceOp.MIN, group=group
                )
                rank = torch.distributed.get_rank(group=group)
                owner_rank = torch.full_like(local_index, group.size())
                owner_rank = owner_rank.masked_fill(owner & (local_min == global_min), rank)
                torch.distributed.all_reduce(
                    owner_rank, op=torch.distributed.ReduceOp.MIN, group=group
                )
                owner = owner_rank == rank
            experts = torch.nonzero(owner).squeeze(-1)
            edge = torch.zeros_like(selected)
            edge[local_index[experts], experts] = True
    return _QBSelectionLMSTE.apply(probs, scores, window, competitor, edge, 1.0 / width, group)


def get_capacity(
    num_tokens: int, num_experts: int, capacity_factor: float, min_capacity: Optional[int] = None
) -> int:
    """
    Calculate the capacity of each expert.

    Args:
        num_tokens (int): num of the input tokens.
        num_experts (int): num of the experts.
        capacity_factor (float): Capacity factor.
        min_capacity (int, optional): Minimum capacity. Defaults to None.

    Returns:
        int: Capacity of each expert.
    """
    capacity = math.ceil((num_tokens / num_experts) * capacity_factor)
    if min_capacity is not None and capacity < min_capacity:
        capacity = min_capacity
    return capacity


def get_tokens_per_expert_and_token_count(
    routing_map: torch.Tensor,
    reduce_group: torch.distributed.ProcessGroup,
    topk: int = None,
    with_padding_mask: bool = False,
) -> torch.Tensor:
    """
    Compute global_tokens_per_expert, local_num_tokens and total_num_tokens with padding mask.
    """
    local_tokens_per_expert = routing_map.sum(dim=0)
    global_tokens_per_expert = reduce_from_tensor_model_parallel_region(
        local_tokens_per_expert, reduce_group
    )
    if with_padding_mask:
        local_num_tokens = local_tokens_per_expert.sum() / topk
        total_num_tokens = global_tokens_per_expert.sum() / topk
    else:
        local_num_tokens = routing_map.shape[0]
        total_num_tokens = local_num_tokens * reduce_group.size()
    return global_tokens_per_expert, local_num_tokens, total_num_tokens


class MoEAuxLossAutoScaler(torch.autograd.Function):
    """An AutoScaler that triggers the backward pass and scales the grad for auxiliary loss."""

    main_loss_backward_scale: Optional[torch.Tensor] = None

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor) -> torch.Tensor:
        """Preserve the aux_loss by storing it in the context to avoid garbage collection.

        Args:
            output (torch.Tensor): The output tensor.
            aux_loss (torch.Tensor): The auxiliary loss tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        ctx.save_for_backward(aux_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute and scale the gradient for auxiliary loss..

        Args:
            grad_output (torch.Tensor): The gradient of the output.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The gradient of the output, scaled auxiliary loss
                                               gradient.
        """
        (aux_loss,) = ctx.saved_tensors
        if MoEAuxLossAutoScaler.main_loss_backward_scale is None:
            MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(
                1.0, device=aux_loss.device
            )
        aux_loss_backward_scale = MoEAuxLossAutoScaler.main_loss_backward_scale
        scaled_aux_loss_grad = torch.ones_like(aux_loss) * aux_loss_backward_scale
        return grad_output, scaled_aux_loss_grad

    @staticmethod
    def set_loss_scale(scale: torch.Tensor) -> None:
        """set the scale of the aux loss.

        Args:
            scale (torch.Tensor): The scale value to set. Please ensure that the scale passed in
                                  matches the scale of the main_loss.
        """
        if MoEAuxLossAutoScaler.main_loss_backward_scale is None:
            MoEAuxLossAutoScaler.main_loss_backward_scale = scale
        else:
            MoEAuxLossAutoScaler.main_loss_backward_scale.copy_(scale)


def permute(
    tokens: torch.Tensor,
    routing_map: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
    num_out_tokens: Optional[int] = None,
    fused: bool = False,
    drop_and_pad: bool = False,
    tokens_per_expert: Optional[torch.Tensor] = None,
    align_size: int = 0,
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Permute the tokens and probs based on the mask.
    Tokens with the same designated expert will be grouped together.
    The shape of mask is [tokens, num_experts], it indicates which experts were selected
    by each token.

    When drop_and_pad=True, in routing_map, the number of non-zeros in each column equals to
    expert capacity. This function exploits this feature to use ops that support cuda graph.

    If the fused permute and pad kernel is available, it will pad the tokens to the align_size
    and return the padded permuted tokens, pad_offsets and padded tokens per expert.

    Args:
        tokens (torch.Tensor): The input token tensor, [num_tokens, hidden].
        routing_map (torch.Tensor): The sparse token to expert mapping, [num_tokens, num_experts].
        probs (torch.Tensor, optional): The probs tensor, [num_tokens, num_experts].
        num_out_tokens (int, optional): The number of output tokens. If None, it's set to
                                        the number of input tokens.
        fused (bool, optional): Whether use the fused permute function.
        drop_and_pad (bool, optional): Whether or not the token dispatcher uses token-drop
                                       and pads the number of tokens to the expert capacity.
                                       If set to true, routing_map has a fixed number of non-zeros
                                       in each column.
        tokens_per_expert (torch.Tensor, optional): Tensor of shape `[num_experts]` containing
                                                    actual token counts per expert.
        align_size (int, optional): The alignment size for the input tensor for fp8 or fp4.

    Returns:
        Tuple[
            torch.Tensor,
            Optional[torch.Tensor],
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
        ]:
            The permuted tokens, (optional) permuted probs, sorted indices,
            (optional) pad_offsets, (optional) padded_tokens_per_expert.
    """
    if fused and probs is None:
        if not HAVE_TE or fused_permute is None:
            raise ValueError("fused_permute is not available. Please install TE >= 2.1.0.")
        permuted_input, sorted_indices = fused_permute(
            tokens, routing_map, num_out_tokens=num_out_tokens
        )
        return permuted_input, None, sorted_indices, None, tokens_per_expert

    if fused and probs is not None:
        if not HAVE_TE or (
            fused_permute_and_pad_with_probs is None and fused_permute_with_probs is None
        ):
            raise ValueError(
                "Transformer Engine (TE) fused kernel is not available. "
                "fused_permute_with_probs typically requires TE >= 2.1.0, and "
                "fused_permute_and_pad_with_probs` typically requires TE >= 2.12.0. "
            )
        if (
            fused_permute_and_pad_with_probs is not None
            and tokens_per_expert is not None
            and align_size > 0
        ):
            return fused_permute_and_pad_with_probs(
                tokens, probs, routing_map, tokens_per_expert, align_size
            )
        else:
            output, permuted_probs, row_id_map = fused_permute_with_probs(
                tokens, probs, routing_map, num_out_tokens=num_out_tokens
            )
            return output, permuted_probs, row_id_map, None, tokens_per_expert

    num_tokens, hidden = tokens.shape
    num_experts = routing_map.shape[1]
    permuted_probs = None
    if drop_and_pad and not (num_out_tokens is None):
        capacity = num_out_tokens // num_experts
        assert not routing_map.requires_grad
        # mask [num_tokens, num_experts] -> [num_experts, num_tokens]
        routing_map = routing_map.to(dtype=torch.int8).T.contiguous()
        # use argsort to put indices of all non-zeros in the beginning of list
        # and keep the first `capacity` number of indices
        sorted_indices = routing_map.argsort(dim=-1, descending=True, stable=True)[
            :, :capacity
        ].contiguous()
        # flatten from [num_experts, capacity] to 1D
        sorted_indices = sorted_indices.view(-1)

        if probs is not None:
            # [num_tokens, num_experts] -> num_experts * num_tokens
            probs_T_1D = probs.T.contiguous().view(-1)
            # get 1D indices of the probs selected by routing_map
            indices_dim0 = torch.arange(num_experts, device=routing_map.device).unsqueeze(-1)
            indices_dim1 = sorted_indices.view(num_experts, capacity)
            indices_1D = (indices_dim0 * num_tokens + indices_dim1).view(-1)
            # get probs from indices
            permuted_probs = probs_T_1D.index_select(0, indices_1D)
    else:
        assert (
            num_out_tokens is not None
        ), "num_out_tokens is required for the argsort-based permute"

        # mask [num_tokens, num_experts] -> [num_experts, num_tokens]
        routing_map = routing_map.bool().T.contiguous()

        # Use argsort to get indices of non-zero entries in row-major order.
        # This is equivalent to masked_select but produces fixed-shape output,
        # making it compatible with CUDA graph capture.
        flat_sorted = routing_map.reshape(-1).argsort(descending=True, stable=True)
        flat_sorted = flat_sorted[:num_out_tokens]
        sorted_indices = flat_sorted % num_tokens

        if probs is not None:
            permuted_probs = probs.T.contiguous().reshape(-1)[flat_sorted]

    # use the mapping to permute the tokens
    permuted_input = tokens.index_select(0, sorted_indices)

    return permuted_input, permuted_probs, sorted_indices, None, tokens_per_expert


def unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    restore_shape: torch.Size,
    probs: Optional[torch.Tensor] = None,
    routing_map: Optional[torch.Tensor] = None,
    fused: bool = False,
    drop_and_pad: bool = False,
    pad_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Restore the original order of tokens after permutation. If probs are provided, it
    will also apply them to the tokens before restoring the order.

    When drop_and_pad=True, the tensors will have the following properties:
      - In routing_map, the number of non-zeros in each column equals to expert capacity
      - The size of sorted_indices equals to num_experts * capacity, each split of `capacity`
        contains the indices of tokens routed to an expert.
    This function exploits these features to use ops that support cuda graph.

    Args:
        permuted_tokens (torch.Tensor): The permuted token tensor.
        sorted_indices (torch.Tensor): The indices used to sort the tokens.
        restore_shape (torch.Size): The shape of the unpermuted tensor.
        probs (torch.Tensor, optional): The unpermuted probs tensor,
        routing_map (torch.Tensor, optional): Token to expert mapping, shape
            [num_tokens, num_experts].
        fused (bool, optional): Whether use the fused unpermute function.
        drop_and_pad (bool, optional): Whether or not the token dispatcher uses token-drop
                                       and pads the number of tokens to the expert capacity.
        pad_offsets (torch.Tensor, optional):
            Tensor of per-expert cumulative padding offsets used to remove padding added
            during permutation. This is the fourth output of `moe_permute_and_pad_with_probs`
            and is required when unpermuting padded outputs. Defaults to None.

    Returns:
        torch.Tensor: The tokens restored to their original order.
    """
    if fused:
        if not HAVE_TE or fused_unpermute is None:
            raise ValueError("fused_unpermute is not available. Please install TE >= 2.1.0.")
        extra_kwargs = {}
        if is_te_min_version("2.12.0"):
            extra_kwargs["pad_offsets"] = pad_offsets
        return fused_unpermute(
            permuted_tokens,
            sorted_indices,
            merging_probs=probs,
            restore_shape=restore_shape,
            **extra_kwargs,
        )

    _, hidden = restore_shape
    input_dtype = permuted_tokens.dtype

    if probs is not None:
        assert routing_map is not None, "Mask must be provided to permute the probs."
        if drop_and_pad:
            num_experts = routing_map.size(1)
            num_permuted_tokens = sorted_indices.size(0)
            capacity = num_permuted_tokens // num_experts
            num_unpermuted_tokens = probs.size(0)

            # [num_unpermuted_tokens, num_experts] -> num_experts * num_unpermuted_tokens
            probs_T_1D = probs.T.contiguous().view(-1)

            # get 1D indices of the probs selected by routing_map
            indices_dim0 = torch.arange(num_experts, device=routing_map.device).unsqueeze(-1)
            indices_dim1 = sorted_indices.view(num_experts, capacity)
            indices_1D = (indices_dim0 * num_unpermuted_tokens + indices_dim1).view(-1)

            # get probs from indices
            permuted_probs = probs_T_1D.index_select(0, indices_1D)
        else:
            permuted_probs = probs.T.contiguous().masked_select(routing_map.T.contiguous())
        # Here may promote permuted_tokens to higher precision (fp32/fp64) if probs is in
        # higher precision due to moe_router_dtype being enabled. This can lead to
        # additional GPU memory usage. Use --moe-permute-fusion flag to avoid this extra memory
        # allocation.
        permuted_tokens = permuted_tokens * permuted_probs.unsqueeze(-1)

    # Create an output tensor filled with zeros
    output_tokens = torch.zeros(
        restore_shape, dtype=permuted_tokens.dtype, device=permuted_tokens.device
    )
    if torch.are_deterministic_algorithms_enabled():
        # Use index_add which is deterministic when deterministic algorithms are enabled
        # and is CUDA graph compatible
        output_tokens = torch.zeros(
            restore_shape, dtype=permuted_tokens.dtype, device=permuted_tokens.device
        )
        # index_add is deterministic when torch.use_deterministic_algorithms(True) is set
        # and is CUDA graph compatible unlike scatter_add
        output_tokens.index_add_(0, sorted_indices, permuted_tokens)
    else:
        # Scatter add the permuted_input back to the original positions
        output_tokens.scatter_add_(
            0, sorted_indices.unsqueeze(1).expand(-1, hidden), permuted_tokens
        )
    return output_tokens.to(dtype=input_dtype)


def sort_chunks_by_idxs(
    input: torch.Tensor,
    split_sizes: torch.Tensor,
    sorted_idxs: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
    fused: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Split and sort the input tensor based on the split_sizes and sorted indices.

    Args:
        input (torch.Tensor): The input tensor.
        split_sizes (torch.Tensor): The split sizes.
        sorted_idxs (torch.Tensor): The sorted indices.
        probs (torch.Tensor, optional): The probs tensor. Defaults to None.
        fused (bool, optional): Whether to use the fused version of the sort_chunks_by_idxs
                                function. Defaults to False.

    Returns:
        Tuple[torch.Tensor, Optional[torch.Tensor]]: The sorted output tensor and permuted probs.
    """
    if fused and probs is None:
        if not HAVE_TE or fused_sort_chunks_by_index is None:
            raise ValueError(
                "fused_sort_chunks_by_index is not available. Please install TE >= 2.1.0."
            )
        return fused_sort_chunks_by_index(input, split_sizes, sorted_idxs), None

    if fused and probs is not None:
        if not HAVE_TE or fused_sort_chunks_by_index_with_probs is None:
            raise ValueError(
                "fused_sort_chunks_by_index_with_probs is not available. "
                "Please install TE >= 2.1.0."
            )
        return fused_sort_chunks_by_index_with_probs(input, probs, split_sizes, sorted_idxs)

    input = torch.split(input, split_sizes.tolist(), dim=0)
    output = torch.cat([input[i] for i in sorted_idxs.tolist()], dim=0)
    if probs is not None:
        probs = torch.split(probs, split_sizes.tolist(), dim=0)
        permuted_probs = torch.cat([probs[i] for i in sorted_idxs.tolist()], dim=0)
    else:
        permuted_probs = None
    return output, permuted_probs


def group_limited_topk(
    scores: torch.Tensor,
    topk: int,
    num_tokens: int,
    num_experts: int,
    num_groups: int,
    group_topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perform top-k routing on a subset of expert groups.

    When using group-limited routing:
    1. Experts are divided into 'moe_router_num_groups' equal-sized groups
    2. For each token, 'moe_router_group_topk' groups are selected based on routing scores
       (specifically, the sum of top-2 expert scores within each group)
    3. From these selected groups, 'moe_router_topk' individual experts are chosen

    Two common use cases:
    - Device-limited routing: Set 'moe_router_num_groups' equal to expert parallel size (EP)
      to limit each token to experts on a subset of devices
      (See DeepSeek-V2: https://arxiv.org/pdf/2405.04434)

    - Node-limited routing: Set 'moe_router_num_groups' equal to number of nodes in EP group
      to limit each token to experts on a subset of nodes
      (See DeepSeek-V3: https://arxiv.org/pdf/2412.19437)

    Args:
        scores (torch.Tensor): Softmax scores generated by the router.
        topk (int): The number of experts to select for each token.
        num_tokens (int): The number of tokens.
        num_experts (int): The number of experts.
        num_groups (int): Number of groups for routed experts.
        group_topk (int): Number of groups selected for each token.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Probs and indices tensor.
    """
    # Organize the experts into groups
    # Select groups based on sum of top-(topk/group_topk) routing scores within each group
    group_scores = (
        scores.view(num_tokens, num_groups, -1).topk(topk // group_topk, dim=-1)[0].sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=group_topk, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)

    # Mask the experts based on selection groups
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, num_groups, num_experts // num_groups)
        .reshape(num_tokens, -1)
    )

    masked_scores = scores.masked_fill(~score_mask.bool(), float('-inf'))
    probs, top_indices = torch.topk(masked_scores, k=topk, dim=-1)

    return probs, top_indices


def pad_routing_map(routing_map: torch.Tensor, pad_multiple: int) -> torch.Tensor:
    """Pad the routing map to ensure each expert has a multiple of pad_multiple tokens.

    This function ensures that each expert has a number of tokens that is a multiple of
    pad_multiple by converting some 0s to 1s in the routing map. The padding is done by
    selecting the first N zero elements in each row, where N is the number needed to reach
    the next multiple of pad_multiple.

    Args:
        routing_map (torch.Tensor): A boolean or integer tensor of shape [num_tokens,
            num_experts] indicating which tokens are routed to which experts.
        pad_multiple (int): The multiple to pad each expert's token count to.

    Returns:
        torch.Tensor: The padded routing map of shape [num_tokens, num_experts].
    """
    # Transpose to [num_experts, num_tokens] for easier row-wise operations
    routing_map = routing_map.transpose(0, 1)  # [num_experts, num_tokens]

    # Calculate how many tokens need to be padded for each expert
    num_ones = routing_map.sum(dim=1)
    num_to_pad = (-num_ones) % pad_multiple

    # Find the positions of zeros in each row and their ranks
    is_zero = routing_map == 0
    zero_ranks = torch.cumsum(is_zero.int(), dim=1)

    # Create mask for elements that need to be padded (converted from 0 to 1)
    mask = zero_ranks <= num_to_pad.unsqueeze(1)
    routing_map[mask] = 1

    routing_map = routing_map.transpose(0, 1)
    return routing_map


def topk_selection_with_score_function(
    logits: torch.Tensor,
    topk: int,
    score_function: str = "none",
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    expert_bias: Optional[torch.Tensor] = None,
    router_replay: Optional['RouterReplay'] = None,
    return_topk_plus_one_indices: bool = False,
    random_tie_breaking: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Select experts from split-router scores without using those scores as combine weights."""
    assert logits.dim() == 2, f"Expected 2D logits [num_tokens, num_experts], got {logits.dim()}."
    num_tokens, num_experts = logits.shape

    if score_function == "none":
        scores = logits.float()
    elif score_function == "softmax":
        scores = torch.softmax(logits.float(), dim=-1)
    elif score_function == "sigmoid":
        scores = torch.sigmoid(logits.float())
    elif score_function == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(logits.float()).sqrt()
    else:
        raise ValueError(f"Invalid split-router score_function: {score_function}")

    scores_for_selection = scores
    if expert_bias is not None:
        if score_function == "softmax":
            # A softmax selection bias is additive in logit space. Keep the bias out of
            # the returned scores so diagnostics still see the unbiased softmax values.
            scores_for_selection = logits.float() + expert_bias.float()
        else:
            scores_for_selection = scores_for_selection + expert_bias.float()

    can_return_topk_plus_one = (
        return_topk_plus_one_indices
        and topk < num_experts
        and group_topk is None
        and router_replay is None
    )
    topk_count = topk + 1 if can_return_topk_plus_one else topk

    def compute_topk(
        current_scores: torch.Tensor,
        current_topk: int,
        num_groups: Optional[int] = None,
        group_topk: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores_for_topk = current_scores
        if random_tie_breaking:
            scores_for_topk = (
                current_scores.float()
                + torch.rand_like(current_scores, dtype=torch.float32) * 1e-7
            )
        if group_topk:
            _, indices = group_limited_topk(
                scores=scores_for_topk,
                topk=current_topk,
                num_tokens=num_tokens,
                num_experts=num_experts,
                num_groups=num_groups,
                group_topk=group_topk,
            )
        else:
            _, indices = torch.topk(scores_for_topk, k=current_topk, dim=1, sorted=True)
        values = torch.gather(current_scores, dim=1, index=indices)
        return values, indices

    if router_replay is None:
        _, top_indices = compute_topk(
            scores_for_selection, topk_count, num_groups=num_groups, group_topk=group_topk
        )
    else:
        _, top_indices = router_replay.get_replay_topk(
            scores_for_selection,
            topk_count,
            num_groups,
            group_topk,
            compute_topk,
        )

    topk_plus_one_indices = None
    if can_return_topk_plus_one:
        topk_plus_one_indices = top_indices[:, topk : topk + 1]
        top_indices = top_indices[:, :topk]

    rows = torch.arange(num_tokens, device=logits.device).unsqueeze(1)
    if torch.are_deterministic_algorithms_enabled():
        routing_map = torch.zeros_like(logits, dtype=logits.dtype)
        routing_map.index_put_(
            (rows, top_indices),
            torch.ones_like(top_indices, dtype=routing_map.dtype),
            accumulate=False,
        )
        routing_map = routing_map.bool()
    else:
        routing_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()

    return scores, routing_map, top_indices, topk_plus_one_indices


def topk_routing_with_score_function(
    logits: torch.Tensor,
    topk: int,
    use_pre_softmax: bool = False,
    num_groups: Optional[int] = None,
    group_topk: Optional[int] = None,
    scaling_factor: Optional[float] = None,
    score_function: str = "softmax",
    expert_bias: Optional[torch.Tensor] = None,
    fused: bool = False,
    router_replay: Optional['RouterReplay'] = None,
    dense_output: bool = False,
    precomputed_indices: Optional[torch.Tensor] = None,
    return_top_indices: bool = False,
    return_topk_plus_one_indices: bool = False,
    random_tie_breaking: bool = False,
    expert_bias_post_softmax: bool = False,
    return_dense_scores: bool = False,
    fast_topk: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
]:
    """Compute the routing probabilities and map for top-k selection with score function.

    With `return_dense_scores` the score function's values over all experts are appended to the
    returned tuple: the sigmoid / sqrtsoftplus scores before normalization, the softmax with
    `use_pre_softmax`, None when the function is not evaluated over all experts (softmax over the
    selected logits). The caller can then derive the normalized scores without a second pass.

    With `fast_topk` the top-k comes from `qc_kernels.topk_indices` when that is available: the
    same experts as torch.topk, except that equal scores are ordered by expert index (torch.topk
    leaves their order unspecified).

    Args:
        logits (torch.Tensor): Logits tensor.
        topk (int): The number of experts to select for each token.
        use_pre_softmax (bool, optional): Whether to apply softmax or sigmoid before top-k
                                          selection. Defaults to False.
        num_groups (int, optional): Number of groups for routed experts. Defaults to None.
        group_topk (int, optional): Number of selected groups for each token. Defaults to None.
        scaling_factor (float, optional): Scaling factor of routing score in top-k selection.
                                         Defaults to None.
        score_function (str, optional): The score function to use. Can be "softmax", "sigmoid"
                                        or "sqrtsoftplus". Defaults to "softmax".
        expert_bias (torch.Tensor, optional): The bias added to logits for expert routing.
                                              Defaults to None.
        fused (bool, optional): Whether to use the fused version. Defaults to False.
        router_replay (Optional['RouterReplay']): For debugging and development, allows for
                                             deterministic routing by replaying a previously
                                             recorded routing sequence.

                                              Defaults to None.
        dense_output (bool, optional): If True, return dense tensors [num_tokens, topk] instead of
                                       sparse tensors [num_tokens, num_experts]. Defaults to False.
        precomputed_indices (torch.Tensor, optional): Top-k indices [num_tokens, topk]
                                       selected by the caller. When given, the score function's
                                       own top-k is bypassed and probs are computed at these
                                       indices (e.g. for quantile balancing). Defaults to None.
        return_top_indices (bool, optional): If True, return top-k expert indices alongside the
                                             sparse tensors. Defaults to False.
        return_topk_plus_one_indices (bool, optional): If True, return the best unselected expert
                                                       index when it can be computed from the same
                                                       top-k operation. Defaults to False.
        random_tie_breaking (bool, optional): If True, add tiny random routing-only noise before
                                              top-k to break exact ties. Defaults to False.
        expert_bias_post_softmax (bool, optional): With the softmax score function, add
                                              expert_bias to the softmax probabilities over all
                                              experts instead of to the logits. Defaults to False.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            When dense_output=False (default):
                - routing_probs (torch.Tensor): Shape [num_tokens, num_experts]. Sparse tensor
                  containing the normalized routing probability for each token-expert pair. Non-zero
                  entries correspond to the top-k selected experts per token.
                - routing_map (torch.Tensor): Shape [num_tokens, num_experts]. Boolean mask where
                  True indicates the token is routed to that expert (i.e. the expert was in the
                  token's top-k selection).
            When dense_output=True:
                - probs (torch.Tensor): Shape [num_tokens, topk]. The normalized routing
                  probabilities for each token's top-k selected experts.
                - top_indices (torch.Tensor): Shape [num_tokens, topk]. The expert indices
                  selected for each token.
            When return_top_indices=True:
                - routing_probs
                - routing_map
                - top_indices
                - topk_plus_one_indices, when return_topk_plus_one_indices=True
    """
    assert logits.dim() == 2, f"Expected 2D logits [num_tokens, num_experts], got {logits.dim()}."
    num_tokens, num_experts = logits.shape
    assert not (
        fused and precomputed_indices is not None
    ), "precomputed_indices is not supported with the fused top-k score function."
    if fused:
        if not HAVE_TE or fused_topk_with_score_function is None:
            raise ValueError(
                "fused_topk_with_score_function is not available. Please install TE >= 2.6.0."
            )
        if return_top_indices or return_topk_plus_one_indices:
            raise ValueError("Returning top-k details is not supported with fused top-k routing.")
        if score_function == "sqrtsoftplus" and not is_te_min_version("2.13.0"):
            raise ValueError(
                "Fused sqrtsoftplus score function requires TE >= 2.13.0. "
                "Please upgrade Transformer Engine or disable moe_router_fusion."
            )
        return fused_topk_with_score_function(
            logits=logits,
            topk=topk,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=scaling_factor,
            score_function=score_function,
            expert_bias=expert_bias,
        )

    def _compute_topk(
        scores: torch.Tensor,
        topk: int,
        num_groups: Optional[int] = None,
        group_topk: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the top-k indices for the given scores.

        Args:
            scores (torch.Tensor): The scores tensor.
            topk (int): The number of top-k indices to compute.
            num_groups (int, optional): The number of groups to compute the top-k indices for.
                                        Defaults to None.
            group_topk (int, optional): The number of top-k indices to compute for each group.
                                        Defaults to None.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The top-k indices and the top-k scores.
        """
        scores_for_topk = scores
        if random_tie_breaking:
            scores_for_topk = (
                scores.float() + torch.rand_like(scores, dtype=torch.float32) * 1e-7
            )
        if group_topk:
            _, top_indices = group_limited_topk(
                scores=scores_for_topk,
                topk=topk,
                num_tokens=num_tokens,
                num_experts=num_experts,
                num_groups=num_groups,
                group_topk=group_topk,
            )
        else:
            # Sorting top-k turned off during inference
            sorted_topk = torch.is_grad_enabled() or can_return_topk_plus_one
            top_indices = None
            if fast_topk:
                top_indices = qc_kernels.topk_indices(scores_for_topk.detach(), topk)
            if top_indices is None:
                _, top_indices = torch.topk(scores_for_topk, k=topk, dim=1, sorted=sorted_topk)
        top_values = torch.gather(scores, dim=1, index=top_indices)
        return top_values, top_indices

    def compute_topk(scores, topk, num_groups=None, group_topk=None):
        # Default behavior if no replay is active

        if router_replay is None:
            return _compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
        else:
            return router_replay.get_replay_topk(
                scores, topk, num_groups, group_topk, _compute_topk
            )

    can_return_topk_plus_one = (
        return_topk_plus_one_indices
        and topk < num_experts
        and group_topk is None
        and router_replay is None
        and precomputed_indices is None
    )
    topk_count = topk + 1 if can_return_topk_plus_one else topk
    topk_plus_one_indices = None
    dense_scores = None

    def _trim_topk_plus_one(
        top_values: torch.Tensor, top_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        nonlocal topk_plus_one_indices
        if can_return_topk_plus_one:
            topk_plus_one_indices = top_indices[:, topk : topk + 1]
            top_values = top_values[:, :topk]
            top_indices = top_indices[:, :topk]
        return top_values, top_indices

    # Precision notes:
    # - Logits are converted to fp32 for score functions.
    # - All the intermediate calculations are in fp32.
    # - The final probs are casted to the same dtype as the logits.
    if score_function == "softmax":
        if expert_bias is not None:
            # Add the selection-only bias in logit space, or to the softmax probabilities
            # (Loss-Free Balancing's softmax gate). Compute combine weights from the unbiased
            # logits so the bias affects assignment but not weighting.
            if precomputed_indices is not None:
                top_indices = precomputed_indices
            else:
                if expert_bias_post_softmax:
                    biased_scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
                else:
                    biased_scores = logits.float()
                scores_for_routing = biased_scores + expert_bias.float()
                top_values, top_indices = compute_topk(
                    scores_for_routing, topk_count, num_groups, group_topk
                )
                _, top_indices = _trim_topk_plus_one(top_values, top_indices)
            if use_pre_softmax:
                scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
                probs = torch.gather(scores, dim=1, index=top_indices)
            else:
                selected_logits = torch.gather(logits.float(), dim=1, index=top_indices)
                probs = torch.softmax(selected_logits, dim=-1, dtype=torch.float32)
        elif use_pre_softmax:
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
            dense_scores = scores
            if precomputed_indices is not None:
                top_indices = precomputed_indices
                probs = torch.gather(scores, dim=1, index=top_indices)
            else:
                probs, top_indices = compute_topk(scores, topk_count, num_groups, group_topk)
                probs, top_indices = _trim_topk_plus_one(probs, top_indices)
        else:
            if precomputed_indices is not None:
                top_indices = precomputed_indices
                scores = torch.gather(logits, dim=1, index=top_indices)
            else:
                scores, top_indices = compute_topk(logits, topk_count, num_groups, group_topk)
                scores, top_indices = _trim_topk_plus_one(scores, top_indices)
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    elif score_function in ("sigmoid", "sqrtsoftplus"):
        if score_function == "sigmoid":
            scores = torch.sigmoid(logits.float())
        else:
            scores = torch.nn.functional.softplus(logits.float()).sqrt()
        dense_scores = scores
        if precomputed_indices is not None:
            top_indices = precomputed_indices
            scores = torch.gather(scores, dim=1, index=top_indices)
        elif expert_bias is not None:
            scores_for_routing = scores + expert_bias.float()
            top_values, top_indices = compute_topk(
                scores_for_routing, topk_count, num_groups, group_topk
            )
            _, top_indices = _trim_topk_plus_one(top_values, top_indices)
            scores = torch.gather(scores, dim=1, index=top_indices)
        else:
            scores, top_indices = compute_topk(scores, topk_count, num_groups, group_topk)
            scores, top_indices = _trim_topk_plus_one(scores, top_indices)
        probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
    else:
        raise ValueError(f"Invalid score_function: {score_function}")

    if scaling_factor:
        probs = probs * scaling_factor

    probs = probs.type_as(logits)

    if dense_output:
        assert not return_dense_scores, "return_dense_scores is not supported with dense_output."
        if return_topk_plus_one_indices:
            return probs, top_indices, topk_plus_one_indices
        return probs, top_indices

    if torch.are_deterministic_algorithms_enabled():
        # build [num_tokens, num_experts] from [num_tokens, topk]
        routing_probs = torch.zeros_like(logits)
        rows = torch.arange(num_tokens, device=logits.device).unsqueeze(1)
        routing_probs.index_put_((rows, top_indices), probs, accumulate=False)

        # The bool map is built directly (the same map as a float one cast to bool). Scattering a
        # constant at a row's distinct top-k indices has one possible result, so the plain
        # scatter is used instead of the sort-based deterministic index_put_.
        routing_map = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device).scatter_(
            1, top_indices, True
        )
    else:
        # TODO Try using element-wise operations instead of scatter?
        routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
        routing_map = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device).scatter_(
            1, top_indices, True
        )

    if return_top_indices:
        if return_topk_plus_one_indices:
            result = (routing_probs, routing_map, top_indices, topk_plus_one_indices)
        else:
            result = (routing_probs, routing_map, top_indices)
    else:
        result = (routing_probs, routing_map)
    if return_dense_scores:
        result = (*result, dense_scores)
    return result


def normalized_scores_for_aux_loss(
    logits: torch.Tensor, score_function: str, dense_scores: Optional[torch.Tensor]
) -> torch.Tensor:
    """The normalized scores of `compute_routing_scores_for_aux_loss`, from the dense score
    function values `topk_routing_with_score_function` returned (`return_dense_scores`) when it
    has them. The values are the same as a second pass over the logits gives."""
    if score_function == "softmax":
        if dense_scores is not None:
            return dense_scores
        return torch.softmax(logits, dim=-1, dtype=torch.float32)
    if score_function in ("sigmoid", "sqrtsoftplus"):
        if dense_scores is None:
            if score_function == "sigmoid":
                dense_scores = torch.sigmoid(logits.float())
            else:
                dense_scores = torch.nn.functional.softplus(logits.float()).sqrt()
        return dense_scores / (dense_scores.sum(dim=-1, keepdim=True) + 1e-20)
    raise ValueError(f"Invalid score_function: {score_function}")


def compute_routing_scores_for_aux_loss(
    logits: torch.Tensor,
    topk: int,
    score_function: str,
    fused: bool = False,
    padding_mask: Optional[torch.Tensor] = None,
    return_top_indices: bool = False,
    return_topk_plus_one_indices: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
]:
    """Compute routing scores based on the score function.

    Args:
        logits (torch.Tensor): The logits tensor after gating, shape: [num_tokens, num_experts].
        topk (int): The number of top-k indices to compute.
        score_function (str): The score function to use. Can be "softmax", "sigmoid"
                              or "sqrtsoftplus".
        fused (bool, optional): Whether to use the fused version. Defaults to False.
        padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                               Shape in [num_tokens]. True for valid tokens,
                                               False for padding tokens. Defaults to None.
        return_top_indices (bool, optional): If True, return top-k expert indices alongside the
                                             routing map and scores. Defaults to False.
        return_topk_plus_one_indices (bool, optional): If True, return the best unselected expert
                                                       index. Defaults to False.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The routing map and the normalized routing scores.
        If return_top_indices=True, returns routing map, scores, and top-k expert indices.
        If return_topk_plus_one_indices=True, also returns top-k-plus-one expert indices.
    """
    top_indices = None
    topk_plus_one_indices = None
    if fused:
        if not HAVE_TE or fused_compute_score_for_moe_aux_loss is None:
            raise ValueError(
                "fused_compute_score_for_moe_aux_loss is not available. Please install TE >= 2.6.0."
            )
        if return_top_indices or return_topk_plus_one_indices:
            raise ValueError("Returning top-k details is not supported with fused aux score computation.")
        if score_function == "sqrtsoftplus" and not is_te_min_version("2.13.0"):
            raise ValueError(
                "Fused sqrtsoftplus score function requires TE >= 2.13.0. "
                "Please upgrade Transformer Engine or disable moe_router_fusion."
            )
        routing_map, scores = fused_compute_score_for_moe_aux_loss(
            logits=logits, topk=topk, score_function=score_function
        )
    else:
        if score_function == "softmax":
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
        elif score_function == "sigmoid":
            scores = torch.sigmoid(logits.float())
            scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        elif score_function == "sqrtsoftplus":
            scores = torch.nn.functional.softplus(logits.float()).sqrt()
            scores = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            raise ValueError(f"Invalid score_function: {score_function}")

        topk_count = topk + 1 if return_topk_plus_one_indices and topk < logits.size(1) else topk
        _, top_indices = torch.topk(scores, k=topk_count, dim=1)
        if return_topk_plus_one_indices and topk_count > topk:
            topk_plus_one_indices = top_indices[:, topk : topk + 1]
            top_indices = top_indices[:, :topk]
        routing_map = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device).scatter_(
            1, top_indices, True
        )

    # Apply padding mask to scores if provided
    if padding_mask is not None:
        # Invert padding_mask and make True indicates valid tokens
        valid_mask = (~padding_mask).unsqueeze(-1)
        routing_map = routing_map * valid_mask
        scores = scores * valid_mask
    if return_top_indices:
        if return_topk_plus_one_indices:
            return routing_map, scores, top_indices, topk_plus_one_indices
        return routing_map, scores, top_indices
    return routing_map, scores


def apply_router_token_dropping(
    routing_probs: torch.Tensor,
    routing_map: torch.Tensor,
    router_topk: int,
    capacity_factor: float,
    drop_policy: str = "probs",
    pad_to_capacity: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply token dropping to top-k expert selection.

    This function enforces expert capacity limits by dropping tokens that exceed
    the capacity and optionally padding to capacity.

    Args:
        routing_probs (torch.Tensor): Tensor of shape [num_tokens, num_experts]
            containing the routing probabilities for selected experts.
        routing_map (torch.Tensor): Boolean tensor of shape [num_tokens, num_experts]
            indicating which experts were selected for each token.
        router_topk (int): Number of experts selected per token.
        capacity_factor (float): The capacity factor of each expert.
        drop_policy (str, optional): Policy to drop tokens - "probs" or "position".
                                     Defaults to "probs".
        pad_to_capacity (bool, optional): Whether to pad to capacity. Defaults to False.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - final_probs: Routing probabilities after applying capacity constraints
            - final_map: Boolean mask after applying capacity constraints
    """
    assert routing_probs.ndim == 2 and routing_map.ndim == 2
    num_tokens, num_experts = routing_probs.shape
    # Calculate expert capacity
    expert_capacity = get_capacity(
        num_tokens=num_tokens * router_topk,
        num_experts=num_experts,
        capacity_factor=capacity_factor,
    )

    # Create capacity mask based on drop policy
    if expert_capacity > num_tokens:
        # No need to drop tokens if capacity exceeds the number of tokens
        capacity_mask = torch.ones_like(routing_probs).bool()
    else:
        if drop_policy == "probs":
            _, capacity_indices = torch.topk(routing_probs, k=expert_capacity, dim=0, sorted=False)
            capacity_mask = torch.zeros_like(routing_probs).scatter(0, capacity_indices, 1).bool()
        elif drop_policy == "position":
            _, capacity_indices = torch.topk(
                routing_map.int(), k=expert_capacity, dim=0, sorted=False
            )
            capacity_mask = torch.zeros_like(routing_probs).scatter(0, capacity_indices, 1).bool()
        else:
            raise ValueError(f"Invalid drop_policy: {drop_policy}")

    # Apply capacity constraints
    if pad_to_capacity:
        final_map = capacity_mask
        final_probs = routing_probs * final_map
    else:
        # Get exceed mask and maskout exceeded probs and indices
        final_map = torch.logical_and(routing_map, capacity_mask)
        final_probs = routing_probs * final_map

    return final_probs, final_map


def save_to_aux_losses_tracker(
    name: str,
    loss: torch.Tensor,
    layer_number: int,
    num_layers: int,
    reduce_group: Optional[torch.distributed.ProcessGroup] = None,
    avg_group: Optional[torch.distributed.ProcessGroup] = None,
    reduce_group_has_dp: bool = False,
) -> None:
    """Save the auxiliary loss for logging.
    Args:
        name (str): The name of the loss.
        loss (torch.Tensor): The loss tensor.
        layer_number (int): Layer index of the loss.
        num_layers (int): The number of total layers.
        reduce_group (torch.distributed.ProcessGroup, optional): The group for reducing the loss.
                                                                 Defaults to None.
        avg_group (torch.distributed.ProcessGroup, optional): The group for averaging the loss.
                                                              Defaults to None.
        reduce_group_has_dp (bool, optional): Whether the reduce group has data parallel ranks.
            Set this to True if the reduce group has data parallel ranks. This flag is used to
            ensure the correct reduction in aux loss tracking. Defaults to False.
    """
    # Skip aux loss logging if layer_number is None.
    if layer_number is None:
        return

    tracker = get_moe_layer_wise_logging_tracker()
    if name not in tracker:
        tracker[name] = {}
        tracker[name]["values"] = torch.zeros(num_layers, device=loss.device)
    tracker[name]["values"][layer_number - 1] += loss.detach()  # Aggregate the loss for the layer.
    tracker[name]["reduce_group"] = reduce_group
    tracker[name]["avg_group"] = avg_group
    tracker[name]["reduce_group_has_dp"] = reduce_group_has_dp


def clear_aux_losses_tracker() -> None:
    """Clear the auxiliary losses."""
    tracker = get_moe_layer_wise_logging_tracker()
    for name in tracker:
        tracker[name]["values"].zero_()


def save_to_metagrad_losses_tracker(name: str, loss: torch.Tensor) -> None:
    """Save a scalar loss whose parameter gradient is needed for meta-gradients."""
    if not loss.requires_grad:
        return
    _MOE_METAGRAD_LOSSES.setdefault(name, []).append(loss)


def consume_metagrad_losses_tracker() -> dict[str, list[torch.Tensor]]:
    """Return and clear current microbatch meta-gradient losses."""
    losses = _MOE_METAGRAD_LOSSES.copy()
    _MOE_METAGRAD_LOSSES.clear()
    return losses


def moe_metagrad_enabled(config: object) -> bool:
    """Return whether load-balance metagrad bookkeeping should run."""
    return (
        getattr(config, "metagrad_params", "none") != "none"
        and getattr(config, "metagrad_lr", 0.0) != 0.0
        )


def get_moe_metagrad_trainable_params(model) -> list[torch.Tensor]:
    """Return the cached trainable parameter list used for metagrad autograd calls."""
    params_by_model = _MOE_METAGRAD_STATE["trainable_params_by_model"]
    model_id = id(model)
    params = params_by_model.get(model_id)
    if params is None:
        params = [param for param in model.parameters() if param.requires_grad]
        params_by_model[model_id] = params
    return params


def add_to_moe_metagrad_raw_sensitivity(
    name: str, param: torch.Tensor, grad: torch.Tensor
) -> None:
    """Accumulate a detached raw sensitivity tensor for one model parameter."""
    raw_by_param = _MOE_METAGRAD_STATE["raw"].setdefault(name, {})
    param_id = id(param)
    grad = grad.detach()
    if param_id in raw_by_param:
        raw_by_param[param_id][1].add_(grad)
    else:
        raw_by_param[param_id] = (param, grad.clone())


def get_moe_metagrad_raw_sensitivities(name: str) -> dict:
    """Return sparse raw sensitivities for a metagrad loss name."""
    return _MOE_METAGRAD_STATE["raw"].setdefault(name, {})


def get_moe_metagrad_prev_sensitivities(name: str) -> dict:
    """Return sparse previous-step sensitivities for a metagrad parameter name."""
    return _MOE_METAGRAD_STATE["prev"].setdefault(name, {})


def set_moe_metagrad_prev_sensitivities(name: str, values: dict) -> None:
    """Replace previous-step sensitivities for a metagrad parameter name."""
    _MOE_METAGRAD_STATE["prev"][name] = values


def get_moe_metagrad_raw_state() -> dict:
    """Return sparse raw metagrad sensitivities."""
    return _MOE_METAGRAD_STATE["raw"]


def get_moe_metagrad_scalar_state() -> dict:
    """Return scalar metagrad parameters and optimizer state."""
    return _MOE_METAGRAD_STATE


def clear_moe_metagrad_raw_sensitivities() -> None:
    """Clear raw metagrad sensitivities from the current training step."""
    for values in _MOE_METAGRAD_STATE["raw"].values():
        values.clear()


def clear_moe_metagrad_prev_sensitivities() -> None:
    """Clear previous-step metagrad sensitivities."""
    for values in _MOE_METAGRAD_STATE["prev"].values():
        values.clear()


def get_moe_metagrad_checkpoint_state(models) -> dict:
    """Build rank-local, parameter-name-based metagrad checkpoint state."""
    if not isinstance(models, list):
        models = [models]
    names_by_param_id = {}
    for model_index, model in enumerate(models):
        prefix = f"model{model_index}."
        for param_name, param in model.named_parameters():
            names_by_param_id[id(param)] = prefix + param_name

    dense_prev = {}
    expert_prev = {}
    for metagrad_name, values in _MOE_METAGRAD_STATE["prev"].items():
        for param_id, (param, sensitivity) in values.items():
            param_name = names_by_param_id.get(param_id)
            if param_name is not None:
                target = (
                    expert_prev
                    if not getattr(param, "allreduce", True)
                    else dense_prev
                )
                target.setdefault(metagrad_name, {})[param_name] = sensitivity.detach().cpu()

    scalar_params = {
        name: param.detach().cpu()
        for name, param in _MOE_METAGRAD_STATE["scalar_params"].items()
    }
    scalar_optimizer = _MOE_METAGRAD_STATE["scalar_optimizer"]
    scalar_optimizer_state = None
    if scalar_optimizer is not None:
        # Optimizer state_dict() shares its nested state dictionaries with the
        # live optimizer. Copy it before moving checkpoint tensors to CPU.
        scalar_optimizer_state = copy.deepcopy(scalar_optimizer.state_dict())
        for optimizer_param_state in scalar_optimizer_state["state"].values():
            for key, value in optimizer_param_state.items():
                if torch.is_tensor(value):
                    optimizer_param_state[key] = value.detach().cpu()

    return {
        "dense_prev": dense_prev,
        "expert_prev": expert_prev,
        "scalar_params": scalar_params,
        "scalar_optimizer": scalar_optimizer_state,
    }


def load_moe_metagrad_checkpoint_state(
    state: Optional[dict], models, args: Optional[object] = None
) -> None:
    """Restore rank-local metagrad state and defer scalar Adam restoration."""
    clear_moe_metagrad_raw_sensitivities()
    clear_moe_metagrad_prev_sensitivities()
    _MOE_METAGRAD_STATE["scalar_params"] = {}
    _MOE_METAGRAD_STATE["scalar_optimizer"] = None
    _MOE_METAGRAD_STATE["pending_scalar_optimizer_state"] = None
    _MOE_METAGRAD_STATE.pop("restored_scalar_params", None)
    if not state:
        return

    if not isinstance(models, list):
        models = [models]
    params_by_name = {}
    for model_index, model in enumerate(models):
        prefix = f"model{model_index}."
        for param_name, param in model.named_parameters():
            params_by_name[prefix + param_name] = param

    restored_prev = {}
    previous_state_parts = (
        state.get("dense_prev", {}),
        state.get("expert_prev", {}),
        state.get("prev", {}),
    )
    for previous_state in previous_state_parts:
        for metagrad_name, named_values in previous_state.items():
            restored_prev.setdefault(metagrad_name, {}).update(named_values)

    for metagrad_name, named_values in restored_prev.items():
        restored = {}
        for param_name, sensitivity in named_values.items():
            param = params_by_name.get(param_name)
            if param is None:
                continue
            restored[id(param)] = (
                param,
                sensitivity.to(device=param.device, dtype=torch.float32),
            )
        set_moe_metagrad_prev_sensitivities(metagrad_name, restored)

    restored_scalar_params = state.get("scalar_params", {})
    _MOE_METAGRAD_STATE["restored_scalar_params"] = restored_scalar_params
    _MOE_METAGRAD_STATE["pending_scalar_optimizer_state"] = state.get("scalar_optimizer")
    scalar_values = {}
    for name, value in restored_scalar_params.items():
        value = value.detach().cpu().tolist()
        scalar_values[name] = (
            [float(item) for item in value] if isinstance(value, list) else float(value)
        )
    if args is not None:
        if "width" in scalar_values:
            args.moe_load_balance_ste_width = scalar_values["width"]
        if "coeff" in scalar_values:
            args.moe_aux_loss_coeff = scalar_values["coeff"]
    for model in models:
        for module in model.modules():
            config = getattr(module, "config", None)
            if config is None:
                continue
            if "width" in scalar_values:
                config.moe_load_balance_ste_width = scalar_values["width"]
            if "coeff" in scalar_values:
                config.moe_aux_loss_coeff = scalar_values["coeff"]


def get_moe_router_metrics_tracker() -> dict:
    """Return the MoE router metrics tracker."""
    return _MOE_ROUTER_METRICS_TRACKER


# The tracker's entries for the metrics of `_MOE_ROUTER_METRIC_SPECS` are views of four buffers,
# one per (reduce op, shape): [metrics, layers] for scalars and [metrics, layers, experts] for
# per-expert metrics. The buffers are reduced across ranks, cleared and (for the scalar sums)
# updated with one operation each instead of one per metric. Built by
# `_initialize_router_metrics_tracker`; until then, and for any other name, entries are separate
# tensors as before.
_MOE_ROUTER_METRIC_BLOCKS: dict = {}


def _router_metric_block_key(name: str) -> tuple[str, str]:
    return ("max" if name in _MOE_ROUTER_MAX_METRICS else "sum", _MOE_ROUTER_METRIC_SPECS[name])


def _router_metric_blocks_in_use() -> list[dict]:
    """The blocks whose views are still the tracker's entries (the tracker dict may have been
    emptied or refilled from outside)."""
    tracker = get_moe_router_metrics_tracker()
    return [
        block
        for block in _MOE_ROUTER_METRIC_BLOCKS.values()
        if all(tracker.get(name) is view for name, view in block["views"].items())
    ]


def save_scalar_sums_to_router_metrics_tracker(
    values: dict[str, torch.Tensor], layer_number: int, num_layers: int
) -> None:
    """`save_to_router_metrics_tracker` for many scalar metrics that are accumulated by sum.

    One add into the scalar-sum block when it exists; the same result as one call per metric.
    """
    if layer_number is None:
        return
    block = _MOE_ROUTER_METRIC_BLOCKS.get(("sum", "scalar"))
    tracker = get_moe_router_metrics_tracker()
    if (
        block is None
        or block["buffer"].size(1) != num_layers
        or any(name not in block["views"] for name in values)
        or any(tracker.get(name) is not view for name, view in block["views"].items())
    ):
        for name, value in values.items():
            save_to_router_metrics_tracker(name, value, layer_number, num_layers)
        return
    buffer = block["buffer"]
    zero = scalar_constant(0.0, buffer.device, torch.float32)
    stacked = torch.stack(
        [
            values[name].detach().float() if name in values else zero
            for name in block["names"]
        ]
    )
    buffer[:, layer_number - 1] += stacked


def save_to_router_metrics_tracker(
    name: str,
    value: torch.Tensor,
    layer_number: int,
    num_layers: int,
) -> None:
    """Accumulate per-layer router metrics for logging.

    Args:
        name (str): Metric name.
        value (torch.Tensor): Scalar or per-expert value to accumulate.
        layer_number (int): 1-indexed layer number.
        num_layers (int): Total number of layers represented in the tracker.
    """
    if layer_number is None:
        return

    tracker = get_moe_router_metrics_tracker()
    value = value.detach().float()
    if name not in tracker:
        tracker[name] = torch.zeros(
            (num_layers, *value.shape), device=value.device, dtype=torch.float32
        )
    if name in _MOE_ROUTER_MAX_METRICS:
        tracker[name][layer_number - 1] = torch.maximum(
            tracker[name][layer_number - 1], value
        )
    else:
        tracker[name][layer_number - 1] += value


class LMSTESignalTracker(torch.autograd.Function):
    """Identity on router scores that records the LM STE verdict in backward.

    `kind` is "extra" for the extra experts and "selected" for the top-k experts; the columns are
    sorted by router score. Per rank, an expert counts as preferred when the LM STE gradient on its
    own score is negative, i.e. gradient descent raises it. For the extra experts, a token also
    counts as preferring its extras when the summed gradient on their scores is negative.
    """

    @staticmethod
    def forward(
        ctx,
        scores: torch.Tensor,
        valid: torch.Tensor,
        kind: str,
        layer_number: int,
        num_layers: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(valid)
        ctx.kind = kind
        ctx.layer_number = layer_number
        ctx.num_layers = num_layers
        return scores

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        (valid,) = ctx.saved_tensors
        grad = grad_output.float()
        stats = [
            (f"lm_ste_{ctx.kind}_rank_better_count", (valid & (grad < 0)).float().sum(dim=0)),
            (f"lm_ste_{ctx.kind}_rank_count", valid.float().sum(dim=0)),
        ]
        if ctx.kind == "extra":
            valid_tokens = valid.any(dim=-1)
            extras_better = valid_tokens & (grad.sum(dim=-1) < 0)
            stats += [
                ("lm_ste_extras_better_count", extras_better.float().sum()),
                ("lm_ste_extras_token_count", valid_tokens.float().sum()),
            ]
        for name, value in stats:
            save_to_router_metrics_tracker(name, value, ctx.layer_number, ctx.num_layers)
        return grad_output, None, None, None, None


def clear_moe_router_metrics_tracker() -> None:
    """Clear the MoE router metrics tracker."""
    tracker = get_moe_router_metrics_tracker()
    blocks = _router_metric_blocks_in_use()
    in_blocks = set()
    for block in blocks:
        block["buffer"].zero_()
        in_blocks.update(block["views"])
    for name, values in tracker.items():
        if name not in in_blocks:
            values.zero_()


def _initialize_router_metrics_tracker(
    num_layers: int,
    num_experts: int,
    device: torch.device,
    include_weighter_diagnostics: bool = False,
) -> None:
    tracker = get_moe_router_metrics_tracker()
    # Block storage for the regular metrics; entries that already exist as separate tensors (saved
    # before the first call) are moved into their block with their values.
    for name in _MOE_ROUTER_METRIC_SPECS:
        key = _router_metric_block_key(name)
        block = _MOE_ROUTER_METRIC_BLOCKS.get(key)
        shape = (num_layers, num_experts) if key[1] == "expert" else (num_layers,)
        if block is None or block["buffer"].shape[1:] != shape or block["buffer"].device != device:
            names = [n for n in _MOE_ROUTER_METRIC_SPECS if _router_metric_block_key(n) == key]
            buffer = torch.zeros((len(names), *shape), device=device, dtype=torch.float32)
            block = {
                "names": names,
                "buffer": buffer,
                "views": {n: buffer[i] for i, n in enumerate(names)},
            }
            _MOE_ROUTER_METRIC_BLOCKS[key] = block
        view = block["views"][name]
        current = tracker.get(name)
        if current is view:
            continue
        if current is not None:
            if current.shape != view.shape or current.device != view.device:
                continue  # an entry of another shape stays a separate tensor
            view.copy_(current)
        else:
            view.zero_()
        tracker[name] = view
    if include_weighter_diagnostics:
        for name, shape_type in _MOE_WEIGHTER_DIAGNOSTIC_METRIC_SPECS.items():
            if name in tracker:
                continue
            shape = (num_layers, num_experts) if shape_type == "expert" else (num_layers,)
            tracker[name] = torch.zeros(shape, device=device, dtype=torch.float32)


def reduce_moe_router_metrics_tracker_across_ranks(
    pg_collection: Optional[ProcessGroupCollection] = None,
    include_weighter_diagnostics: bool = False,
) -> None:
    """Reduce accumulated MoE router metrics across model and data-parallel ranks."""
    tracker = get_moe_router_metrics_tracker()
    if not tracker:
        return

    if pg_collection is None:
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        tp_dp_cp_group = parallel_state.get_tensor_and_data_parallel_group(
            with_context_parallel=True
        )
    else:
        pp_group = pg_collection.pp
        tp_dp_cp_group = pg_collection.tp_dp_cp

    # Metrics stored in blocks are reduced one block (one reduce op) at a time.
    in_blocks = set()
    for block in _router_metric_blocks_in_use():
        reduce_op = (
            torch.distributed.ReduceOp.MAX
            if block["names"][0] in _MOE_ROUTER_MAX_METRICS
            else torch.distributed.ReduceOp.SUM
        )
        torch.distributed.all_reduce(block["buffer"], group=pp_group, op=reduce_op)
        torch.distributed.all_reduce(block["buffer"], group=tp_dp_cp_group, op=reduce_op)
        in_blocks.update(block["views"])

    metric_names = [
        name
        for name in tracker
        if name not in _MOE_WEIGHTER_DIAGNOSTIC_METRIC_NAMES and name not in in_blocks
    ]
    if include_weighter_diagnostics:
        metric_names.extend(_MOE_WEIGHTER_DIAGNOSTIC_METRIC_SPECS)

    for name in metric_names:
        values = tracker[name]
        reduce_op = (
            torch.distributed.ReduceOp.MAX
            if name in _MOE_ROUTER_MAX_METRICS
            else torch.distributed.ReduceOp.SUM
        )
        torch.distributed.all_reduce(values, group=pp_group, op=reduce_op)
        torch.distributed.all_reduce(values, group=tp_dp_cp_group, op=reduce_op)


def _as_load_balance_type_list(moe_router_load_balancing_type: Union[str, List[str]]) -> List[str]:
    if isinstance(moe_router_load_balancing_type, list):
        return moe_router_load_balancing_type
    return [moe_router_load_balancing_type]


def _mean_active(values: torch.Tensor, active_layers: torch.Tensor) -> torch.Tensor:
    if active_layers.any():
        return values[active_layers].mean()
    return values.new_tensor(0.0)


def _compute_moe_router_max_vio_global(
    metrics: dict[str, torch.Tensor], num_experts: int
) -> Optional[float]:
    if not metrics:
        return None

    tokens_per_expert = metrics["tokens_per_expert"].float()
    assignment_count = tokens_per_expert.sum(dim=-1)
    active_layers = assignment_count > 0
    if not active_layers.any():
        return None

    target = tokens_per_expert.new_tensor(1.0 / num_experts)
    load_frac = tokens_per_expert / assignment_count.clamp(min=1.0).unsqueeze(-1)
    max_vio_per_layer = (load_frac.max(dim=-1).values - target) / target
    return float(max_vio_per_layer[active_layers].mean().item())


def _validation_metric_prefixes(prefix: str, metric_root: str) -> List[str]:
    if prefix == "val":
        return [metric_root]
    if not prefix.startswith("val/"):
        return []

    validation_name = prefix.split("/", 1)[1]
    if metric_root in ("vio", "ste") and validation_name != "regular":
        return []

    if validation_name == "regular":
        return [metric_root]
    return [f"{metric_root}/{validation_name}"]


def _add_pre_activation_metric_logs(
    log: dict[str, float],
    metrics: dict[str, torch.Tensor],
) -> None:
    """Add validation pre-activation router/bias summaries to the log dict."""
    for metric_name, log_name in _PRE_ACTIVATION_METRIC_LOG_NAMES.items():
        top_count_key = f"{metric_name}_top_count"
        value_count_key = f"{metric_name}_value_count"
        if top_count_key not in metrics or value_count_key not in metrics:
            continue
        top_count = metrics[top_count_key].float().sum()
        value_count = metrics[value_count_key].float().sum()
        if top_count.item() <= 0 or value_count.item() <= 0:
            continue

        top1_sum = metrics[f"{metric_name}_top1_pre_activation_sum"].float().sum()
        top2_sum = metrics[f"{metric_name}_top2_pre_activation_sum"].float().sum()
        value_sum = metrics[f"{metric_name}_pre_activation_sum"].float().sum()
        log[f"{log_name}/top1_pre_activation"] = float((top1_sum / top_count).item())
        log[f"{log_name}/top2_pre_activation"] = float((top2_sum / top_count).item())
        log[f"{log_name}/avg_pre_activation"] = float((value_sum / value_count).item())


def _build_moe_router_metrics_log(
    metrics: dict[str, torch.Tensor],
    prefix: str,
    num_experts: int,
    loss_scale: float,
    moe_router_load_balancing_type: Union[str, List[str]],
) -> dict[str, float]:
    """Build W&B/TensorBoard scalars from reduced additive router metrics."""
    if not metrics:
        return {}

    tokens_per_expert = metrics["tokens_per_expert"].float()
    prob_sum = metrics["prob_sum"].float()
    token_count = metrics["token_count"].float()
    assignment_count = tokens_per_expert.sum(dim=-1)
    active_layers = assignment_count > 0
    if not active_layers.any():
        return {}

    target = tokens_per_expert.new_tensor(1.0 / num_experts)
    load_frac = tokens_per_expert / assignment_count.clamp(min=1.0).unsqueeze(-1)
    max_vio_per_layer = (load_frac.max(dim=-1).values - target) / target
    total_vio_per_layer = torch.abs(load_frac - target).sum(dim=-1) / target
    prob_mean = prob_sum / token_count.clamp(min=1.0).unsqueeze(-1)
    f_p_l1_per_layer = torch.abs(load_frac - prob_mean).sum(dim=-1)
    entropy_per_layer = metrics["entropy_sum"].float() / token_count.clamp(min=1.0)
    avg_1_2_coef_diff_per_layer = (
        metrics["avg_1_2_coef_diff_sum"].float() / token_count.clamp(min=1.0)
    )

    task_specific_validation = (
        prefix.startswith("val/") and prefix.split("/", 1)[1] != "regular"
    )
    # Collapse val/regular -> val so per-task metrics live alongside the train/val pair.
    effective_prefix = "val" if prefix == "val/regular" else prefix
    mean_entropy = float(_mean_active(entropy_per_layer, active_layers).item())

    log: dict[str, float] = {}
    if prefix in ("val", "val/regular"):
        _add_pre_activation_metric_logs(log, metrics)
        logit_std_sum = metrics.get("router_logit_std_sum")
        logit_std_count = metrics.get("router_logits_top_count")
        if logit_std_sum is not None and logit_std_count is not None:
            logit_std_sum = logit_std_sum.float()
            logit_std_count = logit_std_count.float()
            if logit_std_count.sum().item() > 0:
                log["router_logits/std_pre_activation"] = float(
                    (logit_std_sum.sum() / logit_std_count.sum()).item()
                )
                std_layers = torch.nonzero(logit_std_count > 0, as_tuple=False).flatten().tolist()
                layer_std = (logit_std_sum / logit_std_count.clamp(min=1.0)).tolist()
                for layer_idx in std_layers:
                    log[f"router_logits/std_pre_activation/Layer {layer_idx}"] = layer_std[layer_idx]

        weighter_diag_token_count = metrics.get("weighter_diag_token_count")
        if weighter_diag_token_count is not None:
            weighter_diag_token_count = weighter_diag_token_count.float()
        weighter_active_layers = (
            weighter_diag_token_count > 0
            if weighter_diag_token_count is not None
            else None
        )
        if weighter_active_layers is not None and weighter_active_layers.any():
            weighter_entropy = metrics["weighter_entropy_sum"].float() / (
                weighter_diag_token_count.clamp(min=1.0)
            )
            routed_k = assignment_count / token_count.clamp(min=1.0)
            normalized_entropy = weighter_entropy / routed_k.clamp(min=2.0).log()
            effective_k = metrics["weighter_effective_k_sum"].float() / (
                weighter_diag_token_count.clamp(min=1.0)
            )
            top1_weight = metrics["weighter_top1_sum"].float() / (
                weighter_diag_token_count.clamp(min=1.0)
            )

            weighter_weight_sum = metrics["weighter_weight_sum"].float()
            weighted_load = weighter_weight_sum / weighter_weight_sum.sum(dim=-1).clamp(
                min=1e-12
            ).unsqueeze(-1)
            weighted_assignment_l1 = torch.abs(weighted_load - load_frac).sum(dim=-1)

            selected_weight_per_expert = weighter_weight_sum / tokens_per_expert.clamp(
                min=1.0
            )
            selected_experts = tokens_per_expert > 0
            min_selected_weight = selected_weight_per_expert.masked_fill(
                ~selected_experts, float('inf')
            ).min(dim=-1).values
            max_selected_weight = selected_weight_per_expert.masked_fill(
                ~selected_experts, float('-inf')
            ).max(dim=-1).values

            log["weighter/selected_weight_entropy_normalized"] = float(
                normalized_entropy[weighter_active_layers].mean().item()
            )
            log["weighter/effective_k"] = float(
                effective_k[weighter_active_layers].mean().item()
            )
            log["weighter/top1_weight"] = float(
                top1_weight[weighter_active_layers].mean().item()
            )
            log["weighter/weighted_vs_assignment_l1"] = float(
                weighted_assignment_l1[weighter_active_layers].mean().item()
            )
            log["weighter/per_expert_mean_selected_weight_min"] = float(
                min_selected_weight[weighter_active_layers].mean().item()
            )
            log["weighter/per_expert_mean_selected_weight_max"] = float(
                max_selected_weight[weighter_active_layers].mean().item()
            )

    if task_specific_validation:
        task_name = prefix.split("/", 1)[1]
        log[f"task_entropy/{task_name}"] = mean_entropy
    else:
        log[f"{effective_prefix}/router_entropy"] = mean_entropy
        log[f"{effective_prefix}/router_values/avg_1_2_coef_diff"] = float(
            _mean_active(avg_1_2_coef_diff_per_layer, active_layers).item()
        )
        log[f"{effective_prefix}/router_values/f_p_l1"] = float(
            _mean_active(f_p_l1_per_layer, active_layers).item()
        )
        # Recorded in backward, so these only appear for training.
        lm_ste_extras_token_count = metrics["lm_ste_extras_token_count"].float().sum()
        if lm_ste_extras_token_count.item() > 0:
            log[f"{effective_prefix}/lm_ste/extras_better_frac"] = float(
                (
                    metrics["lm_ste_extras_better_count"].float().sum()
                    / lm_ste_extras_token_count
                ).item()
            )
            # Per-rank counts have one entry per expert rank, so they are not in the specs.
            for kind, log_name in (("extra", "extras"), ("selected", "selected")):
                rank_better_count = metrics[f"lm_ste_{kind}_rank_better_count"].float().sum(dim=0)
                rank_count = metrics[f"lm_ste_{kind}_rank_count"].float().sum(dim=0)
                for rank, (better, count) in enumerate(
                    zip(rank_better_count.tolist(), rank_count.tolist()), start=1
                ):
                    if count > 0:
                        log[f"{effective_prefix}/lm_ste/{log_name}_better_frac_rank{rank}"] = (
                            better / count
                        )

        dispatch_count = metrics["dispatch_count"].float().sum()
        sequence_count = metrics["sequence_count"].float().sum()
        log[f"{effective_prefix}/router_balance/max_vio_dispatch_mean"] = float(
            (
                metrics["dispatch_max_vio_sum"].float().sum()
                / dispatch_count.clamp(min=1.0)
            ).item()
        )
        log[f"{effective_prefix}/router_balance/max_vio_dispatch_worst"] = float(
            metrics["dispatch_max_vio_max"].float().max().item()
        )
        log[f"{effective_prefix}/router_balance/max_vio_sequence_mean"] = float(
            (
                metrics["sequence_max_vio_sum"].float().sum()
                / sequence_count.clamp(min=1.0)
            ).item()
        )
        log[f"{effective_prefix}/router_balance/max_vio_sequence_worst"] = float(
            metrics["sequence_max_vio_max"].float().max().item()
        )
        log[f"{effective_prefix}/router_balance/min_vio_dispatch_mean"] = float(
            (
                metrics["dispatch_min_vio_sum"].float().sum()
                / dispatch_count.clamp(min=1.0)
            ).item()
        )
        log[f"{effective_prefix}/router_balance/min_vio_sequence_mean"] = float(
            (
                metrics["sequence_min_vio_sum"].float().sum()
                / sequence_count.clamp(min=1.0)
            ).item()
        )
        # Worst layer: the layer with the highest mean over its own calls (or sequences).
        for log_name, sum_name, count_name in (
            ("max_vio_dispatch_worst_layer", "dispatch_max_vio_sum", "dispatch_count"),
            ("min_vio_dispatch_worst_layer", "dispatch_min_vio_sum", "dispatch_count"),
            ("max_vio_sequence_worst_layer", "sequence_max_vio_sum", "sequence_count"),
            ("min_vio_sequence_worst_layer", "sequence_min_vio_sum", "sequence_count"),
        ):
            layer_count = metrics[count_name].float()
            layer_used = layer_count > 0
            layer_mean = metrics[sum_name].float() / layer_count.clamp(min=1.0)
            log[f"{effective_prefix}/router_balance/{log_name}"] = float(
                layer_mean[layer_used].max().item() if layer_used.any() else 0.0
            )

        capacity_call_count = metrics["capacity_call_count"].float().sum()
        if capacity_call_count.item() > 0:
            attempted_assignment_count = metrics["attempted_assignment_count"].float().sum()
            accepted_assignment_count = metrics["accepted_assignment_count"].float().sum()
            dropped_assignment_count = metrics["dropped_assignment_count"].float().sum()
            total_token_count = token_count.sum()
            attempted_routing_weight_sum = (
                metrics["attempted_routing_weight_sum"].float().sum()
            )
            capacity_slot_count = metrics["capacity_slot_count"].float().sum()

            accepted_tokens_per_expert = metrics["accepted_tokens_per_expert"].float()
            accepted_count_per_layer = accepted_tokens_per_expert.sum(dim=-1)
            accepted_active_layers = accepted_count_per_layer > 0
            accepted_load_frac = accepted_tokens_per_expert / accepted_count_per_layer.clamp(
                min=1.0
            ).unsqueeze(-1)
            accepted_max_vio_per_layer = (
                accepted_load_frac.max(dim=-1).values - target
            ) / target

            log[f"{effective_prefix}/token_dropping/assignment_drop_fraction"] = float(
                (
                    dropped_assignment_count / attempted_assignment_count.clamp(min=1.0)
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/tokens_with_any_drop_fraction"] = float(
                (
                    metrics["tokens_with_any_drop_count"].float().sum()
                    / total_token_count.clamp(min=1.0)
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/fully_dropped_token_fraction"] = float(
                (
                    metrics["fully_dropped_token_count"].float().sum()
                    / total_token_count.clamp(min=1.0)
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/sequences_with_any_drop_fraction"] = float(
                (
                    metrics["sequences_with_any_drop_count"].float().sum()
                    / sequence_count.clamp(min=1.0)
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/sequence_assignment_drop_fraction_mean"] = (
                float(
                    (
                        metrics["sequence_assignment_drop_fraction_sum"].float().sum()
                        / sequence_count.clamp(min=1.0)
                    ).item()
                )
            )
            log[f"{effective_prefix}/token_dropping/sequence_assignment_drop_fraction_worst"] = (
                float(
                    metrics["sequence_assignment_drop_fraction_max"].float().max().item()
                )
            )
            log[f"{effective_prefix}/token_dropping/routing_weight_drop_fraction"] = float(
                (
                    metrics["dropped_routing_weight_sum"].float().sum()
                    / attempted_routing_weight_sum.clamp(min=1e-12)
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/accepted_assignments_per_token"] = float(
                (accepted_assignment_count / total_token_count.clamp(min=1.0)).item()
            )
            log[f"{effective_prefix}/token_dropping/useful_capacity_utilization"] = float(
                (accepted_assignment_count / capacity_slot_count.clamp(min=1.0)).item()
            )
            log[f"{effective_prefix}/token_dropping/overflowed_expert_fraction"] = float(
                (
                    metrics["overflowed_expert_fraction_sum"].float().sum()
                    / capacity_call_count
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/max_capacity_ratio_mean"] = float(
                (
                    metrics["capacity_max_load_ratio_sum"].float().sum()
                    / capacity_call_count
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/max_capacity_ratio_worst"] = float(
                metrics["capacity_max_load_ratio_max"].float().max().item()
            )
            log[f"{effective_prefix}/token_dropping/max_vio_accepted_dispatch_mean"] = float(
                (
                    metrics["accepted_dispatch_max_vio_sum"].float().sum()
                    / dispatch_count.clamp(min=1.0)
                ).item()
            )
            log[f"{effective_prefix}/token_dropping/max_vio_accepted_dispatch_worst"] = float(
                metrics["accepted_dispatch_max_vio_max"].float().max().item()
            )
            log[f"{effective_prefix}/token_dropping/max_vio_accepted_aggregate"] = float(
                _mean_active(
                    accepted_max_vio_per_layer, accepted_active_layers
                ).item()
            )

    quantile_delta_bias_count = metrics.get("quantile_delta_bias_count")
    if quantile_delta_bias_count is not None:
        quantile_delta_bias_count = quantile_delta_bias_count.float()
    quantile_active_layers = (
        quantile_delta_bias_count > 0
        if quantile_delta_bias_count is not None
        else None
    )
    if (
        prefix in ("val", "val/regular")
        and quantile_active_layers is not None
        and quantile_active_layers.any()
    ):
        quantile_delta_bias = metrics["quantile_delta_bias_sum"].float() / (
            quantile_delta_bias_count.clamp(min=1.0).unsqueeze(-1)
        )
        all_layer_delta_bias = quantile_delta_bias[quantile_active_layers].flatten()
        quantile_log_prefix = "quantile_correction/delta_b_e"
        log[f"{quantile_log_prefix}/mean"] = float(all_layer_delta_bias.mean().item())
        log[f"{quantile_log_prefix}/max"] = float(all_layer_delta_bias.max().item())
        log[f"{quantile_log_prefix}/min"] = float(all_layer_delta_bias.min().item())
        affected_entry_count = metrics["quantile_affected_entry_count"].float().sum()
        log["quantile_correction/affected_token_expert_fraction"] = float(
            (
                affected_entry_count
                / (token_count.sum().clamp(min=1.0) * num_experts)
            ).item()
        )
        # The mirror band of the symmetric window, beside the flip band counted above.
        mirror_entry_count = metrics["quantile_mirror_entry_count"].float().sum()
        log["quantile_correction/mirror_token_expert_fraction"] = float(
            (mirror_entry_count / (token_count.sum().clamp(min=1.0) * num_experts)).item()
        )
        log["quantile_correction/mirror_to_flip_ratio"] = float(
            (mirror_entry_count / affected_entry_count.clamp(min=1.0)).item()
        )
        inv_window_width_max = metrics.get("quantile_inv_window_width_max")
        if inv_window_width_max is not None:
            log["quantile_correction/ste_height_max"] = float(
                inv_window_width_max.float().max().item()
            )

    if prefix == "train":
        # Per-step load violations of this global batch, as in the ID Balancing paper (Eq. 13).
        train_max_vio = max_vio_per_layer[active_layers]
        train_min_vio = 1.0 - load_frac[active_layers].min(dim=-1).values * num_experts
        busiest_experts = math.ceil(0.1 * num_experts)
        top10_share = (
            load_frac[active_layers].topk(busiest_experts, dim=-1).values.sum(dim=-1)
        )
        log[f"{effective_prefix}/vio/MaxVioBatch"] = float(train_max_vio.mean().item())
        log[f"{effective_prefix}/vio/MaxVioBatchWorstLayer"] = float(train_max_vio.max().item())
        log[f"{effective_prefix}/vio/MinVioBatch"] = float(train_min_vio.mean().item())
        log[f"{effective_prefix}/vio/MinVioBatchWorstLayer"] = float(train_min_vio.max().item())
        log[f"{effective_prefix}/vio/Top10PctShare"] = float(top10_share.mean().item())
        # The same per-step values for every MoE layer (ID Balancing paper, Fig. 10).
        for layer_idx, layer_max_vio, layer_min_vio in zip(
            torch.nonzero(active_layers, as_tuple=False).flatten().tolist(),
            train_max_vio.tolist(),
            train_min_vio.tolist(),
        ):
            log[f"{effective_prefix}/vio/MaxVio/Layer {layer_idx}"] = layer_max_vio
            log[f"{effective_prefix}/vio/MinVio/Layer {layer_idx}"] = layer_min_vio

    # Bias updates are recorded once per global batch on every TPxDPxCP rank with the same
    # values, so the rank count cancels in the ratios below.
    bias_update_count = metrics.get("expert_bias_update_count")
    if prefix == "train" and bias_update_count is not None:
        bias_update_count = bias_update_count.float()
        bias_active_layers = bias_update_count > 0
        if bias_active_layers.any():
            for name in ("abs_delta", "std", "range"):
                per_layer = metrics[f"expert_bias_{name}_sum"].float() / (
                    bias_update_count.clamp(min=1.0)
                )
                log[f"{effective_prefix}/expert_bias/{name}"] = float(
                    per_layer[bias_active_layers].mean().item()
                )

    id_update_count = metrics.get("id_balancing_update_count")
    if prefix == "train" and id_update_count is not None:
        id_update_count = id_update_count.float()
        id_active_layers = id_update_count > 0
        if id_active_layers.any():
            gate_frac = metrics["id_balancing_gate_open_count"].float() / (
                id_update_count.clamp(min=1.0) * num_experts
            )
            log[f"{effective_prefix}/id_balancing/gate_frac"] = float(
                gate_frac[id_active_layers].mean().item()
            )

    vio_prefixes = _validation_metric_prefixes(prefix, "vio")
    if vio_prefixes:
        active_max_vio = max_vio_per_layer[active_layers]
        # Low-load tail: load relative to the fair share (1 = balanced), per layer, then mean over layers.
        active_rel_load = load_frac[active_layers] * num_experts
        zero_load_frac_per_layer = (load_frac == 0).float().mean(dim=-1).tolist()
        zero_load_frac = (active_rel_load == 0).float().mean(dim=-1).mean()
        low_load_frac = (active_rel_load < 0.1).float().mean(dim=-1).mean()
        load_p10 = torch.quantile(active_rel_load, 0.1, dim=-1).mean()
        active_min_vio = 1.0 - active_rel_load.min(dim=-1).values  # (n̄ - min_i n_i) / n̄
        min_vio_per_layer = (1.0 - load_frac.min(dim=-1).values * num_experts).tolist()
        for vio_prefix in vio_prefixes:
            log[f"{vio_prefix}/MaxVioGlobal"] = float(active_max_vio.mean().item())
            log[f"{vio_prefix}/MaxVioGlobalWorstLayer"] = float(active_max_vio.max().item())
            log[f"{vio_prefix}/MinVioGlobal"] = float(active_min_vio.mean().item())
            log[f"{vio_prefix}/MinVioGlobalWorstLayer"] = float(active_min_vio.max().item())
            log[f"{vio_prefix}/TotalVioGlobal"] = float(
                total_vio_per_layer[active_layers].mean().item()
            )
            log[f"{vio_prefix}/ZeroLoadFracGlobal"] = float(zero_load_frac.item())
            log[f"{vio_prefix}/LowLoadFracGlobal"] = float(low_load_frac.item())
            log[f"{vio_prefix}/LoadP10Global"] = float(load_p10.item())
            for layer_idx in torch.nonzero(active_layers, as_tuple=False).flatten().tolist():
                log[f"{vio_prefix}/MaxVio/Layer {layer_idx}"] = float(
                    max_vio_per_layer[layer_idx].item()
                )
                log[f"{vio_prefix}/MinVio/Layer {layer_idx}"] = min_vio_per_layer[layer_idx]
                log[f"{vio_prefix}/ZeroLoadFrac/Layer {layer_idx}"] = zero_load_frac_per_layer[
                    layer_idx
                ]
        qb_shift_count = metrics.get("qb_shift_count")
        if qb_shift_count is not None and (qb_shift_count > 0).any():
            qb_layers = qb_shift_count.float() > 0
            # Per expert: |mean over eval calls of the QB shift|, in selection-score units.
            qb_shift_abs = (
                metrics["qb_shift_sum"].float()[qb_layers]
                / qb_shift_count.float()[qb_layers].unsqueeze(-1)
            ).abs()
            qb_p50 = torch.quantile(qb_shift_abs, 0.5, dim=-1)
            qb_p90 = torch.quantile(qb_shift_abs, 0.9, dim=-1)
            qb_max = qb_shift_abs.max(dim=-1).values
            qb_layer_indices = torch.nonzero(qb_layers, as_tuple=False).flatten().tolist()
            qb_p50_list = qb_p50.tolist()
            for vio_prefix in vio_prefixes:
                log[f"{vio_prefix}/QBShiftAbsP50Global"] = float(qb_p50.mean().item())
                log[f"{vio_prefix}/QBShiftAbsP90Global"] = float(qb_p90.mean().item())
                log[f"{vio_prefix}/QBShiftAbsMaxGlobal"] = float(qb_max.mean().item())
                for position, layer_idx in enumerate(qb_layer_indices):
                    log[f"{vio_prefix}/QBShiftAbsP50/Layer {layer_idx}"] = qb_p50_list[position]
        # The same shift per eval batch, from exact margins and the exact global quantile: each
        # batch is summarized (`qb_shift_batch_stats`) and the summaries are averaged over the eval
        # batches. Sums and counts are both summed over ranks, so the ratio is the mean over ranks
        # and batches.
        batch_count = metrics.get("qb_shift_batch_count")
        if batch_count is not None and (batch_count > 0).any():
            batch_count = batch_count.float()
            batch_layers = batch_count > 0
            batch_layer_indices = torch.nonzero(batch_layers, as_tuple=False).flatten().tolist()
            for name in QB_SHIFT_BATCH_STATS:
                total = metrics[f"qb_shift_batch_{name}_sum"].float()
                per_layer = total / batch_count.clamp(min=1.0)
                layer_mean = float(per_layer[batch_layers].mean().item())
                per_layer_list = per_layer.tolist()
                for vio_prefix in vio_prefixes:
                    log[f"{vio_prefix}/QBShiftBatch/all_layers/{name}"] = layer_mean
                    for layer_idx in batch_layer_indices:
                        log[f"{vio_prefix}/QBShiftBatch/Layer {layer_idx}/{name}"] = per_layer_list[
                            layer_idx
                        ]

    aux_loss_per_layer = tokens_per_expert.new_zeros(tokens_per_expert.size(0))
    load_balance_types = _as_load_balance_type_list(moe_router_load_balancing_type)
    if "aux_loss" in load_balance_types:
        aux_loss_per_layer += num_experts * (load_frac * prob_mean).sum(dim=-1)
    for load_balancing_type in DIRECT_LOAD_BALANCING_LOSS_TYPES:
        if load_balancing_type in load_balance_types:
            aux_loss_per_layer += _direct_load_balance_from_load(
                load_frac, num_experts, load_balancing_type
            )
    if not task_specific_validation and (
        "aux_loss" in load_balance_types
        or any(
            load_balancing_type in load_balance_types
            for load_balancing_type in DIRECT_LOAD_BALANCING_LOSS_TYPES
        )
    ):
        log[f"{effective_prefix}/aux_loss"] = float(
            _mean_active(aux_loss_per_layer, active_layers).item()
        )

    ste_prefixes = _validation_metric_prefixes(prefix, "ste")
    if ste_prefixes:
        ste_selected_count = metrics["ste_selected_count"].float()
        ste_in_rect_count = metrics["ste_in_rect_count"].float()
        ste_all_experts_in_rect_count = metrics["ste_all_experts_in_rect_count"].float()
        ste_over_rect_count = metrics["ste_over_rect_count"].float()
        in_rect_frac = ste_in_rect_count.sum() / ste_selected_count.sum().clamp(min=1.0)
        all_experts_in_rect_frac = ste_all_experts_in_rect_count.sum() / (
            token_count.sum().clamp(min=1.0) * num_experts
        )
        over_rect_frac_per_expert = (
            ste_over_rect_count / token_count.clamp(min=1.0).unsqueeze(-1)
        )
        active_over_rect = over_rect_frac_per_expert[active_layers]
        avg_over_rect = (
            active_over_rect.mean() if active_over_rect.numel() else in_rect_frac.new_tensor(0.0)
        )
        max_over_rect = (
            active_over_rect.max() if active_over_rect.numel() else in_rect_frac.new_tensor(0.0)
        )

        for ste_prefix in ste_prefixes:
            log[f"{ste_prefix}/all_layers/in_rect_frac"] = float(in_rect_frac.item())
            log[f"{ste_prefix}/all_layers/all_experts_in_rect_frac"] = float(
                all_experts_in_rect_frac.item()
            )
            log[f"{ste_prefix}/all_layers/max_over_rect"] = float(max_over_rect.item())
            log[f"{ste_prefix}/all_layers/avg_over_rect"] = float(avg_over_rect.item())

        # Window occupancy at several radii and per-expert coverage (rect-type STEs only).
        ste_window_call_count = metrics.get("ste_window_call_count")
        if ste_window_call_count is not None and ste_window_call_count.sum().item() > 0:
            pair_count = token_count.sum().clamp(min=1.0) * num_experts
            window_fracs = {
                name: metrics[f"ste_window_count_{name}"].float().sum() / pair_count
                for name in ("half_r", "1r", "2r", "4r")
            }
            window_expert_count = metrics["ste_window_expert_count"].float()[active_layers]
            balanced_load = (assignment_count[active_layers] / num_experts).clamp(min=1.0)
            relative_window_tokens = window_expert_count / balanced_load.unsqueeze(-1)
            window_tokens_p10 = torch.quantile(relative_window_tokens, 0.1, dim=-1).mean()
            window_empty_frac = (window_expert_count == 0).float().mean()
            # The same per MoE layer (global 0-based layer index, as vio/MaxVio/Layer N).
            active_layer_indices = torch.nonzero(active_layers, as_tuple=False).flatten().tolist()
            layer_pair_count = token_count[active_layers].clamp(min=1.0) * num_experts
            layer_window_fracs = {
                name: (
                    metrics[f"ste_window_count_{name}"].float()[active_layers] / layer_pair_count
                ).tolist()
                for name in ("half_r", "1r", "2r", "4r")
            }
            layer_window_empty_frac = (window_expert_count == 0).float().mean(dim=-1).tolist()
            window_selected = metrics.get("ste_window_selected_expert_count")
            window_side_logs = {}
            if window_selected is not None:
                window_selected = window_selected.float()[active_layers]
                window_unselected = window_expert_count - window_selected
                layer_load = tokens_per_expert[active_layers]
                fair_load = (assignment_count[active_layers] / num_experts).unsqueeze(-1)
                # Useful side: selected pairs of overloaded experts, unselected pairs of
                # underloaded ones (the pairs whose flip would reduce the load error).
                useful = torch.where(
                    layer_load > fair_load,
                    window_selected,
                    torch.where(layer_load < fair_load, window_unselected, torch.zeros_like(window_selected)),
                )
                need = (layer_load - fair_load).abs()
                coverage = useful / need.clamp(min=1.0)
                unreachable = ((need >= 0.1 * fair_load) & (useful == 0)).float().mean(dim=-1)
                layer_useful_frac = useful.sum(dim=-1) / window_expert_count.sum(dim=-1).clamp(min=1.0)
                window_side_logs = {
                    "window_useful_frac": float(
                        (useful.sum() / window_expert_count.sum().clamp(min=1.0)).item()
                    ),
                    "window_need_coverage_p10": float(
                        torch.quantile(coverage, 0.1, dim=-1).mean().item()
                    ),
                    "window_need_coverage_median": float(
                        torch.quantile(coverage, 0.5, dim=-1).mean().item()
                    ),
                    "window_unreachable_frac": float(unreachable.mean().item()),
                }
                layer_side_logs = {
                    "window_useful_frac": layer_useful_frac.tolist(),
                    "window_unreachable_frac": unreachable.tolist(),
                }
            for ste_prefix in ste_prefixes:
                for name, value in window_side_logs.items():
                    log[f"{ste_prefix}/all_layers/{name}"] = value
                if window_side_logs:
                    for position, layer_idx in enumerate(active_layer_indices):
                        for name, values in layer_side_logs.items():
                            log[f"{ste_prefix}/{name}/Layer {layer_idx}"] = values[position]
                for name, window_frac in window_fracs.items():
                    log[f"{ste_prefix}/all_layers/window_frac_{name}"] = float(
                        window_frac.item()
                    )
                log[f"{ste_prefix}/all_layers/window_expert_tokens_rel_p10"] = float(
                    window_tokens_p10.item()
                )
                log[f"{ste_prefix}/all_layers/window_experts_empty_frac"] = float(
                    window_empty_frac.item()
                )
                for position, layer_idx in enumerate(active_layer_indices):
                    for name, layer_fracs in layer_window_fracs.items():
                        log[f"{ste_prefix}/window_frac_{name}/Layer {layer_idx}"] = layer_fracs[
                            position
                        ]
                    log[f"{ste_prefix}/window_experts_empty_frac/Layer {layer_idx}"] = (
                        layer_window_empty_frac[position]
                    )

    return log


# A load error |n_e - q| / sqrt(q) above this is one that sampling noise rarely reaches
# (q = mean load).
LOAD_DYNAMICS_SIGNIFICANCE = 3.0
_MOE_LOAD_DYNAMICS_STATE: dict = {}
# Columns of the per-layer window counters in `_update_load_dynamics`.
_LD_PAIRS, _LD_FLIPS, _LD_SIG_FLIPS, _LD_WORSEN = 0, 1, 2, 3
_LD_OVER, _LD_OVER_WORSE, _LD_UNDER, _LD_UNDER_WORSE = 4, 5, 6, 7
_LD_CARRY_NUM, _LD_CARRY_DEN, _LD_Q_SUM = 8, 9, 10


def _update_load_dynamics(
    state: dict, tokens_per_expert: torch.Tensor, iteration: int, window: int
) -> dict[str, float]:
    """Track how each expert's load error moves from one training step to the next.

    `tokens_per_expert` is one step's global load, [layers, experts], with zero rows for dense
    layers. Per expert, r = n/q - 1 is the load error (> 0 overloaded, q the mean load) and
    z = (n - q)/sqrt(q) the same error in units of sampling noise. Counters accumulate over the
    steps of a window; at every iteration that is a multiple of `window` the window's summary is
    returned (see `train/load_dynamics/*` in metrics.md), otherwise {}. `state` persists between
    calls.
    """
    with torch.no_grad():
        loads = tokens_per_expert.detach().float()
        active = loads.sum(dim=-1) > 0
        layer_ids = torch.nonzero(active, as_tuple=False).flatten().tolist()
        if not layer_ids:
            return {}
        if state.get("layer_ids") != layer_ids:
            state.clear()
            state["layer_ids"] = layer_ids
        n = loads[active]
        num_experts = n.size(-1)
        q = n.mean(dim=-1, keepdim=True)
        r = n / q - 1.0
        z = (n - q) / q.sqrt()
        theta = LOAD_DYNAMICS_SIGNIFICANCE
        if "window" not in state:
            state["window"] = {
                "steps": 0,
                "counts": r.new_zeros(r.size(0), 11),
                "sum": torch.zeros_like(r),
                "sum_sq": torch.zeros_like(r),
                "lag_prod": torch.zeros_like(r),
                "first": r.clone(),
            }
        acc = state["window"]
        counts = acc["counts"]
        if "prev_r" in state:
            prev_r, prev_z = state["prev_r"], state["prev_z"]
            delta = r - prev_r
            over, under = prev_z > theta, prev_z < -theta
            imbalanced = (over | under).float()
            counts[:, _LD_PAIRS] += num_experts
            counts[:, _LD_FLIPS] += ((r > 0) != (prev_r > 0)).float().sum(dim=-1)
            # ID Balancing's gate: the error grew in the same direction without crossing zero.
            counts[:, _LD_WORSEN] += (prev_r * delta > 0).float().sum(dim=-1)
            counts[:, _LD_OVER] += over.float().sum(dim=-1)
            counts[:, _LD_OVER_WORSE] += (over & (delta > 0)).float().sum(dim=-1)
            counts[:, _LD_UNDER] += under.float().sum(dim=-1)
            counts[:, _LD_UNDER_WORSE] += (under & (delta < 0)).float().sum(dim=-1)
            counts[:, _LD_CARRY_NUM] += (r * prev_r * imbalanced).sum(dim=-1)
            counts[:, _LD_CARRY_DEN] += (prev_r * prev_r * imbalanced).sum(dim=-1)
            if acc["steps"] > 0:
                acc["lag_prod"] += r * prev_r
        # Side with hysteresis: it changes only when the expert is clearly over- or underloaded.
        side = state.get("side", torch.zeros_like(r))
        new_side = torch.where(z > theta, 1.0, torch.where(z < -theta, -1.0, side))
        counts[:, _LD_SIG_FLIPS] += ((side != 0) & (new_side != side)).float().sum(dim=-1)
        state["side"] = new_side
        acc["sum"] += r
        acc["sum_sq"] += r * r
        counts[:, _LD_Q_SUM] += q.squeeze(-1)
        acc["steps"] += 1
        if acc["steps"] == window // 2:  # first half of the window, for the window-scale drift
            acc["half_sum"], acc["half_steps"] = acc["sum"].clone(), acc["steps"]
        state["prev_r"], state["prev_z"] = r, z

        steps = acc["steps"]
        if window <= 0 or iteration % window != 0 or steps < 2:
            return {}
        del state["window"]
        mean = acc["sum"] / steps
        var = acc["sum_sq"] - steps * mean * mean  # sum over steps of (r - mean)^2
        # sum over consecutive pairs of (r_t - mean)(r_{t-1} - mean)
        cov = (
            acc["lag_prod"]
            - mean * (acc["sum"] - acc["first"])
            - mean * (acc["sum"] - r)
            + (steps - 1) * mean * mean
        )
        var_sum = var.sum(dim=-1)
        pairs = counts[:, _LD_PAIRS]
        q_mean = counts[:, _LD_Q_SUM] / steps
        threshold = (theta / torch.sqrt(q_mean)).unsqueeze(-1)  # a clear imbalance, in units of r
        stats = {
            "flip_frac": counts[:, _LD_FLIPS] / pairs,
            "dwell_steps": steps * num_experts / (counts[:, _LD_FLIPS] + num_experts),
            "sig_flip_frac": counts[:, _LD_SIG_FLIPS] / (steps * num_experts),
            "worsen_frac": counts[:, _LD_WORSEN] / pairs,
            "worsen_over_frac": counts[:, _LD_OVER_WORSE] / counts[:, _LD_OVER],
            "worsen_under_frac": counts[:, _LD_UNDER_WORSE] / counts[:, _LD_UNDER],
            "carry_over": counts[:, _LD_CARRY_NUM] / counts[:, _LD_CARRY_DEN],
            "persist_corr": (cov.sum(dim=-1) / (steps - 1)) / (var_sum / steps),
            "persistent_share": (steps * mean * mean).sum(dim=-1) / acc["sum_sq"].sum(dim=-1),
            "fluct_noise_ratio": torch.sqrt(var_sum / (num_experts * (steps - 1)) * q_mean),
            "imbalanced_frac": (mean.abs() > threshold).float().mean(dim=-1),
        }
        if "half_sum" in acc and steps > acc["half_steps"]:
            # Window scale: mean error over the first and the second half of the window, for the
            # experts that were clearly imbalanced in the first half. Averaging over the half
            # windows removes the step-to-step sampling noise.
            first_half = acc["half_sum"] / acc["half_steps"]
            second_half = (acc["sum"] - acc["half_sum"]) / (steps - acc["half_steps"])
            over, under = first_half > threshold, first_half < -threshold
            imbalanced = (over | under).float()
            over_worse = (over & (second_half > first_half)).float().sum(dim=-1)
            under_worse = (under & (second_half < first_half)).float().sum(dim=-1)
            stats["drift_worsen_over_frac"] = over_worse / over.float().sum(dim=-1)
            stats["drift_worsen_under_frac"] = under_worse / under.float().sum(dim=-1)
            stats["drift_ratio"] = (first_half * second_half * imbalanced).sum(dim=-1) / (
                first_half * first_half * imbalanced
            ).sum(dim=-1)
        log = {}
        for name, per_layer in stats.items():
            values = per_layer.tolist()
            finite = [value for value in values if math.isfinite(value)]
            if finite:
                log[f"train/load_dynamics/all_layers/{name}"] = sum(finite) / len(finite)
            for layer_idx, value in zip(layer_ids, values):
                if math.isfinite(value):
                    log[f"train/load_dynamics/Layer {layer_idx}/{name}"] = value
        return log


def track_moe_router_metrics(
    loss_scale: float,
    iteration: int,
    writer: Optional["SummaryWriter"] = None,
    wandb_writer: Optional["wandb.Run"] = None,
    prefix: str = "train",
    force_initialize: bool = False,
    num_layers: Optional[int] = None,
    num_experts: Optional[int] = None,
    moe_router_load_balancing_type: Union[str, List[str]] = "aux_loss",
    pg_collection: Optional[ProcessGroupCollection] = None,
    return_current_max_vio_global: bool = False,
    include_weighter_diagnostics: bool = False,
    load_dynamics_window: int = 0,
) -> dict[str, float]:
    """Reduce and log accumulated MoE router diagnostics.

    With prefix "train" and `load_dynamics_window` > 0, it also tracks the step-to-step load
    dynamics and logs their summary once per window (`_update_load_dynamics`).
    """
    tracker = get_moe_router_metrics_tracker()
    if force_initialize:
        assert num_layers is not None
        assert num_experts is not None
        device = next(iter(tracker.values())).device if tracker else torch.device("cuda")
        _initialize_router_metrics_tracker(
            num_layers,
            num_experts,
            device,
            include_weighter_diagnostics=include_weighter_diagnostics,
        )

    reduce_moe_router_metrics_tracker_across_ranks(
        pg_collection=pg_collection,
        include_weighter_diagnostics=include_weighter_diagnostics,
    )
    current_max_vio_global = None
    if return_current_max_vio_global:
        current_max_vio_global = _compute_moe_router_max_vio_global(tracker, num_experts)
    log = _build_moe_router_metrics_log(
        tracker,
        prefix=prefix,
        num_experts=num_experts,
        loss_scale=loss_scale,
        moe_router_load_balancing_type=moe_router_load_balancing_type,
    )
    if prefix == "train" and load_dynamics_window > 0 and "tokens_per_expert" in tracker:
        log.update(
            _update_load_dynamics(
                _MOE_LOAD_DYNAMICS_STATE,
                tracker["tokens_per_expert"],
                iteration,
                load_dynamics_window,
            )
        )

    if writer:
        for key, value in log.items():
            writer.add_scalar(key, value, iteration)
    if wandb_writer and log:
        wandb_writer.log(log, iteration)

    if current_max_vio_global is not None:
        log[MOE_ROUTER_CURRENT_MAX_VIO_GLOBAL_KEY] = current_max_vio_global

    clear_moe_router_metrics_tracker()
    return log


def reduce_aux_losses_tracker_across_ranks(
    track_names: Optional[List[str]] = None, pg_collection: Optional[ProcessGroupCollection] = None
) -> None:
    """Collect and reduce the auxiliary losses across ranks.

    Args:
        track_names (Optional[List[str]], optional):
            The names of the losses to track. Defaults to None.
        pg_collection (Optional[ProcessGroupCollection], optional):
            The process group collection. Defaults to None.
    """
    tracker = get_moe_layer_wise_logging_tracker()
    if track_names is None:
        track_names = tracker.keys()

    if pg_collection is None:
        # Use parallel_state groups
        pp_group = parallel_state.get_pipeline_model_parallel_group()
        dp_group = parallel_state.get_data_parallel_group(
            with_context_parallel=False, partial_data_parallel=False
        )
    else:
        pp_group = pg_collection.pp
        dp_group = pg_collection.dp

    for name in track_names:
        values = tracker[name]["values"]
        # TODO(Hepteract): delete the usage of the global parallel_state.
        # Collect aux losses across PP.
        torch.distributed.all_reduce(values, group=pp_group)
        # Reduce aux losses across ranks.
        if tracker[name].get('reduce_group') is not None:
            torch.distributed.all_reduce(values, group=tracker[name].get('reduce_group'))
            # Need to conduct reduction across data parallel ranks. When the reduce_group
            # does not have 'dp' attribute, do it manually.
            if not tracker[name].get('reduce_group_has_dp', False):
                torch.distributed.all_reduce(
                    values, group=dp_group, op=torch.distributed.ReduceOp.AVG
                )
        if tracker[name].get('avg_group') is not None:
            torch.distributed.all_reduce(
                values, group=tracker[name]['avg_group'], op=torch.distributed.ReduceOp.AVG
            )


def track_moe_metrics(
    loss_scale: float,
    iteration: int,
    writer: Optional["SummaryWriter"] = None,
    wandb_writer: Optional["wandb.Run"] = None,
    total_loss_dict: Optional[dict[str, torch.Tensor]] = None,
    per_layer_logging: bool = False,
    force_initialize: bool = False,
    track_names: Optional[List[str]] = None,
    num_layers: Optional[int] = None,
    moe_layer_freq: Optional[Union[int, List[int]]] = None,
    mtp_num_layers: Optional[int] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
) -> None:
    """Track the MoE metrics for logging.

    Args:
        loss_scale (float): The loss scale.
        iteration (int): The iteration.
        writer (SummaryWriter, optional): The tensorboard writer. Defaults to None.
        wandb_writer (wandb.Run, optional): The wandb writer. Defaults to None.
        total_loss_dict (dict[str, torch.Tensor], optional): The total loss dictionary.
                                                             Defaults to None.
        per_layer_logging (bool, optional): Whether to log per layer. Defaults to False.
        force_initialize (bool, optional): Whether to force initialize the tracker.
                                           Defaults to False.
        track_names (List[str], optional): The names of the losses to track. Defaults to None.
        num_layers (int, optional): The number of layers. Defaults to None.
        moe_layer_freq (Union[int, List[int]], optional): The frequency of the MoE layers.
                                                          Defaults to None.
        mtp_num_layers (int, optional): The number of layers in the model parallel group.
                                        Defaults to None.
        pg_collection (ProcessGroupCollection, optional): The process group collection.
                                                          Defaults to None.
    """
    # Aux loss logging
    tracker = get_moe_layer_wise_logging_tracker()
    # Initialize the tracker if force_initialize is True.
    # The values tensor size must match what the router creates in save_to_aux_losses_tracker,
    # which uses (num_layers + mtp_num_layers). This is important for PP ranks that have no
    # MoE layers (so the tracker is empty and force_initialize creates the entry); their tensor
    # size must match ranks that do have MoE layers, otherwise all_reduce across PP will hang.
    tracker_num_layers = num_layers
    if mtp_num_layers is not None:
        tracker_num_layers += mtp_num_layers
    if force_initialize:
        if track_names is not None:
            for key in track_names:
                if key not in tracker:
                    tracker[key] = {}
                    tracker[key]["values"] = torch.zeros(tracker_num_layers, device="cuda")
                    tracker[key]["reduce_group"] = None
                    tracker[key]["avg_group"] = None
                    tracker[key]["reduce_group_has_dp"] = False
    reduce_aux_losses_tracker_across_ranks(track_names, pg_collection=pg_collection)

    # Get number of MoE layers
    if moe_layer_freq is None:
        num_moe_layers = num_layers
    elif isinstance(moe_layer_freq, int):
        assert isinstance(num_layers, int)
        moe_layer_pattern = [1 if (i % moe_layer_freq == 0) else 0 for i in range(num_layers)]
        num_moe_layers = sum(moe_layer_pattern)
    elif isinstance(moe_layer_freq, list):
        num_moe_layers = sum(moe_layer_freq)
    else:
        raise ValueError(f"Invalid moe_layer_freq: {moe_layer_freq}")

    if mtp_num_layers is not None:
        num_moe_layers += mtp_num_layers

    aux_losses = {k: v['values'].float() * loss_scale for k, v in tracker.items()}
    for name, loss_list in aux_losses.items():
        if total_loss_dict is not None:
            if name not in total_loss_dict:
                total_loss_dict[name] = loss_list.sum() / num_moe_layers
            else:
                total_loss_dict[name] += loss_list.sum() / num_moe_layers
        if writer is not None:
            # currently when using add_scalars,
            # torch.utils.add_scalars makes each timer its own run, which
            # polutes the runs list, so we just add each as a scalar
            writer.add_scalar(name, loss_list.sum() / num_moe_layers, iteration)
            if per_layer_logging:
                for i, loss in enumerate(loss_list.tolist()):
                    writer.add_scalar(f"moe/{name}_layer_{i}", loss, iteration)

            # W&B logging lacks support for logging multiple scalars simultaneously.
            # As a workaround, we log each scalar individually first, then we can create
            # a custom panel to manually group them to a single plot.
            if wandb_writer:
                wandb_writer.log({f"{name}": loss_list.sum() / num_moe_layers}, iteration)
                if per_layer_logging:
                    wandb_writer.log(
                        {
                            f"moe/{name}_layer_{i}": loss
                            for i, loss in enumerate(loss_list.tolist())
                        },
                        iteration,
                    )

    clear_aux_losses_tracker()


def get_updated_expert_bias(
    tokens_per_expert: torch.Tensor,
    expert_bias: torch.Tensor,
    expert_bias_update_rate: float,
    proportional: bool = False,
) -> torch.Tensor:
    """Update expert bias for biased expert routing. See https://arxiv.org/abs/2408.15664v1#

    Args:
        tokens_per_expert (torch.Tensor): The number of tokens assigned to each expert.
        expert_bias (torch.Tensor): The bias for each expert.
        expert_bias_udpate_rate (float): The update rate for the expert bias.
        proportional (bool): Use the paper's b += rate * e variant, with the load error
            e = mean_load - load in token counts, instead of b += rate * sign(e).

    Returns:
        torch.Tensor: The updated expert bias.
    """
    with torch.no_grad():
        # All Reduce Across TPxCPxDP group
        torch.distributed.all_reduce(
            tokens_per_expert,
            # TODO(Hepteract): delete the usage of the global parallel_state.
            group=parallel_state.get_tensor_and_data_parallel_group(with_context_parallel=True),
        )
        num_experts = tokens_per_expert.shape[-1]
        total_tokens = tokens_per_expert.sum(dim=-1, keepdim=True)
        # Compare each tokens_per_expert value with the row average without converting the integer
        # counts to floating point: tokens_per_expert < total / num_experts iff
        # tokens_per_expert * num_experts < total.
        scaled_offset = total_tokens - tokens_per_expert * num_experts
        if proportional:
            # mean_load - load, from the exact integer difference.
            step = scaled_offset.to(dtype=expert_bias.dtype) / num_experts
        else:
            step = torch.sign(scaled_offset).to(dtype=expert_bias.dtype)
        updated_expert_bias = expert_bias + step * expert_bias_update_rate
        return updated_expert_bias


def get_id_balancing_updated_expert_bias(
    tokens_per_expert: torch.Tensor,
    expert_bias: torch.Tensor,
    prev_error: torch.Tensor,
    integral_gain: float,
    derivative_gain: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ID Balancing expert-bias update. See https://arxiv.org/abs/2609.39137 (Algorithm 1).

    Args:
        tokens_per_expert (torch.Tensor): Local tokens per expert, [..., num_experts].
        expert_bias (torch.Tensor): The bias for each expert.
        prev_error (torch.Tensor): The normalized load error of the previous global batch.
        integral_gain (float): K_i, scales the load error.
        derivative_gain (float): K_d, scales the gated change of the load error.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The updated expert bias, this global
        batch's load error (the next `prev_error`), and the derivative gate.
    """
    with torch.no_grad():
        # All Reduce Across TPxCPxDP group
        torch.distributed.all_reduce(
            tokens_per_expert,
            group=parallel_state.get_tensor_and_data_parallel_group(with_context_parallel=True),
        )
        # The counts are reduced as exact int64; fp32 holds them exactly below 2**24.
        tokens_per_expert = tokens_per_expert.to(dtype=expert_bias.dtype)
        average_tokens = tokens_per_expert.sum(dim=-1, keepdim=True) / tokens_per_expert.shape[-1]
        error = (average_tokens - tokens_per_expert) / average_tokens
        delta_error = error - prev_error
        # Open only when the imbalance grows without crossing zero (closed at the first step).
        gate = (prev_error * delta_error > 0).float()
        updated_expert_bias = (
            expert_bias + integral_gain * error + derivative_gain * gate * delta_error
        )
        # The gated term breaks the zero mean; a common shift does not change top-k selection.
        updated_expert_bias = updated_expert_bias - updated_expert_bias.mean(dim=-1, keepdim=True)
        return updated_expert_bias, error, gate


def get_zaya1_updated_expert_bias(
    tokens_per_expert: torch.Tensor,
    expert_bias: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ZAYA1-8B expert-bias update. See https://arxiv.org/abs/2605.05365 (Eq. 5).

    One AdamW step on the bias, with torch.optim.AdamW's arithmetic, where the gradient is
    load_share - 1/num_experts and load_share is each expert's share of the global batch's
    assigned tokens. Overloaded experts get a positive gradient, so their bias goes down.

    Args:
        tokens_per_expert (torch.Tensor): Local tokens per expert, [..., num_experts].
        expert_bias (torch.Tensor): The bias for each expert.
        exp_avg (torch.Tensor): AdamW first moment of the bias.
        exp_avg_sq (torch.Tensor): AdamW second moment of the bias.
        step (torch.Tensor): Number of AdamW steps taken so far, [..., 1].
        lr (float): Learning rate.
        beta1 (float): First-moment decay.
        beta2 (float): Second-moment decay.
        eps (float): Added to the denominator.
        weight_decay (float): Decoupled weight decay.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: The updated expert bias,
        first moment, second moment and step count.
    """
    with torch.no_grad():
        # All Reduce Across TPxCPxDP group
        torch.distributed.all_reduce(
            tokens_per_expert,
            group=parallel_state.get_tensor_and_data_parallel_group(with_context_parallel=True),
        )
        # The counts are reduced as exact int64; fp32 holds them exactly below 2**24.
        tokens_per_expert = tokens_per_expert.to(dtype=expert_bias.dtype)
        load_share = tokens_per_expert / tokens_per_expert.sum(dim=-1, keepdim=True)
        grad = load_share - 1.0 / tokens_per_expert.shape[-1]
        step = step + 1
        exp_avg = beta1 * exp_avg + (1 - beta1) * grad
        exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad * grad
        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 - beta2**step
        denom = exp_avg_sq.sqrt() / bias_correction2.sqrt() + eps
        updated_expert_bias = expert_bias * (1 - lr * weight_decay) - (
            lr / bias_correction1
        ) * exp_avg / denom
        return updated_expert_bias, exp_avg, exp_avg_sq, step


def maybe_move_tensor_to_cpu(
    tensor: torch.Tensor, as_numpy: bool = False, record_stream: bool = False
) -> torch.Tensor:
    """Move a tensor to CPU if it is on GPU.
    Args:
        tensor (torch.Tensor): The tensor to move to CPU.
        as_numpy (bool, optional): Whether to convert the tensor to a numpy array.
                                   Defaults to False.
        record_stream (bool, optional): Whether to record the stream of the tensor, to prevent
                                        memory leak when the DtoH data transfer is on a side
                                        stream. Defaults to False.

    Returns:
        torch.Tensor: The tensor moved to CPU.
    """
    if torch.is_tensor(tensor) and tensor.is_cuda:
        cpu_tensor = tensor.to(torch.device("cpu"), non_blocking=True)
        if as_numpy:
            cpu_tensor = cpu_tensor.numpy()
        if record_stream:
            tensor.record_stream(torch.cuda.current_stream())
        tensor = cpu_tensor
    return tensor


def get_moe_layer_wise_logging_tracker() -> dict:
    """Return the moe layer wise tracker."""
    global _MOE_LAYER_WISE_LOGGING_TRACKER
    return _MOE_LAYER_WISE_LOGGING_TRACKER


@internal_api
class RandomSTE(torch.autograd.Function):
    """
    Straight-Through Estimator(STE) function that returns random values
    with different seed for each rank.

    This is used to generate random logits of router for load-balanced benchmark.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returns random logits with rank-specific seed.

        Args:
            logits (torch.Tensor): The logits.

        Returns:
            torch.Tensor: The random logits.
        """
        with get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name()):
            random_logits = logits.clone().normal_()
        return random_logits

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        """
        Backward pass propagates the gradient for logits.

        Args:
            grad_output (torch.Tensor): The gradient output.

        Returns:
            torch.Tensor: The gradient input.
        """
        return grad_output


def apply_random_logits(logits: torch.Tensor) -> torch.Tensor:
    """
    Apply the RandomSTE function to the logits.

    Args:
        logits (torch.Tensor): The logits.

    Returns:
        torch.Tensor: The random logits.
    """
    return RandomSTE.apply(logits)


@internal_api
class RandomSTEShared(torch.autograd.Function):
    """
    Straight-Through Estimator(STE) function that returns random values
    with a shared seed across all ranks.
    When std < 0, caches and reuses values per layer.
    """

    _cache = {}

    @staticmethod
    def forward(ctx, logits, std, layer_number):
        """Forward pass: apply random bias to logits."""
        # Check cache if reuse mode (negative std)
        if std < 0 and layer_number in RandomSTEShared._cache:
            return logits + RandomSTEShared._cache[layer_number]

        # Generate random bias with shared seed across all ranks
        with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
            bias = torch.empty(logits.shape[-1], device=logits.device, dtype=logits.dtype).normal_(
                std=abs(std)
            )

        # Cache if reuse mode
        if std < 0 and layer_number is not None:
            RandomSTEShared._cache[layer_number] = bias

        return logits + bias

    @staticmethod
    def backward(ctx, grad_output):
        """Backward pass: pass through gradients."""
        return grad_output, None, None


def apply_biased_logits(logits, std, layer_number=None):
    """
    Apply random bias to logits. All ranks get the same random values.

    Args:
        logits: Input logits tensor [num_tokens, num_experts]
        std: Standard deviation for random bias. If negative, generate once
             per layer and reuse (using abs(std) as actual std).
        layer_number: Layer number for caching when std is negative.
    """
    logits = apply_random_logits(logits)
    return RandomSTEShared.apply(logits, std, layer_number)


class RouterGatingLinearFunction(torch.autograd.Function):
    """
    Autograd function for router gating linear.
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        router_dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Forward pass of the RouterGatingLinearFunction function.

        Args:
            inp (torch.Tensor): The input tensor.
            weight (torch.Tensor): The weight tensor.
            bias (torch.Tensor): The bias tensor. Could be None.
            router_dtype (torch.dtype): The router dtype.

        Returns:
            torch.Tensor: The output tensor.
        """
        ctx.save_for_backward(inp, weight, bias)
        ctx.router_dtype = router_dtype
        ctx.input_dtype = inp.dtype
        ctx.weight_dtype = weight.dtype
        inp_shape = inp.shape
        inp = inp.view(-1, inp_shape[-1])

        if te_general_gemm is not None and router_dtype != torch.float64:
            # Transformer Engine's fused bias path is not reliable when the router
            # parameters are BF16 and the requested output is FP32. In particular,
            # it can return corrupt values even for an all-zero bias. Compute the
            # GEMM without bias and add it explicitly in the output dtype instead.
            output = te_general_gemm(weight, inp, router_dtype, layout="TN")[0]
            if bias is not None:
                output = output + bias.to(dtype=router_dtype)
        elif bias is None:
            output = torch.mm(inp.to(router_dtype), weight.to(router_dtype).t())
        else:
            output = torch.addmm(
                bias.to(router_dtype), inp.to(router_dtype), weight.to(router_dtype).t()
            )

        output = output.view(*inp_shape[:-1], -1)
        return output

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], None]:
        """
        Backward pass of the RouterGatingLinearFunction function.

        Args:
            grad_output (torch.Tensor): The gradient output.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], None]:
                The gradient input, gradient weight, gradient bias, and None.
        """
        inp, weight, bias = ctx.saved_tensors
        inp_shape = inp.shape
        grad_shape = grad_output.shape
        inp = inp.view(-1, inp_shape[-1])
        grad_output = grad_output.view(-1, grad_shape[-1])

        if te_general_gemm is not None and ctx.router_dtype != torch.float64:
            grad_input = te_general_gemm(
                weight.to(ctx.router_dtype), grad_output, ctx.router_dtype, layout="NN", grad=True
            )
            grad_weight = te_general_gemm(
                inp.to(ctx.router_dtype), grad_output, ctx.router_dtype, layout="NT", grad=True
            )
            grad_input = grad_input[0].to(ctx.input_dtype)
            grad_weight = grad_weight[0].to(ctx.weight_dtype)
        else:
            grad_input = torch.mm(grad_output, weight.to(ctx.router_dtype)).to(ctx.input_dtype)
            grad_weight = torch.mm(grad_output.t(), inp.to(ctx.router_dtype)).to(ctx.weight_dtype)

        grad_bias = grad_output.sum(dim=0).to(bias.dtype) if bias is not None else None
        grad_input = grad_input.view(*inp_shape)
        return grad_input, grad_weight, grad_bias, None


def router_gating_linear(
    inp: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], router_dtype: torch.dtype
) -> torch.Tensor:
    """
    Customized linear layer for router gating.
    This linear layer accepts bfloat16 input and weight, and can return output with router_dtype.
    It can reduce the memory usage by avoiding saving the intermediate high precision tensors.

    Args:
        inp (torch.Tensor): The input tensor.
        weight (torch.Tensor): The weight tensor.
        bias (torch.Tensor): The bias tensor. Could be None.
        router_dtype (torch.dtype): The router dtype.

    Returns:
        torch.Tensor: The output tensor.
    """
    return RouterGatingLinearFunction.apply(inp, weight, bias, router_dtype)


class RouterGatingLinearLBSplitFunction(torch.autograd.Function):
    """RouterGatingLinearFunction with a second copy of the logits for the load-balancing losses
    (`moe_load_balance_detach_router_input`).

    Both outputs hold the same logits. The gradient of the first (routing, combine weights, LM
    loss) reaches the input, the weight and the bias. The gradient of the second (the
    load-balancing losses) reaches only the weight and the bias, so the balancing signal trains
    the router but stops at its input. Same GEMMs as RouterGatingLinearFunction: one forward, and
    in the backward the input gradient from the first output's gradient and the weight gradient
    from the sum of both.
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        router_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, a copy of the logits for the load-balancing losses)."""
        output = RouterGatingLinearFunction.forward(ctx, inp, weight, bias, router_dtype)
        return output, output.clone()

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor, grad_output_load_balance: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], None]:
        """Input gradient from the first output's gradient only, weight and bias gradients from
        the sum of both outputs' gradients."""
        inp, weight, bias = ctx.saved_tensors
        inp_shape = inp.shape
        inp = inp.view(-1, inp_shape[-1])
        grad_output = grad_output.contiguous().view(-1, grad_output.shape[-1])
        grad_output_all = grad_output + grad_output_load_balance.contiguous().view(
            -1, grad_output_load_balance.shape[-1]
        )

        if te_general_gemm is not None and ctx.router_dtype != torch.float64:
            grad_input = te_general_gemm(
                weight.to(ctx.router_dtype), grad_output, ctx.router_dtype, layout="NN", grad=True
            )
            grad_weight = te_general_gemm(
                inp.to(ctx.router_dtype), grad_output_all, ctx.router_dtype, layout="NT", grad=True
            )
            grad_input = grad_input[0].to(ctx.input_dtype)
            grad_weight = grad_weight[0].to(ctx.weight_dtype)
        else:
            grad_input = torch.mm(grad_output, weight.to(ctx.router_dtype)).to(ctx.input_dtype)
            grad_weight = torch.mm(grad_output_all.t(), inp.to(ctx.router_dtype)).to(
                ctx.weight_dtype
            )

        grad_bias = grad_output_all.sum(dim=0).to(bias.dtype) if bias is not None else None
        grad_input = grad_input.view(*inp_shape)
        return grad_input, grad_weight, grad_bias, None


def router_gating_linear_lb_split(
    inp: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], router_dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """router_gating_linear that also returns a copy of the logits for the load-balancing losses,
    whose gradient reaches `weight` and `bias` but not `inp` (RouterGatingLinearLBSplitFunction)."""
    return RouterGatingLinearLBSplitFunction.apply(inp, weight, bias, router_dtype)


def get_align_size_for_quantization(config: TransformerConfig) -> int:
    """Get the alignment size for quantization.

    Args:
        config (TransformerConfig): The configuration.

    Returns:
        int: The alignment size for quantization.
    """
    if config.fp8:
        return get_fp8_align_size(config.fp8_recipe)
    elif config.fp4:
        return get_fp4_align_size(config.fp4_recipe)
    # Only FP8 or FP4 requires padding. Defaults to 0.
    return 0


# TODO(Hepteract): delete the usage of the global parallel_state.
# Initialize process groups with the global parallel_state.
def get_default_pg_collection() -> ProcessGroupCollection:
    """Get the default process groups for MoE.

    Returns:
        ProcessGroupCollection: The default process groups for MoE.
    """
    pg_collection = ProcessGroupCollection()
    pg_collection.ep = parallel_state.get_expert_model_parallel_group()
    pg_collection.tp = parallel_state.get_tensor_model_parallel_group()
    pg_collection.cp = parallel_state.get_context_parallel_group()
    pg_collection.expt_tp = parallel_state.get_expert_tensor_parallel_group()
    pg_collection.expt_dp = parallel_state.get_expert_data_parallel_group()
    pg_collection.tp_ep = parallel_state.get_expert_tensor_and_model_parallel_group()
    pg_collection.tp_cp = parallel_state.get_tensor_and_context_parallel_group()
    pg_collection.tp_dp_cp = parallel_state.get_tensor_and_data_parallel_group(
        with_context_parallel=True
    )
    return pg_collection


class MoECudaGraphPartialCaptureSignal(Exception):
    """
    Used to early-return from a MoE layer forward pass in CUDA graph capture.
    This signal is raised when we are partially capturing the CUDA graph of the MoE layer,
    and the related intermediate tensors are recorded in self.kwargs.
    Call self.get_early_return_outputs() to collect the CUDA graph outputs.
    """

    def __init__(self, moe_layer, return_step: str, **kwargs):
        self.moe_layer = moe_layer
        self.return_step = return_step
        self.kwargs = kwargs

    def get_early_return_outputs(
        self, hidden_states: torch.Tensor, shared_expert_output: torch.Tensor
    ) -> List[torch.Tensor]:
        """
        Get the CUDA graph early return outputs for the MoE layer, including the intermediate
        tensors and the intermediate attributes of the token dispatcher.

        The returned output tensors are in the order of:
        - routed experts path outputs
          - hidden states, probs, and routing map for capturing router
          - hidden states and probs for capturing router and preprocess
        - intermediate attributes of the token dispatcher (if capturing the preprocess step)
        - shared expert path output (if exists)
        """
        if self.return_step == "route":
            # Capturing the router step returns three intermediate tensors:
            # hidden states, routing probabilities, and routing map.
            outputs = [hidden_states, self.kwargs['probs'], self.kwargs['routing_map']]
        elif self.return_step == "preprocess":
            # Capturing the preprocess step returns two intermediate tensors:
            # hidden states and routing probabilities.
            # It also returns the intermediate attributes of the token dispatcher, recorded in
            # "token_dispatcher.cudagraph_attrs".
            outputs = [self.kwargs['hidden_states'], self.kwargs['probs']]
            valid_cudagraph_attrs = []
            for attr_name in self.moe_layer.token_dispatcher.cudagraph_attrs:
                hier_attr_name = attr_name.split('.')
                attr = self.moe_layer.token_dispatcher
                for name in hier_attr_name:
                    attr = getattr(attr, name, None)
                    if attr is None:
                        break
                if isinstance(attr, torch.Tensor):
                    outputs.append(attr)
                    valid_cudagraph_attrs.append(attr_name)
            if self.moe_layer.token_dispatcher.valid_cudagraph_attrs is None:
                self.moe_layer.token_dispatcher.valid_cudagraph_attrs = valid_cudagraph_attrs
            else:
                assert (
                    self.moe_layer.token_dispatcher.valid_cudagraph_attrs == valid_cudagraph_attrs
                ), (
                    "valid_cudagraph_attrs mismatch: "
                    f"{self.moe_layer.token_dispatcher.valid_cudagraph_attrs} != "
                    f"{valid_cudagraph_attrs}"
                )
        # Also return the shared expert output, if it is not None.
        if shared_expert_output is not None:
            outputs.append(shared_expert_output)
        return outputs


@internal_api
@dataclass
class MoECudaGraphTensorStore:
    """Storage for tensors used in CUDA graph replay for MoE layers.

    This dataclass stores intermediate tensors computed during CUDA graph replay
    that need to be resumed from the end of the CUDA graph scope to skip redundant computations.

    Attributes:
        hidden_states (Optional[torch.Tensor]): The hidden states output from the CUDA graph replay.
        probs (Optional[torch.Tensor]): The routing probabilities for each token-expert pair.
        routing_map (Optional[torch.Tensor]): The sparse mapping indicating which experts
            were selected for each token. Used to skip the normal router step.
        shared_expert_output (Optional[torch.Tensor]): The output from shared experts
            computation. Used to skip the normal shared expert computation step.
    """

    hidden_states: Optional[torch.Tensor] = None
    probs: Optional[torch.Tensor] = None
    routing_map: Optional[torch.Tensor] = None
    shared_expert_output: Optional[torch.Tensor] = None

    def is_empty(self) -> bool:
        """Check if the store has any non-None tensors.

        Returns:
            bool: True if all fields are None, False otherwise.
        """
        return all(
            getattr(self, field_name) is None
            for field_name in ['hidden_states', 'probs', 'routing_map', 'shared_expert_output']
        )

    def set(self, **kwargs):
        """Set the tensors in the store from keyword arguments."""
        for field_name, value in kwargs.items():
            assert field_name in [
                'hidden_states',
                'probs',
                'routing_map',
                'shared_expert_output',
            ], f"Invalid field name: {field_name}"
            if value is not None:
                assert isinstance(
                    value, torch.Tensor
                ), f"Value must be a torch.Tensor, got {type(value)} for field {field_name}"
                setattr(self, field_name, value)

    def clear(self):
        """Reset all stored tensors to None."""
        for field_name in ['hidden_states', 'probs', 'routing_map', 'shared_expert_output']:
            setattr(self, field_name, None)


def maybe_skip_or_early_return_by_cudagraph(step_condition):
    """
    Decorator to skip certain codepaths in the MoE layer forward pass in CUDA graph replay,
    or early return from the MoE layer forward pass in CUDA graph capture.

    Args:
        step_condition: The step condition to check. Can be "shared_experts_compute", "route",
        or "preprocess". If "shared_experts_compute", the shared experts computation will be
        skipped in replay if it is in the CUDA graph scope. If "route" or "preprocess", the
        router or preprocess will be skipped in replay if it is in the CUDA graph scope, or
        early return from the MoE layer forward pass if it is in CUDA graph capturing mode.

    Returns:
        A decorator function that wraps the MoE layer forward pass.
    """

    def maybe_raise_signal(moe_layer, **kwargs):
        """
        Check if the MoE layer should early return for CUDA graph capture.
        If so, raise a MoECudaGraphPartialCaptureSignal.
        """
        if (
            moe_layer.config.cuda_graph_impl == "transformer_engine"
            and moe_layer.training
            and is_graph_capturing()
        ):
            if (
                step_condition == "route"
                and CudaGraphScope.moe_router in moe_layer.config.cuda_graph_scope
                and CudaGraphScope.moe_preprocess not in moe_layer.config.cuda_graph_scope
            ):
                raise MoECudaGraphPartialCaptureSignal(moe_layer, "route", **kwargs)
            elif (
                step_condition == "preprocess"
                and CudaGraphScope.moe_preprocess in moe_layer.config.cuda_graph_scope
            ):
                raise MoECudaGraphPartialCaptureSignal(moe_layer, "preprocess", **kwargs)

    def decorator(func):

        @functools.wraps(func)
        def wrapped_func(moe_layer, *args, **kwargs):
            """
            Check if we should skip executing the original function based on the current
            step condition and the tensor store status. If the tensor can be found in the store,
            it indicates that it is already computed by the CUDA graph replay, so we can skip it.
            Otherwise, we execute the original function and check if we should raise a signal to
            early return in CUDA graph capture.
            """

            if moe_layer.config.cuda_graph_impl != "transformer_engine":
                return func(moe_layer, *args, **kwargs)

            # The non-cudagraph codepath just calls the original function.
            if not is_graph_capturing() and moe_layer.cudagraph_tensor_store.is_empty():
                return func(moe_layer, *args, **kwargs)

            assert (
                not is_graph_capturing() or moe_layer.cudagraph_tensor_store.is_empty()
            ), "cudagraph_tensor_store cannot be used when it is capturing cuda graph."
            if step_condition == "shared_experts_compute":
                if moe_layer.cudagraph_tensor_store.shared_expert_output is None:
                    # Don't skip the shared expert computation.
                    shared_expert_output = func(moe_layer, *args, **kwargs)
                else:
                    # Skip the shared expert computation and get value from store.
                    shared_expert_output = moe_layer.cudagraph_tensor_store.shared_expert_output
                return shared_expert_output
            elif step_condition == "route":
                if moe_layer.cudagraph_tensor_store.probs is None:
                    # Don't skip the router.
                    assert (
                        moe_layer.cudagraph_tensor_store.routing_map is None
                    ), "routing_map must be None if probs is None"
                    probs, routing_map = func(moe_layer, *args, **kwargs)

                    # Maybe early return after the router.
                    maybe_raise_signal(moe_layer, probs=probs, routing_map=routing_map)
                else:
                    # Skip the router and get value from store.
                    probs, routing_map = (
                        moe_layer.cudagraph_tensor_store.probs,
                        moe_layer.cudagraph_tensor_store.routing_map,
                    )
                return probs, routing_map
            elif step_condition == "preprocess":
                if (
                    moe_layer.cudagraph_tensor_store.is_empty()
                    or moe_layer.cudagraph_tensor_store.routing_map is not None
                ):
                    # Don't skip the preprocess.
                    hidden_states, probs = func(moe_layer, *args, **kwargs)

                    # Maybe early return after the preprocess.
                    maybe_raise_signal(moe_layer, hidden_states=hidden_states, probs=probs)
                else:
                    # Skip the preprocess and get value from store.
                    assert (
                        moe_layer.cudagraph_tensor_store.hidden_states is not None
                        and moe_layer.cudagraph_tensor_store.probs is not None
                    ), "hidden_states and probs must be given in moe_preprocess cudagraph replay"
                    hidden_states, probs = (
                        moe_layer.cudagraph_tensor_store.hidden_states,
                        moe_layer.cudagraph_tensor_store.probs,
                    )
                return hidden_states, probs

        return wrapped_func

    return decorator
