# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import torch

from megatron.core import num_microbatches_calculator
from megatron.core.fusions.fused_selected_row_linear import selected_row_linear
from megatron.core.jit import jit_fuser
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe import qc_kernels
from megatron.core.transformer.moe.moe_utils import (
    DIRECT_LOAD_BALANCING_LOSS_TYPES,
    LMSTESignalTracker,
    MoEAuxLossAutoScaler,
    ProcessGroupCollection,
    QB_SHIFT_BATCH_STATS,
    QuantileCorrectionMicrobatchPool,
    _load_balance_margin,
    _quantile_correction_delta_bias,
    _quantile_correction_mirror_band,
    _quantile_correction_refined_delta_bias,
    apply_biased_logits,
    apply_random_logits,
    apply_router_token_dropping,
    compute_routing_scores_for_aux_loss,
    direct_load_balancing_loss_func,
    direct_load_balancing_width_sensitivity_loss_func,
    get_capacity,
    get_load_balance_ste_params,
    get_tokens_per_expert_and_token_count,
    load_balance_ste_soft_mask,
    moe_router_eval_selection_ranks,
    moe_router_regular_validation_diagnostics_enabled,
    moe_router_weighting_eval_enabled,
    moe_weighter_routing_eval_enabled,
    moe_metagrad_enabled,
    qb_dual_step_alpha,
    qb_dual_update,
    qb_projection_distillation_loss_func,
    qb_refit_bias,
    qb_selection_lm_ste,
    qb_shift_batch_stats,
    normalized_scores_for_aux_loss,
    quantile_correction_margin_position,
    quantile_correction_pooled_delta_bias,
    save_scalar_sums_to_router_metrics_tracker,
    scalar_constant,
    router_gating_linear,
    router_gating_linear_lb_split,
    save_to_aux_losses_tracker,
    save_to_metagrad_losses_tracker,
    save_to_router_metrics_tracker,
    sinkhorn,
    switch_load_balancing_load_ste_term,
    switch_load_balancing_loss_func,
    topk_selection_with_score_function,
    topk_routing_with_score_function,
    z_loss_func,
)
from megatron.core.transformer.moe.router_replay import RouterReplay
from megatron.core.transformer.transformer_config import TransformerConfig


class QBRefitPassDone(Exception):
    """Raised by the last quantile-balancing router of a layer-by-layer refit pass
    (`moe_qb_layerwise_refit`, megatron/training/qb_refit.py) once its bias is set: the rest of
    the forward pass is not needed."""


class Router(ABC, MegatronModule):
    """Base Router class"""

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        """
        Initialize the Router module.

        Args:
            config (TransformerConfig): Configuration object for the Transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
            is_mtp_layer (bool): Flag indicating if this router is part of an MTP layer.
        """
        super().__init__(config)
        self.config = config
        self.num_experts = self.config.num_moe_experts
        self.moe_aux_loss_func = None
        self.layer_number = None
        self.is_mtp_layer = is_mtp_layer
        self.tp_group = pg_collection.tp
        self.cp_group = pg_collection.cp
        self.tp_cp_group = pg_collection.tp_cp
        self.tp_dp_cp_group = pg_collection.tp_dp_cp
        self.use_separate_weighter = self.config.moe_router_use_separate_weighter
        self.extra_computation_width = self.config.moe_router_extra_computation

        # Initialize the gate weights.
        # TODO: Add support for GPU initialization, which requires updating the golden values.
        self.weight = torch.nn.Parameter(
            torch.empty((self.config.num_moe_experts, self.config.hidden_size), dtype=torch.float32)
        )
        self.weighter_weight = None
        if self.use_separate_weighter:
            self.weighter_weight = torch.nn.Parameter(
                torch.empty(
                    (self.config.num_moe_experts, self.config.hidden_size), dtype=torch.float32
                )
            )
            setattr(self.weight, 'is_split_moe_router_parameter', True)

        self.extra_computation_fc1_weight = None
        self.extra_computation_fc2_weight = None
        if self.extra_computation_width > 0:
            self.extra_computation_fc1_weight = torch.nn.Parameter(
                torch.empty(
                    (self.extra_computation_width, self.config.hidden_size), dtype=torch.float32
                )
            )
            self.extra_computation_fc2_weight = torch.nn.Parameter(
                torch.empty(
                    (self.config.hidden_size, self.extra_computation_width), dtype=torch.float32
                )
            )

        router_has_bias = (
            self.config.moe_router_enable_bias
            if self.use_separate_weighter
            else self.config.add_bias_linear
        )
        if router_has_bias:
            self.bias = torch.nn.Parameter(
                torch.empty((self.config.num_moe_experts), dtype=torch.float32)
            )
            if self.use_separate_weighter:
                setattr(self.bias, 'is_split_moe_router_parameter', True)
        else:
            self.bias = None
        # If calculate per token loss, we need to scale up moe aux loss by the number of tokens.
        # So we need to know if the model is configured to calculate per token loss.
        self.calculate_per_token_loss = self.config.calculate_per_token_loss
        self.reset_parameters()

    def reset_parameters(self):
        """Reset the router parameters."""
        if self.config.perform_initialization:
            if self.use_separate_weighter:
                torch.nn.init.normal_(self.weight, mean=0.0, std=1e-6)
                self.config.init_method(self.weighter_weight)
                if self.config.moe_router_init_identical_to_weighter:
                    with torch.no_grad():
                        self.weight.copy_(self.weighter_weight)
            elif self.config.init_moe_router_zero:
                torch.nn.init.zeros_(self.weight)
            else:
                self.config.init_method(self.weight)
            if self.bias is not None:
                if self.use_separate_weighter:
                    torch.nn.init.zeros_(self.bias)
                else:
                    self.config.init_method(self.bias)
            if self.extra_computation_fc1_weight is not None:
                self.config.init_method(self.extra_computation_fc1_weight)
                self.config.init_method(self.extra_computation_fc2_weight)
        self.weight.data = self.weight.data.to(dtype=self.config.params_dtype)
        setattr(self.weight, 'sequence_parallel', self.config.sequence_parallel)
        if self.weighter_weight is not None:
            self.weighter_weight.data = self.weighter_weight.data.to(
                dtype=self.config.params_dtype
            )
            setattr(self.weighter_weight, 'sequence_parallel', self.config.sequence_parallel)
        if self.extra_computation_fc1_weight is not None:
            self.extra_computation_fc1_weight.data = self.extra_computation_fc1_weight.data.to(
                dtype=self.config.params_dtype
            )
            self.extra_computation_fc2_weight.data = self.extra_computation_fc2_weight.data.to(
                dtype=self.config.params_dtype
            )
            setattr(
                self.extra_computation_fc1_weight,
                'sequence_parallel',
                self.config.sequence_parallel,
            )
            setattr(
                self.extra_computation_fc2_weight,
                'sequence_parallel',
                self.config.sequence_parallel,
            )
        if self.bias is not None:
            self.bias.data = self.bias.data.to(dtype=self.config.params_dtype)
            setattr(self.bias, 'sequence_parallel', self.config.sequence_parallel)

    def _apply_extra_computation(
        self, input: torch.Tensor, detach_parameters: bool = False
    ) -> torch.Tensor:
        """Apply the optional residual bottleneck MLP to the router input."""
        if self.extra_computation_fc1_weight is None:
            return input

        if self.extra_computation_fc1_weight.device.type == 'cpu':
            device = torch.cuda.current_device()
            self.extra_computation_fc1_weight.data = self.extra_computation_fc1_weight.data.to(
                device=device
            )
            self.extra_computation_fc2_weight.data = self.extra_computation_fc2_weight.data.to(
                device=device
            )

        fc1_weight = self.extra_computation_fc1_weight
        fc2_weight = self.extra_computation_fc2_weight
        if detach_parameters:
            fc1_weight = fc1_weight.detach()
            fc2_weight = fc2_weight.detach()

        extra_computation_dtype = input.dtype
        if self.extra_computation_width == 1:
            intermediate = (input * fc1_weight.squeeze(0)).sum(dim=-1, keepdim=True)
        else:
            intermediate = router_gating_linear(
                input, fc1_weight, None, extra_computation_dtype
            )
        intermediate = self.config.activation_func(intermediate)
        if self.extra_computation_width == 1:
            residual = intermediate * fc2_weight.squeeze(-1)
        else:
            residual = router_gating_linear(
                intermediate, fc2_weight, None, extra_computation_dtype
            )
        return input + residual

    def gating(self, input: torch.Tensor, load_balance_copy: bool = False):
        """Forward pass of the router gate.

        Args:
            input (torch.Tensor): Input tensor.
            load_balance_copy (bool): Also return a copy of the logits for the load-balancing
                losses, whose gradient reaches the router weights but not `input`
                (`moe_load_balance_detach_router_input`).

        Returns:
            torch.Tensor: Logits tensor, or (logits, the load-balancing copy) with
                `load_balance_copy`.
        """
        if self.weight.device.type == 'cpu':
            # move weights to GPU
            self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
        if self.bias is not None and self.bias.device.type == 'cpu':
            self.bias.data = self.bias.data.to(device=torch.cuda.current_device())

        # Convert to specified datatype for routing computation if enabled
        router_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            router_dtype = torch.float64
        input = self._apply_extra_computation(input)
        if load_balance_copy:
            return router_gating_linear_lb_split(input, self.weight, self.bias, router_dtype)
        logits = router_gating_linear(input, self.weight, self.bias, router_dtype)
        return logits

    def weighting(self, input: torch.Tensor):
        """Return bias-free split-weighter logits."""
        if self.weighter_weight.device.type == 'cpu':
            self.weighter_weight.data = self.weighter_weight.data.to(
                device=torch.cuda.current_device()
            )

        weighter_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            weighter_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            weighter_dtype = torch.float64
        return router_gating_linear(input, self.weighter_weight, None, weighter_dtype)

    def selected_weighting(self, input: torch.Tensor, indices: torch.Tensor):
        """Return split-weighter logits only for each token's selected experts."""
        if self.weighter_weight.device.type == 'cpu':
            self.weighter_weight.data = self.weighter_weight.data.to(
                device=torch.cuda.current_device()
            )

        weighter_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            weighter_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            weighter_dtype = torch.float64
        return selected_row_linear(input, self.weighter_weight, indices, weighter_dtype)

    @abstractmethod
    def routing(self, logits: torch.Tensor):
        """Routing function.

        Args:
            logits (torch.Tensor): Logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mapping.
        """
        raise NotImplementedError("Routing function not implemented.")

    @abstractmethod
    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        raise NotImplementedError("Forward function not implemented.")

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the router."""
        self.layer_number = layer_number

    def prepare_input(self, input: torch.Tensor) -> torch.Tensor:
        """Prepare the representation shared by the router and experts."""
        return input


class TopKRouter(Router):
    """Route each token to the top-k experts.

    The workflow of TopKRouter is as follows:
    (1) Calculate the logits by the router gating network.
    (2) Calculate the routing probabilities and map for top-k selection with score function.
    (3) [Optional] Apply token dropping to top-k expert selection.
    (4) [Optional] Apply the auxiliary load balancing loss for the given scores and routing map.

    Naming convention:
        logits: The output logits by the router gating network.
        scores: The scores after score function used to select the experts and calculate aux loss.
        probs: The topk weights used to combined the experts' outputs.
        routing_map: The masked routing map between tokens and experts.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
            is_mtp_layer (bool): Flag indicating if this router is part of an MTP layer.
        """
        super().__init__(config=config, pg_collection=pg_collection, is_mtp_layer=is_mtp_layer)
        self.topk = self.config.moe_router_topk
        self.routing_type = self.config.moe_router_load_balancing_type
        self.score_function = self.config.moe_router_score_function
        self.router_selection_activation = self.config.moe_router_selection_activation
        self.weighter_activation = self.config.moe_weighter_activation
        self.input_jitter = None

        self.enable_expert_bias = self.config.moe_router_enable_expert_bias
        # Constant selection bias -b from `moe_router_init_bias_path`, loaded in set_layer_number.
        # A plain tensor, not a buffer: Float16Module would cast a buffer to bf16, and it is
        # reloaded from the file on every start, so it stays out of checkpoints.
        self.init_selection_bias = None
        # Loss-Free Balancing's softmax gate: the expert bias is added to softmax probabilities.
        self.expert_bias_post_softmax = (
            self.enable_expert_bias
            and self.config.moe_router_expert_bias_post_softmax
            and not self.use_separate_weighter
        )
        if self.enable_expert_bias:
            self.register_buffer(
                'local_tokens_per_expert',
                torch.zeros(
                    self.config.num_moe_experts,
                    # Keep token counts exact through accumulation and cross-rank reduction.
                    # Float16Module leaves integer buffers in their original dtype.
                    dtype=torch.int64,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            self.register_buffer(
                'expert_bias',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
            if self.config.moe_router_bias_update_type == "id":
                # ID Balancing's derivative term needs the previous global batch's load error.
                self.register_buffer(
                    'expert_bias_prev_error',
                    torch.zeros(
                        self.config.num_moe_experts,
                        dtype=torch.float32,
                        device=torch.cuda.current_device(),
                    ),
                )
            if self.config.moe_router_bias_update_type == "zaya1":
                # ZAYA1's bias AdamW state: first and second moments, and the step count.
                for name, size in (
                    ('expert_bias_exp_avg', self.config.num_moe_experts),
                    ('expert_bias_exp_avg_sq', self.config.num_moe_experts),
                    ('expert_bias_adam_step', 1),
                ):
                    self.register_buffer(
                        name,
                        torch.zeros(size, dtype=torch.float32, device=torch.cuda.current_device()),
                    )
        else:
            self.local_tokens_per_expert = None
            self.expert_bias = None

        # Initialize global tokens per expert for global aux loss
        if self.get_aux_loss_coeff("global_aux_loss") > 0:
            self.register_buffer(
                'global_tokens_per_expert',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            self.register_buffer(
                'ga_steps',
                torch.tensor(0, dtype=torch.float32, device=torch.cuda.current_device()),
                persistent=False,
            )
        else:
            self.global_tokens_per_expert = None
            self.ga_steps = None

        # Quantile balancing replaces the aux loss with a per-expert bias `qb_beta`.
        # `qb_beta_accum`/`qb_beta_count` collect microbatch quantiles for the global-batch update.
        if self.routing_type == "quantile_balancing":
            # `moe_additional_aux_loss_coeff` asks for an aux loss on top of quantile balancing.
            assert (
                getattr(self.config, "moe_additional_aux_loss_coeff", 0.0) > 0
                or not self.is_aux_loss_enabled()
            ), (
                "Quantile balancing handles load balance via the bias update; "
                "aux losses must be disabled (set moe_aux_loss_coeff to 0)."
            )
            self.register_buffer(
                'qb_beta',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
            self.register_buffer(
                'qb_beta_accum',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            self.register_buffer(
                'qb_beta_count',
                torch.zeros((), dtype=torch.long, device=torch.cuda.current_device()),
                persistent=False,
            )
        else:
            self.qb_beta = None
            self.qb_beta_accum = None
            self.qb_beta_count = None
        # With a global quantile estimator, QB keeps the step's margins (one [tokens, experts]
        # tensor per microbatch) until finalize pools them over the data-parallel group.
        self.qb_margin_buffer = []
        # Forced QB calibration (megatron/training/qb_force.py), None in normal runs. "record": every
        # forward keeps its QB scores in qb_force_buffer; "count": every forward adds its
        # selections to qb_force_counts. Router metrics are not tracked while it is set.
        self.qb_force_mode = None
        self.qb_force_buffer = []
        self.qb_force_counts = None
        # IQB sweep: when a list, every quantile-balancing forward appends each token's score mass on
        # its selected experts over its top-k score mass (1 = the router's own top-k), batch-major.
        self.qb_mass_record = None
        # Per-step refits of the QB bias (megatron/training/qb_refit.py). While qb_force_mode is
        # "refit" (a layer-by-layer refit pass, `moe_qb_layerwise_refit`), `qb_refit_pass` holds
        # the pass's settings: the data-parallel group the quantiles pool over, the sequences in
        # the pass and how many of them (the first) are the step's own batch, and whether this
        # router is the pass's last. `qb_refit_stats` keeps what the last refit measured.
        self.qb_refit_pass = None
        self.qb_refit_stats = None
        # `moe_qb_stored_inputs`: the bias update scores the router inputs of the last N training
        # micro-batches with the current weights. They are kept in a ring buffer [N, tokens,
        # hidden], allocated at the first store; `qb_inputs_stored` counts the stores.
        self.qb_stored_inputs = (
            getattr(self.config, "moe_qb_stored_inputs", 0)
            if self.routing_type == "quantile_balancing"
            else 0
        )
        self.qb_input_store = None
        self.qb_inputs_stored = 0
        self.qb_on_scores = (
            self.routing_type == "quantile_balancing"
            and self.config.moe_router_quantile_balancing_on_scores
            and not self.use_separate_weighter
        )

        # QC + QB (`quantile_correction_qb_routing`): the bias the router routes with. Finalize adds
        # each step's delta_b of the biased scores to it (QB's update). The buffer keeps each
        # training forward's (biased margin scores, actual routing map, delta_b or None) until
        # finalize takes the step's delta_b from them.
        if getattr(self.config, "quantile_correction_qb_routing", False):
            self.register_buffer(
                'qc_routing_bias',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
        else:
            self.qc_routing_bias = None
        self.qc_routing_buffer = []

        # Per-expert noise deadband (`moe_lb_deadband_noise_z`): moving averages of each expert's
        # load and of its variance. A negative variance marks averages that haven't started.
        if getattr(self.config, "moe_lb_deadband_noise_z", 0.0) > 0:
            self.register_buffer(
                'lb_deadband_load_mean',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
            self.register_buffer(
                'lb_deadband_load_var',
                torch.full(
                    (self.config.num_moe_experts,),
                    -1.0,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
        else:
            self.lb_deadband_load_mean = None
            self.lb_deadband_load_var = None

        # Learnable routing biases (selection-only or routing-weight variants).
        self.learnable_bias_type = getattr(self.config, "moe_learnable_bias_type", "none")
        self.lm_loss_ste = getattr(self.config, "moe_lm_loss_ste", False)
        self.learnable_expert_biases = None
        self.learnable_bias_weight = None
        self._per_token_bias = None
        self._per_token_bias_for_load_balance = None
        self.bias_adder_weight = None
        self.bias_adder_norm = None
        self._bias_adder_input_for_load_balance = None
        self._bias_adder_logits_for_load_balance = None
        self._quantile_correction_delta_bias_cache = None
        # (margin, valid_tokens, routing_map) of that delta_b, when the loss can reuse the margins.
        self._quantile_correction_margin_cache = None
        # (global tokens per expert, routing_map) when quantile correction's delta_b already
        # summed the loss's tokens per expert over the load-balancing group. With the micro-batch
        # pool: the pool's mean tokens per expert per micro-batch.
        self._lb_tokens_per_expert_cache = None
        # `moe_load_balance_detach_router_input`: this forward's copy of the router logits for the
        # load-balancing losses (its gradient trains the router but stops at the router input).
        # None otherwise, and outside a training forward.
        self._detached_input_logits_for_load_balance = None
        # `quantile_correction_microbatch_pool`: quantile correction's running pool over the
        # micro-batches of the current step, emptied after every step
        # (`reset_quantile_correction_microbatch_pool`).
        self.qc_microbatch_pool = (
            QuantileCorrectionMicrobatchPool()
            if getattr(self.config, "quantile_correction_microbatch_pool", False)
            else None
        )
        if self.learnable_bias_type != "none":
            assert self.learnable_bias_type in (
                "expert_bias",
                "per_token_bias",
                "per_token_expert_bias",
                "expert_bias_weight",
                "per_token_bias_weight",
                "bias_adder_joint",
                "bias_adder_balance_only",
            ), (
                f"Invalid moe_learnable_bias_type: {self.learnable_bias_type}"
            )
            assert not self.enable_expert_bias, (
                "learnable routing biases cannot be combined with moe_router_enable_expert_bias"
            )
            assert not self.config.moe_router_fusion, (
                "learnable routing biases are not supported with moe_router_fusion"
            )
        if self.learnable_bias_type in (
            "expert_bias",
            "per_token_expert_bias",
            "expert_bias_weight",
        ):
            self.learnable_expert_biases = torch.nn.Parameter(
                torch.zeros(self.config.num_moe_experts, dtype=torch.float32)
            )
            setattr(self.learnable_expert_biases, 'is_moe_learnable_bias_parameter', True)
        if self.learnable_bias_type in (
            "per_token_bias",
            "per_token_expert_bias",
            "per_token_bias_weight",
        ):
            self.learnable_bias_weight = torch.nn.Parameter(
                torch.empty(
                    (self.config.num_moe_experts, self.config.hidden_size), dtype=torch.float32
                )
            )
            torch.nn.init.zeros_(self.learnable_bias_weight)
            # if self.config.perform_initialization:
            #     self.config.init_method(self.learnable_bias_weight)
            self.learnable_bias_weight.data = self.learnable_bias_weight.data.to(
                dtype=self.config.params_dtype
            )
            setattr(self.learnable_bias_weight, 'sequence_parallel', self.config.sequence_parallel)
            setattr(self.learnable_bias_weight, 'is_moe_learnable_bias_parameter', True)
        if self._uses_bias_adder():
            self.bias_adder_weight = torch.nn.Parameter(
                torch.zeros(
                    (self.config.hidden_size, self.config.hidden_size),
                    dtype=self.config.params_dtype,
                )
            )
            setattr(self.bias_adder_weight, 'sequence_parallel', self.config.sequence_parallel)
            if self.learnable_bias_type == "bias_adder_balance_only":
                setattr(self.bias_adder_weight, 'is_moe_aux_only_parameter', True)

            norm_cls = (
                torch.nn.RMSNorm
                if self.config.normalization == "RMSNorm"
                else torch.nn.LayerNorm
            )
            self.bias_adder_norm = norm_cls(
                self.config.hidden_size,
                eps=self.config.layernorm_epsilon,
                elementwise_affine=False,
            )

        self.router_replay = None
        if self.config.moe_enable_routing_replay:
            self.router_replay = RouterReplay()

    def set_layer_number(self, layer_number: int):
        """Set the layer number; with `moe_router_init_bias_path`, also load this layer's bias."""
        super().set_layer_number(layer_number)
        path = getattr(self.config, "moe_router_init_bias_path", None)
        if path:
            saved = torch.load(path, map_location="cpu")
            row = list(saved["qb_beta_layer_numbers"]).index(layer_number)
            bias = saved["qb_beta"][row].to(
                dtype=torch.float32, device=torch.cuda.current_device()
            )
            # Top-k on logits - b, i.e. the selection bias -b, with b centered per layer.
            self.init_selection_bias = -(bias - bias.mean())

    def _maintain_float32_expert_bias(self):
        """
        Maintain the expert bias in float32.

        When using bf16/fp16, the expert bias gets converted to lower precision in Float16Module.
        We keep it in float32 to avoid routing errors when updating the expert_bias.
        """
        if hasattr(self, 'expert_bias') and self.expert_bias is not None:
            if self.expert_bias.dtype != torch.float32:
                self.expert_bias.data = self.expert_bias.data.to(torch.float32)
        if hasattr(self, 'expert_bias_prev_error'):
            if self.expert_bias_prev_error.dtype != torch.float32:
                self.expert_bias_prev_error.data = self.expert_bias_prev_error.data.to(
                    torch.float32
                )
        if hasattr(self, 'qb_beta') and self.qb_beta is not None:
            if self.qb_beta.dtype != torch.float32:
                self.qb_beta.data = self.qb_beta.data.to(torch.float32)
        if hasattr(self, 'qb_beta_accum') and self.qb_beta_accum is not None:
            if self.qb_beta_accum.dtype != torch.float32:
                self.qb_beta_accum.data = self.qb_beta_accum.data.to(torch.float32)
        for name in (
            'qc_routing_bias',
            'lb_deadband_load_mean',
            'lb_deadband_load_var',
            'expert_bias_exp_avg',
            'expert_bias_exp_avg_sq',
            'expert_bias_adam_step',
        ):
            buf = getattr(self, name, None)
            if buf is not None and buf.dtype != torch.float32:
                buf.data = buf.data.to(torch.float32)

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mask.
        """

        def _sinkhorn_activation(logits):
            if self.topk == 1:
                logits = torch.sigmoid(logits)
            else:  # k > 1
                logits = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            return logits

        assert self.config.moe_aux_loss_coeff == 0, "Sinkhorn routing does not support aux loss."
        if self.training:
            with torch.no_grad():
                norm_logits = sinkhorn(
                    logits.to(dtype=torch.float32)
                )  # explicit fp32 conversion for stability
                _, indices = torch.topk(norm_logits, k=self.topk, dim=1)
            logits = _sinkhorn_activation(logits)
        else:
            logits = _sinkhorn_activation(logits)
            _, indices = torch.topk(logits, k=self.topk, dim=1)
        map = torch.zeros_like(logits).int().scatter(1, indices, 1).bool()
        scores = logits * map
        return scores, map

    def quantile_balancing(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply quantile-balancing (QB) routing to the logits tensor."""
        assert (
            not self.config.moe_router_fusion
        ), "Quantile balancing routing does not support moe_router_fusion."
        assert (
            self.config.moe_router_num_groups is None and self.config.moe_router_group_topk is None
        ), "Quantile balancing routing does not support group-limited routing."

        local_num_tokens = logits.shape[0]
        gather_group = self.tp_cp_group
        gather_size = gather_group.size() if gather_group is not None else 1
        # With a per-step refit (qb_refit.py) the bias update does not use the forward's scores.
        should_update_beta = (
            self.training and torch.is_grad_enabled() and not self._qb_refits_bias()
        )

        with torch.no_grad():
            logits_fp32 = logits.detach().to(dtype=torch.float32)

            if gather_size > 1:
                full_logits = torch.empty(
                    (local_num_tokens * gather_size, self.config.num_moe_experts),
                    dtype=logits_fp32.dtype,
                    device=logits_fp32.device,
                )
                torch.distributed.all_gather_into_tensor(
                    full_logits, logits_fp32.contiguous(), group=gather_group
                )
                gather_rank = torch.distributed.get_rank(group=gather_group)
            else:
                full_logits = logits_fp32
                gather_rank = 0

            qb_scores = (
                self._compute_selection_scores(full_logits) if self.qb_on_scores else full_logits
            )
            if self.init_selection_bias is not None and not self.qb_on_scores:
                qb_scores = qb_scores + self.init_selection_bias
            if self.qb_force_mode == "refit":
                full_indices = self._qb_refit_and_select(qb_scores)
            else:
                full_indices = self._qb_select_and_record(qb_scores, should_update_beta)
            if self.qb_force_mode == "record":
                self.qb_force_buffer.append(qb_scores.clone())

            if gather_size > 1:
                indices = full_indices[
                    gather_rank * local_num_tokens : (gather_rank + 1) * local_num_tokens
                ].contiguous()
            else:
                indices = full_indices

        probs, routing_map = topk_routing_with_score_function(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            fused=self.config.moe_router_fusion,
            precomputed_indices=indices,
        )
        if self.qb_force_mode == "count":
            self.qb_force_counts += routing_map.sum(dim=0)
        return probs, routing_map

    def qc_qb_routing(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """QC + QB routing (`quantile_correction_qb_routing`): each token's top-k of the scores QC
        takes its margins on plus `qc_routing_bias`, the quantile-balancing bias. The combine
        weights are the unbiased ones, as with quantile balancing."""
        with torch.no_grad():
            if getattr(self.config, "quantile_correction_post_margin", False):
                _, margin_scores = compute_routing_scores_for_aux_loss(
                    logits, self.topk, self.score_function
                )
            else:
                margin_scores = logits.float()
            indices = (margin_scores + self.qc_routing_bias).topk(self.topk, dim=-1).indices
        return topk_routing_with_score_function(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            fused=self.config.moe_router_fusion,
            precomputed_indices=indices,
        )

    def _qc_qb_counts_post_bias(self) -> bool:
        """QC + QB routing whose QC counts the actual, biased selection
        (`moe_load_balance_bias_counting` "post_bias")."""
        return (
            self.qc_routing_bias is not None
            and getattr(self.config, "moe_load_balance_bias_counting", "default") == "post_bias"
        )

    def _qb_select_and_record(self, scores: torch.Tensor, update_beta: bool) -> torch.Tensor:
        """Top-k on `scores - qb_beta`; in training, also record what the bias update needs.

        The legacy estimator accumulates this batch's own quantile. "histogram" and "exact" keep
        the margins, so that finalize can take the quantile of the global batch; with
        `moe_quantile_bias_iterations` > 1 they keep the scores instead, because finalize
        re-routes the batch for every further step.
        """
        if self.config.moe_quantile_estimator == "legacy":
            indices, beta_local = qb_dual_update(
                scores, self.topk, self.qb_beta, update_beta=update_beta
            )
            if update_beta:
                self.qb_beta_accum.add_(beta_local)
                self.qb_beta_count.add_(1)
            return indices
        indices, margins = qb_dual_update(
            scores, self.topk, self.qb_beta, update_beta=update_beta, return_margins=True
        )
        if update_beta:
            if self.config.moe_quantile_bias_iterations > 1:
                self.qb_margin_buffer.append(scores.clone())
            else:
                self.qb_margin_buffer.append(margins)
        return indices

    def _qb_refits_bias(self) -> bool:
        """Whether a per-step refit sets the QB bias instead of the update on the forward's scores
        (`moe_qb_layerwise_refit` or `moe_qb_stored_inputs`, megatron/training/qb_refit.py)."""
        return bool(getattr(self.config, "moe_qb_layerwise_refit", False)) or self.qb_stored_inputs > 0

    def _qb_refit_and_select(self, scores: torch.Tensor) -> torch.Tensor:
        """In a layer-by-layer refit pass (`moe_qb_layerwise_refit`): QB's per-step update on the
        pass's scores at this layer (`qb_refit_bias`: `moe_quantile_bias_iterations` dual steps
        from the current bias, quantiles pooled over the data-parallel group), set as the bias,
        then the pass's top-k under the new bias (the same selection as `qb_dual_update`), which
        the later layers' inputs follow. Records the selections per expert under the old and the
        new bias, and under the new bias for the step's own batch alone (`qb_refit_stats`). The
        pass's last router raises QBRefitPassDone after that."""
        settings = self.qb_refit_pass
        config = self.config
        old = self.qb_beta.detach().clone()
        new, start, rms = qb_refit_bias(
            scores,
            old,
            self.topk,
            settings["group"],
            config.moe_quantile_estimator,
            config.moe_quantile_bias_iterations,
            ema=config.moe_router_quantile_balancing_ema,
            num_bins=config.moe_quantile_histogram_bins,
            value_range_fn=self.qb_histogram_value_range,
        )
        self.save_bias_update_metrics(old, new)
        self.qb_beta.copy_(new)
        indices, _ = qb_dual_update(scores, self.topk, self.qb_beta, update_beta=False)
        num_experts = scores.size(1)
        fit = torch.bincount(indices.reshape(-1), minlength=num_experts)
        # Rows are [sequence position, sequence]: the step's own sequences are the first ones.
        sequences, own = settings["sequences"], settings["own_sequences"]
        if own < sequences and indices.size(0) % sequences == 0:
            own_indices = indices.reshape(-1, sequences, self.topk)[:, :own]
            fit_own = torch.bincount(own_indices.reshape(-1), minlength=num_experts)
        else:
            fit_own = fit
        self.qb_refit_stats = {"counts": torch.stack([start, fit, fit_own]), "rms": rms}
        if settings["last"]:
            raise QBRefitPassDone()
        return indices

    def _qb_store_input(self, input: torch.Tensor) -> None:
        """`moe_qb_stored_inputs`: keep this training micro-batch's router input (what `gating`
        gets) in the ring buffer, over the oldest one."""
        rows = input.detach().reshape(-1, input.size(-1))
        if self.qb_input_store is None:
            self.qb_input_store = torch.empty(
                (self.qb_stored_inputs, rows.size(0), rows.size(1)),
                dtype=rows.dtype,
                device=rows.device,
            )
        self.qb_input_store[self.qb_inputs_stored % self.qb_stored_inputs].copy_(rows)
        self.qb_inputs_stored += 1

    def qb_refit_from_stored_inputs(self, group) -> None:
        """`moe_qb_stored_inputs` (called by finalize_model_grads in place of QB's update on the
        step's scores): score every kept router input (the last N training micro-batches, this
        step's included) with the current router weights, as the forward does, and take QB's
        per-step update on them pooled (`qb_refit_bias`). The inputs of earlier steps are stale:
        they came from the earlier layers with their weights and biases at that step. Records
        the selections per expert under the old and the new bias, and under the new bias for this
        step's inputs and for the oldest kept ones (`qb_refit_stats`)."""
        config = self.config
        capacity = self.qb_input_store.size(0)
        kept = min(self.qb_inputs_stored, capacity)
        tokens = self.qb_input_store.size(1)
        num_experts = config.num_moe_experts
        newest = (self.qb_inputs_stored - 1) % capacity
        oldest = (self.qb_inputs_stored - kept) % capacity
        with torch.no_grad():
            scores = torch.empty(
                (kept * tokens, num_experts), dtype=torch.float32, device=self.qb_input_store.device
            )
            for slot in range(kept):
                logits = self.gating(self.qb_input_store[slot])
                rows = scores[slot * tokens : (slot + 1) * tokens]
                if self.qb_on_scores:
                    rows.copy_(self._compute_selection_scores(logits))
                else:
                    rows.copy_(logits)
                    if self.init_selection_bias is not None:
                        rows.add_(self.init_selection_bias)
                del logits
            old = self.qb_beta.detach().clone()
            new, start, rms = qb_refit_bias(
                scores,
                old,
                self.topk,
                group,
                config.moe_quantile_estimator,
                config.moe_quantile_bias_iterations,
                ema=config.moe_router_quantile_balancing_ema,
                num_bins=config.moe_quantile_histogram_bins,
                value_range_fn=self.qb_histogram_value_range,
            )
            _, top = qb_dual_step_alpha(scores, new, self.topk, with_indices=True)
            slot_of_row = torch.arange(kept * tokens, device=top.device) // tokens
            per_slot = torch.bincount(
                (slot_of_row.unsqueeze(1) * num_experts + top).reshape(-1),
                minlength=kept * num_experts,
            ).view(kept, num_experts)
            del scores, top, slot_of_row
            self.save_bias_update_metrics(old, new)
            self.qb_beta.copy_(new)
            self.qb_refit_stats = {
                "counts": torch.stack([start, per_slot.sum(dim=0), per_slot[newest], per_slot[oldest]]),
                "rms": rms,
                "batches": kept,
            }

    def qb_histogram_value_range(self, beta: Optional[torch.Tensor] = None):
        """Kimi K3's histogram range for sigmoid scores, or None (use each expert's min/max).

        With scores in (0, 1), every margin `s - alpha` lies in [min(beta) - 1, max(beta) + 1],
        because the cutoff alpha is itself some expert's score minus its bias. `beta` is the bias
        the margins were taken with, `qb_beta` by default.
        """
        if self.use_separate_weighter:
            score_function = self.router_selection_activation
        else:
            score_function = self.score_function if self.qb_on_scores else None
        if score_function != "sigmoid":
            return None
        beta = (self.qb_beta if beta is None else beta).float()
        return (beta.min() - 1.0, beta.max() + 1.0)

    def split_quantile_balancing(
        self, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select split-router experts with the quantile-balancing bias.

        Unlike :meth:`quantile_balancing`, this returns only the router's hard assignment;
        the separate weighter supplies the combine weights in ``routing``.
        """
        assert (
            not self.config.moe_router_fusion
        ), "Quantile balancing routing does not support moe_router_fusion."
        assert (
            self.config.moe_router_num_groups is None and self.config.moe_router_group_topk is None
        ), "Quantile balancing routing does not support group-limited routing."

        selection_scores = self._compute_selection_scores(logits)
        local_num_tokens = selection_scores.shape[0]
        gather_group = self.tp_cp_group
        gather_size = gather_group.size() if gather_group is not None else 1
        should_update_beta = self.training and torch.is_grad_enabled()

        with torch.no_grad():
            scores_fp32 = selection_scores.detach().to(dtype=torch.float32)

            if gather_size > 1:
                full_scores = torch.empty(
                    (local_num_tokens * gather_size, self.config.num_moe_experts),
                    dtype=scores_fp32.dtype,
                    device=scores_fp32.device,
                )
                torch.distributed.all_gather_into_tensor(
                    full_scores, scores_fp32.contiguous(), group=gather_group
                )
                gather_rank = torch.distributed.get_rank(group=gather_group)
            else:
                full_scores = scores_fp32
                gather_rank = 0

            full_indices = self._qb_select_and_record(full_scores, should_update_beta)

            if gather_size > 1:
                indices = full_indices[
                    gather_rank * local_num_tokens : (gather_rank + 1) * local_num_tokens
                ].contiguous()
            else:
                indices = full_indices

            routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, indices, True)

        return selection_scores, routing_map, indices

    def get_aux_loss_coeff(self, aux_loss_type: str) -> float:
        """Return the aux loss coeff for the given auxiliary loss type.
        If the auxiliary loss type is not found, return 0.0, except for "aux_loss", which then
        returns `moe_additional_aux_loss_coeff` (0.0 unless set).
        """
        if isinstance(self.routing_type, str):
            if self.routing_type == aux_loss_type:
                return self.config.moe_aux_loss_coeff
        if isinstance(self.routing_type, list):
            try:
                idx = self.routing_type.index(aux_loss_type)
                return self.config.moe_aux_loss_coeff[idx]
            except ValueError:
                pass
        if aux_loss_type == "aux_loss":
            # The aux loss on top of another load-balancing type (e.g. quantile balancing + aux).
            return getattr(self.config, "moe_additional_aux_loss_coeff", 0.0)
        return 0.0

    def has_aux_loss_type(self, aux_loss_type: str) -> bool:
        """Return whether the given auxiliary loss type is configured."""
        if isinstance(self.routing_type, str):
            return self.routing_type == aux_loss_type
        if isinstance(self.routing_type, list):
            return aux_loss_type in self.routing_type
        return False

    def _metagrad_tracks(self, name: str) -> bool:
        if not moe_metagrad_enabled(self.config):
            return False
        metagrad_params = getattr(self.config, "metagrad_params", "none")
        if name == "width":
            return metagrad_params in ("width", "width_and_coeff")
        if name == "coeff":
            return metagrad_params in ("coeff", "width_and_coeff")
        return False

    def is_aux_loss_enabled(self) -> bool:
        """Check if the auxiliary loss is enabled."""
        aux_loss_types = (
            "aux_loss",
            "seq_aux_loss",
            "global_aux_loss",
            "qb_projection_distillation",
        ) + DIRECT_LOAD_BALANCING_LOSS_TYPES
        for aux_loss_type in aux_loss_types:
            if self.get_aux_loss_coeff(aux_loss_type) > 0:
                return True
            if self._metagrad_tracks("coeff") and self.has_aux_loss_type(aux_loss_type):
                return True
        return False

    def _lb_deadband_weights(self, tokens_per_expert: torch.Tensor) -> Optional[torch.Tensor]:
        """Per-expert weights of the load-balancing push from the deadband: 0 inside it, else 1.

        `tokens_per_expert` are the load-balancing batch's loads n_e, with mean q. The fixed
        deadband (`moe_lb_deadband_vio`) silences |n_e - q| < vio * q; the noise deadband
        (`moe_lb_deadband_noise_z`) silences |n_e - q| < z * sigma_e and then adds the batch to
        each expert's moving averages. With `moe_lb_deadband_rescale` the weight outside the
        deadband is sum_e |n_e - q| / sum_{e outside} |n_e - q| instead of 1, so the total push is
        the one without the deadband. None when no deadband is set.
        """
        vio = getattr(self.config, "moe_lb_deadband_vio", 0.0)
        noise_z = getattr(self.config, "moe_lb_deadband_noise_z", 0.0)
        if vio <= 0.0 and noise_z <= 0.0:
            return None
        with torch.no_grad():
            load = tokens_per_expert.float()
            fair = load.mean()
            error = (load - fair).abs()
            if vio > 0.0:
                active = error >= vio * fair
            else:
                mean, var = self.lb_deadband_load_mean, self.lb_deadband_load_var
                # First batch: start from a balanced expert with sampling noise only (mean q, var q).
                start = var < 0
                mean.copy_(torch.where(start, fair, mean))
                var.copy_(torch.where(start, fair, var))
                active = error >= noise_z * var.sqrt()
                # Exponentially weighted mean and variance (Finch 2009, incremental form).
                alpha = 1.0 - self.config.moe_lb_deadband_noise_ema_decay
                diff = load - mean
                mean.add_(alpha * diff)
                var.copy_((1.0 - alpha) * (var + alpha * diff * diff))
            weights = active.float()
            if getattr(self.config, "moe_lb_deadband_rescale", False):
                kept = (error * weights).sum().clamp(min=1e-12)
                weights = torch.where(active, error.sum() / kept, torch.zeros_like(weights))
            return weights

    def _apply_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: torch.Tensor,
        with_padding_mask: bool = False,
        logits: Optional[torch.Tensor] = None,
    ):
        """Apply the auxiliary loss for the given scores and routing map.

        With `moe_aux_loss_load_ste`, `logits` (the logits the scores and routing map come from)
        carry the STE margins of the load term."""
        aux_loss_coeff = self.get_aux_loss_coeff("aux_loss")
        if aux_loss_coeff == 0:
            return probs

        use_global_lb = getattr(self.config, "moe_use_global_lb", False)
        reduce_group = self.tp_dp_cp_group if use_global_lb else self.tp_cp_group

        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=reduce_group,
                topk=self.topk,
                with_padding_mask=with_padding_mask,
            )
        )
        lb_weights = self._lb_deadband_weights(global_tokens_per_expert)
        if lb_weights is not None:
            # Scale each expert's deviation from the mean load; a silenced expert gets the mean
            # load, the coefficient of a balanced expert.
            loads = global_tokens_per_expert.float()
            fair = loads.mean()
            global_tokens_per_expert = fair + lb_weights * (loads - fair)

        aux_loss = switch_load_balancing_loss_func(
            probs=scores_for_aux_loss,
            tokens_per_expert=global_tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=aux_loss_coeff,
            fused=self.config.moe_router_fusion,
        )
        if getattr(self.config, "moe_aux_loss_load_ste", False):
            load_balance_ste_type, load_balance_ste_width, load_balance_tanh_ste_slope = (
                get_load_balance_ste_params(self.config)
            )
            aux_loss = aux_loss + switch_load_balancing_load_ste_term(
                probs=scores_for_aux_loss,
                logits=logits,
                routing_map=routing_map,
                tokens_per_expert=global_tokens_per_expert,
                total_num_tokens=total_num_tokens,
                topk=self.topk,
                num_experts=self.config.num_moe_experts,
                moe_aux_loss_coeff=aux_loss_coeff,
                reduce_group=reduce_group,
                load_balance_ste_type=load_balance_ste_type,
                load_balance_ste_width=load_balance_ste_width,
                load_balance_tanh_ste_slope=load_balance_tanh_ste_slope,
                load_balance_ste_rect_poistion=getattr(
                    self.config, "moe_ste_rect_poistion", "topk"
                ),
                detach_threshold=getattr(
                    self.config, "moe_load_balance_ste_detach_threshold", False
                ),
                post_scores=(
                    scores_for_aux_loss
                    if getattr(self.config, "moe_load_balance_ste_post_activation", False)
                    else None
                ),
                mass_normalized=getattr(
                    self.config, "moe_load_balance_ste_mass_normalized", False
                ),
            )
        probs = self.attach_and_log_load_balancing_loss(
            probs,
            aux_loss_coeff,
            aux_loss,
            "load_balancing_loss",
            reduce_group,
            reduce_group_has_dp=use_global_lb,
            valid_token_count=local_num_tokens,
        )
        return probs

    def _apply_direct_load_balancing_aux_losses(
        self,
        probs: torch.Tensor,
        logits: torch.Tensor,
        routing_map: torch.Tensor,
        selection_routing_map: torch.Tensor,
        aux_topk_indices: Optional[torch.Tensor] = None,
        aux_topk_plus_one_indices: Optional[torch.Tensor] = None,
        selection_topk_indices: Optional[torch.Tensor] = None,
        selection_topk_plus_one_indices: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
        scores_for_aux_loss: Optional[torch.Tensor] = None,
    ):
        """Apply direct routed-load auxiliary losses for the given logits and routing map.

        `scores_for_aux_loss` (the normalized scores the aux loss uses) is where the STE gradient
        enters with `moe_load_balance_ste_post_activation`.
        """
        direct_loss_coeffs = []
        for load_balancing_type in DIRECT_LOAD_BALANCING_LOSS_TYPES:
            direct_aux_loss_coeff = self.get_aux_loss_coeff(load_balancing_type)
            if direct_aux_loss_coeff != 0 or (
                self._metagrad_tracks("coeff")
                and self.has_aux_loss_type(load_balancing_type)
            ):
                direct_loss_coeffs.append((load_balancing_type, direct_aux_loss_coeff))
        if not direct_loss_coeffs:
            return probs

        with_padding_mask = padding_mask is not None
        margin_input, biased = self._margin_input_for_ste(logits, detached=False)
        if biased:
            # Selection happened on p + b, so f_e and the STE threshold must come
            # from the actual biased routing map, not the unbiased aux-loss map.
            routing_map = selection_routing_map
            if padding_mask is not None:
                routing_map = routing_map & ~padding_mask.unsqueeze(-1)
            topk_indices = selection_topk_indices
            topk_plus_one_indices = selection_topk_plus_one_indices
        else:
            topk_indices = aux_topk_indices
            topk_plus_one_indices = aux_topk_plus_one_indices

        use_global_lb = getattr(self.config, "moe_use_global_lb", False)
        reduce_group = self.tp_dp_cp_group if use_global_lb else self.tp_cp_group

        tokens_cache = self._lb_tokens_per_expert_cache
        if tokens_cache is not None and tokens_cache[1] is routing_map and not with_padding_mask:
            # Quantile correction's delta_b summed this map's tokens per expert over the group.
            global_tokens_per_expert = tokens_cache[0]
            local_num_tokens = routing_map.shape[0]
            total_num_tokens = local_num_tokens * reduce_group.size()
        else:
            global_tokens_per_expert, local_num_tokens, total_num_tokens = (
                get_tokens_per_expert_and_token_count(
                    routing_map=routing_map,
                    reduce_group=reduce_group,
                    topk=self.topk,
                    with_padding_mask=with_padding_mask,
                )
            )

        load_balance_ste_type, load_balance_ste_width, load_balance_tanh_ste_slope = (
            get_load_balance_ste_params(self.config)
        )
        load_balance_ste_rect_poistion = getattr(self.config, "moe_ste_rect_poistion", "topk")
        load_balance_gate_metric = getattr(self.config, "moe_load_balance_gate_metric", "none")
        load_balance_gate_threshold = getattr(
            self.config, "moe_load_balance_gate_threshold", 0.0
        )
        load_balance_ste_boundary_fraction = getattr(
            self.config, "moe_load_balance_ste_boundary_fraction", 0.0
        )
        load_balance_ste_detach_threshold = getattr(
            self.config, "moe_load_balance_ste_detach_threshold", False
        )
        quantile_correction_mean_local = getattr(
            self.config, "quantile_correction_mean_local", False
        )
        quantile_correction_unnormalized = getattr(
            self.config, "quantile_correction_unnormalized", False
        )
        quantile_correction_extended_window = getattr(
            self.config, "quantile_correction_extended_window", False
        )
        quantile_correction_count_normalized = getattr(
            self.config, "quantile_correction_count_normalized", False
        )
        # Post-activation path: the gradient enters at the normalized scores.
        load_balance_ste_post_scores = None
        if getattr(self.config, "moe_load_balance_ste_post_activation", False):
            load_balance_ste_post_scores = self._load_balance_ste_post_scores(
                margin_input, biased, scores_for_aux_loss, padding_mask
            )
        new_ste_kwargs = dict(
            quantile_correction_exact_margin=getattr(
                self.config, "quantile_correction_exact_margin", False
            ),
            quantile_estimator=self.config.moe_quantile_estimator,
            quantile_histogram_bins=self.config.moe_quantile_histogram_bins,
            load_balance_ste_post_scores=load_balance_ste_post_scores,
            load_balance_ste_mass_normalized=getattr(
                self.config, "moe_load_balance_ste_mass_normalized", False
            ),
            quantile_correction_symmetric_window=getattr(
                self.config, "quantile_correction_symmetric_window", False
            ),
            quantile_correction_post_margin=getattr(
                self.config, "quantile_correction_post_margin", False
            ),
            quantile_correction_coordinate_coefficient=getattr(
                self.config, "quantile_correction_coordinate_coefficient", False
            ),
            quantile_correction_midpoint_coefficient=getattr(
                self.config, "quantile_correction_midpoint_coefficient", False
            ),
            quantile_correction_logistic_tau=getattr(
                self.config, "quantile_correction_logistic_tau", 0.0
            ),
            quantile_correction_squared_loss=getattr(
                self.config, "quantile_correction_squared_loss", False
            ),
            load_balance_expert_weights=self._lb_deadband_weights(global_tokens_per_expert),
            load_balance_ste_full_attach_threshold=getattr(
                self.config, "moe_load_balance_ste_full_attach_threshold", False
            ),
            quantile_correction_window_scale=getattr(
                self.config, "quantile_correction_window_scale", 1.0
            ),
            quantile_correction_window_all_biases=getattr(
                self.config, "quantile_correction_window_all_biases", False
            ),
            quantile_correction_diff_from_biased=getattr(
                self.config, "quantile_correction_diff_from_biased", False
            ),
            # Without a padding mask every row of the routing map selects top-k experts.
            all_tokens_valid=padding_mask is None,
        )
        # Quantile correction: the margins its delta_b came from, if they are the loss's margins
        # (shared top-k: the same margin input, routing map and indices).
        margin_cache = self._quantile_correction_margin_cache
        quantile_correction_margin = None
        if margin_cache is not None and not biased and margin_cache[2] is routing_map:
            quantile_correction_margin = (margin_cache[0], margin_cache[1])
        for load_balancing_type, direct_aux_loss_coeff in direct_loss_coeffs:
            quantile_correction_delta_bias = (
                self._quantile_correction_delta_bias_cache
                if load_balancing_type == "quantile_correction_ste"
                else None
            )
            aux_loss = direct_load_balancing_loss_func(
                load_balancing_type=load_balancing_type,
                logits=margin_input,
                routing_map=routing_map,
                tokens_per_expert=global_tokens_per_expert,
                total_num_tokens=total_num_tokens,
                topk=self.topk,
                num_experts=self.config.num_moe_experts,
                moe_aux_loss_coeff=direct_aux_loss_coeff,
                load_balance_ste_width=load_balance_ste_width,
                load_balance_ste_type=load_balance_ste_type,
                load_balance_tanh_ste_slope=load_balance_tanh_ste_slope,
                load_balance_ste_rect_poistion=load_balance_ste_rect_poistion,
                load_balance_gate_metric=load_balance_gate_metric,
                load_balance_gate_threshold=load_balance_gate_threshold,
                reduce_group=reduce_group,
                load_balance_topk_indices=topk_indices,
                load_balance_topk_plus_one_indices=topk_plus_one_indices,
                quantile_correction_delta_bias=quantile_correction_delta_bias,
                quantile_correction_mean_local=quantile_correction_mean_local,
                load_balance_ste_boundary_fraction=load_balance_ste_boundary_fraction,
                load_balance_ste_detach_threshold=load_balance_ste_detach_threshold,
                quantile_correction_unnormalized=quantile_correction_unnormalized,
                quantile_correction_extended_window=quantile_correction_extended_window,
                quantile_correction_count_normalized=quantile_correction_count_normalized,
                quantile_correction_margin=(
                    quantile_correction_margin
                    if load_balancing_type == "quantile_correction_ste"
                    else None
                ),
                **new_ste_kwargs,
            )
            metagrad_coeff_loss = None
            if self._metagrad_tracks("coeff"):
                if direct_aux_loss_coeff != 0:
                    metagrad_coeff_loss = aux_loss / direct_aux_loss_coeff
                else:
                    metagrad_coeff_loss = direct_load_balancing_loss_func(
                        load_balancing_type=load_balancing_type,
                        logits=margin_input,
                        routing_map=routing_map,
                        tokens_per_expert=global_tokens_per_expert,
                        total_num_tokens=total_num_tokens,
                        topk=self.topk,
                        num_experts=self.config.num_moe_experts,
                        moe_aux_loss_coeff=1.0,
                        load_balance_ste_width=load_balance_ste_width,
                        load_balance_ste_type=load_balance_ste_type,
                        load_balance_tanh_ste_slope=load_balance_tanh_ste_slope,
                        load_balance_ste_rect_poistion=load_balance_ste_rect_poistion,
                        load_balance_gate_metric=load_balance_gate_metric,
                        load_balance_gate_threshold=load_balance_gate_threshold,
                        reduce_group=reduce_group,
                        load_balance_topk_indices=topk_indices,
                        load_balance_topk_plus_one_indices=topk_plus_one_indices,
                        quantile_correction_delta_bias=quantile_correction_delta_bias,
                        quantile_correction_mean_local=quantile_correction_mean_local,
                        load_balance_ste_boundary_fraction=load_balance_ste_boundary_fraction,
                        load_balance_ste_detach_threshold=load_balance_ste_detach_threshold,
                        quantile_correction_unnormalized=quantile_correction_unnormalized,
                        quantile_correction_extended_window=quantile_correction_extended_window,
                        quantile_correction_count_normalized=quantile_correction_count_normalized,
                        **new_ste_kwargs,
                    )
            metagrad_width_loss = None
            if (
                self._metagrad_tracks("width")
                and load_balancing_type
                not in (
                    "exact_jump_ste",
                    "coordinate_perturbation_ste",
                    "quantile_correction_ste",
                    "fixed_number_boundary_ste",
                )
                and load_balance_ste_type not in ("full", "higher_order_rect")
            ):
                metagrad_width_loss = direct_load_balancing_width_sensitivity_loss_func(
                    load_balancing_type=load_balancing_type,
                    logits=margin_input,
                    routing_map=routing_map,
                    tokens_per_expert=global_tokens_per_expert,
                    total_num_tokens=total_num_tokens,
                    topk=self.topk,
                    num_experts=self.config.num_moe_experts,
                    moe_aux_loss_coeff=direct_aux_loss_coeff,
                    load_balance_ste_width=load_balance_ste_width,
                    load_balance_ste_type=load_balance_ste_type,
                    load_balance_tanh_ste_slope=load_balance_tanh_ste_slope,
                    load_balance_ste_rect_poistion=load_balance_ste_rect_poistion,
                    load_balance_gate_metric=load_balance_gate_metric,
                    load_balance_gate_threshold=load_balance_gate_threshold,
                    reduce_group=reduce_group,
                    load_balance_topk_indices=topk_indices,
                    load_balance_topk_plus_one_indices=topk_plus_one_indices,
                    load_balance_ste_detach_threshold=load_balance_ste_detach_threshold,
                )
            probs = self.attach_and_log_load_balancing_loss(
                probs,
                direct_aux_loss_coeff,
                aux_loss,
                f"{load_balancing_type}_load_balancing_loss",
                reduce_group,
                reduce_group_has_dp=use_global_lb,
                valid_token_count=local_num_tokens,
                metagrad_width_loss=metagrad_width_loss,
                metagrad_coeff_loss=metagrad_coeff_loss,
            )
        self._quantile_correction_margin_cache = None
        self._lb_tokens_per_expert_cache = None
        return probs

    def _apply_qb_projection_distillation(
        self,
        probs: torch.Tensor,
        raw_router_logits: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Train raw router logits to imitate a stopped-gradient QB target."""
        aux_loss_coeff = self.get_aux_loss_coeff("qb_projection_distillation")
        if aux_loss_coeff == 0:
            return probs

        use_global_lb = getattr(self.config, "moe_use_global_lb", False)
        reduce_group = self.tp_dp_cp_group if use_global_lb else self.tp_cp_group
        aux_loss = qb_projection_distillation_loss_func(
            logits=raw_router_logits,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=aux_loss_coeff,
            temperature=self.config.moe_qb_projection_temperature,
            projection_score_function=self.config.moe_qb_projection_score_function,
            reduce_group=reduce_group,
            padding_mask=padding_mask,
        )
        local_num_tokens = (
            (~padding_mask).sum()
            if padding_mask is not None
            else raw_router_logits.new_tensor(raw_router_logits.size(0))
        )
        return self.attach_and_log_load_balancing_loss(
            probs,
            aux_loss_coeff,
            aux_loss,
            "qb_projection_distillation_loss",
            reduce_group,
            reduce_group_has_dp=use_global_lb,
            valid_token_count=local_num_tokens,
        )

    def _learnable_bias_affects_expert_weights(self) -> bool:
        """Whether the learnable bias is added to logits used for routing weights."""
        return not self.use_separate_weighter and self.learnable_bias_type in (
            "expert_bias_weight",
            "per_token_bias_weight",
        )

    def _uses_bias_adder(self) -> bool:
        """Whether to transform the representation shared by routing and experts."""
        return self.learnable_bias_type in (
            "bias_adder_joint",
            "bias_adder_balance_only",
        )

    def _apply_bias_adder_norm(self, input: torch.Tensor) -> torch.Tensor:
        """Apply the parameter-free bias-adder normalization."""
        return self.bias_adder_norm(input)

    def prepare_input(self, input: torch.Tensor) -> torch.Tensor:
        """Return Norm(x + A x) for both routing and expert computation.

        The auxiliary-loss graph is numerically identical, but only A remains
        differentiable. In the balance-only variant the main graph uses detach(A),
        so A receives no LM gradient while the LM gradient to x is preserved.
        """
        self._bias_adder_input_for_load_balance = None
        if not self._uses_bias_adder():
            return input
        if self.bias_adder_weight.device != input.device:
            self.bias_adder_weight.data = self.bias_adder_weight.data.to(device=input.device)
            self.bias_adder_norm.to(device=input.device)

        main_weight = self.bias_adder_weight
        if self.learnable_bias_type == "bias_adder_balance_only":
            main_weight = main_weight.detach()
        main_input = input + torch.nn.functional.linear(input, main_weight)
        transformed_input = self._apply_bias_adder_norm(main_input)

        if self.training and torch.is_grad_enabled():
            detached_input = input.detach()
            load_balance_input = detached_input + torch.nn.functional.linear(
                detached_input, self.bias_adder_weight
            )
            self._bias_adder_input_for_load_balance = self._apply_bias_adder_norm(
                load_balance_input
            )

        return transformed_input

    def _gating_with_detached_parameters(self, input: torch.Tensor) -> torch.Tensor:
        """Apply the router gate while allowing gradients only to its input."""
        router_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            router_dtype = torch.float64
        bias = self.bias.detach() if self.bias is not None else None
        input = self._apply_extra_computation(input, detach_parameters=True)
        return router_gating_linear(input, self.weight.detach(), bias, router_dtype)

    def _get_raw_learnable_routing_bias_components(self, for_load_balance: bool = False):
        """Return raw expert, per-token, and combined learnable routing biases."""
        expert_bias = None
        token_bias = None
        per_token_bias = self._per_token_bias
        if for_load_balance and self._per_token_bias_for_load_balance is not None:
            per_token_bias = self._per_token_bias_for_load_balance
        if per_token_bias is not None:
            token_bias = per_token_bias.view(-1, self.config.num_moe_experts).float()
        if self.learnable_expert_biases is not None:
            expert_bias = self.learnable_expert_biases.float()
        if token_bias is None:
            combined_bias = expert_bias
        elif expert_bias is None:
            combined_bias = token_bias
        else:
            combined_bias = token_bias + expert_bias
        return expert_bias, token_bias, combined_bias

    def _get_learnable_routing_bias(self, for_load_balance: bool = False):
        """Return the learnable routing bias ([num_experts] or [num_tokens, num_experts])."""
        _, _, bias = self._get_raw_learnable_routing_bias_components(
            for_load_balance=for_load_balance
        )
        if bias is not None and getattr(self.config, "moe_learnable_bias_sqrtsoftplus", False):
            bias = torch.nn.functional.softplus(bias.float()).sqrt()
        return bias

    def _compute_selection_scores(self, logits: torch.Tensor) -> torch.Tensor:
        """Scores p = activation(logits), matching what top-k selection uses."""
        score_function = (
            self.router_selection_activation if self.use_separate_weighter else self.score_function
        )
        if score_function == "none":
            return logits.float()
        if score_function == "softmax":
            return torch.softmax(logits, dim=-1, dtype=torch.float32)
        if score_function == "sigmoid":
            return torch.sigmoid(logits.float())
        if score_function == "sqrtsoftplus":
            return torch.nn.functional.softplus(logits.float()).sqrt()
        raise ValueError(f"Invalid score_function: {score_function}")

    def _compute_split_scores_for_aux_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """Return normalized router scores for metrics and soft auxiliary losses."""
        if self.router_selection_activation == "none":
            return torch.softmax(logits, dim=-1, dtype=torch.float32)
        scores = self._compute_selection_scores(logits)
        return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)

    def _compute_selected_weighter_probs(self, selected_logits: torch.Tensor) -> torch.Tensor:
        """Activate and normalize already-selected split-weighter logits."""
        if self.weighter_activation == "softmax":
            probs = torch.softmax(selected_logits, dim=-1, dtype=torch.float32)
        elif self.weighter_activation == "sigmoid":
            probs = torch.sigmoid(selected_logits.float())
            if self.topk > 1:
                probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20)
        elif self.weighter_activation == "sqrtsoftplus":
            probs = torch.nn.functional.softplus(selected_logits.float()).sqrt()
            if self.topk > 1:
                probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            raise ValueError(f"Invalid split-weighter activation: {self.weighter_activation}")
        return probs.type_as(selected_logits)

    @staticmethod
    def _scatter_selected_probs(
        logits: torch.Tensor, indices: torch.Tensor, selected_probs: torch.Tensor
    ) -> torch.Tensor:
        """Scatter compact selected probabilities into the dispatcher's dense layout."""
        if torch.are_deterministic_algorithms_enabled():
            rows = torch.arange(logits.size(0), device=logits.device).unsqueeze(1)
            probs = torch.zeros_like(logits)
            probs.index_put_((rows, indices), selected_probs, accumulate=False)
            return probs
        return torch.zeros_like(logits).scatter(1, indices, selected_probs)

    def _selection_bias_for_margin(self, detached: bool):
        """Bias added to scores for top-k selection (learnable or DeepSeek), or None.

        With `moe_load_balance_bias_counting` "pre_bias", DeepSeek's bias is left out, so QC takes
        its margins on the router's own scores."""
        bias = None
        if not self._learnable_bias_affects_expert_weights():
            bias = self._get_learnable_routing_bias()
        if bias is not None:
            bias = bias.detach() if detached else bias
        elif (
            self.enable_expert_bias
            and self.expert_bias is not None
            and getattr(self.config, "moe_load_balance_bias_counting", "default") != "pre_bias"
        ):
            bias = self.expert_bias.float()
        if self.init_selection_bias is not None:
            bias = (
                self.init_selection_bias if bias is None else bias + self.init_selection_bias
            )
        return bias

    def _biased_selection_probs(
        self, margin_input: torch.Tensor, padding_mask: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Softmax of the biased selection logits: where the post-activation STE gradient enters
        when a selection bias is active.

        The gradient reaches the bias, and the router logits unless `_margin_input_for_ste`
        detached them. Only a bias added to logits under softmax selection gives such a
        distribution; for a bias added to scores (sigmoid, sqrtsoftplus, post-softmax expert bias,
        split QB) this returns None, and the gradient enters at the biased scores as before.
        """
        if self.use_separate_weighter:
            logit_space = self.qb_beta is None and self.router_selection_activation in (
                "softmax",
                "none",
            )
        else:
            logit_space = self.score_function == "softmax" and not self.expert_bias_post_softmax
        if not logit_space:
            return None
        probs = torch.softmax(margin_input.float(), dim=-1)
        if padding_mask is not None:
            probs = probs * (~padding_mask).unsqueeze(-1)
        return probs

    def _load_balance_ste_post_scores(
        self,
        margin_input: torch.Tensor,
        biased: bool,
        scores_for_aux_loss: Optional[torch.Tensor],
        padding_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """The normalized scores the post-activation STE gradient enters at. With a selection
        bias the load is decided by the biased selection scores, so it enters at their softmax."""
        if biased:
            if self._qc_qb_counts_post_bias() and getattr(
                self.config, "quantile_correction_post_margin", False
            ):
                # QC + QB counting post-bias on the normalized scores: the margin input is already
                # those scores plus the routing bias, and the gradient enters at the scores.
                if padding_mask is not None:
                    return margin_input * (~padding_mask).unsqueeze(-1)
                return margin_input
            return self._biased_selection_probs(margin_input, padding_mask)
        return scores_for_aux_loss

    def _margin_input_for_ste(self, logits: torch.Tensor, detached: bool):
        """Return the tensor the STE margin is computed on, and whether it is biased.

        Without selection biases this stays logits (margin in logit space, gradients
        flow to the router as before). Softmax selection biases are additive in logit
        space; sigmoid and sqrtsoftplus selection biases are additive in score space.
        """
        if self.use_separate_weighter and self.qb_beta is not None:
            scores = self._compute_selection_scores(logits)
            if detached:
                scores = scores.detach()
            return scores - self.qb_beta, True

        if self._qc_qb_counts_post_bias():
            # QC + QB counting post-bias: the scores the batch was routed with, as in
            # `qc_qb_routing` (the logits, or the normalized scores with the post margin).
            if getattr(self.config, "quantile_correction_post_margin", False):
                _, scores = compute_routing_scores_for_aux_loss(
                    logits, self.topk, self.score_function
                )
            else:
                scores = logits.float()
            if detached:
                scores = scores.detach()
            return scores + self.qc_routing_bias, True

        bias = self._selection_bias_for_margin(detached)
        selection_score_function = (
            self.router_selection_activation if self.use_separate_weighter else self.score_function
        )

        def selection_scores():
            if selection_score_function == "softmax" and not self.expert_bias_post_softmax:
                return logits.float()
            return self._compute_selection_scores(logits)

        if self.use_separate_weighter:
            scores = selection_scores()
            if detached:
                scores = scores.detach()
            if bias is None:
                return scores, False
            return scores + bias, True
        if bias is None:
            return logits, False
        scores = selection_scores()
        if detached:
            scores = scores.detach()
        elif self.learnable_bias_type != "none" and not getattr(
            self.config, "moe_learnable_bias_pass_grad_through_scores", False
        ):
            scores = scores.detach()
        return scores + bias, True

    def _apply_selection_lm_ste(
        self,
        probs: torch.Tensor,
        logits: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Route the LM-loss gradient through hard top-k selection via the STE.

        Top-k selection is non-differentiable, so the LM loss cannot train the
        split router or a selection-only learnable bias on its own. A zero-valued
        forward term attaches the same selection STE used by the LB loss to the expert
        combine weights. The MoE output and the ordinary weighter gradient are unchanged,
        while the backward pass trains the parameters that made the assignment.
        """
        load_balance_ste_type, load_balance_ste_width, load_balance_tanh_ste_slope = (
            get_load_balance_ste_params(self.config)
        )
        # In split mode the router input was detached in forward unless explicitly
        # configured otherwise, so this trains the router without changing the token
        # representation. For selection-only learned biases, score detachment remains
        # controlled by moe_learnable_bias_pass_grad_through_scores.
        margin_input, _ = self._margin_input_for_ste(logits, detached=False)
        ste_rect_poistion = getattr(self.config, "moe_ste_rect_poistion", "topk")
        if padding_mask is not None:
            routing_map = routing_map & ~padding_mask.unsqueeze(-1)
        soft_mask = load_balance_ste_soft_mask(
            margin_input,
            routing_map,
            load_balance_ste_type,
            load_balance_ste_width,
            load_balance_tanh_ste_slope,
            ste_rect_poistion,
            detach_threshold=getattr(
                self.config, "moe_load_balance_ste_detach_threshold", False
            ),
        )
        # Keep the ordinary LM gradient into probs exactly unchanged. The additive,
        # zero-forward term creates a separate assignment-gradient branch whose
        # coefficient is detached from the weighter.
        soft_mask = soft_mask.to(probs.dtype)
        return probs + probs.detach() * (soft_mask - soft_mask.detach())

    def _apply_normalized_relative_lm_ste(
        self,
        probs: torch.Tensor,
        logits: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Give every selected expert a rect-independent relative LM assignment signal.

        The normalized surrogate has derivative `p_e * grad_y dot (h_e - y)` with
        respect to each selected expert's activated router score. Its contribution is
        zero in forward, and all weighter probabilities are detached on this branch.
        With `moe_lm_loss_ste_post_activation` the derivative is taken with respect to the
        normalized scores instead, as the LB STE's post path does.
        """
        selection_scores, biased = self._margin_input_for_ste(logits, detached=False)
        if getattr(self.config, "moe_lm_loss_ste_post_activation", False):
            post_scores = (
                self._biased_selection_probs(selection_scores, padding_mask)
                if biased
                else self._compute_split_scores_for_aux_loss(logits)
            )
            if post_scores is not None:
                selection_scores = post_scores
        if padding_mask is not None:
            routing_map = routing_map & ~padding_mask.unsqueeze(-1)

        hard_assignment = routing_map.to(dtype=selection_scores.dtype)
        assignment_ste = (
            hard_assignment + selection_scores - selection_scores.detach()
        )
        detached_probs = probs.detach().to(dtype=selection_scores.dtype)
        relative_weights = detached_probs * assignment_ste
        relative_weights = relative_weights / (
            relative_weights.sum(dim=-1, keepdim=True) + 1e-20
        )
        relative_weights = relative_weights.to(dtype=probs.dtype)
        return probs + relative_weights - relative_weights.detach()

    def _apply_counterfactual_routing_lm_ste(
        self,
        probs: torch.Tensor,
        logits: torch.Tensor,
        selected_indices: torch.Tensor,
        extra_indices: torch.Tensor,
        accepted_routing_map: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        weighter_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attach the average selected-to-extra swap signal to the expert coefficients.

        The added coefficients are zero in forward. In backward, every pair of a selected
        expert i and an extra expert j contributes a swap signal with opposite signs to the
        two router scores, averaged over the K*m pairs. Without `weighter_input` the signal
        is `grad_y dot (h_j - h_i)`, which uses no weighter values. With it, the signal is
        `grad_y dot (y_ij - y)`, the first-order change in the LM loss when the weighter
        mixture uses j in place of i.
        """
        selection_scores, _ = self._margin_input_for_ste(logits, detached=False)

        selected_accepted = torch.gather(
            accepted_routing_map, dim=-1, index=selected_indices
        )
        extra_accepted = torch.gather(accepted_routing_map, dim=-1, index=extra_indices)
        valid_pairs = extra_accepted.unsqueeze(-1) & selected_accepted.unsqueeze(-2)
        if padding_mask is not None:
            valid_pairs = valid_pairs & ~padding_mask.view(-1, 1, 1)

        selected_scores = self._track_lm_ste_signal(
            torch.gather(selection_scores, dim=-1, index=selected_indices),
            valid_pairs.any(dim=-2),
            "selected",
        )
        extra_scores = self._track_lm_ste_signal(
            torch.gather(selection_scores, dim=-1, index=extra_indices),
            valid_pairs.any(dim=-1),
            "extra",
        )

        score_gaps = extra_scores.unsqueeze(-1) - selected_scores.unsqueeze(-2)
        zero_forward_gaps = score_gaps - score_gaps.detach()
        zero_forward_gaps = zero_forward_gaps * valid_pairs.to(zero_forward_gaps.dtype)

        scale = 1.0 / (selected_indices.size(-1) * extra_indices.size(-1))
        if weighter_input is None:
            selected_coeffs = -zero_forward_gaps.sum(dim=-2) * scale
            extra_coeffs = zero_forward_gaps.sum(dim=-1) * scale
        else:
            selected_coeffs, extra_coeffs = self._weighted_swap_coeffs(
                zero_forward_gaps * scale,
                weighter_input,
                selected_indices,
                extra_indices,
                selected_accepted,
            )

        surrogate_probs = torch.zeros_like(selection_scores)
        surrogate_probs = surrogate_probs.scatter_add(1, selected_indices, selected_coeffs)
        surrogate_probs = surrogate_probs.scatter_add(1, extra_indices, extra_coeffs)
        return probs + surrogate_probs.to(dtype=probs.dtype)

    def _weighted_swap_coeffs(
        self,
        pair_gaps: torch.Tensor,
        weighter_input: torch.Tensor,
        selected_indices: torch.Tensor,
        extra_indices: torch.Tensor,
        selected_accepted: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expert coefficients whose LM gradient is the weighter-mixture swap signal.

        `pair_gaps[:, j, i]` is the zero-forward gap between the scores of extra expert j and
        selected expert i. With weighter weights q, Z = sum of q over the selected experts,
        g_i = q_i / Z and Z_ij = Z - q_i + q_j, its backward multiplier is
        `grad_y dot (y_ij - y) = q_j/Z_ij v_j - g_i v_i + (q_i - q_j)/Z_ij sum_{l != i} g_l v_l`,
        where v_e = grad_y dot h_e is the gradient of the coefficient of expert e.
        """
        num_selected = selected_indices.size(-1)
        with torch.no_grad():
            weights = self._compute_selected_weighter_probs(
                self.selected_weighting(
                    weighter_input, torch.cat([selected_indices, extra_indices], dim=-1)
                )
            ).float()
        selected_weights = weights[:, :num_selected] * selected_accepted.to(weights.dtype)
        extra_weights = weights[:, num_selected:].unsqueeze(-1)

        if self.weighter_activation == "softmax" or self.topk > 1:
            total = selected_weights.sum(dim=-1, keepdim=True) + 1e-20
            swapped_total = (total - selected_weights).unsqueeze(-2) + extra_weights
            selected_gates = selected_weights / total
            extra_coeffs = (pair_gaps * extra_weights / swapped_total).sum(dim=-1)
            # Swapping i for j rescales the share of every other selected expert l.
            share_shift = (
                pair_gaps * (selected_weights.unsqueeze(-2) - extra_weights) / swapped_total
            ).sum(dim=-2)
            other_coeffs = selected_gates * (
                share_shift.sum(dim=-1, keepdim=True) - share_shift
            )
        else:
            # A top-1 sigmoid or sqrtsoftplus weighter does not normalize, so y_ij - y is
            # q_j h_j - q_i h_i.
            selected_gates = selected_weights
            extra_coeffs = (pair_gaps * extra_weights).sum(dim=-1)
            other_coeffs = 0.0

        selected_coeffs = -pair_gaps.sum(dim=-2) * selected_gates + other_coeffs
        return selected_coeffs, extra_coeffs

    def _apply_counterfactual_addition_lm_ste(
        self,
        probs: torch.Tensor,
        logits: torch.Tensor,
        weighter_input: torch.Tensor,
        selected_indices: torch.Tensor,
        extra_indices: torch.Tensor,
        accepted_routing_map: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attach the rect-STE addition signal to the selected and the extra experts.

        A selected expert i receives `g_i * grad_y dot (h_i - y)`, the derivative of the LM loss
        with respect to softly including it in the weighter mixture (the normalized-relative
        signal). An extra expert j receives `q_j / (Z + q_j) / m * grad_y dot (h_j - y)`, where q
        are the weighter weights and Z is their total over the selected experts: the first-order
        change in the loss when j is added to the mixture at full weight, divided by m to keep
        the LM signal's scale relative to LB as m changes. The derivative's weight q_j / Z grows
        exponentially with the weighter-logit gap and made training diverge; q_j / (Z + q_j) is
        at most 1. Compared with the rect STE, the fixed set of extra experts replaces the
        window. The added coefficients are zero in forward, and the weighter values are detached.
        """
        selection_scores, _ = self._margin_input_for_ste(logits, detached=False)
        num_selected = selected_indices.size(-1)
        evaluated_indices = torch.cat([selected_indices, extra_indices], dim=-1)

        evaluated_accepted = torch.gather(accepted_routing_map, dim=-1, index=evaluated_indices)
        if padding_mask is not None:
            evaluated_accepted = evaluated_accepted & ~padding_mask.unsqueeze(-1)
        selected_accepted = evaluated_accepted[:, :num_selected]
        # An extra expert is compared with the mixture, so it needs an accepted selected expert.
        extra_accepted = evaluated_accepted[:, num_selected:] & selected_accepted.any(
            dim=-1, keepdim=True
        )
        evaluated_accepted = torch.cat([selected_accepted, extra_accepted], dim=-1)

        selected_scores = self._track_lm_ste_signal(
            torch.gather(selection_scores, dim=-1, index=selected_indices),
            selected_accepted,
            "selected",
        )
        extra_scores = self._track_lm_ste_signal(
            torch.gather(selection_scores, dim=-1, index=extra_indices),
            extra_accepted,
            "extra",
        )

        normalize = self.weighter_activation == "softmax" or self.topk > 1
        with torch.no_grad():
            # Proportional to the unnormalized weighter weights, and equal to them when the
            # weighter does not normalize (top-1 sigmoid or sqrtsoftplus).
            weights = self._compute_selected_weighter_probs(
                self.selected_weighting(weighter_input, evaluated_indices)
            ).float()
            weights = weights * evaluated_accepted.to(dtype=weights.dtype)
            selected_gates = weights[:, :num_selected]
            extra_gates = weights[:, num_selected:]
            if normalize:
                selected_total = selected_gates.sum(dim=-1, keepdim=True)
                selected_gates = selected_gates / (selected_total + 1e-20)
                extra_gates = extra_gates / (selected_total + extra_gates + 1e-20)
            extra_gates = extra_gates / extra_indices.size(-1)

        selected_coeffs = selected_gates * (selected_scores - selected_scores.detach())
        extra_coeffs = extra_gates * (extra_scores - extra_scores.detach())
        if normalize:
            # Measure every signal against the current output y = sum_i g_i h_i.
            selected_coeffs = selected_coeffs - selected_gates * (
                selected_coeffs.sum(dim=-1, keepdim=True) + extra_coeffs.sum(dim=-1, keepdim=True)
            )

        surrogate_probs = torch.zeros_like(selection_scores)
        surrogate_probs = surrogate_probs.scatter_add(1, selected_indices, selected_coeffs)
        surrogate_probs = surrogate_probs.scatter_add(1, extra_indices, extra_coeffs)
        return probs + surrogate_probs.to(dtype=probs.dtype)

    def _track_lm_ste_signal(
        self, scores: torch.Tensor, valid: torch.Tensor, kind: str
    ) -> torch.Tensor:
        """Count, in backward, how often the LM STE raises the "selected" or "extra" experts."""
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        if self.is_mtp_layer:
            layer_number = self.layer_number + self.config.num_layers
        else:
            layer_number = self.layer_number
        return LMSTESignalTracker.apply(scores, valid, kind, layer_number, num_layers)

    def quantile_correction_delta_b(
        self,
        margin_input: torch.Tensor,
        routing_map: torch.Tensor,
        all_tokens_valid: bool = False,
        topk_indices: Optional[torch.Tensor] = None,
        topk_plus_one_indices: Optional[torch.Tensor] = None,
        lb_routing_map: Optional[torch.Tensor] = None,
        pool_microbatches: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantile correction's shift for `routing_map` on `margin_input` (the scores QC takes its
        margins on), over QC's load-balancing group.

        `pool_microbatches`: this forward is part of a training step. With
        `quantile_correction_microbatch_pool` and more than one micro-batch per step, delta_b and
        the loss's tokens per expert then come from the step's micro-batches so far
        (`quantile_correction_pooled_delta_bias`).

        `all_tokens_valid`: the caller knows every row of `routing_map` selects an expert, so the
        global quantile need not check the valid-token mask (a GPU-to-CPU synchronization).

        `topk_indices` / `topk_plus_one_indices`: the top-k call `routing_map` was scattered from,
        if the caller has it; the margins' thresholds are then read at those indices instead of
        searched in the [tokens, experts] matrix.

        `lb_routing_map`: the routing map the load-balancing loss will count its tokens per expert
        on. With the exact estimator they are summed over the group on the quantile's first
        all-reduce and left in `_lb_tokens_per_expert_cache`, which saves the loss a collective.

        Returns the step-1 margins, their valid tokens and step-1 delta_b, and the delta_b the STE
        windows use: step 1 refined by the further dual steps of moe_quantile_bias_iterations (the
        same tensor with 1).
        """
        margin_position = quantile_correction_margin_position(
            getattr(self.config, "quantile_correction_exact_margin", False)
        )
        margin, valid_tokens = _load_balance_margin(
            margin_input,
            routing_map,
            margin_position,
            topk_indices=topk_indices,
            topk_plus_one_indices=topk_plus_one_indices,
        )
        use_global_lb = getattr(self.config, "moe_use_global_lb", False)
        reduce_group = self.tp_dp_cp_group if use_global_lb else self.tp_cp_group
        mean_local = getattr(self.config, "quantile_correction_mean_local", False)
        local_tokens_per_expert = None
        if lb_routing_map is not None and self.config.moe_quantile_estimator == "exact":
            local_tokens_per_expert = lb_routing_map.sum(dim=0)
        if (
            pool_microbatches
            and self.qc_microbatch_pool is not None
            and self.config.moe_quantile_estimator == "exact"
            and self.config.moe_quantile_bias_iterations <= 1
            and not mean_local
        ):
            num_microbatches = num_microbatches_calculator.get_num_microbatches()
            if num_microbatches > 1:
                delta_bias, mean_tokens_per_expert = quantile_correction_pooled_delta_bias(
                    margin,
                    valid_tokens,
                    self.topk,
                    self.config.num_moe_experts,
                    reduce_group,
                    self.qc_microbatch_pool,
                    num_microbatches,
                    local_tokens_per_expert=local_tokens_per_expert,
                    all_tokens_valid=all_tokens_valid,
                )
                if mean_tokens_per_expert is not None:
                    self._lb_tokens_per_expert_cache = (mean_tokens_per_expert, lb_routing_map)
                return margin, valid_tokens, delta_bias, delta_bias
        first_step_delta_bias = _quantile_correction_delta_bias(
            margin,
            (
                None
                if all_tokens_valid and self.config.moe_quantile_estimator != "legacy"
                else valid_tokens
            ),
            self.topk,
            self.config.num_moe_experts,
            reduce_group,
            mean_local=mean_local,
            estimator=self.config.moe_quantile_estimator,
            num_bins=self.config.moe_quantile_histogram_bins,
            extra_sum=local_tokens_per_expert,
        )
        if local_tokens_per_expert is not None:
            first_step_delta_bias, global_tokens_per_expert = first_step_delta_bias
            self._lb_tokens_per_expert_cache = (global_tokens_per_expert, lb_routing_map)
        delta_bias = _quantile_correction_refined_delta_bias(
            margin_input,
            routing_map,
            first_step_delta_bias,
            self.topk,
            self.config.num_moe_experts,
            reduce_group,
            self.config.moe_quantile_bias_iterations,
            margin_position,
            mean_local=mean_local,
            estimator=self.config.moe_quantile_estimator,
            num_bins=self.config.moe_quantile_histogram_bins,
        )
        return margin, valid_tokens, first_step_delta_bias, delta_bias

    def _save_router_metrics(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        logits: torch.Tensor,
        attempted_routing_map: torch.Tensor,
        accepted_routing_map: torch.Tensor,
        seq_length: int,
        bsz: int,
        weighter_logits: Optional[torch.Tensor] = None,
        expert_capacity: Optional[int] = None,
        padding_mask: Optional[torch.Tensor] = None,
        margin_routing_map: Optional[torch.Tensor] = None,
        dispatch_topk_indices: Optional[torch.Tensor] = None,
        shared_lb_topk: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        lb_routing_map: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate router diagnostics for later logging.

        `margin_routing_map` is the routing the quantile-correction delta_b and the QB-shift
        diagnostics take their margins against, if not `attempted_routing_map` (QC + QB: the
        router's own unbiased top-k).

        `dispatch_topk_indices` ([tokens, top-k]) are the indices `attempted_probs` and
        `attempted_routing_map` were scattered from, when the caller has them: the probabilities
        are then zero outside those entries, and the weight metrics read the top-k entries instead
        of the whole [tokens, experts] matrix.

        `shared_lb_topk` (top-k indices, top-k-plus-one indices): set when the load-balancing loss
        shares the dispatch top-k. Quantile correction then reads its delta_b margins' thresholds
        at those indices and keeps the margins for the loss.

        `lb_routing_map`: the routing map the load-balancing loss of this call will count its
        tokens per expert on (see `quantile_correction_delta_b`), if a loss follows.

        Nothing here is differentiated, so it all runs without autograd.
        """
        if self.layer_number is None:
            return
        grad_enabled = torch.is_grad_enabled()
        with torch.no_grad():
            self._save_router_metrics_no_grad(
                probs,
                scores_for_aux_loss,
                logits,
                attempted_routing_map,
                accepted_routing_map,
                seq_length,
                bsz,
                weighter_logits=weighter_logits,
                expert_capacity=expert_capacity,
                padding_mask=padding_mask,
                margin_routing_map=margin_routing_map,
                dispatch_topk_indices=dispatch_topk_indices,
                shared_lb_topk=shared_lb_topk,
                lb_routing_map=lb_routing_map,
                grad_enabled=grad_enabled,
            )

    def _save_router_metrics_no_grad(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        logits: torch.Tensor,
        attempted_routing_map: torch.Tensor,
        accepted_routing_map: torch.Tensor,
        seq_length: int,
        bsz: int,
        weighter_logits: Optional[torch.Tensor],
        expert_capacity: Optional[int],
        padding_mask: Optional[torch.Tensor],
        margin_routing_map: Optional[torch.Tensor],
        dispatch_topk_indices: Optional[torch.Tensor],
        shared_lb_topk: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]],
        lb_routing_map: Optional[torch.Tensor],
        grad_enabled: bool,
    ) -> None:
        # Without token dropping the accepted map is the attempted map: its load is the same and
        # every drop statistic is zero, so none of them is computed from the maps.
        no_drop = accepted_routing_map is attempted_routing_map
        attempted_routing_map = attempted_routing_map.bool()
        if not no_drop:
            # In pad-to-capacity mode accepted_routing_map also contains padding slots.
            # Intersect it with the attempted map so accepted load only counts real routes.
            accepted_routing_map = attempted_routing_map & accepted_routing_map.bool()
        if padding_mask is not None:
            valid_mask = ~padding_mask.unsqueeze(-1)
            attempted_routing_map = attempted_routing_map & valid_mask
            if not no_drop:
                accepted_routing_map = accepted_routing_map & valid_mask
        if no_drop:
            accepted_routing_map = attempted_routing_map
        # routing_map_for_aux_loss, the only map passed here, already excludes padding tokens.
        margin_routing_map = (
            attempted_routing_map if margin_routing_map is None else margin_routing_map.bool()
        )

        device = attempted_routing_map.device
        zero = scalar_constant(0.0, device)
        one = scalar_constant(1.0, device)
        valid_tokens = attempted_routing_map.any(dim=-1)
        token_count = valid_tokens.sum().float()
        # Loads are whole numbers far below 2^24: the int64 sum of the bool map, cast to float32,
        # equals the float32 sum of the cast map.
        tokens_per_expert = attempted_routing_map.sum(dim=0).float()
        accepted_tokens_per_expert = (
            tokens_per_expert if no_drop else accepted_routing_map.sum(dim=0).float()
        )
        scores = scores_for_aux_loss.float()
        probs = probs.float()

        eps = 1e-9
        # One pass per sum with the kernels. They add in another order than torch.sum, so these
        # two logged metrics agree with the PyTorch path up to rounding.
        score_sums = qc_kernels.xlogx_row_sums_and_column_sums(scores, eps)
        if score_sums is not None:
            entropy_per_token = -score_sums[0]
            prob_sum = score_sums[1]
        else:
            entropy_per_token = -(scores * (scores + eps).log()).sum(dim=-1)
            prob_sum = scores.sum(dim=0)
        entropy_per_token = (
            entropy_per_token
            / scalar_constant(float(self.config.num_moe_experts), device, scores.dtype).log()
        )
        entropy_sum = (entropy_per_token * valid_tokens.float()).sum()

        topk_count = min(2, probs.size(-1))
        # The probabilities are zero outside the top-k entries (and no selected one is negative),
        # so their two largest values per token are the two largest of the top-k entries.
        probs_on_topk = (
            dispatch_topk_indices is not None
            and no_drop
            and dispatch_topk_indices.size(-1) >= topk_count
        )
        if probs_on_topk:
            selected_probs_on_topk = torch.gather(probs, dim=-1, index=dispatch_topk_indices)
            top_coefficients = torch.topk(selected_probs_on_topk, k=topk_count, dim=-1).values
        else:
            top_coefficients = torch.topk(probs, k=topk_count, dim=-1).values
        top1_coef = top_coefficients[:, 0]
        if topk_count == 2:
            top2_coef = top_coefficients[:, 1]
        else:
            top2_coef = torch.zeros_like(top1_coef)
        avg_1_2_coef_diff_sum = ((top1_coef - top2_coef) * valid_tokens.float()).sum()

        collect_weighter_diagnostics = (
            self.use_separate_weighter
            and not self.training
            and moe_router_regular_validation_diagnostics_enabled()
        )
        if collect_weighter_diagnostics:
            selected_probs = probs * attempted_routing_map.float()
            weighter_entropy = -(
                selected_probs * (selected_probs + eps).log()
            ).sum(dim=-1)
            weighter_entropy_sum = (weighter_entropy * valid_tokens.float()).sum()
            weighter_effective_k_sum = (
                weighter_entropy.exp() * valid_tokens.float()
            ).sum()
            weighter_top1_sum = (selected_probs.max(dim=-1).values * valid_tokens.float()).sum()
            weighter_weight_sum = selected_probs.sum(dim=0)

        ste_in_rect_count = zero
        ste_all_experts_in_rect_count = zero
        ste_selected_count = tokens_per_expert.sum()
        ste_over_rect_count = torch.zeros_like(tokens_per_expert)
        ste_window_call_count = zero
        ste_window_counts = {name: zero for name in ("half_r", "1r", "2r", "4r")}
        ste_window_expert_count = torch.zeros_like(tokens_per_expert)
        ste_window_selected_expert_count = torch.zeros_like(tokens_per_expert)
        quantile_delta_bias = None
        first_step_delta_bias = None
        quantile_affected_entry_count = zero
        quantile_mirror_entry_count = zero
        quantile_inv_window_width_max = zero
        load_balance_ste_type, load_balance_ste_width, _ = get_load_balance_ste_params(self.config)
        if (not self.training) and load_balance_ste_type == "full":
            # Preserve the existing STE-support metrics for comparisons: every
            # valid score has a nonzero surrogate derivative under the full STE.
            ste_in_rect_count = ste_selected_count
            ste_all_experts_in_rect_count = (
                token_count * self.config.num_moe_experts
            )
        elif (
            (not self.training)
            and load_balance_ste_type in ("rect", "higher_order_rect")
            and load_balance_ste_width > 0.0
        ):
            # True margin: biased scores when selection biases are active, else logits.
            margin_input, _ = self._margin_input_for_ste(logits, detached=True)
            ste_rect_poistion = getattr(self.config, "moe_ste_rect_poistion", "topk")
            margin, _ = _load_balance_margin(
                margin_input, attempted_routing_map, ste_rect_poistion
            )
            support_radius = load_balance_ste_width * (
                1.0 if load_balance_ste_type == "higher_order_rect" else 0.5
            )
            selected_in_rect = attempted_routing_map & (margin.abs() < support_radius)
            all_experts_in_rect = valid_tokens.unsqueeze(-1) & (
                margin.abs() < support_radius
            )
            selected_over_rect = attempted_routing_map & (margin >= support_radius)
            ste_in_rect_count = selected_in_rect.float().sum()
            ste_all_experts_in_rect_count = all_experts_in_rect.float().sum()
            ste_over_rect_count = selected_over_rect.float().sum(dim=0)

            # Occupancy at 0.5/1/2/4 x the support radius, and per-expert counts at 1x.
            # Margins of exactly 0 belong to the expert that sets the threshold
            # (topk / topk_plus_one), so they are left out.
            abs_margin = margin.abs()
            boundary_entries = valid_tokens.unsqueeze(-1) & (margin != 0)
            for name, radius_mult in (("half_r", 0.5), ("2r", 2.0), ("4r", 4.0)):
                ste_window_counts[name] = (
                    boundary_entries & (abs_margin < radius_mult * support_radius)
                ).float().sum()
            ste_window_expert_count = (
                boundary_entries & (abs_margin < support_radius)
            ).float().sum(dim=0)
            # In-window pairs that are currently selected; the rest of the window is unselected.
            ste_window_selected_expert_count = (
                boundary_entries & (abs_margin < support_radius) & attempted_routing_map
            ).float().sum(dim=0)
            ste_window_counts["1r"] = ste_window_expert_count.sum()
            ste_window_call_count = one

        quantile_post_margin = getattr(self.config, "quantile_correction_post_margin", False)
        if self.has_aux_loss_type("quantile_correction_ste"):
            margin_input, biased = self._margin_input_for_ste(logits, detached=True)
            if quantile_post_margin:
                # Fully post: delta_b and the windows come from the margins of the normalized
                # scores the STE gradient enters at.
                margin_input = self._load_balance_ste_post_scores(
                    margin_input, biased, scores_for_aux_loss, padding_mask
                ).detach()
            (
                quantile_margin,
                quantile_valid_tokens,
                first_step_delta_bias,
                quantile_delta_bias,
            ) = self.quantile_correction_delta_b(
                margin_input,
                margin_routing_map,
                all_tokens_valid=padding_mask is None,
                topk_indices=None if shared_lb_topk is None else shared_lb_topk[0],
                topk_plus_one_indices=None if shared_lb_topk is None else shared_lb_topk[1],
                lb_routing_map=lb_routing_map,
                pool_microbatches=self.training and grad_enabled,
            )
            self._quantile_correction_delta_bias_cache = quantile_delta_bias
            if shared_lb_topk is not None and self.config.moe_quantile_bias_iterations <= 1:
                # The loss takes its margins on the same input, map and indices.
                self._quantile_correction_margin_cache = (
                    quantile_margin,
                    quantile_valid_tokens,
                    margin_routing_map,
                )
            if self.qc_routing_bias is not None and self.training and grad_enabled:
                # QC + QB: finalize adds the step's delta_b of the biased scores, pooled over the
                # step's micro-batches, to the routing bias (QB's update).
                if self._qc_qb_counts_post_bias():
                    # QC's delta_b above was measured on the biased scores and the actual top-k.
                    self.qc_routing_buffer.append(
                        (margin_input.detach(), margin_routing_map, quantile_delta_bias)
                    )
                else:
                    # QC's delta_b above counted the router's own top-k, so finalize measures the
                    # biased one from these.
                    self.qc_routing_buffer.append(
                        (
                            margin_input.detach() + self.qc_routing_bias,
                            attempted_routing_map,
                            None,
                        )
                    )
            if not self.training:
                hard_assignment = quantile_margin > 0.0
                corrected_assignment = (
                    quantile_margin + quantile_delta_bias.unsqueeze(0)
                ) > 0.0
                quantile_flips = (
                    (hard_assignment != corrected_assignment)
                    & quantile_valid_tokens.unsqueeze(-1)
                ).float()
                quantile_affected_entry_count = quantile_flips.sum()
                # Tokens within |delta_b_e| on the other side of the boundary: the band the
                # symmetric window adds (it gets gradient only with that window).
                quantile_mirror_entry_count = (
                    _quantile_correction_mirror_band(
                        quantile_margin, quantile_delta_bias.unsqueeze(0)
                    )
                    & quantile_valid_tokens.unsqueeze(-1)
                ).float().sum()
                # Largest per-token STE height 1/|delta_b_e| over experts with a non-empty window.
                quantile_window_width = quantile_delta_bias.abs()
                quantile_inv_window_width_max = torch.where(
                    (quantile_flips.sum(dim=0) > 0) & (quantile_window_width > 0),
                    1.0 / quantile_window_width.clamp(min=1e-12),
                    torch.zeros_like(quantile_window_width),
                ).max()

        # Distance to balance in logit units: each expert's QB shift (regular validation only).
        # Quantile-correction runs reuse their own step-1 delta_b, unless it is in probability
        # units.
        logit_quantile_delta_bias = None if quantile_post_margin else first_step_delta_bias
        qb_shift = None
        if (not self.training) and moe_router_regular_validation_diagnostics_enabled():
            if logit_quantile_delta_bias is not None:
                qb_shift = logit_quantile_delta_bias
            else:
                qb_margin_input, _ = self._margin_input_for_ste(logits, detached=True)
                qb_margin, qb_valid_tokens = _load_balance_margin(
                    qb_margin_input, margin_routing_map, "topk_plus_one"
                )
                qb_group = (
                    self.tp_dp_cp_group
                    if getattr(self.config, "moe_use_global_lb", False)
                    else self.tp_cp_group
                )
                qb_shift = _quantile_correction_delta_bias(
                    qb_margin,
                    qb_valid_tokens,
                    self.topk,
                    self.config.num_moe_experts,
                    qb_group,
                    mean_local=True,
                )

        # The same shift for this batch alone, from exact margins and the exact global quantile
        # (EQB) for every load-balancing method, summarized per batch (regular validation only).
        # Quantile-correction runs that already use both reuse their own delta_b.
        qb_batch_stats = None
        if (not self.training) and moe_router_regular_validation_diagnostics_enabled():
            if (
                logit_quantile_delta_bias is not None
                and getattr(self.config, "quantile_correction_exact_margin", False)
                and self.config.moe_quantile_estimator == "exact"
            ):
                batch_shift = logit_quantile_delta_bias
            else:
                batch_margin_input, _ = self._margin_input_for_ste(logits, detached=True)
                batch_margin, batch_valid_tokens = _load_balance_margin(
                    batch_margin_input, margin_routing_map, "exact_margin"
                )
                batch_shift = _quantile_correction_delta_bias(
                    batch_margin,
                    batch_valid_tokens,
                    self.topk,
                    self.config.num_moe_experts,
                    (
                        self.tp_dp_cp_group
                        if getattr(self.config, "moe_use_global_lb", False)
                        else self.tp_cp_group
                    ),
                    estimator="exact",
                )
            qb_batch_stats = qb_shift_batch_stats(batch_shift)

        attempted_assignment_count = tokens_per_expert.sum()
        accepted_assignment_count = accepted_tokens_per_expert.sum()
        if no_drop:
            dropped_routing_map = None
            dropped_assignment_count = zero
            tokens_with_any_drop_count = zero
            fully_dropped_token_count = zero
            dropped_routing_weight_sum = zero
        else:
            dropped_routing_map = attempted_routing_map & ~accepted_routing_map
            dropped_assignment_count = dropped_routing_map.float().sum()
            tokens_with_any_drop_count = dropped_routing_map.any(dim=-1).float().sum()
            fully_dropped_token_count = (
                valid_tokens & ~accepted_routing_map.any(dim=-1)
            ).float().sum()
            dropped_routing_weight_sum = (probs * dropped_routing_map.float()).sum()
        if probs_on_topk and padding_mask is None:
            # Zero outside the attempted map already: the masked product is the tensor itself.
            attempted_routing_weight_sum = probs.sum()
        else:
            attempted_routing_weight_sum = (probs * attempted_routing_map.float()).sum()

        num_experts_constant = scalar_constant(float(self.config.num_moe_experts), device)

        def max_vio_from_load(load: torch.Tensor) -> torch.Tensor:
            assignment_count = load.sum(dim=-1)
            max_vio = (
                load.max(dim=-1).values
                * num_experts_constant.to(dtype=load.dtype)
                / assignment_count.clamp(min=1.0)
                - 1.0
            )
            return torch.where(assignment_count > 0, max_vio, torch.zeros_like(max_vio))

        def min_vio_from_load(load: torch.Tensor) -> torch.Tensor:
            # (mean load - min load) / mean load = 1 - E * min_e f_e; 1 when an expert gets nothing.
            assignment_count = load.sum(dim=-1)
            min_vio = 1.0 - (
                load.min(dim=-1).values
                * num_experts_constant.to(dtype=load.dtype)
                / assignment_count.clamp(min=1.0)
            )
            return torch.where(assignment_count > 0, min_vio, torch.zeros_like(min_vio))

        dispatch_max_vio = max_vio_from_load(tokens_per_expert)
        dispatch_min_vio = min_vio_from_load(tokens_per_expert)
        accepted_dispatch_max_vio = (
            dispatch_max_vio if no_drop else max_vio_from_load(accepted_tokens_per_expert)
        )
        dispatch_count = one

        sequence_load = attempted_routing_map.reshape(
            seq_length, bsz, self.config.num_moe_experts
        ).sum(dim=0).float()
        sequence_assignment_count = sequence_load.sum(dim=-1)
        valid_sequences = sequence_assignment_count > 0
        sequence_max_vio = max_vio_from_load(sequence_load)
        sequence_count = valid_sequences.float().sum()
        sequence_max_vio_sum = (sequence_max_vio * valid_sequences.float()).sum()
        sequence_max_vio_max = sequence_max_vio.max()
        sequence_min_vio_sum = (min_vio_from_load(sequence_load) * valid_sequences.float()).sum()
        if no_drop:
            sequence_assignment_drop_fraction_sum = zero
            sequence_assignment_drop_fraction_max = zero
            sequences_with_any_drop_count = zero
        else:
            sequence_dropped_assignment_count = dropped_routing_map.reshape(
                seq_length, bsz, self.config.num_moe_experts
            ).float().sum(dim=(0, 2))
            sequence_assignment_drop_fraction = (
                sequence_dropped_assignment_count
                / sequence_assignment_count.clamp(min=1.0)
            )
            sequence_assignment_drop_fraction = torch.where(
                valid_sequences,
                sequence_assignment_drop_fraction,
                torch.zeros_like(sequence_assignment_drop_fraction),
            )
            sequence_assignment_drop_fraction_sum = sequence_assignment_drop_fraction.sum()
            sequence_assignment_drop_fraction_max = sequence_assignment_drop_fraction.max()
            sequences_with_any_drop_count = (
                sequence_dropped_assignment_count > 0
            ).float().sum()

        capacity_slot_count = zero
        capacity_call_count = zero
        capacity_max_load_ratio = zero
        overflowed_expert_fraction = zero
        if expert_capacity is not None:
            capacity = token_count.new_tensor(float(expert_capacity))
            capacity_slot_count = capacity * self.config.num_moe_experts
            capacity_call_count = one
            capacity_max_load_ratio = tokens_per_expert.max() / capacity.clamp(min=1.0)
            overflowed_expert_fraction = (tokens_per_expert > capacity).float().mean()

        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        if self.is_mtp_layer:
            layer_number = self.layer_number + self.config.num_layers
        else:
            layer_number = self.layer_number

        # Per-expert metrics and the metrics kept by maximum: one tracker update each.
        save_to_router_metrics_tracker(
            "tokens_per_expert", tokens_per_expert, layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            "accepted_tokens_per_expert",
            accepted_tokens_per_expert,
            layer_number,
            num_layers,
        )
        save_to_router_metrics_tracker("prob_sum", prob_sum, layer_number, num_layers)
        save_to_router_metrics_tracker(
            "ste_over_rect_count", ste_over_rect_count, layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            "ste_window_expert_count", ste_window_expert_count, layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            "ste_window_selected_expert_count",
            ste_window_selected_expert_count,
            layer_number,
            num_layers,
        )
        # Scalar metrics accumulated by sum: one tracker update for all of them.
        scalar_sums = {
            "token_count": token_count,
            "entropy_sum": entropy_sum,
            "avg_1_2_coef_diff_sum": avg_1_2_coef_diff_sum,
            "ste_in_rect_count": ste_in_rect_count,
            "ste_all_experts_in_rect_count": ste_all_experts_in_rect_count,
            "ste_selected_count": ste_selected_count,
            "ste_window_call_count": ste_window_call_count,
        }
        for name, count in ste_window_counts.items():
            scalar_sums[f"ste_window_count_{name}"] = count
        if qb_shift is not None:
            save_to_router_metrics_tracker("qb_shift_sum", qb_shift, layer_number, num_layers)
            scalar_sums["qb_shift_count"] = one
        if qb_batch_stats is not None:
            for name, value in zip(QB_SHIFT_BATCH_STATS, qb_batch_stats.unbind()):
                scalar_sums[f"qb_shift_batch_{name}_sum"] = value
            scalar_sums["qb_shift_batch_count"] = one
        if quantile_delta_bias is not None:
            save_to_router_metrics_tracker(
                "quantile_delta_bias_sum",
                quantile_delta_bias,
                layer_number,
                num_layers,
            )
            scalar_sums["quantile_delta_bias_count"] = one
            scalar_sums["quantile_affected_entry_count"] = quantile_affected_entry_count
            scalar_sums["quantile_mirror_entry_count"] = quantile_mirror_entry_count
            save_to_router_metrics_tracker(
                "quantile_inv_window_width_max",
                quantile_inv_window_width_max,
                layer_number,
                num_layers,
            )
        for name, value in (
            ("dispatch_count", dispatch_count),
            ("dispatch_max_vio_sum", dispatch_max_vio),
            ("dispatch_min_vio_sum", dispatch_min_vio),
            ("accepted_dispatch_max_vio_sum", accepted_dispatch_max_vio),
            ("sequence_count", sequence_count),
            ("sequence_max_vio_sum", sequence_max_vio_sum),
            ("sequence_min_vio_sum", sequence_min_vio_sum),
            (
                "sequence_assignment_drop_fraction_sum",
                sequence_assignment_drop_fraction_sum,
            ),
            ("sequences_with_any_drop_count", sequences_with_any_drop_count),
            ("attempted_assignment_count", attempted_assignment_count),
            ("accepted_assignment_count", accepted_assignment_count),
            ("dropped_assignment_count", dropped_assignment_count),
            ("tokens_with_any_drop_count", tokens_with_any_drop_count),
            ("fully_dropped_token_count", fully_dropped_token_count),
            ("attempted_routing_weight_sum", attempted_routing_weight_sum),
            ("dropped_routing_weight_sum", dropped_routing_weight_sum),
            ("capacity_slot_count", capacity_slot_count),
            ("capacity_call_count", capacity_call_count),
            ("capacity_max_load_ratio_sum", capacity_max_load_ratio),
            ("overflowed_expert_fraction_sum", overflowed_expert_fraction),
        ):
            scalar_sums[name] = value
        save_scalar_sums_to_router_metrics_tracker(scalar_sums, layer_number, num_layers)
        for name, value in (
            ("dispatch_max_vio_max", dispatch_max_vio),
            ("accepted_dispatch_max_vio_max", accepted_dispatch_max_vio),
            ("sequence_max_vio_max", sequence_max_vio_max),
            (
                "sequence_assignment_drop_fraction_max",
                sequence_assignment_drop_fraction_max,
            ),
            ("capacity_max_load_ratio_max", capacity_max_load_ratio),
        ):
            save_to_router_metrics_tracker(name, value, layer_number, num_layers)

        if collect_weighter_diagnostics:
            for name, value in (
                ("weighter_diag_token_count", token_count),
                ("weighter_entropy_sum", weighter_entropy_sum),
                ("weighter_effective_k_sum", weighter_effective_k_sum),
                ("weighter_top1_sum", weighter_top1_sum),
                ("weighter_weight_sum", weighter_weight_sum),
            ):
                save_to_router_metrics_tracker(name, value, layer_number, num_layers)

        if not self.training:
            self._save_pre_activation_value_metrics(
                "router_logits", logits, valid_tokens, token_count, layer_number, num_layers
            )
            logit_rows = logits.detach().float().view(-1, self.config.num_moe_experts)[valid_tokens]
            save_to_router_metrics_tracker(
                "router_logit_std_sum", logit_rows.std(dim=-1).sum(), layer_number, num_layers
            )
            if collect_weighter_diagnostics:
                self._save_pre_activation_value_metrics(
                    "weighter_logits",
                    weighter_logits,
                    valid_tokens,
                    token_count,
                    layer_number,
                    num_layers,
                )
            expert_bias, token_bias, combined_bias = (
                self._get_raw_learnable_routing_bias_components()
            )
            if expert_bias is not None:
                self._save_pre_activation_value_metrics(
                    "learnable_expert_bias",
                    expert_bias,
                    valid_tokens,
                    token_count,
                    layer_number,
                    num_layers,
                )
            if token_bias is not None:
                self._save_pre_activation_value_metrics(
                    "learnable_token_bias",
                    token_bias,
                    valid_tokens,
                    token_count,
                    layer_number,
                    num_layers,
                )
            if expert_bias is not None and token_bias is not None:
                self._save_pre_activation_value_metrics(
                    "learnable_both_bias",
                    combined_bias,
                    valid_tokens,
                    token_count,
                    layer_number,
                    num_layers,
                )

    def _save_pre_activation_value_metrics(
        self,
        name: str,
        values: torch.Tensor,
        valid_tokens: torch.Tensor,
        token_count: torch.Tensor,
        layer_number: int,
        num_layers: int,
    ) -> None:
        """Save validation-only pre-activation top1/top2/mean summaries."""
        values = values.detach().float()
        if values.dim() == 1:
            top_values = torch.topk(values, k=min(2, values.size(0)), dim=0).values
            top1_sum = top_values[0] * token_count
            top2_sum = top_values[1] * token_count if top_values.numel() > 1 else top1_sum
            value_sum = values.sum() * token_count
            value_count = token_count * values.new_tensor(values.numel())
            top_count = token_count
        else:
            values = values.view(-1, self.config.num_moe_experts)
            values = values[valid_tokens]
            top_values = torch.topk(values, k=min(2, values.size(-1)), dim=-1).values
            top1_sum = top_values[:, 0].sum()
            top2_sum = top_values[:, 1].sum() if top_values.size(-1) > 1 else top1_sum
            value_sum = values.sum()
            value_count = values.new_tensor(values.numel())
            top_count = values.new_tensor(values.size(0))

        save_to_router_metrics_tracker(
            f"{name}_top1_pre_activation_sum", top1_sum, layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            f"{name}_top2_pre_activation_sum", top2_sum, layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            f"{name}_pre_activation_sum", value_sum, layer_number, num_layers
        )
        save_to_router_metrics_tracker(f"{name}_top_count", top_count, layer_number, num_layers)
        save_to_router_metrics_tracker(
            f"{name}_value_count", value_count, layer_number, num_layers
        )

    def _apply_seq_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: torch.Tensor,
        seq_length: int,
        bsz: int,
        with_padding_mask: bool = False,
    ):
        """Apply the sequence-level auxiliary loss for the given scores and routing map.

        To calculate the sequence-level aux loss, we reshape the batch_size dimension to
        experts dimension. The resulted loss by switch_load_balancing_loss_func is equal
        to the sum of aux loss for each sequence in the batch. And then we divide the aux
        loss by the batch size to get averaged aux loss.
        """
        seq_aux_loss_coeff = self.get_aux_loss_coeff("seq_aux_loss")
        if seq_aux_loss_coeff == 0:
            return probs

        scores_for_aux_loss = scores_for_aux_loss.reshape(seq_length, -1)
        routing_map = routing_map.reshape(seq_length, -1)

        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=self.tp_cp_group,
                with_padding_mask=with_padding_mask,
                topk=self.topk * bsz,
            )
        )

        aux_loss = (
            switch_load_balancing_loss_func(
                probs=scores_for_aux_loss,
                tokens_per_expert=global_tokens_per_expert,
                total_num_tokens=total_num_tokens,
                topk=self.topk,
                num_experts=self.config.num_moe_experts,
                moe_aux_loss_coeff=seq_aux_loss_coeff,
                fused=self.config.moe_router_fusion,
            )
            / bsz
        )

        probs = self.attach_and_log_load_balancing_loss(
            probs,
            seq_aux_loss_coeff,
            aux_loss,
            "seq_load_balancing_loss",
            self.tp_cp_group,
            valid_token_count=local_num_tokens,
        )
        return probs

    def _apply_global_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: torch.Tensor,
        with_padding_mask: bool = False,
    ):
        """Apply the global auxiliary loss for the given scores and routing map."""
        global_aux_loss_coeff = self.get_aux_loss_coeff("global_aux_loss")
        if global_aux_loss_coeff == 0:
            return probs

        # Use unified function to compute tokens_per_expert and num_tokens
        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=self.tp_dp_cp_group,
                with_padding_mask=with_padding_mask,
                topk=self.topk,
            )
        )

        self.global_tokens_per_expert += global_tokens_per_expert
        self.ga_steps += 1
        averated_tokens_per_expert = self.global_tokens_per_expert / self.ga_steps

        global_aux_loss = switch_load_balancing_loss_func(
            probs=scores_for_aux_loss,
            tokens_per_expert=averated_tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=global_aux_loss_coeff,
            fused=self.config.moe_router_fusion,
        )
        probs = self.attach_and_log_load_balancing_loss(
            probs,
            global_aux_loss_coeff,
            global_aux_loss,
            "global_load_balancing_loss",
            self.tp_dp_cp_group,
            reduce_group_has_dp=True,
            valid_token_count=local_num_tokens,
        )
        return probs

    def attach_and_log_load_balancing_loss(
        self,
        activation: torch.Tensor,
        aux_loss_coeff: float,
        aux_loss: torch.Tensor,
        aux_loss_name: str,
        reduce_group: torch.distributed.ProcessGroup,
        reduce_group_has_dp: bool = False,
        valid_token_count: Optional[Union[int, torch.Tensor]] = None,
        metagrad_width_loss: Optional[torch.Tensor] = None,
        metagrad_coeff_loss: Optional[torch.Tensor] = None,
    ):
        """Attach aux loss function to activation and add to logging.

        Args:
            activation (torch.Tensor): Activation tensor to attach the aux loss to.
            aux_loss_coeff (float): Coefficient for the aux loss.
            aux_loss (torch.Tensor): Computed aux loss.
            aux_loss_name (str): Name of the aux loss for logging.
            reduce_group (torch.distributed.ProcessGroup): Process group for reduction.
            reduce_group_has_dp (bool): Whether the reduce group has data parallel ranks.
                Set this to True if the reduce group has data parallel ranks. This flag is used to
                ensure the correct reduction in aux loss tracking.
            valid_token_count (int or torch.Tensor, optional): Number of valid tokens excluding
                padding tokens. Can be a Python int or a torch.Tensor (typically 0-d tensor).
                If None, uses activation.shape[0]. Defaults to None.
        """
        # When using repeated MTP layers, the loss is counted "mtp_num_layers" times.
        # To avoid accumulating the load balancing loss multiple times, we scale it by
        # 1/mtp_num_layers so the total loss is correct.
        if (
            self.is_mtp_layer
            and self.config.mtp_use_repeated_layer
            and self.config.mtp_num_layers is not None
        ):
            aux_loss = aux_loss / self.config.mtp_num_layers
            if metagrad_width_loss is not None:
                metagrad_width_loss = metagrad_width_loss / self.config.mtp_num_layers
            if metagrad_coeff_loss is not None:
                metagrad_coeff_loss = metagrad_coeff_loss / self.config.mtp_num_layers

        # TODO (zijiey): fix the per_layer_logging for MTP, currently it will incorrectly
        # add the aux loss logging value to other layer's since it is difficult to get the
        # correct layer_number for MTP. It does not affect the correctness of the calculation
        # results and the reduced load_balancing_loss logging value.
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers

        if self.is_mtp_layer:
            layer_number = self.layer_number + self.config.num_layers
        else:
            layer_number = self.layer_number

        if aux_loss_coeff != 0:
            save_to_aux_losses_tracker(
                aux_loss_name,
                aux_loss / aux_loss_coeff,
                layer_number,
                num_layers,
                reduce_group=reduce_group,
                reduce_group_has_dp=reduce_group_has_dp,
            )
        if self.calculate_per_token_loss:
            # Scale the aux_loss by the number of tokens.
            # The expected final scaling for aux_loss gradients is 1/(num_micro_batches * dp_size).
            # After commit 02648000, Megatron started using the number of total tokens to scale
            # gradients under the argument of calculate_per_token_loss,
            # which scales both the main_loss gradient and aux_loss gradient by
            # 1/(num_local_tokens * dp_size * num_micro_batches) in finalize_model_grads function.
            # To correct this scaling, we need to scale the aux_loss by num_local_tokens here.
            # Use valid_token_count (excluding padding) if provided, otherwise use total tokens.
            num_tokens = valid_token_count if valid_token_count is not None else activation.shape[0]
            attached_aux_loss = aux_loss * num_tokens
            if metagrad_width_loss is not None:
                metagrad_width_loss = metagrad_width_loss * num_tokens
            if metagrad_coeff_loss is not None:
                metagrad_coeff_loss = metagrad_coeff_loss * num_tokens
        else:
            attached_aux_loss = aux_loss

        if moe_metagrad_enabled(self.config):
            save_to_metagrad_losses_tracker("aux", attached_aux_loss)
            if self._metagrad_tracks("coeff"):
                save_to_metagrad_losses_tracker("coeff", metagrad_coeff_loss)
            if self._metagrad_tracks("width") and metagrad_width_loss is not None:
                save_to_metagrad_losses_tracker("width", metagrad_width_loss)

        activation = MoEAuxLossAutoScaler.apply(activation, attached_aux_loss)
        return activation

    def apply_z_loss(self, logits, padding_mask: Optional[torch.Tensor] = None):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape in [num_tokens]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        if self.config.moe_z_loss_coeff is not None and self.training and torch.is_grad_enabled():
            # Skip Z loss calculations when using torch.no_grad() or checkpointing.
            moe_z_loss_coeff = self.config.moe_z_loss_coeff / self.tp_cp_group.size()
            z_loss = z_loss_func(logits, moe_z_loss_coeff, padding_mask=padding_mask)
            if self.calculate_per_token_loss:
                # The expected final scaling for z_loss gradients is
                # 1/(num_micro_batches * dp_size).
                # After commit 02648000, Megatron started using the number of total tokens
                # to scale gradients under the argument of calculate_per_token_loss,
                # which scales both the main_loss gradient and z_loss gradient by
                # 1/(num_local_tokens * dp_size * num_micro_batches) in finalize_model_grads().
                # To correct this scaling, we need to scale the z_loss by num_local_tokens here.
                # Count valid tokens: sum of inverted mask (False -> True = valid)
                num_tokens = (~padding_mask).sum() if padding_mask is not None else logits.shape[0]
                logits = MoEAuxLossAutoScaler.apply(logits, z_loss * num_tokens)
            else:
                logits = MoEAuxLossAutoScaler.apply(logits, z_loss)

            # When using repeated MTP layers, the same MTP layer is called mtp_num_layers times.
            # To avoid accumulating the z_loss multiple times, we scale it by 1/mtp_num_layers
            # so the total loss is correct.
            if (
                self.is_mtp_layer
                and self.config.mtp_use_repeated_layer
                and self.config.mtp_num_layers is not None
            ):
                z_loss = z_loss / self.config.mtp_num_layers

            num_layers = self.config.num_layers
            if self.config.mtp_num_layers is not None:
                num_layers += self.config.mtp_num_layers

            if self.is_mtp_layer:
                layer_number = self.layer_number + self.config.num_layers
            else:
                layer_number = self.layer_number

            save_to_aux_losses_tracker(
                "z_loss", z_loss / moe_z_loss_coeff, layer_number, num_layers
            )
        return logits

    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, dtype=input.dtype, device=input.device),
                    torch.tensor(1.0 + eps, dtype=input.dtype, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    def save_bias_update_metrics(
        self,
        old_bias: torch.Tensor,
        new_bias: torch.Tensor,
        gate: Optional[torch.Tensor] = None,
    ):
        """Record one global-batch update of the balancing bias (expert_bias or qb_beta).

        The change is measured with the common shift removed, since it does not affect routing.
        `gate` is the ID Balancing derivative gate, if any.
        """
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        if self.is_mtp_layer:
            layer_number = self.layer_number + self.config.num_layers
        else:
            layer_number = self.layer_number
        delta = new_bias - old_bias
        delta = delta - delta.mean()
        save_to_router_metrics_tracker(
            "expert_bias_update_count", new_bias.new_tensor(1.0), layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            "expert_bias_abs_delta_sum", delta.abs().mean(), layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            "expert_bias_std_sum", new_bias.std(), layer_number, num_layers
        )
        save_to_router_metrics_tracker(
            "expert_bias_range_sum", new_bias.max() - new_bias.min(), layer_number, num_layers
        )
        if gate is not None:
            save_to_router_metrics_tracker(
                "id_balancing_gate_open_count", gate.sum(), layer_number, num_layers
            )
            save_to_router_metrics_tracker(
                "id_balancing_update_count", gate.new_tensor(1.0), layer_number, num_layers
            )

    @jit_fuser
    def _apply_expert_bias(
        self, routing_map: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ):
        """
        Update expert bias and tokens_per_expert
        Prevent extra local tokens accumulation on evaluation or activation recomputation
        """
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                if padding_mask is not None:
                    routing_map = routing_map & (~padding_mask)
                self.local_tokens_per_expert += routing_map.sum(dim=0)

    def routing(
        self,
        logits: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        weighter_logits: Optional[torch.Tensor] = None,
        weighter_input: Optional[torch.Tensor] = None,
    ):
        """Top-k routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating.
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape [seq_length, bsz]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.

        Returns:
            probs (torch.Tensor): The probabilities of token to experts assignment.
            routing_map (torch.Tensor): The mapping of token to experts assignment,
                with shape [num_tokens, num_experts].
        """
        seq_length, bsz = logits.shape[:2]
        logits = logits.view(-1, self.config.num_moe_experts)
        if weighter_logits is not None:
            weighter_logits = weighter_logits.view(-1, self.config.num_moe_experts)
        raw_router_logits = logits
        self._quantile_correction_delta_bias_cache = None
        self._quantile_correction_margin_cache = None
        self._lb_tokens_per_expert_cache = None

        # Flatten padding_mask to [num_tokens] if provided
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(-1)

        # Weight-bias variants add their learned correction to the router logits, so it
        # affects both top-k selection and the expert combine weights. Keep a separate
        # differentiable view for LB losses: by default the base router logits and token
        # representations are detached, leaving only the learned bias parameters trainable.
        learnable_bias = self._get_learnable_routing_bias()
        learnable_bias_affects_weights = (
            self._learnable_bias_affects_expert_weights() and not self.use_separate_weighter
        )
        logits_for_load_balance = (
            self._bias_adder_logits_for_load_balance.reshape(
                -1, self.config.num_moe_experts
            )
            if self._bias_adder_logits_for_load_balance is not None
            else logits
        )
        logits_for_lm_ste = logits
        if learnable_bias is not None and learnable_bias_affects_weights:
            learnable_bias_for_load_balance = self._get_learnable_routing_bias(
                for_load_balance=True
            )
            pass_grad_through_scores = getattr(
                self.config, "moe_learnable_bias_pass_grad_through_scores", False
            )
            base_logits_for_aux = logits if pass_grad_through_scores else logits.detach()
            logits_for_load_balance = base_logits_for_aux + learnable_bias_for_load_balance
            logits_for_lm_ste = base_logits_for_aux + learnable_bias
            logits = logits + learnable_bias

        # Apply Z-Loss
        logits = self.apply_z_loss(logits, padding_mask=padding_mask)
        if not learnable_bias_affects_weights and not self._uses_bias_adder():
            logits_for_load_balance = logits
            logits_for_lm_ste = logits
            if self._detached_input_logits_for_load_balance is not None:
                # `moe_load_balance_detach_router_input`: the load-balancing losses take the copy
                # of the logits whose gradient trains the router but stops at the router input.
                logits_for_load_balance = self._detached_input_logits_for_load_balance.view(
                    -1, self.config.num_moe_experts
                )

        # Selection-only learnable biases use p + b for top-k while keeping the expert
        # weights unbiased. Weight-bias variants were already added to logits above.
        selection_bias = self.expert_bias
        if learnable_bias is not None and not learnable_bias_affects_weights:
            selection_bias = learnable_bias
        if self.init_selection_bias is not None:
            selection_bias = (
                self.init_selection_bias
                if selection_bias is None
                else selection_bias + self.init_selection_bias
            )

        should_apply_aux_loss = self.training and torch.is_grad_enabled() and self.is_aux_loss_enabled()
        direct_loss_enabled = should_apply_aux_loss and any(
            self.get_aux_loss_coeff(load_balancing_type) > 0
            or (
                self._metagrad_tracks("coeff")
                and self.has_aux_loss_type(load_balancing_type)
            )
            for load_balancing_type in DIRECT_LOAD_BALANCING_LOSS_TYPES
        )
        should_return_top_indices = direct_loss_enabled and not self.config.moe_router_fusion
        quantile_correction_enabled = direct_loss_enabled and self.has_aux_loss_type(
            "quantile_correction_ste"
        )
        fixed_boundary_enabled = direct_loss_enabled and self.has_aux_loss_type(
            "fixed_number_boundary_ste"
        )
        load_balance_ste_type, load_balance_ste_width, _ = get_load_balance_ste_params(self.config)
        load_balance_ste_rect_poistion = getattr(self.config, "moe_ste_rect_poistion", "topk")
        should_return_topk_plus_one_indices = (
            should_return_top_indices
            and (
                quantile_correction_enabled
                or (
                    fixed_boundary_enabled
                    and load_balance_ste_rect_poistion
                    in ("topk_plus_one", "midpoint", "exact_margin")
                )
                or (
                    load_balance_ste_type in ("rect", "higher_order_rect", "triangle")
                    and load_balance_ste_width > 0.0
                    and load_balance_ste_rect_poistion
                    in ("topk_plus_one", "midpoint", "exact_margin")
                )
            )
        )
        should_return_selection_top_indices = should_return_top_indices and selection_bias is not None
        selection_topk_indices = None
        selection_topk_plus_one_indices = None
        split_selection_scores = None
        counterfactual_selected_indices = None
        counterfactual_extra_indices = None
        counterfactual_routing_map = None
        # Top-k indices the plain branch scattered probs and routing_map from.
        dispatch_topk_indices = None
        # Shared top-k (`moe_router_shared_lb_topk`, off by default): the plain router's dispatch
        # top-k and score-function pass also serve the load-balancing loss and the metrics, which
        # otherwise repeat both on the normalized scores.
        share_lb_topk = (
            getattr(self.config, "moe_router_shared_lb_topk", False)
            and not self.use_separate_weighter
            and self.routing_type not in ("sinkhorn", "quantile_balancing")
            and self.qc_routing_bias is None
            and selection_bias is None
            and not self.config.moe_router_fusion
            and self.router_replay is None
            and not self.config.moe_router_group_topk
            and not self.config.init_moe_router_zero
            and padding_mask is None
            and self.config.moe_expert_capacity_factor is None
            and not learnable_bias_affects_weights
            and not self._uses_bias_adder()
            and self._detached_input_logits_for_load_balance is None
            and (should_apply_aux_loss or self.layer_number is not None)
        )
        shared_topk_plus_one_indices = None
        shared_dense_scores = None

        # Calculate probs and routing_map for token dispatching
        if self.use_separate_weighter and self.routing_type not in (
            "sinkhorn",
            "quantile_balancing",
        ):
            use_weighter_for_selection = moe_weighter_routing_eval_enabled()
            selection_logits = weighter_logits if use_weighter_for_selection else logits
            selection_activation = (
                self.weighter_activation
                if use_weighter_for_selection
                else self.router_selection_activation
            )
            (
                split_selection_scores,
                routing_map,
                selection_topk_indices,
                selection_topk_plus_one_indices,
            ) = topk_selection_with_score_function(
                selection_logits,
                self.topk,
                score_function=selection_activation,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                expert_bias=None if use_weighter_for_selection else selection_bias,
                router_replay=self.router_replay,
                return_topk_plus_one_indices=should_return_topk_plus_one_indices,
                random_tie_breaking=(
                    self.config.init_moe_router_zero and not use_weighter_for_selection
                ),
            )
            eval_selection_ranks = moe_router_eval_selection_ranks()
            if eval_selection_ranks is not None and not self.training:
                # Alternate eval pass: use the experts at these router-score ranks in place of
                # the top-k; the weighter then weights the chosen experts as usual.
                rank_scores, _ = self._margin_input_for_ste(logits, detached=True)
                ranked_indices = torch.topk(
                    rank_scores, k=max(eval_selection_ranks), dim=-1
                ).indices
                selection_topk_indices = ranked_indices[
                    :, [rank - 1 for rank in eval_selection_ranks]
                ]
                routing_map = torch.zeros_like(routing_map).scatter_(
                    1, selection_topk_indices, True
                )
            if moe_router_weighting_eval_enabled() or weighter_logits is not None:
                weighting_logits = (
                    logits if moe_router_weighting_eval_enabled() else weighter_logits
                )
                probs, _ = topk_routing_with_score_function(
                    weighting_logits,
                    self.topk,
                    use_pre_softmax=False,
                    score_function=self.weighter_activation,
                    fused=False,
                    precomputed_indices=selection_topk_indices,
                )
            else:
                selected_weighter_logits = self.selected_weighting(
                    weighter_input, selection_topk_indices
                )
                selected_probs = self._compute_selected_weighter_probs(
                    selected_weighter_logits
                )
                probs = self._scatter_selected_probs(
                    logits, selection_topk_indices, selected_probs
                )
        elif self.use_separate_weighter and self.routing_type == "quantile_balancing":
            assert (
                padding_mask is None
            ), "Quantile balancing routing does not support padding masks yet."
            use_weighter_for_selection = moe_weighter_routing_eval_enabled()
            if use_weighter_for_selection:
                (
                    split_selection_scores,
                    routing_map,
                    selection_topk_indices,
                    _,
                ) = topk_selection_with_score_function(
                    weighter_logits,
                    self.topk,
                    score_function=self.weighter_activation,
                    router_replay=self.router_replay,
                )
            else:
                (
                    split_selection_scores,
                    routing_map,
                    selection_topk_indices,
                ) = self.split_quantile_balancing(logits)

            if moe_router_weighting_eval_enabled() or weighter_logits is not None:
                weighting_logits = (
                    logits if moe_router_weighting_eval_enabled() else weighter_logits
                )
                probs, _ = topk_routing_with_score_function(
                    weighting_logits,
                    self.topk,
                    use_pre_softmax=False,
                    score_function=self.weighter_activation,
                    fused=False,
                    precomputed_indices=selection_topk_indices,
                )
            else:
                selected_weighter_logits = self.selected_weighting(
                    weighter_input, selection_topk_indices
                )
                selected_probs = self._compute_selected_weighter_probs(
                    selected_weighter_logits
                )
                probs = self._scatter_selected_probs(
                    logits, selection_topk_indices, selected_probs
                )
        elif self.routing_type == "sinkhorn":
            probs, routing_map = self.sinkhorn_load_balancing(logits)
        elif self.routing_type == "quantile_balancing":
            assert (
                padding_mask is None
            ), "Quantile balancing routing does not support padding masks yet."
            probs, routing_map = self.quantile_balancing(logits)
            if self.qb_mass_record is not None:
                with torch.no_grad():
                    # The router's own scores (softmax probabilities, or sqrtsoftplus / sigmoid scores):
                    # the ratio of sums does not depend on their normalization.
                    full = self._compute_selection_scores(logits)
                    own = full.topk(self.topk, dim=-1).values.sum(dim=-1)
                    selected = (full * routing_map).sum(dim=-1)
                    self.qb_mass_record.append(
                        (selected / own).view(seq_length, bsz).t().reshape(-1)
                    )
                    del full
            qb_lm_ste_width = getattr(self.config, "moe_router_qb_lm_ste_width", 0.0)
            if qb_lm_ste_width > 0.0 and self.training and torch.is_grad_enabled():
                probs = qb_selection_lm_ste(
                    probs,
                    (
                        self._compute_selection_scores(logits)
                        if self.qb_on_scores
                        else logits.float()
                    ),
                    self.qb_beta,
                    self.topk,
                    qb_lm_ste_width,
                    self.config.moe_router_qb_lm_ste_bias_grad,
                    self.tp_dp_cp_group,
                )
        elif self.qc_routing_bias is not None:
            probs, routing_map = self.qc_qb_routing(logits)
        elif share_lb_topk:
            # One score-function pass and one top-k (top-k-plus-one if a loss needs the runner-up)
            # for dispatch, the load-balancing loss and the metrics.
            want_topk_plus_one = should_return_top_indices and should_return_topk_plus_one_indices
            routing_output = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                return_top_indices=True,
                return_topk_plus_one_indices=want_topk_plus_one,
                expert_bias_post_softmax=self.expert_bias_post_softmax,
                return_dense_scores=True,
                fast_topk=True,
            )
            if want_topk_plus_one:
                (
                    probs,
                    routing_map,
                    dispatch_topk_indices,
                    shared_topk_plus_one_indices,
                    shared_dense_scores,
                ) = routing_output
            else:
                probs, routing_map, dispatch_topk_indices, shared_dense_scores = routing_output
                shared_topk_plus_one_indices = None
        else:
            # The top-k indices are also returned for the metrics (the same top-k call; asking
            # for them does not change what is selected). The fused op cannot return them.
            return_dispatch_indices = not self.config.moe_router_fusion
            routing_output = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                expert_bias=selection_bias,
                fused=self.config.moe_router_fusion,
                router_replay=self.router_replay,
                return_top_indices=should_return_selection_top_indices or return_dispatch_indices,
                return_topk_plus_one_indices=(
                    should_return_selection_top_indices and should_return_topk_plus_one_indices
                ),
                random_tie_breaking=self.config.init_moe_router_zero,
                expert_bias_post_softmax=self.expert_bias_post_softmax,
            )
            if (
                should_return_selection_top_indices
                and should_return_topk_plus_one_indices
                and len(routing_output) == 4
            ):
                (
                    probs,
                    routing_map,
                    selection_topk_indices,
                    selection_topk_plus_one_indices,
                ) = routing_output
                dispatch_topk_indices = selection_topk_indices
            elif should_return_selection_top_indices:
                probs, routing_map, selection_topk_indices = routing_output
                dispatch_topk_indices = selection_topk_indices
            elif return_dispatch_indices:
                probs, routing_map, dispatch_topk_indices = routing_output
            else:
                probs, routing_map = routing_output

        num_extra_experts = (
            self.config.moe_router_lm_loss_extra_experts
            if self.use_separate_weighter
            else 0
        )
        if num_extra_experts > 0:
            if selection_topk_indices is None:
                selection_topk_indices = torch.topk(
                    routing_map.to(dtype=torch.int32), k=self.topk, dim=-1
                ).indices
            counterfactual_selected_indices = selection_topk_indices
            candidate_scores, _ = self._margin_input_for_ste(
                logits_for_lm_ste, detached=True
            )
            candidate_scores = candidate_scores.masked_fill(routing_map, float('-inf'))
            counterfactual_extra_indices = torch.topk(
                candidate_scores, k=num_extra_experts, dim=-1, sorted=True
            ).indices
            extra_routing_map = torch.zeros_like(routing_map)
            extra_routing_map.scatter_(1, counterfactual_extra_indices, True)
            counterfactual_routing_map = routing_map | extra_routing_map

        # Preserve router intent so capacity clipping cannot hide imbalance in diagnostics.
        attempted_probs = probs
        attempted_routing_map = routing_map
        dispatch_routing_map = (
            counterfactual_routing_map
            if counterfactual_routing_map is not None
            else routing_map
        )
        expert_capacity = None

        # Apply token dropping to probs and routing_map.
        if self.config.moe_expert_capacity_factor is not None:
            dispatch_topk = self.topk + num_extra_experts
            expert_capacity = get_capacity(
                num_tokens=attempted_routing_map.size(0) * dispatch_topk,
                num_experts=self.config.num_moe_experts,
                capacity_factor=self.config.moe_expert_capacity_factor,
            )
            probs, dispatch_routing_map = apply_router_token_dropping(
                probs,
                dispatch_routing_map,
                router_topk=dispatch_topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                drop_policy=self.config.moe_token_drop_policy,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            )
            if counterfactual_routing_map is not None:
                routing_map = attempted_routing_map & dispatch_routing_map
            else:
                routing_map = dispatch_routing_map
            selection_topk_indices = None
            selection_topk_plus_one_indices = None

        # Pass the LM-loss gradient through hard selection. In split mode this trains
        # the router from expert usefulness while leaving combine weights to the weighter.
        if (
            (
                self.use_separate_weighter
                or (
                    self.lm_loss_ste
                    and self.learnable_bias_type != "none"
                    and not self._uses_bias_adder()
                )
            )
            and self.training
            and torch.is_grad_enabled()
        ):
            if counterfactual_routing_map is not None:
                accepted_counterfactual_map = (
                    counterfactual_routing_map & dispatch_routing_map
                )
                extra_experts_signal = self.config.moe_router_lm_loss_extra_experts_signal
                if extra_experts_signal == "addition":
                    probs = self._apply_counterfactual_addition_lm_ste(
                        probs,
                        logits_for_lm_ste,
                        weighter_input,
                        counterfactual_selected_indices,
                        counterfactual_extra_indices,
                        accepted_counterfactual_map,
                        padding_mask=padding_mask,
                    )
                else:
                    probs = self._apply_counterfactual_routing_lm_ste(
                        probs,
                        logits_for_lm_ste,
                        counterfactual_selected_indices,
                        counterfactual_extra_indices,
                        accepted_counterfactual_map,
                        padding_mask=padding_mask,
                        weighter_input=(
                            weighter_input
                            if extra_experts_signal == "weighted_replacement"
                            else None
                        ),
                    )
            elif (
                self.use_separate_weighter
                and self.config.moe_lm_loss_ste_normalized_relative
            ):
                probs = self._apply_normalized_relative_lm_ste(
                    probs, logits_for_lm_ste, routing_map, padding_mask=padding_mask
                )
            else:
                probs = self._apply_selection_lm_ste(
                    probs, logits_for_lm_ste, routing_map, padding_mask=padding_mask
                )

        routing_map_for_aux_loss = None
        scores_for_aux_loss = None
        aux_topk_indices = None
        aux_topk_plus_one_indices = None
        should_track_router_metrics = self.layer_number is not None and self.qb_force_mode is None
        if should_apply_aux_loss or should_track_router_metrics:
            if self.use_separate_weighter and split_selection_scores is not None:
                routing_map_for_aux_loss = attempted_routing_map
                scores_for_aux_loss = self._compute_split_scores_for_aux_loss(logits)
                if padding_mask is not None:
                    valid_mask = ~padding_mask.unsqueeze(-1)
                    routing_map_for_aux_loss = routing_map_for_aux_loss & valid_mask
                    scores_for_aux_loss = scores_for_aux_loss * valid_mask
                aux_topk_indices = selection_topk_indices
                aux_topk_plus_one_indices = selection_topk_plus_one_indices
            elif share_lb_topk:
                routing_map_for_aux_loss = attempted_routing_map
                scores_for_aux_loss = normalized_scores_for_aux_loss(
                    logits, self.score_function, shared_dense_scores
                )
                if should_return_top_indices:
                    aux_topk_indices = dispatch_topk_indices
                    aux_topk_plus_one_indices = shared_topk_plus_one_indices
            else:
                aux_logits = (
                    logits_for_load_balance
                    if learnable_bias_affects_weights
                    or self._uses_bias_adder()
                    or self._detached_input_logits_for_load_balance is not None
                    else logits
                )
                if self.init_selection_bias is not None:
                    # Count the load of the actual selection and take the probabilities there,
                    # so the loss reacts to imbalance of logits - b instead of undoing b.
                    aux_logits = aux_logits + self.init_selection_bias
                aux_routing_output = compute_routing_scores_for_aux_loss(
                    aux_logits,
                    self.topk,
                    self.score_function,
                    fused=self.config.moe_router_fusion,
                    padding_mask=padding_mask,
                    return_top_indices=should_return_top_indices,
                    return_topk_plus_one_indices=(
                        should_return_top_indices and should_return_topk_plus_one_indices
                    ),
                )
                if (
                    should_return_top_indices
                    and should_return_topk_plus_one_indices
                    and len(aux_routing_output) == 4
                ):
                    (
                        routing_map_for_aux_loss,
                        scores_for_aux_loss,
                        aux_topk_indices,
                        aux_topk_plus_one_indices,
                    ) = aux_routing_output
                elif should_return_top_indices:
                    (
                        routing_map_for_aux_loss,
                        scores_for_aux_loss,
                        aux_topk_indices,
                    ) = aux_routing_output
                else:
                    routing_map_for_aux_loss, scores_for_aux_loss = aux_routing_output

        if should_track_router_metrics:
            self._save_router_metrics(
                attempted_probs,
                scores_for_aux_loss,
                logits,
                attempted_routing_map,
                routing_map,
                seq_length,
                bsz,
                weighter_logits=weighter_logits,
                expert_capacity=expert_capacity,
                padding_mask=padding_mask,
                # QC + QB (unless it counts post-bias), and QC that counts before DeepSeek's bias:
                # QC's margins come from the router's own top-k, not the biased dispatch.
                margin_routing_map=(
                    routing_map_for_aux_loss
                    if (self.qc_routing_bias is not None and not self._qc_qb_counts_post_bias())
                    or (
                        self.enable_expert_bias
                        and getattr(self.config, "moe_load_balance_bias_counting", "default")
                        == "pre_bias"
                    )
                    else None
                ),
                dispatch_topk_indices=dispatch_topk_indices,
                shared_lb_topk=(
                    (dispatch_topk_indices, shared_topk_plus_one_indices)
                    if share_lb_topk
                    else None
                ),
                lb_routing_map=(
                    routing_map_for_aux_loss
                    if should_apply_aux_loss and padding_mask is None
                    else None
                ),
            )

        # `moe_load_balance_bias_counting` "post_bias": the aux losses (aux, sequence-wise, global)
        # count the actual, biased selection (DeepSeek's bias or quantile balancing) instead of the
        # router's own top-k. Their probabilities stay the router's own, unbiased scores.
        routing_map_for_aux_counts = routing_map_for_aux_loss
        if (
            routing_map_for_aux_loss is not None
            and getattr(self.config, "moe_load_balance_bias_counting", "default") == "post_bias"
            and (self.enable_expert_bias or self.routing_type == "quantile_balancing")
            and not self.use_separate_weighter
        ):
            routing_map_for_aux_counts = attempted_routing_map
            if padding_mask is not None:
                routing_map_for_aux_counts = routing_map_for_aux_counts & ~padding_mask.unsqueeze(-1)

        # Apply each aux loss type and attach aux loss autograd function to probs
        if should_apply_aux_loss:
            probs = self._apply_aux_loss(
                probs,
                scores_for_aux_loss,
                routing_map_for_aux_counts,
                with_padding_mask=padding_mask is not None,
                logits=logits_for_load_balance,
            )
            probs = self._apply_direct_load_balancing_aux_losses(
                probs,
                logits_for_load_balance,
                routing_map_for_aux_loss,
                selection_routing_map=attempted_routing_map,
                aux_topk_indices=aux_topk_indices,
                aux_topk_plus_one_indices=aux_topk_plus_one_indices,
                selection_topk_indices=selection_topk_indices,
                selection_topk_plus_one_indices=selection_topk_plus_one_indices,
                padding_mask=padding_mask,
                scores_for_aux_loss=scores_for_aux_loss,
            )
            probs = self._apply_qb_projection_distillation(
                probs,
                raw_router_logits,
                padding_mask=padding_mask,
            )
            probs = self._apply_seq_aux_loss(
                probs,
                scores_for_aux_loss,
                routing_map_for_aux_counts,
                seq_length,
                bsz,
                with_padding_mask=padding_mask is not None,
            )
            probs = self._apply_global_aux_loss(
                probs,
                scores_for_aux_loss,
                routing_map_for_aux_counts,
                with_padding_mask=padding_mask is not None,
            )

        # Optionally apply expert bias
        self._apply_expert_bias(routing_map, padding_mask=padding_mask)

        # The delta_b margins are only for this call's loss; do not keep them (e.g. in eval).
        self._quantile_correction_margin_cache = None
        self._lb_tokens_per_expert_cache = None
        return probs, dispatch_routing_map

    def reset_global_aux_loss_tracker(self):
        """Reset the global aux loss tracker."""
        if self.global_tokens_per_expert is not None:
            self.global_tokens_per_expert.zero_()
            self.ga_steps.zero_()

    def reset_quantile_correction_microbatch_pool(self):
        """Empty quantile correction's micro-batch pool (after every step)."""
        if self.qc_microbatch_pool is not None:
            self.qc_microbatch_pool.reset()

    def forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
            padding_mask (torch.Tensor, optional): Boolean mask indicating non-padding tokens.
                                                   Shape [seq_length, bsz]. True for valid tokens,
                                                   False for padding tokens. Defaults to None.
        """
        self._maintain_float32_expert_bias()

        weighter_input = input
        # Input jitter and stop-gradient apply only to the split router branch.
        input = self.apply_input_jitter(input)
        if self.use_separate_weighter and not self.config.moe_router_pass_grad_to_input:
            input = input.detach()
        if self.qb_stored_inputs > 0 and self.training and torch.is_grad_enabled():
            self._qb_store_input(input)
        self._detached_input_logits_for_load_balance = None
        if (
            getattr(self.config, "moe_load_balance_detach_router_input", False)
            and self.training
            and torch.is_grad_enabled()
        ):
            logits, self._detached_input_logits_for_load_balance = self.gating(
                input, load_balance_copy=True
            )
        else:
            logits = self.gating(input)
        needs_dense_weighter = self.use_separate_weighter and (
            moe_weighter_routing_eval_enabled()
            or (
                not self.training
                and moe_router_regular_validation_diagnostics_enabled()
            )
        )
        weighter_logits = self.weighting(weighter_input) if needs_dense_weighter else None
        self._bias_adder_logits_for_load_balance = None
        if self._bias_adder_input_for_load_balance is not None:
            self._bias_adder_logits_for_load_balance = self._gating_with_detached_parameters(
                self._bias_adder_input_for_load_balance
            )

        # Per-token routing bias: a linear layer exactly like the router gate.
        self._per_token_bias = None
        self._per_token_bias_for_load_balance = None
        if self.learnable_bias_weight is not None:
            if self.learnable_bias_weight.device.type == 'cpu':
                self.learnable_bias_weight.data = self.learnable_bias_weight.data.to(
                    device=torch.cuda.current_device()
                )
            per_token_bias_input = (
                input.detach()
                if getattr(self.config, "detatch_per_token_bias_input", False)
                else input
            )
            self._per_token_bias = router_gating_linear(
                per_token_bias_input, self.learnable_bias_weight, None, torch.float32
            )
            if self._learnable_bias_affects_expert_weights():
                self._per_token_bias_for_load_balance = router_gating_linear(
                    input.detach(), self.learnable_bias_weight, None, torch.float32
                )

        if self.config.moe_router_force_load_balancing:
            # Apply force load balancing with random logits for benchmark
            logits = apply_random_logits(logits)

        if self.config.moe_router_force_biased is not None:
            # Apply biased logits with shared random bias across all ranks
            logits = apply_biased_logits(
                logits, self.config.moe_router_force_biased, self.layer_number
            )

        probs, routing_map = self.routing(
            logits,
            padding_mask=padding_mask,
            weighter_logits=weighter_logits,
            weighter_input=weighter_input if self.use_separate_weighter else None,
        )
        self._detached_input_logits_for_load_balance = None

        return probs, routing_map

    def _load_from_state_dict(self, *args, **kwargs):
        """Load the state dict of the router."""
        self._maintain_float32_expert_bias()  # switch to float32 before loading
        return super()._load_from_state_dict(*args, **kwargs)

    def _save_to_state_dict(self, *args, **kwargs):
        """Save the state dict of the router."""
        self._maintain_float32_expert_bias()  # switch to float32 before saving
        return super()._save_to_state_dict(*args, **kwargs)


class InferenceTopKRouter(TopKRouter):
    """Inference-only top-k router that strips out training-specific overhead.

    A stripped-down version of TopKRouter that skips z-loss, auxiliary load
    balancing losses, token dropping, and expert bias updates. The _forward()
    method is @torch.compile()'d and returns dense [num_tokens, topk] tensors
    instead of sparse [num_tokens, num_experts] for compatibility with FlashInfer.

    Falls back to the parent TopKRouter.forward() for training or
    non-CUDA-graphed inference iterations.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        """Initialize the specialized inference top-k router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        # Enforce constraints before calling super().__init__
        assert config.moe_router_num_groups is None, (
            f"InferenceTopKRouter requires moe_router_num_groups=None, "
            f"got {config.moe_router_num_groups}"
        )
        assert config.moe_router_score_function in ["sigmoid", "softmax"], (
            f"InferenceTopKRouter requires moe_router_score_function in "
            f"['sigmoid', 'softmax'], got '{config.moe_router_score_function}'"
        )

        super().__init__(config=config, pg_collection=pg_collection)

    @staticmethod
    @torch.compile
    def _compiled_topk_routing(
        logits,
        topk,
        use_pre_softmax,
        num_groups,
        group_topk,
        scaling_factor,
        score_function,
        expert_bias,
        fused,
        router_replay,
        dense_output,
        precomputed_indices,
    ):
        return topk_routing_with_score_function(
            logits,
            topk,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=scaling_factor,
            score_function=score_function,
            expert_bias=expert_bias,
            fused=fused,
            router_replay=router_replay,
            dense_output=dense_output,
            precomputed_indices=precomputed_indices,
        )

    def _forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        logits = self.gating(input).squeeze(1)  # [num_tokens, num_experts]

        if self.use_separate_weighter:
            if self.qb_beta is not None:
                selection_scores = self._compute_selection_scores(logits)
                top_indices = (selection_scores - self.qb_beta).topk(self.topk, dim=1).indices
            else:
                _, _, top_indices, _ = topk_selection_with_score_function(
                    logits,
                    self.topk,
                    score_function=self.router_selection_activation,
                    expert_bias=self.expert_bias,
                    router_replay=self.router_replay,
                )
            selected_weighter_logits = self.selected_weighting(input, top_indices)
            probs = self._compute_selected_weighter_probs(selected_weighter_logits)
            return probs.squeeze(1), top_indices.squeeze(1)

        precomputed_indices = None
        if self.qb_beta is not None:
            qb_scores = self._compute_selection_scores(logits) if self.qb_on_scores else logits
            precomputed_indices = (qb_scores - self.qb_beta).topk(self.topk, dim=1).indices

        probs, top_indices = self._compiled_topk_routing(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            num_groups=self.config.moe_router_num_groups,
            group_topk=self.config.moe_router_group_topk,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            expert_bias=self.expert_bias,
            fused=self.config.moe_router_fusion,
            router_replay=self.router_replay,
            dense_output=True,
            precomputed_indices=precomputed_indices,
        )
        return probs.squeeze(1), top_indices.squeeze(1)

    def forward(self, input: torch.Tensor, padding_mask: Optional[torch.Tensor] = None):
        """Simplified forward pass for inference - returns dense tensors only.

        Args:
            input (torch.Tensor): Input tensor of shape [seq_length, bsz, hidden_size].
            padding_mask (torch.Tensor, optional): Not used in inference.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - probs: Normalized routing probabilities [num_tokens, topk]
                - top_indices: Selected expert indices [num_tokens, topk]
        """

        if self.training:
            return super().forward(input, padding_mask)

        return self._forward(input, padding_mask)
