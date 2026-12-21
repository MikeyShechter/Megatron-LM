# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain utilities."""
import argparse
import time

from megatron.training.config.container import PretrainConfigContainer

# The earliest we can measure the start time.
_TRAIN_START_TIME = time.time()

# Startup timestamps for tracking program initialization phases
_STARTUP_TIMESTAMPS = {
    'program_start': None,  # Set by entry script before imports
    'main_entry': None,     # Set by entry script at start of __main__
    'pretrain_entry': None, # Set at top of pretrain()
}


def set_startup_timestamps(program_start=None, main_entry=None):
    """Set startup timestamps from the entry script.

    Call this after imports but before calling pretrain() to register
    the program start time and main entry time.

    Args:
        program_start: Timestamp captured at very start of program, before any imports.
        main_entry: Timestamp captured right after entering __main__ block.
    """
    global _TRAIN_START_TIME, _STARTUP_TIMESTAMPS
    if program_start is not None:
        _TRAIN_START_TIME = program_start
        _STARTUP_TIMESTAMPS['program_start'] = program_start
    if main_entry is not None:
        _STARTUP_TIMESTAMPS['main_entry'] = main_entry


import copy
import dataclasses
import functools
import gc
import inspect
import logging
import math
import os
import sys
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import torch.distributed

from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer_param_scheduler import (
    get_canonical_lr_for_logging,
    get_decoupled_lr_for_logging,
)

from .log_handler import CustomHandler

# Make default logging level INFO, but filter out all log messages not from MCore.
logging.basicConfig(handlers=[CustomHandler()], level=logging.INFO)
from .theoretical_memory_usage import report_theoretical_memory

_LEGACY_TRAIN_START_TIME = time.time() # NOTE(asolergi-nv): Legacy timestamp

import torch

try:
    from megatron.rl import rl_utils
    has_rl_utils = True
except ImportError:
    has_rl_utils = False


# Canonical list of RL timer names to include in timers_to_log.
# When the profiling branch is merged, this will be imported from rl_profiling
# as RL_LOGGABLE_TIMER_NAMES instead of being defined here.
RL_LOGGABLE_TIMER_NAMES = [
    # Top-level RL phases
    'rl/rollout-collection',
    'rl/prepare-data-for-update',
    # Rollout collection breakdown
    'rl/inference-setup',
    'rl/collect-rollouts',
    'rl/sync-rollouts',
    'rl/suspend-engine',
    # Optimizer offload/restore
    'rl/offload-optimizer-before-inference',
    'rl/restore-optimizer-after-inference',
    'rl/offload-kv-cache-after-inference',
    'rl/restore-kv-cache-before-inference',
    # Fine-grained offload/restore breakdown
    'rl/restore/grad-buffers',
    'rl/restore/optimizer-state',
    'rl/restore/wait-for-transfers',
    'rl/offload/grad-buffers',
    'rl/offload/optimizer-state',
    # Weight prefetching
    'rl/prefetch-weights-to-gpu',
    'rl/prefetch-weights-to-cpu',
    # Data preparation
    'rl/compute-group-stats',
    'rl/prepare-advantages',
    'rl/prepare-trajectories',
    'rl/get-ltor-masks',
    'rl/create-dataloader',
    'rl/sequence-packing',
    'rl/align-inference-logprobs',
    'rl/log-wandb-tb',
    'rl/pack-sequences',
    'rl/regather-trajectories',
    # Logprobs computation
    'rl/compute-logprobs',
    'rl/compute-old-logprobs',
    'rl/compute-ref-logprobs',
    'rl/get-logprobs',
    'rl/forward-pass',
    'rl/log-softmax',
    # Inference / cuda graphs
    'rl/build-cuda-graphs',
    'rl/wait-for-decode-only',
]

try:
    from modelopt.torch.distill.plugins.megatron import get_tensor_shapes_adjust_fn_for_distillation

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

from megatron.core import mpu, tensor_parallel
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import (
    DistributedDataParallelConfig,
    TorchFullyShardedDataParallelConfig,
)
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallel as megatron_FSDP,
)
from megatron.core.fp8_utils import correct_amax_history_if_needed
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    is_linear_attention_variant,
)
from megatron.core.optimizer import get_mup_config_overrides, get_standard_config_overrides
from megatron.core.optimizer.optimizer_config import ParamKey
from megatron.core.optimizer.optimizer import param_group_identifier_keys
from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper
from megatron.core.optimizer.qk_clip import clip_qk
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.enums import CudaGraphScope
from megatron.core.transformer.module import Float16Module, param_is_not_shared
from megatron.core.utils import (
    StragglerDetector,
    check_param_hashes_across_dp_replicas,
    configure_nvtx_profiling,
    get_attr_wrapped_model,
    get_model_config,
    get_pg_rank,
    get_pg_size,
)
from megatron.training.checkpointing import (
    checkpoint_exists,
    get_loaded_iteration,
    load_checkpoint,
    load_moe_aux_loss_coeff_from_checkpoint,
    save_checkpoint,
    save_grads,
    should_save_pre_decay_checkpoint,
)

try:
    from megatron.core.distributed import TorchFullyShardedDataParallel as torch_FSDP

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

from megatron.core.datasets.data_schedule import HybridCPDataLoaderWrapper
from megatron.core.distributed import finalize_model_grads
from megatron.core.enums import ModelType
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.unified_memory import create_unified_mempool
from megatron.core.optimizer import OptimizerConfig, ParamKey, get_megatron_optimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.parallel_state import (
    create_all_gather_groups,
    destroy_global_memory_buffer,
    destroy_model_parallel,
    update_pg_timeout,
)
from megatron.core.rerun_state_machine import (
    RerunDataIterator,
    RerunMode,
    destroy_rerun_state_machine,
    get_rerun_state_machine,
)
from megatron.core.resharding.refit import swap_model_weights
from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper
from megatron.core.transformer.moe import upcycling_utils
from megatron.core.transformer.moe.moe_utils import (
    MOE_ROUTER_CURRENT_MAX_VIO_GLOBAL_KEY,
    clear_aux_losses_tracker,
    clear_moe_metagrad_prev_sensitivities,
    clear_moe_metagrad_raw_sensitivities,
    clear_moe_router_metrics_tracker,
    get_load_balance_ste_params,
    get_moe_metagrad_prev_sensitivities,
    get_moe_metagrad_raw_sensitivities,
    get_moe_metagrad_raw_state,
    get_moe_metagrad_scalar_state,
    get_moe_router_metrics_tracker,
    moe_metagrad_enabled,
    set_moe_metagrad_prev_sensitivities,
    set_moe_router_regular_validation_diagnostics_enabled,
    set_moe_router_eval_selection_ranks,
    set_moe_router_weighting_eval_enabled,
    set_moe_weighter_routing_eval_enabled,
    track_moe_metrics,
    track_moe_router_metrics,
)
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.training.config import FaultInjectorConfig
from megatron.training.datasets.data_samplers import build_pretraining_data_loader
from megatron.training.datasets.task_loss_dataset import PreparedTaskLossGPTDataset
from megatron.training.initialize import (
    initialize_megatron,
    set_jit_fusion_options,
    write_args_to_tensorboard,
)
from megatron.training.utils import (
    get_batch_on_this_cp_rank,
    get_batch_on_this_tp_rank,
    is_hybrid_model,
)

try:
    from torch_memory_saver import torch_memory_saver
    torch_memory_saver.hook_mode = "torch"
    HAVE_TORCH_MEMORY_SAVER = True
except ImportError:
    HAVE_TORCH_MEMORY_SAVER = False

from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    get_current_global_batch_size,
    get_current_running_global_batch_size,
    get_num_microbatches,
    update_num_microbatches,
)
from megatron.core.pipeline_parallel import get_forward_backward_func

from . import ft_integration, one_logger_utils, qb_force, qb_refit
from .activation_logging import (
    disable_activation_logging,
    disable_tokens_per_expert_logging,
    enable_activation_logging,
    enable_tokens_per_expert_logging,
    save_activations,
    save_tokens_per_expert,
)
from .async_utils import maybe_finalize_async_save
from .dgrad_logging import disable_dgrad_logging, enable_dgrad_logging, save_dgrads
from .global_vars import (
    destroy_global_vars,
    get_args,
    get_energy_monitor,
    get_one_logger,
    get_signal_handler,
    get_tensorboard_writer,
    get_timers,
    get_tokenizer,
    get_wandb_writer,
)
from .utils import (
    append_to_progress_log,
    calc_params_l2_norm,
    check_adlr_autoresume_termination,
    is_last_rank,
    logical_and_across_model_parallel_group,
    print_rank_0,
    print_rank_last,
    reduce_max_stat_across_model_parallel_group,
    report_memory,
    to_empty_if_meta_device,
    unwrap_model,
    update_use_dist_ckpt,
)

stimer = StragglerDetector()

from megatron.core.msc_utils import MultiStorageClientFeature, open_file


def destroy_global_state():
    destroy_global_vars()
    destroy_num_microbatches_calculator()
    destroy_global_memory_buffer()
    SymmetricMemoryManager.destroy()
    destroy_model_parallel()
    destroy_rerun_state_machine()


def print_datetime(string, override_timestamp=None):
    """Note that this call will sync across all ranks. Use override_timestamp if provided;
       otherwise use current timestamp."""
    torch.distributed.barrier()
    if override_timestamp is None:
        time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
    else:
        time_str = datetime.fromtimestamp(override_timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
    print_rank_0(f'[{string}] datetime: {time_str} ')

def num_floating_point_operations(args, batch_size):
    def mlp_layer_flops(batch_size, seq_len, hidden_size, expansion=4.0, swiglu=False):
        """Calculate FLOPs for an MLP layer."""
        scale_factor = 3.0 / 2.0 if swiglu else 1.0
        return 4 * expansion * scale_factor * batch_size * seq_len * hidden_size**2

    def moe_layer_flops(batch_size, seq_len, hidden_size, moe_ffn_hidden_size,
                        shared_expert_ffn_hidden_size, num_experts_routed_to,
                        moe_latent_size=None, swiglu=False):
        """Calculate FLOPs for an MoE layer."""
        scale_factor = 3.0 / 2.0 if swiglu else 1.0
        if moe_latent_size is None:
            routed_flops = (4 * batch_size * seq_len * hidden_size *
                            moe_ffn_hidden_size * num_experts_routed_to * scale_factor)
        else:
            # Routed experts run on moe_latent_size.
            routed_flops = (4 * batch_size * seq_len * moe_latent_size *
                            moe_ffn_hidden_size * num_experts_routed_to * scale_factor)
            # Up proj and down proj.
            routed_flops += (4 * batch_size * seq_len * hidden_size * moe_latent_size)
        shared_flops = 4 * batch_size * seq_len * hidden_size * shared_expert_ffn_hidden_size * scale_factor
        return routed_flops + shared_flops

    def attn_layer_flops(
        batch_size, seq_len, hidden_size, num_heads, gqa=True, gqa_groups=8, kv_channels=None
    ):
        """Calculate FLOPs for an attention layer."""
        p = (kv_channels * num_heads / hidden_size) if kv_channels else 1
        g = gqa_groups if gqa else num_heads
        return (
            4
            * batch_size
            * seq_len
            * hidden_size
            * p
            * (hidden_size + (hidden_size * (g / num_heads)) + (seq_len / 2))
        )

    def mamba_layer_flops(batch_size, seq_len, hidden_size, state_dim=16,
                          head_dim=64, num_groups=1, num_heads=128):
        """Calculate FLOPs for a Mamba layer."""
        # Note (rwaleffe): flops estimate for scan should be updated based on new SSD kernels,
        # but small percent of overall layer flops
        d_in = 2 * hidden_size
        if num_heads:
            nheads = num_heads
        else:
            nheads = d_in // head_dim
        return (
            (
                2
                * batch_size
                * seq_len
                * hidden_size
                * (2 * d_in + 2 * num_groups * state_dim + nheads)
            )  # in_proj
            + (7 * batch_size * seq_len * d_in * state_dim)  # scan
            + (2 * batch_size * seq_len * d_in * hidden_size)  # out_proj
        )

    def gdn_layer_flops(batch_size, seq_len, hidden_size,
                        qk_head_dim=128, v_head_dim=128,
                        num_qk_heads=16, num_v_heads=32,
                        conv_kernel_dim=4):
        """Calculate FLOPs for a Gated Delta Net (GDN) layer."""
        qk_dim = qk_head_dim * num_qk_heads
        v_dim = v_head_dim * num_v_heads
        return (
            2 * batch_size * seq_len * (
                # in_proj: hidden_size -> (2*qk_dim + 2*v_dim + 2*num_v_heads)
                hidden_size * (2 * qk_dim + 2 * v_dim + 2 * num_v_heads)
                # conv1d
                + conv_kernel_dim * (2 * qk_dim + v_dim)
                # gated delta rule: KK^T, VK^T, S(a(I-bKK^T)), and SQ
                + num_v_heads * (v_head_dim ** 2) * 4
                # out_proj: v_dim -> hidden_size
                + hidden_size * v_dim
            )
        )

    def hybrid_flops(batch_size, seq_len, hidden_size,
                     num_attn_layers, num_mamba_layers, num_mlp_layers, num_moe_layers,
                     num_gdn_layers=0,
                     mamba_state_dim=128, mamba_head_dim=64,
                     mamba_num_groups=8, mamba_num_heads=128,
                     num_attn_heads=32, gqa=True,
                     gqa_groups=8, kv_channels=None,
                     mlp_expansion=4.0, swiglu=False,
                     moe_latent_size=None,
                     moe_ffn_hidden_size=2048, shared_expert_ffn_hidden_size=2048, num_experts_routed_to=1,
                     gdn_qk_head_dim=128, gdn_v_head_dim=128,
                     gdn_num_qk_heads=16, gdn_num_v_heads=32,
                     gdn_conv_kernel_dim=4,
                     vocab_size=256000, mtp_num_layers=0):
        """Calculate total FLOPs for the hybrid model."""
        flops_fwd = (
                num_attn_layers * attn_layer_flops(batch_size, seq_len, hidden_size,
                                                   num_attn_heads, gqa, gqa_groups, kv_channels) +
                num_mlp_layers * mlp_layer_flops(batch_size, seq_len, hidden_size,
                                                 mlp_expansion, swiglu) +
                num_mamba_layers * mamba_layer_flops(batch_size, seq_len, hidden_size,
                                                     mamba_state_dim, mamba_head_dim,
                                                     mamba_num_groups, mamba_num_heads) +
                num_moe_layers * moe_layer_flops(batch_size, seq_len, hidden_size, moe_ffn_hidden_size,
                                                 shared_expert_ffn_hidden_size, num_experts_routed_to,
                                                 moe_latent_size, swiglu) +
                num_gdn_layers * gdn_layer_flops(batch_size, seq_len, hidden_size,
                                                  gdn_qk_head_dim, gdn_v_head_dim,
                                                  gdn_num_qk_heads, gdn_num_v_heads,
                                                  gdn_conv_kernel_dim) +
                (2 * batch_size * seq_len * hidden_size * vocab_size * (1 + mtp_num_layers))  # logits computation
        )
        return flops_fwd * 3

    def transformer_flops():
        """Calculate FLOPs for a standard Transformer model."""
        # TODO(helenn/dnarayanan): Refactor this to reuse the helper methods.
        # Group Query Attention.
        if not args.group_query_attention:
            args.num_query_groups = args.num_attention_heads
        # MoE.
        if args.num_experts is None:
            # Every Transformer MLP is dense.
            num_dense_layers = args.num_layers
            num_moe_layers = 0
            num_experts_routed_to = 0
            last_layer_is_moe = 0
        else:
            # Calculate number of dense and MoE Transformer MLPs.
            if isinstance(args.moe_layer_freq, int):
                moe_layer_pattern = [
                    1 if (i % args.moe_layer_freq == 0) else 0 for i in range(args.num_layers)
                ]
            elif isinstance(args.moe_layer_freq, list):
                moe_layer_pattern = args.moe_layer_freq
            else:
                raise RuntimeError("Illegal --moe-layer-freq argument provided!")
            assert len(moe_layer_pattern) == args.num_layers, (
                f"Invalid length of moe_layer_pattern: {len(moe_layer_pattern)}, "
                f"expected {args.num_layers}, "
                f"current moe layer pattern: {args.moe_layer_freq}"
            )
            num_moe_layers = sum(moe_layer_pattern)  # Number of 1s in `moe_layer_pattern`.
            num_dense_layers = args.num_layers - num_moe_layers
            num_experts_routed_to = args.moe_router_topk
            last_layer_is_moe = moe_layer_pattern[-1]

        if args.mtp_num_layers is not None:
            mtp_num_layers = args.mtp_num_layers
            num_moe_layers += last_layer_is_moe * mtp_num_layers
            num_dense_layers += (1 - last_layer_is_moe) * mtp_num_layers
            num_layers = args.num_layers + mtp_num_layers
        else:
            mtp_num_layers = 0
            num_layers = args.num_layers

        moe_ffn_hidden_size = (
            args.moe_ffn_hidden_size
            if args.moe_ffn_hidden_size is not None
            else args.ffn_hidden_size
        )
        moe_latent_size = args.moe_latent_size
        shared_expert_ffn_hidden_size = (
            0
            if args.moe_shared_expert_intermediate_size is None
            else args.moe_shared_expert_intermediate_size
        )

        # - 3x: Each GEMM in the model needs to be performed 3 times (forward pass,
        #       backward wgrad [weight gradient], backward dgrad [data gradient]).
        forward_backward_expansion_factor = 3
        # - 2x: A GEMM of a m*n tensor with a n*k tensor requires 2mnk floating-point operations.
        fma_expansion_factor = 2
        # - 3x (SwiGLU enabled): h->2*ffn_h GEMM and ffn_h->h GEMM are stacked.
        # - 2x (SwiGLU disabled): h->ffn_h GEMM and ffn_h->h GEMM are stacked.
        ffn_expansion_factor = 3 if args.swiglu else 2

        if args.multi_latent_attention:
            assert not args.group_query_attention
            '''
            Basic arithmetic
            let B is batch size, s is seq_len, h is embedding dim,
            for one self_attnetion block (prenorm is not included)
            qkv projection:  6Bsh^2
            attn:            2Bs^2h
            attn over value: 2Bs^2h
            oproj:           2Bsh^2

            references
            https://arxiv.org/abs/2305.10403
            https://arxiv.org/abs/2205.05198
            '''
            ## MLA
            if args.q_lora_rank is None:
                q_term = (
                    args.hidden_size
                    * args.num_attention_heads
                    * (args.qk_head_dim + args.qk_pos_emb_head_dim)
                )
            else:
                q_term = args.q_lora_rank * (
                    args.hidden_size
                    + args.num_attention_heads * (args.qk_head_dim + args.qk_pos_emb_head_dim)
                    + 1
                )
            standard_self_attn_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    ## q lora + rope + q norm
                    q_term
                    ## kv lora + rope + kv norm
                    + args.kv_lora_rank
                    * (
                        args.hidden_size
                        + args.num_attention_heads * (args.qk_head_dim + args.v_head_dim)
                        + 1
                    )
                    + args.hidden_size * args.qk_pos_emb_head_dim
                    ## o proj
                    + (args.num_attention_heads * args.v_head_dim) * args.hidden_size
                    ## core attn
                    + args.seq_length
                    * (args.num_attention_heads * (args.qk_head_dim + args.qk_pos_emb_head_dim))
                    / 2  # causal mask (only half of the mask is non-zero)
                    + args.seq_length * args.num_attention_heads * args.v_head_dim / 2
                )
            )

        else:
            ## MHA or GQA
            query_projection_size = args.kv_channels * args.num_attention_heads
            key_projection_size = args.kv_channels * args.num_query_groups
            value_projection_size = args.kv_channels * args.num_query_groups
            gate_projection_size = query_projection_size if args.attention_output_gate else 0
            standard_self_attn_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    ## qkv proj
                    args.hidden_size
                    * (
                        query_projection_size
                        + key_projection_size
                        + value_projection_size
                        + gate_projection_size
                    )
                    ## core attention
                    + query_projection_size
                    * args.seq_length
                    / 2  # causal mask (only half of the mask is non-zero)
                    * 2  # QK^T and (QK^T)V
                    ## out proj
                    + query_projection_size
                    * args.hidden_size
                )
            )

        if is_linear_attention_variant(args.experimental_attention_variant):
            # Calculate number of dense and MoE Transformer MLPs.
            if isinstance(args.linear_attention_freq, int):
                linear_attention_pattern = [
                    # [1,1,...,1,0,1,1,...,1,0,...]
                    0 if ((i + 1) % args.linear_attention_freq == 0)
                    else 1 for i in range(num_layers)
                ]
            elif isinstance(args.linear_attention_freq, list):
                linear_attention_pattern = args.linear_attention_freq
                assert len(linear_attention_pattern) == num_layers, (
                    f"Invalid length of linear_attention_pattern: {len(linear_attention_pattern)}, "
                    f"expected {num_layers}, "
                    f"current linear attention pattern: {args.linear_attention_freq}"
                )
            elif args.linear_attention_freq is None:
                # This should be caught by config validation, but raise here as a safety check
                raise ValueError(
                    f"Linear attention type {args.experimental_attention_variant} is specified "
                    "but linear_attention_freq is None. "
                    "Please set linear_attention_freq to specify the LA/SDPA layer pattern."
                )
            else:
                raise ValueError(
                    f"Invalid linear_attention_freq: {type(args.linear_attention_freq)},"
                    f" {args.linear_attention_freq}"
                )
            num_linear_attention_layers = sum(linear_attention_pattern)
            num_standard_attention_layers = num_layers - num_linear_attention_layers

            if args.experimental_attention_variant == "gated_delta_net":
                # Calculate the FLOPs for the gated delta net attention.
                qk_head_dim = args.linear_key_head_dim
                v_head_dim = args.linear_value_head_dim
                num_qk_heads = args.linear_num_key_heads
                num_v_heads = args.linear_num_value_heads
                qk_dim = qk_head_dim * num_qk_heads
                v_dim = v_head_dim * num_v_heads
                linear_self_attn_term = (
                    forward_backward_expansion_factor
                    * fma_expansion_factor
                    * (
                        ## in proj
                        args.hidden_size
                        * (2 * qk_dim + 2 * v_dim + 2 * num_v_heads)
                        ## conv1d
                        + args.linear_conv_kernel_dim
                        * (2 * qk_dim + v_dim)
                        ## gated delta rule
                        + num_v_heads
                        * (v_head_dim ** 2)
                        * 4  # KK^T, VK^T, S(a(I-bKK^T)), and SQ
                        ## out proj
                        + args.hidden_size
                        * v_dim
                    )
                )
            else:
                raise ValueError(
                    "Invalid experimental_attention_variant: "
                    f"{args.experimental_attention_variant}"
                )
        else:
            num_linear_attention_layers = 0
            linear_self_attn_term = 0
            num_standard_attention_layers = num_layers

        self_attn_term = (
            linear_self_attn_term * num_linear_attention_layers
            + standard_self_attn_term * num_standard_attention_layers
        )

        total_floating_point_operations = (
            batch_size
            * args.seq_length
            * (
                # MLP
                forward_backward_expansion_factor
                * fma_expansion_factor
                * args.hidden_size
                * (
                    # dense layer (deepseek v2, v3 style)
                    (args.ffn_hidden_size * ffn_expansion_factor)
                    * num_dense_layers
                    # routed experts
                    + (
                        (moe_ffn_hidden_size * num_experts_routed_to * ffn_expansion_factor)
                        if moe_latent_size is None
                        else (
                            (
                                moe_ffn_hidden_size
                                * num_experts_routed_to
                                * ffn_expansion_factor
                                * moe_latent_size
                                / args.hidden_size
                            )  # Routed experts run on moe_latent_size.
                            + 2 * moe_latent_size  # Up proj and down proj.
                        )
                    )
                    * num_moe_layers
                    # Shared Experts.
                    + (shared_expert_ffn_hidden_size * ffn_expansion_factor)
                    * num_moe_layers
                )
                # Self Attention
                + self_attn_term
                # MTP norms and proj
                + forward_backward_expansion_factor
                * fma_expansion_factor
                * mtp_num_layers
                * (
                    # MTP eh norm + final nrom
                    3 * args.hidden_size
                    # MTH eh proj
                    + 2 * args.hidden_size * args.hidden_size
                )
                # Logit.
                + forward_backward_expansion_factor
                * fma_expansion_factor
                * args.hidden_size
                * args.padded_vocab_size
                * (mtp_num_layers + 1)  # MTP + final logit
            )
        )
        return total_floating_point_operations

    # Main entrypoint for FLOPs calculation.
    if is_hybrid_model(args):
        # Calculate the number of each type of layer.
        from operator import itemgetter

        from megatron.core.models.hybrid.hybrid_layer_allocation import (
            Symbols,
            get_hybrid_layer_counts,
        )
        num_mamba_layers, num_gdn_layers, num_attn_layers, num_mlp_layers, num_moe_layers = (
            itemgetter(Symbols.MAMBA, Symbols.GDN, Symbols.ATTENTION, Symbols.MLP, Symbols.MOE)(
                get_hybrid_layer_counts(args.hybrid_layer_pattern)
            )
        )

        mtp_num_layers = args.mtp_num_layers
        if mtp_num_layers is None:
            mtp_num_layers = 0
        # Compute hybrid model FLOPs.
        return hybrid_flops(
            batch_size=batch_size,
            seq_len=args.seq_length,
            hidden_size=args.hidden_size,
            num_attn_layers=num_attn_layers,
            num_mamba_layers=num_mamba_layers,
            num_mlp_layers=num_mlp_layers,
            num_moe_layers=num_moe_layers,
            num_gdn_layers=num_gdn_layers,
            mamba_state_dim=args.mamba_state_dim,
            mamba_head_dim=args.mamba_head_dim,
            mamba_num_groups=args.mamba_num_groups,
            mamba_num_heads=args.mamba_num_heads,
            num_attn_heads=args.num_attention_heads,
            gqa=args.group_query_attention,
            gqa_groups=args.num_query_groups,
            kv_channels=args.kv_channels,
            mlp_expansion=args.ffn_hidden_size / args.hidden_size,
            swiglu=args.swiglu,
            moe_latent_size=args.moe_latent_size,
            moe_ffn_hidden_size=(args.moe_ffn_hidden_size if args.moe_ffn_hidden_size is not None
                                 else args.ffn_hidden_size),
            shared_expert_ffn_hidden_size=(0 if args.moe_shared_expert_intermediate_size is None
                                           else args.moe_shared_expert_intermediate_size),
            num_experts_routed_to=args.moe_router_topk,
            gdn_qk_head_dim=args.linear_key_head_dim or 128,
            gdn_v_head_dim=args.linear_value_head_dim or 128,
            gdn_num_qk_heads=args.linear_num_key_heads or 16,
            gdn_num_v_heads=args.linear_num_value_heads or 32,
            gdn_conv_kernel_dim=args.linear_conv_kernel_dim or 4,
            vocab_size=args.padded_vocab_size,
            mtp_num_layers=mtp_num_layers,
        )
    else:
        # Compute standard Transformer model FLOPs.
        return transformer_flops()


def get_start_time_from_progress_log():
    """
    Gets start time of earliest job with same world size. Also returns the number
    of floating-point operations completed in last saved checkpoint.
    """
    args = get_args()
    assert args.save is not None
    progress_log_filename = os.path.join(args.save, "progress.txt")

    # start_time is time when job with same world size started.
    # start_num_floating_point_operations is the number of floating-point operations
    # completed when this job started.
    # latest_num_floating_point_operations is the number of floating-point operations
    # completed in most recent saved checkpoint.
    start_time = None
    start_num_floating_point_operations = None
    latest_num_floating_point_operations = 0
    latest_num_floating_point_operations_uncommitted = None

    def _get_field(string, type):
        return type(string.split(': ')[1])

    with open_file(progress_log_filename, 'r') as f:
        for line in f:
            line = line.strip()
            line_tokens = line.split('\t')
            world_size_in_line = _get_field(line_tokens[2], int)
            if line_tokens[3] == "Saved checkpoint":
                latest_num_floating_point_operations = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saving async checkpoint":
                # Checkpoint hasn't committed yet, so store for now in a different variable.
                latest_num_floating_point_operations_uncommitted = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saved async checkpoint":
                # Checkpoint has committed, so can update latest_num_floating_point_operations to
                # value from latest 'Saving async checkpoint' message.
                # Note: latest_num_floating_point_operations_uncommitted can be None if
                # save_checkpoint was called directly (without save_checkpoint_and_time),
                # which writes "Saved async checkpoint" but not "Saving async checkpoint".
                if latest_num_floating_point_operations_uncommitted is not None:
                    latest_num_floating_point_operations = latest_num_floating_point_operations_uncommitted
                    latest_num_floating_point_operations_uncommitted = None
            if world_size_in_line != args.world_size:
                # Re-start search if we see a different world size.
                start_time = None
                start_num_floating_point_operations = None
                continue
            if line_tokens[3] == "Starting job":
                if start_time is None:
                    start_time = line_tokens[0]
                    start_num_floating_point_operations = latest_num_floating_point_operations
    assert (
        start_time is not None and start_num_floating_point_operations is not None
    ), "Should have seen at least one 'Starting job' entry with same world_size"
    print_rank_0(f"megatron.training.get_start_time_from_progress_log: "
                 f"{start_time=}, {start_num_floating_point_operations=}")
    return datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S'), start_num_floating_point_operations


def preprocess_common_state_dict(common_state_dict):
    import copy

    # Convert args key of type namespace to dictionary
    preprocessed_common_state_dict = copy.deepcopy(common_state_dict)
    preprocessed_common_state_dict['args'] = vars(preprocessed_common_state_dict['args'])
    # Remove rank and local rank from state dict if it exists, since they are expected to be different
    preprocessed_common_state_dict['args'].pop('local_rank', None)
    preprocessed_common_state_dict['args'].pop('rank', None)
    if (
        preprocessed_common_state_dict['args']['use_distributed_optimizer']
        and "optimizer" in preprocessed_common_state_dict
    ):
        def reorder_inner_param_groups(optimizer_state_dict):
            # When distributed optimizer loading, source param groups will be reordered,
            # so we reorder the param groups here to prevent warning.

            # Pop empty param_state.
            if "param_state" in optimizer_state_dict and not optimizer_state_dict["param_state"]:
                optimizer_state_dict.pop("param_state")

            # Reorder param groups.
            if "optimizer" not in optimizer_state_dict:
                return
            inner_optimizer = optimizer_state_dict["optimizer"]
            if "param_groups" not in inner_optimizer:
                return
            param_groups = inner_optimizer["param_groups"]
            key_fn = lambda pg: [pg[key] for key in param_group_identifier_keys]
            param_groups.sort(key=key_fn)
            inner_optimizer["param_groups"] = param_groups

        optimizer_state_dict = preprocessed_common_state_dict['optimizer']
        if "optimizer" in optimizer_state_dict:
            # Only 1 optimizer in chained optimizer.
            reorder_inner_param_groups(optimizer_state_dict)
        else:
            # Multiple optimizers in chained optimizer.
            for i in range(len(optimizer_state_dict)):
                if i in optimizer_state_dict.keys():
                    reorder_inner_param_groups(optimizer_state_dict[i])

    return preprocessed_common_state_dict


def pretrain(
    cfg_container: PretrainConfigContainer,
    train_valid_test_dataset_provider,
    model_provider,
    model_type,
    forward_step_func,
    process_non_loss_data_func=None,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    non_loss_data_func=None,
    store=None,
    inprocess_call_wrapper: Optional[Any] = None,
):
    """Main training program.

    This function will run the followings in the order provided:
        1) initialize Megatron.
        2) setup model, optimizer and lr schedule using the model_provider.
        3) call train_val_test_data_provider to get train/val/test datasets.
        4) train the model using the forward_step_func.

    Args:
        train_valid_test_dataset_provider: a function that takes the size of
            train/valid/test dataset and returns `train, valid, test` datasets.
        model_provider: a function that returns a vanilla version of the
            model. By vanilla we mean a simple model on cpu with no fp16 or ddp.
        model_type: an enum that specifies the type of model being trained.
        forward_step_func: a function that takes a `data iterator` and `model`,
            and returns a `loss` scalar with a dictionary with key:values being
            the info we would like to monitor during training, for example
            `lm-loss: value`. We also require that this function add
            `batch generator` to the timers class.
        process_non_loss_data_func: a function to post process outputs of the
            network. It can be used for dumping output tensors (e.g images) to
            tensorboard. It takes `collected data`(list of tensors),
            `current iteration index` and `tensorboard writer` as arguments.
        extra_args_provider: a function that takes a parser and adds arguments
            to it. It is used for programs to add their own arguments.
        args_defaults: a dictionary from argument-name to argument-value. It
            to set already parse arguments.
        get_embedding_ranks: a function that takes a list of ranks for a pipeline
            group and returns those ranks that should have word embeddings.
            For most models, these are the first and last pipeline stages.
            If None, defaults to returning the first and last pipeline stages.
        get_position_embedding_ranks: a function that takes a list of ranks for
            a pipeline group and returns those ranks that should have position
            embeddings. For most models, this is only the first pipeline stage.
            If None, defaults to returning only the first pipeline stage.
        non_loss_data_func (callable): A custom function to call during evaluation.
            It can run e.g. benchmarks.
        store: an optional instance of torch.distributed.Store, to be used by
            torch.distributed.init_process_group
        inprocess_call_wrapper: an optional instance of inprocess.CallWrapper,
            it is automatically injected when in-process restart is in use
    """
    # Capture timestamp right at top of pretrain, before initialize_megatron
    global _STARTUP_TIMESTAMPS
    _STARTUP_TIMESTAMPS['pretrain_entry'] = time.time()

    if inprocess_call_wrapper is not None:
        iteration = inprocess_call_wrapper.iteration
        store = torch.distributed.PrefixStore(str(iteration), store)

    timestamp_after_inprocess_setup = time.time()

    # Early fault tolerance setup - must be done before initialize_megatron
    # to enable monitoring of the initialization process
    ft_integration.setup()
    timestamp_after_in_job_setup = time.time()

    # Initalize and get arguments, timers, and Tensorboard writer.
    initialize_megatron(
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        store=store,
    )

    timestamp_after_initialize_megatron = time.time()

    args = get_args()
    timers = get_timers()

    if args.fine_grained_activation_offloading:
        from megatron.core.pipeline_parallel.utils import set_ideal_affinity_for_current_gpu
        set_ideal_affinity_for_current_gpu()


    if cfg_container.logger.log_progress:
        append_to_progress_log("Starting job")

    if moe_metagrad_enabled(args):
        # Meta-gradients run synthetic VJPs before the ordinary model backward,
        # so compiled backward graphs must support retain_graph=True. Configure
        # this before warming up any torch.compile-based fusion.
        from torch._functorch import config as functorch_config

        functorch_config.donated_buffer = False

    # Set pytorch JIT layer fusion options and warmup JIT functions.
    set_jit_fusion_options()

    timestamp_after_set_jit_fusion_options = time.time()

    # Adjust the startup time so it reflects the global minimum.
    # This will be closer to what scheduler will see (outside of
    # image ... launches).
    program_start = _STARTUP_TIMESTAMPS.get('program_start')
    main_entry = _STARTUP_TIMESTAMPS.get('main_entry')
    pretrain_entry = _STARTUP_TIMESTAMPS.get('pretrain_entry')

    # Initialize program_start_global with a fallback value in case set_startup_timestamps() wasn't called
    program_start_global = _TRAIN_START_TIME
    if _STARTUP_TIMESTAMPS['program_start'] is not None:
        program_start_global = torch.tensor([_STARTUP_TIMESTAMPS['program_start']], dtype=torch.double, device='cuda')
        torch.distributed.all_reduce(program_start_global, op=torch.distributed.ReduceOp.MIN)
        program_start_global = program_start_global.item()
    set_startup_timestamps(program_start=program_start_global)

    global _LEGACY_TRAIN_START_TIME
    start_time_tensor = torch.tensor([_LEGACY_TRAIN_START_TIME], dtype=torch.double, device='cuda')
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    _LEGACY_TRAIN_START_TIME = start_time_tensor.item()

    # Capture megatron init end time (matches original time.time() placement)
    megatron_init_end = time.time()

    app_metrics = {}
    app_metrics['app_start_time'] = round(program_start_global * 1000.0)
    app_metrics['app_model_init_start_time'] = round(program_start_global * 1000.0)

    # Print basic megatron init time (using global min start)
    # NOTE(asolergi-nv): This is not entirely accurate, but we keep it for backwards compatibility.
    print_rank_0(
        'time to initialize megatron (seconds): {:.3f}'.format(megatron_init_end - _LEGACY_TRAIN_START_TIME)
    )

    # Note, not entirely accurate as rank 0 might not be the first or last to hit these timestamps
    print_datetime('after in-process setup and before initialize_megatron', timestamp_after_inprocess_setup)
    print_datetime('after in-job setup and before initialize_megatron', timestamp_after_in_job_setup)

    if program_start is not None and main_entry is not None and pretrain_entry is not None:
        # Inject startup deltas into timers
        startup_timers = {
            'startup-program-entry-spread': program_start - program_start_global, # Local program start timestamp vs the global earliest program start timestamp
            'startup-library-setup': main_entry - program_start, # Local library imports
            'startup-program-setup': pretrain_entry - main_entry, # Local __main__ entry to pretrain entry
            'startup-in-process-setup': timestamp_after_inprocess_setup - pretrain_entry, # Local in-process setup
            'startup-in-job-setup': timestamp_after_in_job_setup - timestamp_after_inprocess_setup, # Local in-job setup
            'startup-initialize-megatron': timestamp_after_initialize_megatron - timestamp_after_in_job_setup, # Local initialize megatron
            'startup-set-jit-fusion-options': timestamp_after_set_jit_fusion_options - timestamp_after_initialize_megatron, # Local set JIT fusion options
            'all-reduce-start-timestamps-tensor': megatron_init_end - timestamp_after_set_jit_fusion_options, # 2x All-reduce, first collective call
            'startup-megatron-init-local': megatron_init_end - pretrain_entry, # Local megatron init
            'startup-megatron-init-global': megatron_init_end - program_start_global, # Local megatron init vs the global earliest program start timestamp
        }
        for name, delta in startup_timers.items():
            timers(name, log_level=0).set_elapsed(delta)
        timers.log(list(startup_timers.keys()), barrier=True)

        # Print rank 0's absolute timestamps
        startup_timestamps = {
            'before library-setup': program_start,
            'after library-setup': main_entry,
            'before megatron-init': pretrain_entry,
        }
        for name, ts in startup_timestamps.items():
            ts_str = datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S.%f')
            print_rank_0(f'[{name}] datetime: {ts_str}')

    print_datetime('after megatron is initialized')
    app_metrics['app_model_init_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track E2E metrics on pretrain start
    one_logger_utils.on_pretrain_start()

    # Context used for persisting some state between checkpoint saves.
    if cfg_container.checkpoint.non_persistent_ckpt_type == 'local':
        try:
            from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (
                LocalCheckpointManager,
            )
            from nvidia_resiliency_ext.checkpointing.local.replication.group_utils import (
                GroupWrapper,
                parse_group_sequence,
            )
            from nvidia_resiliency_ext.checkpointing.local.replication.strategies import (
                CliqueReplicationStrategy,
            )
        except ModuleNotFoundError:
            raise RuntimeError(
                "The 'nvidia_resiliency_ext' module is required for local "
                "checkpointing but was not found. Please ensure it is installed."
            )

        if cfg_container.checkpoint.replication:
            repl_strategy = CliqueReplicationStrategy.from_replication_params(
                cfg_container.checkpoint.replication_jump, cfg_container.checkpoint.replication_factor
            )
        else:
            repl_strategy = None

        checkpointing_context = {
            'local_checkpoint_manager': LocalCheckpointManager(
                cfg_container.checkpoint.non_persistent_local_ckpt_dir, repl_strategy=repl_strategy
            )
        }
    else:
        checkpointing_context = {}

    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
        model_provider, model_type, checkpointing_context=checkpointing_context
    )

    timers('model-and-optimizer-setup').stop()
    print_datetime('after model, optimizer, and learning rate ' 'scheduler are built')
    model_cfg = get_model_config(model[0])

    # Build a separate inference model for RL if requested.
    inference_model = None
    if args.perform_rl_step:
        if (
            args.rl_inference_tensor_model_parallel_size is not None
            or args.rl_inference_pipeline_model_parallel_size is not None
            or args.rl_inference_expert_model_parallel_size is not None
            or args.rl_inference_expert_tensor_model_parallel_size is not None
        ):
            from megatron.rl.parallel_utils import build_inference_pg_collection

            print_rank_0(
                "Building separate RL inference model with custom parallelism: "
                f"TP={args.rl_inference_tensor_model_parallel_size}, "
                f"PP={args.rl_inference_pipeline_model_parallel_size}, "
                f"EP={args.rl_inference_expert_model_parallel_size}, "
                f"ExptTP={args.rl_inference_expert_tensor_model_parallel_size}"
            )
            inference_pg_collection = build_inference_pg_collection(
                args.world_size,
                tp_size=args.rl_inference_tensor_model_parallel_size,
                pp_size=args.rl_inference_pipeline_model_parallel_size,
                ep_size=args.rl_inference_expert_model_parallel_size,
                expt_tp_size=args.rl_inference_expert_tensor_model_parallel_size,
                use_tp_pp_dp_mapping=args.use_tp_pp_dp_mapping,
            )

            # Build an isolated inference config so training config remains unchanged
            inference_config = copy.deepcopy(model_cfg)
            if args.rl_inference_tensor_model_parallel_size is not None:
                inference_config.tensor_model_parallel_size = args.rl_inference_tensor_model_parallel_size
            if args.rl_inference_pipeline_model_parallel_size is not None:
                inference_config.pipeline_model_parallel_size = (
                    args.rl_inference_pipeline_model_parallel_size
                )
            if args.rl_inference_expert_model_parallel_size is not None:
                inference_config.expert_model_parallel_size = (
                    args.rl_inference_expert_model_parallel_size
                )
            if args.rl_inference_expert_tensor_model_parallel_size is not None:
                inference_config.expert_tensor_parallel_size = (
                    args.rl_inference_expert_tensor_model_parallel_size
                )

            # Optionally allocate the RL inference model weights from a unified virtual memory (UVM)
            # mempool so we can prefetch weights to CPU when idle while keeping CUDA-graph-safe pointers.
            # Alternatively, use torch_memory_saver to offload the weights to CPU when idle.
            uvm_mempool = None
            uvm_level = args.rl_inference_model_unified_memory_level
            if uvm_level and uvm_level > 0:
                uvm_mempool = create_unified_mempool()

            # Determine which context manager to use for model allocation
            # Use torch_memory_saver if offloading is requested but UVM is not enabled
            use_torch_saver_for_inference_model = (
                args.rl_offload_inference_model_weights_when_idle
                and uvm_level == 0
                and HAVE_TORCH_MEMORY_SAVER
            )
            if use_torch_saver_for_inference_model:
                # Use torch_memory_saver for offloading - allocate within a tagged region
                model_alloc_ctx = torch_memory_saver.region(
                    tag="rl_inference_model", enable_cpu_backup=True
                )
            elif uvm_mempool is not None:
                model_alloc_ctx = torch.cuda.use_mem_pool(uvm_mempool)
            else:
                model_alloc_ctx = nullcontext()

            with model_alloc_ctx:
                inference_model = get_model(
                    model_provider,
                    model_type,
                    wrap_with_ddp=False,
                    pg_collection=inference_pg_collection,
                    config=inference_config,
                )
            inference_model[0].eval()

        # Validate: offloading flag requires a separate inference model
        if args.rl_offload_inference_model_weights_when_idle and inference_model is None:
            raise ValueError(
                "--rl-offload-inference-model-weights-when-idle requires a separate inference model. "
                "This flag is only useful when doing refit since the weights are shared with the training model."
            )

    # Data stuff.
    app_metrics['app_build_dataiters_start_time'] = one_logger_utils.get_timestamp_in_ms()
    timers('train/valid/test-data-iterators-setup', log_level=0).start(barrier=True)
    if args.virtual_pipeline_model_parallel_size is not None:
        train_data_iterator = []
        valid_data_iterator = []
        test_data_iterator = []
        for vp_stage in range(len(model)):
            dataset_provider_parameters = inspect.signature(train_valid_test_dataset_provider).parameters
            assert "vp_stage" in dataset_provider_parameters, \
                "vp_stage must be a kwarg in train_valid_test_dataset_provider when using virtual pipeline parallelism"
            vp_stage_train_valid_test_dataset_provider = \
                functools.partial(train_valid_test_dataset_provider, vp_stage=vp_stage)
            if getattr(train_valid_test_dataset_provider, 'is_distributed', False):
                vp_stage_train_valid_test_dataset_provider.is_distributed = True
            iterators = build_train_valid_test_data_iterators(
                vp_stage_train_valid_test_dataset_provider
            )
            train_data_iterator.append(iterators[0])
            valid_data_iterator.append(iterators[1])
            test_data_iterator.append(iterators[2])
    else:
        train_data_iterator, valid_data_iterator, test_data_iterator = (
            build_train_valid_test_data_iterators(train_valid_test_dataset_provider)
        )
    timers('train/valid/test-data-iterators-setup').stop()
    qb_force.setup(train_valid_test_dataset_provider)
    print_datetime('after dataloaders are built')
    app_metrics['app_build_dataiters_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track if training is enabled. Can only be done once args.do_train is assigned after dataloader is built.
    one_logger_utils.track_config_flags(
        args.train_iters,
        cfg_container.validation.skip_train,
        args.do_train,
        args.do_valid,
        args.do_test,
        args.dataloader_type,
    )

    # Print setup timing.
    print_rank_0('done with setup ...')
    timers.log(['model-and-optimizer-setup', 'train/valid/test-data-iterators-setup'], barrier=True)

    one_logger = get_one_logger()
    one_logger and one_logger.log_metrics(app_metrics)

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        # Add job name to the wandb config to make it easier to run more singleton dependency jobs.
        wandb_writer.config.update({'slurm_job_name': os.getenv("SLURM_JOB_NAME", "N/A")})

    if not cfg_container.validation.skip_train or args.perform_rl_step:
        if cfg_container.validation.skip_train:
            print_rank_0('RL inference-only mode (--skip-train --perform-rl-step) ...')
        else:
            print_rank_0('training ...')

        iteration = 0
        args.curr_iteration = iteration
        if args.do_train and (args.train_iters or 0) > 0:
            iteration, num_floating_point_operations_so_far = train(
                forward_step_func,
                model,
                optimizer,
                opt_param_scheduler,
                train_data_iterator,
                valid_data_iterator,
                process_non_loss_data_func,
                model_cfg,
                checkpointing_context,
                non_loss_data_func,
                inference_model,
            )

        print_datetime('after training is done')

        if not cfg_container.validation.skip_train and cfg_container.checkpoint.save and iteration != 0 and iteration % cfg_container.checkpoint.save_interval != 0:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator
            )

        one_logger and one_logger.log_metrics(
            {'app_train_loop_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )

    else:
        print_rank_0('skipping training (--skip-train is on) ...')

        iteration = args.iteration

    if args.qb_force_sweep_batches:
        if args.qb_force_sweep_per_layer:
            qb_force.run_iqb_sweep(model, forward_step_func, model_cfg)
        else:
            qb_force.run_sweep(model, forward_step_func, model_cfg)
        args.do_valid = False
        args.do_test = False

    if args.do_valid:
        prefix = f'iteration {iteration} on validation set'
        if args.perform_rl_step:
            rl_eval_model = model
            rl_training_model = None
            if inference_model is not None:
                inf_core = unwrap_model(inference_model[0])
                # If separate inference and training models, swap training weights
                # back to the inference model for RL evaluation.
                rl_utils._maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
                swap_model_weights(model, inference_model, args.refit_method)
                rl_eval_model = inference_model
                rl_training_model = model
            rl_utils.evaluate_and_print_results_rl(
                valid_data_iterator,
                rl_eval_model,
                optimizer,
                iteration,
                write_to_tensorboard=not cfg_container.validation.skip_train,
                training_model=rl_training_model,
            )
        else:
            qb_force.force_before_eval(model, forward_step_func, model_cfg, iteration)
            evaluate_and_print_results(
                prefix, forward_step_func,
                valid_data_iterator, model,
                iteration, process_non_loss_data_func, model_cfg,
                verbose=True, write_to_tensorboard=not cfg_container.validation.skip_train,
                non_loss_data_func=non_loss_data_func
            )

    if args.do_test:
        prefix = f'iteration {iteration} on test set'
        evaluate_and_print_results(
            prefix,
            forward_step_func,
            test_data_iterator,
            model,
            iteration,
            process_non_loss_data_func,
            model_cfg,
            verbose=True,
            write_to_tensorboard=not cfg_container.validation.skip_train,
            non_loss_data_func=non_loss_data_func,
        )

    # Finalize async saves before finishing wandb: the finalize callback logs the checkpoint to wandb.
    ft_integration.on_checkpointing_start()
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.finish()

    one_logger and one_logger.log_metrics(
        {'app_finish_time': one_logger_utils.get_timestamp_in_ms()}
    )

    if args.perform_rl_step:
        rl_utils.rl_inference_interface_shutdown()

    ft_integration.shutdown()
    one_logger_utils.finish()

    if (
        args.do_train
        and (args.train_iters or 0) > 0
        and iteration >= args.train_iters
        and args.save is not None
        and torch.distributed.get_rank() == 0
    ):
        Path(args.save).joinpath('done').touch()


def update_train_iters(args):

    # For iteration-based training, we don't need to do anything
    if args.train_iters:
        return

    if args.step_batch_size_schedule is not None:
        # Sample based training with step batch size schedule.
        iterations = 0
        consumed_samples = 0
        while consumed_samples < args.train_samples:
            update_num_microbatches(consumed_samples, consistency_check=False)
            consumed_samples += get_current_global_batch_size()
            iterations += 1
        # Reset
        update_num_microbatches(0, consistency_check=False)
        args.train_iters = iterations
    else:
        # Constant batch size with sample-based training.
        args.train_iters = args.train_samples // args.global_batch_size

    print_rank_0(f'setting training iterations to {args.train_iters}')


def get_model(model_provider_func, model_type=ModelType.encoder_or_decoder, wrap_with_ddp=True, config=None, pg_collection=None):
    """Build the model."""
    args = get_args()
    args.model_type = model_type
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        if args.create_all_gather_group:
            timeout = timedelta(minutes=args.distributed_timeout_minutes) if args.distributed_timeout_minutes else None
            dp_cp_ag, expt_dp_ag = create_all_gather_groups(
                for_expert_parallelism=(args.expert_model_parallel_size > 1),
                timeout=timeout,
            )
            pg_collection.dp_cp_ag = dp_cp_ag
            pg_collection.expt_dp_ag = expt_dp_ag

            print_rank_0("> created all-gather process groups for AG/RS overlap")
            if expt_dp_ag is not None:
                print_rank_0(">   including expert parallelism AG group")

    if has_nvidia_modelopt:
        from megatron.post_training.checkpointing import has_modelopt_state

        # [ModelOpt]: Check if the checkpoint is a ModelOpt checkpoint and
        # set a flag to use our model provider if so.
        if args.load is not None and has_modelopt_state(args.load):
            print_rank_0(f'ModelOpt checkpoint detected')
            args.modelopt_enabled = True
        elif getattr(args, "export_kd_teacher_load", None):
            # For distillation ckpts without ModelOpt state
            args.modelopt_enabled = True

    # Build model.
    def build_model():
        if (
            get_pg_size(pg_collection.pp) > 1
            and args.virtual_pipeline_model_parallel_size is not None
        ):
            model = []
            vp_size = args.virtual_pipeline_model_parallel_size
            for i in range(vp_size):
                # Set pre_process and post_process only after virtual rank is set.
                pre_process = is_pp_first_stage(pg_collection.pp) and is_vp_first_stage(
                    vp_stage=i, vp_size=vp_size
                )
                post_process = is_pp_last_stage(pg_collection.pp) and is_vp_last_stage(
                    vp_stage=i, vp_size=vp_size
                )
                this_model = model_provider_func(
                    pre_process=pre_process,
                    post_process=post_process,
                    vp_stage=i,
                    config=config,
                    pg_collection=pg_collection,
                )
                this_model.model_type = model_type
                this_model.vp_stage = i
                model.append(this_model)
        else:
            pre_process = is_pp_first_stage(pg_collection.pp)
            post_process = is_pp_last_stage(pg_collection.pp)
            model = model_provider_func(
                pre_process=pre_process,
                post_process=post_process,
                config=config,
                pg_collection=pg_collection,
            )
            model.model_type = model_type
        return model


    if args.init_model_with_meta_device:
        with torch.device('meta'):
            model = build_model()
    else:
        model = build_model()

    if not isinstance(model, list):
        model = [model]

    # Set tensor model parallel attributes if not set.
    # Only parameters that are already tensor model parallel have these
    # attributes set for them. We should make sure the default attributes
    # are set for all params so the optimizer can use them.
    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)

    # Print number of parameters.
    num_parameters = sum(
        [sum([p.nelement() for p in model_module.parameters()]) for model_module in model]
    )
    if get_pg_rank(pg_collection.dp) == 0 and get_pg_rank(pg_collection.cp) == 0:
        print(
            ' > number of parameters on (tensor, pipeline) '
            'model parallel rank ({}, {}): {}'.format(
                get_pg_rank(pg_collection.tp),
                get_pg_rank(pg_collection.pp),
                num_parameters,
            ),
            flush=True,
        )

    # GPU allocation.
    # For FSDP2, we don't allocate GPU memory here. We allocate GPU memory
    # in the fully_shard function of FSDP2 instead.
    if (
        not (args.use_torch_fsdp2 and args.use_cpu_initialization)
        and not args.init_model_with_meta_device
    ):
        for model_module in model:
            model_module.cuda(torch.cuda.current_device())

    # Fp16 conversion.
    if args.fp16 or args.bf16:
        config = get_model_config(model[0])
        model = [Float16Module(config, model_module) for model_module in model]

    # Materialize tensors on meta device (GPU allocation) if not using FSDP2 and not using Megatron FSDP.
    if args.init_model_with_meta_device and not args.use_torch_fsdp2 and not args.use_megatron_fsdp:
        model = [to_empty_if_meta_device(model_module, device=torch.device("cuda")) for model_module in model]

    # Before TE2.x: The model_module.bfloat16()/model_module.half() above will call the inplace
    #               copy of TE's Float8Tensor, which will write an unwanted value (amax calculated
    #               from the current fp8 param) to its amax_history. The below function will correct
    #               the amax_history back.
    # After TE2.x: Below function is an empty function and does nothing.
    correct_amax_history_if_needed(model)

    # Single-batch experiments: only the routers learn (before DDP, which buffers trainable params).
    if getattr(args, "train_router_only", False):
        for model_module in model:
            for name, param in model_module.named_parameters():
                if '.router.' not in name:
                    param.requires_grad_(False)

    if wrap_with_ddp:
        if args.use_torch_fsdp2:
            assert HAVE_FSDP2, "Torch FSDP2 requires torch>=2.4.0"
            DP = torch_FSDP
        elif args.use_megatron_fsdp:
            DP = megatron_FSDP
        else:
            DP = DDP

        config = get_model_config(model[0])

        if getattr(args, "use_torch_fsdp2", False):
            reshard_after_forward = getattr(args, "torch_fsdp2_reshard_after_forward", True)
            ddp_config = TorchFullyShardedDataParallelConfig(reshard_after_forward=reshard_after_forward)
        else:
            if args.ddp_num_buckets is not None:
                assert args.ddp_bucket_size is None, \
                    "Cannot specify both --ddp-num-buckets and --ddp-bucket-size"
                assert args.ddp_num_buckets > 0, \
                    "--ddp-num-buckets must be greater than 0"
                bucket_size = num_parameters // args.ddp_num_buckets
            else:
                bucket_size = args.ddp_bucket_size

            # Initialize DDPConfig.
            ddp_config = get_megatron_ddp_config(args)
            ddp_config.bucket_size = bucket_size

            # In the Megatron FSDP and DDP use path, we need to initialize the bucket size.
            # If bucket_size is not provided as an input, use sane default.
            # If using very large dp_sizes, make buckets larger to ensure that chunks used in NCCL
            # ring-reduce implementations are large enough to remain bandwidth-bound rather than
            # latency-bound.
            if ddp_config.bucket_size is None:
                ddp_config.bucket_size = max(
                    40000000, 1000000 * mpu.get_data_parallel_world_size(with_context_parallel=True)
                )
            # Set bucket_size to infinity if overlap_grad_reduce is False.
            if not ddp_config.overlap_grad_reduce:
                ddp_config.bucket_size = None

        # Setup stream for ddp initialization. The side-stream may be necessary for cuda graph
        #  capture support with DDP, but we sync it with the current stream to avoid races.
        ddp_stream = torch.cuda.Stream()
        # Wait for the default stream to complete before starting ddp_stream
        ddp_stream.wait_stream(torch.cuda.current_stream())
        # Make ddp_stream start after whatever the default stream already queued
        with torch.cuda.stream(ddp_stream):
            # Megatron-FSDP reads dtypes from ddp_config; pass pg_collection for AG/RS overlap.
            dp_init_kwargs = {}
            if args.use_megatron_fsdp:
                dp_init_kwargs["pg_collection"] = pg_collection

            wrapped_model = []
            for model_chunk_idx, model_chunk in enumerate(model):
                chunk_kwargs = dict(dp_init_kwargs)
                disable_bucketing = (
                    (model_chunk_idx > 0)
                    or args.overlap_param_gather_with_optimizer_step
                )

                # Pre-compute parameter layouts for the distributed optimizer.
                # Only pass to DDP; FSDP variants don't accept full_param_layout.
                if args.use_distributed_optimizer and DP is DDP:
                    all_params = [
                        p for p in model_chunk.parameters() if p.requires_grad
                    ]
                    pp_rank = mpu.get_pipeline_model_parallel_rank()
                    effective_bucket_size = (
                        None
                        if disable_bucketing or pp_rank > 0
                        else ddp_config.bucket_size
                    )
                    chunk_kwargs["full_param_layout"] = (
                        DistributedOptimizer.compute_full_param_layout(
                            all_params,
                            effective_bucket_size,
                            mpu.get_data_parallel_world_size(with_context_parallel=True),
                            ddp_config,
                            expert_data_parallel_world_size=(
                                mpu.get_expert_data_parallel_world_size()
                            ),
                        )
                    )

                wrapped_model.append(
                    DP(
                        config=config,
                        ddp_config=ddp_config,
                        module=model_chunk,
                        disable_bucketing=disable_bucketing,
                        **chunk_kwargs,
                    )
                )
            model = wrapped_model
        # End of setup_stream
        # Critical: ensure side-stream work completes before touching params on default stream
        torch.cuda.current_stream().wait_stream(ddp_stream)

        # Broadcast params from data parallel src rank to other data parallel ranks.
        if args.data_parallel_random_init:
            for model_module in model:
                model_module.broadcast_params()

    return model


def get_optimizer_param_scheduler(optimizer):
    """Build the learning rate scheduler."""
    args = get_args()

    # Iteration-based training.
    if args.train_iters:
        if args.lr_decay_iters is None:
            args.lr_decay_iters = args.train_iters
        lr_decay_steps = args.lr_decay_iters * args.global_batch_size
        wd_incr_steps = args.train_iters * args.global_batch_size
        wsd_decay_steps = None
        if args.lr_wsd_decay_iters is not None:
            wsd_decay_steps = args.lr_wsd_decay_iters * args.global_batch_size
        if args.lr_warmup_fraction is not None:
            lr_warmup_steps = args.lr_warmup_fraction * lr_decay_steps
        else:
            lr_warmup_steps = args.lr_warmup_iters * args.global_batch_size
    # Sample-based training.
    elif args.train_samples:
        # We need to set training iters for later use. Technically
        # we need to adjust the training samples too (due to last
        # batch being incomplete) but we leave it as is for now.
        update_train_iters(args)
        if args.lr_decay_samples is None:
            args.lr_decay_samples = args.train_samples
        lr_decay_steps = args.lr_decay_samples
        wd_incr_steps = args.train_samples
        wsd_decay_steps = args.lr_wsd_decay_samples
        if args.lr_warmup_fraction is not None:
            lr_warmup_steps = args.lr_warmup_fraction * lr_decay_steps
        else:
            lr_warmup_steps = args.lr_warmup_samples
    else:
        raise Exception('either train-iters or train-samples should be provided.')

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=args.lr_warmup_init,
        max_lr=args.lr,
        min_lr=args.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=args.lr_decay_style,
        start_wd=args.start_weight_decay,
        end_wd=args.end_weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=args.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=args.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=args.override_opt_param_scheduler,
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=args.lr_wsd_decay_style,
    )

    return opt_param_scheduler


def _uses_balance_only_bias_adder(args: Any) -> bool:
    return getattr(args, 'moe_learnable_bias_type', 'none') == 'bias_adder_balance_only'


def _has_aux_loss_coeff_tied_parameter_lr(args: Any) -> bool:
    return _uses_balance_only_bias_adder(args) or getattr(
        args, 'tie_learnable_bias_lr_to_aux_loss_coeff', False
    )


def get_megatron_optimizer_config(args: Any) -> OptimizerConfig:
    """Return a Megatron optimizer config object from Megatron's arguments."""

    kwargs = {}
    for f in dataclasses.fields(OptimizerConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)
    config = OptimizerConfig(**kwargs)

    # Construct the appropriate config_overrides object. This default handles many cases, but
    #  can be added to as needed by the user, or replaced entirely with a custom override.
    config_overrides = get_standard_config_overrides(config=config)
    if _uses_balance_only_bias_adder(args):
        aux_loss_coeff = args.moe_aux_loss_coeff
        aux_only_override = {
            'max_lr': config.lr * aux_loss_coeff,
            'is_aux_loss_coeff_tied': True,
        }
        if config.min_lr is not None:
            aux_only_override['min_lr'] = config.min_lr * aux_loss_coeff
        config_overrides[ParamKey(attr='is_moe_aux_only_parameter')] = aux_only_override
    else:
        moe_learnable_bias_lr_mult = getattr(args, 'moe_learnable_bias_lr_mult', None)
        if moe_learnable_bias_lr_mult is not None:
            moe_learnable_bias_override = {
                'max_lr': config.lr * moe_learnable_bias_lr_mult
            }
            if config.min_lr is not None:
                moe_learnable_bias_override['min_lr'] = (
                    config.min_lr * moe_learnable_bias_lr_mult
                )
            config_overrides[ParamKey(attr='is_moe_learnable_bias_parameter')] = (
                moe_learnable_bias_override
            )

    moe_router_lr_mult = getattr(args, 'moe_router_lr_mult', 1.0)
    if moe_router_lr_mult != 1.0:
        split_router_override = {'max_lr': config.lr * moe_router_lr_mult}
        if config.min_lr is not None:
            split_router_override['min_lr'] = config.min_lr * moe_router_lr_mult
        config_overrides[ParamKey(attr='is_split_moe_router_parameter')] = split_router_override

    return config, config_overrides


def get_megatron_ddp_config(args: argparse.Namespace) -> DistributedDataParallelConfig:
    """Return an MCore DDPConfig from the argparse arguments."""

    kwargs = {}
    for f in dataclasses.fields(DistributedDataParallelConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)
    kwargs["grad_reduce_in_fp32"] = args.accumulate_allreduce_grads_in_fp32
    kwargs["check_for_nan_in_grad"] = args.check_for_nan_in_loss_and_grad
    kwargs["check_for_large_grads"] = args.check_for_large_grads
    kwargs["pad_buckets_for_high_nccl_busbw"] = args.ddp_pad_buckets_for_high_nccl_busbw
    kwargs["reduce_scatter_with_fp32_accumulation"] = args.ddp_reduce_scatter_with_fp32_accumulation
    kwargs["param_name_patterns_for_fp32_local_accumulation"] = \
        tuple(args.ddp_param_name_patterns_for_fp32_local_accumulation)
    kwargs["average_in_collective"] = args.ddp_average_in_collective
    # Megatron-FSDP arguments.
    kwargs["megatron_fsdp_main_params_dtype"] = args.megatron_fsdp_main_params_dtype
    kwargs["megatron_fsdp_main_grads_dtype"] = args.megatron_fsdp_main_grads_dtype
    kwargs["megatron_fsdp_grad_comm_dtype"] = args.megatron_fsdp_grad_comm_dtype
    kwargs["megatron_fsdp_use_decoupled_grad"] = args.use_precision_aware_optimizer

    return DistributedDataParallelConfig(**kwargs)


def setup_model_and_optimizer(
    model_provider_func,
    model_type,
    checkpointing_context=None,
):
    """Setup model and optimizer."""
    args = get_args()
    timers = get_timers()
    one_logger = get_one_logger()

    # Typically, --skip-train is the only thing needed to disable the optimizer.
    has_normal_optimizer = not args.skip_train
    # Even with --skip-train, RL still creates an optimizer unless --no-load-optim is set.
    has_rl_optimizer = args.perform_rl_step and not args.no_load_optim
    skip_optimizer = not (has_normal_optimizer or has_rl_optimizer)
    wrap_with_ddp = not skip_optimizer
    load_optimizer = (
        not skip_optimizer
        and args.load is not None
        and not args.finetune
        and not args.no_load_optim
    )
    restored_moe_aux_loss_coeff = _restore_tied_moe_aux_loss_coeff_for_resume(
        args, checkpointing_context, load_optimizer
    )
    model = get_model(model_provider_func, model_type, wrap_with_ddp=wrap_with_ddp)
    unwrapped_model = unwrap_model(model)

    one_logger and one_logger.log_metrics({"app_build_optimzer_start_time": one_logger_utils.get_timestamp_in_ms()})
    if skip_optimizer:
        optimizer, opt_param_scheduler = None, None
        # In RL inference-only mode, train_iters must still be set despite having no optimizer.
        if args.perform_rl_step:
            update_train_iters(args)
    else:
        config, config_overrides = get_megatron_optimizer_config(args)
        config.timers = timers
        if getattr(args, "use_mup", False):
            model_config_source = (
                unwrapped_model[0] if isinstance(unwrapped_model, list) else unwrapped_model
            )
            model_config = get_model_config(model_config_source)
            mup_overrides = get_mup_config_overrides(
                config=config,
                mup_width_mult=model_config.mup_width_mult,
                optimizer_type=config.optimizer,
            )
            if mup_overrides:
                config_overrides = {**(config_overrides or {}), **mup_overrides}

        optimizer = get_megatron_optimizer(
            config,
            model,
            config_overrides=config_overrides,
            use_gloo_process_groups=args.use_gloo_process_groups,
            dump_param_to_param_group_map=args.dump_param_to_param_group_map,
        )
        opt_param_scheduler = get_optimizer_param_scheduler(optimizer)

    one_logger and one_logger.log_metrics({"app_build_optimzer_finish_time": one_logger_utils.get_timestamp_in_ms()})

    if args.moe_use_upcycling:
        torch.distributed.barrier()
        assert not checkpoint_exists(args.save), (
            "The upcycling destination directory already exists. "
            "Please check if --moe-use-upcycling is mistakenly enabled. "
            "Upcycling should only be set for the first run when converting the dense model. "
            "All subsequent runs should remove this flag. "
        )
        # before changing moe related global args, save them in local variables
        num_experts = args.num_experts
        expert_model_parallel_size = args.expert_model_parallel_size
        moe_ffn_hidden_size = args.ffn_hidden_size

        # set dense model related args in to global args before getting dense model
        args.num_experts = None
        args.expert_model_parallel_size = 1
        args.ffn_hidden_size = moe_ffn_hidden_size * args.moe_upcycling_granularity

        # get dense model
        dense_model_for_upcycling = get_model(model_provider_func, model_type)

        # recover moe upcycling related args in global args before executing upcycling
        args.num_experts = num_experts
        args.expert_model_parallel_size = expert_model_parallel_size
        args.ffn_hidden_size = moe_ffn_hidden_size

        # execute upcycling
        _, args.num_floating_point_operations_so_far = upcycling_utils.load_and_upcycle_model(
            load_checkpoint,
            unwrapped_model,
            dense_model_for_upcycling,
            load_kwargs={
                'model': dense_model_for_upcycling,
                'optimizer': None,
                'opt_param_scheduler': None,
            },
        )
        args.iteration = 1
        save_checkpoint(
            args.iteration, model, None, None, args.num_floating_point_operations_so_far
        )
        torch.distributed.barrier()
        del dense_model_for_upcycling
        if (args.fp16 or args.bf16) and optimizer is not None:
            optimizer.reload_model_params()
        print_rank_0(f'Upcycled checkpoint saved to {args.save}')

    if (
        args.load is not None or args.pretrained_checkpoint is not None
    ) and not args.moe_use_upcycling:
        one_logger and one_logger.log_metrics(
            {'load_checkpoint_start_time': one_logger_utils.get_timestamp_in_ms()}
        )
        timers('load-checkpoint', log_level=0).start(barrier=True)

        args.iteration, args.num_floating_point_operations_so_far = load_checkpoint(
            model,
            optimizer,
            opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=HAVE_FSDP2
            and getattr(args, "use_torch_fsdp2", False)
            and args.ckpt_format == "torch_dist",
        )
        if restored_moe_aux_loss_coeff is not None:
            _clamp_restored_moe_aux_loss_coeff_after_load(
                args,
                unwrapped_model,
                optimizer,
                opt_param_scheduler,
                restored_moe_aux_loss_coeff,
            )
        timers('load-checkpoint').stop(barrier=True)
        timers.log(['load-checkpoint'])
        one_logger and one_logger.log_metrics(
            {
                'load_checkpoint_finish_time': one_logger_utils.get_timestamp_in_ms(),
                'load_checkpoint_time': timers('load-checkpoint').active_time(),
            }
        )
    else:
        args.iteration = 0
        args.num_floating_point_operations_so_far = 0

    # Validate that the world size can accommodate the current batch size.
    # This catches the case where GPUs were scaled up mid-training but the
    # current position in the batch size schedule yields a batch size that
    # is too small for the number of data-parallel replicas.
    num_microbatches = get_num_microbatches()
    current_global_batch_size = get_current_global_batch_size()
    data_parallel_size = mpu.get_data_parallel_world_size()
    assert num_microbatches is not None and num_microbatches >= 1, (
        f'current global batch size ({current_global_batch_size}) is too small for '
        f'micro_batch_size ({args.micro_batch_size}) * data_parallel_size ({data_parallel_size}) = '
        f'{args.micro_batch_size * data_parallel_size}. The world size cannot accommodate the '
        f'batch size. This can happen when resuming with more GPUs than the current batch size '
        f'schedule entry supports.'
    )

    # get model without FP16 and/or DDP wrappers
    if (
        args.iteration == 0
        and len(unwrapped_model) == 1
        and hasattr(unwrapped_model[0], 'init_state_dict_from_bert')
    ):
        print_rank_0("Initializing ICT from pretrained BERT model")
        unwrapped_model[0].init_state_dict_from_bert()
        if args.fp16:
            optimizer.reload_model_params()

    # Convert checkpoint format.
    if args.ckpt_convert_format is not None:
        load_ckpt_format = args.ckpt_format
        args.ckpt_format = args.ckpt_convert_format
        args.save = os.path.join(args.ckpt_convert_save, args.ckpt_convert_format)
        update_use_dist_ckpt(args)

        save_checkpoint(
            args.iteration,
            model,
            optimizer,
            opt_param_scheduler,
            args.num_floating_point_operations_so_far,
            preprocess_common_state_dict_fn=preprocess_common_state_dict,
        )

        print_rank_0("> converted checkpoint: %s -> %s." % (load_ckpt_format, args.ckpt_format))
        torch.distributed.barrier()
        exit()

    return model, optimizer, opt_param_scheduler


def dummy_train_step(data_iterator):
    """Single dummy training step."""
    num_microbatches = get_num_microbatches()
    rerun_state_machine = get_rerun_state_machine()
    while rerun_state_machine.should_run_forward_backward(data_iterator):
        for _ in range(num_microbatches):
            # Re-use methods used in get_batch() from pretrain_{gpt, mamba}.py.
            batch = get_batch_on_this_tp_rank(data_iterator)
            batch = get_batch_on_this_cp_rank(batch)


def train_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler, config, forward_backward_func, iteration=None):
    """Single training step."""
    args = get_args()
    timers = get_timers()

    rerun_state_machine = get_rerun_state_machine()
    save_params_in_this_iteration = (args.save_params_interval is not None and
                                     (iteration + 1) % args.save_params_interval == 0)
    save_activations_in_this_iteration = (args.save_activations_interval is not None and
                                          (iteration + 1) % args.save_activations_interval == 0)
    save_tpe_in_this_iteration = (args.save_tokens_per_expert_interval is not None and
                                  (iteration + 1) % args.save_tokens_per_expert_interval == 0)
    save_wgrads_in_this_iteration = (args.save_wgrads_interval is not None and
                                     (iteration + 1) % args.save_wgrads_interval == 0)
    save_dgrads_in_this_iteration = (args.save_dgrads_interval is not None and
                                     (iteration + 1) % args.save_dgrads_interval == 0)
    while rerun_state_machine.should_run_forward_backward(data_iterator):
        # Set grad to zero.
        for model_chunk in model:
            model_chunk.zero_grad_buffer()
            # If saving main_grads in this iteration, then all-reduce instead of reduce-scatter.
            model_chunk.force_all_reduce = save_wgrads_in_this_iteration
        optimizer.zero_grad()

        if has_nvidia_modelopt:
            # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
            adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
                model,
                seq_length=args.seq_length,
                micro_batch_size=args.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
            )
        else:
            adjust_tensor_shapes_fn = None

        # For the mxfp8_param with reuse_grad_buf_for_mxfp8_param_ag and dp_ag_overlap,
        # we need to call the _copy_main_params_to_param_buffer() after the grad buffer
        # is zeroed by zero_grad_buffer() because param and grad buffer are shared.
        #
        # However, we should skip this on the first iteration when forward_pre_hook is disabled,
        # because:
        # 1. The first iteration's params are already in param.data (from init or checkpoint).
        # 2. Without forward_pre_hook, finish_param_sync() won't be called to zero the grad buffer,
        #    so the main grads will be polluted by the main params.
        if args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather:
            # Check if forward_pre_hook is enabled by checking if hooks are registered.
            forward_pre_hook_enabled = len(model[0].remove_forward_pre_hook_handles) > 0
            if forward_pre_hook_enabled:
                for optim_instance in optimizer.chained_optimizers:
                    if isinstance(optim_instance, DistributedOptimizer):
                        optim_instance._copy_main_params_to_param_buffer()

        # Forward pass.
        if save_activations_in_this_iteration:
            enable_activation_logging(model, args.save)
        if save_tpe_in_this_iteration:
            enable_tokens_per_expert_logging(model, args.save)
        if save_dgrads_in_this_iteration:
            enable_dgrad_logging(model, args.save)
        losses_reduced = forward_backward_func(
            # With moe_qb_layerwise_refit it also keeps the step's micro-batches (qb_refit.py).
            forward_step_func=qb_refit.wrap_forward_step(forward_step_func, config),
            data_iterator=data_iterator,
            model=model,
            num_microbatches=get_num_microbatches(),
            seq_length=args.seq_length,
            micro_batch_size=args.micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
            forward_only=False,
            adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
            force_all_reduce=save_wgrads_in_this_iteration,
        )
        if save_activations_in_this_iteration:
            save_activations(iteration + 1)
            disable_activation_logging()
        if save_tpe_in_this_iteration:
            save_tokens_per_expert(iteration + 1)
            disable_tokens_per_expert_logging()
        if save_dgrads_in_this_iteration:
            save_dgrads(iteration + 1)
            disable_dgrad_logging()

        # Reset force_all_reduce field.
        for model_chunk in model:
            model_chunk.force_all_reduce = False

    def _save_state_dict(attr_name, label):
        # Collect state_dict of the given attribute for each parameter.
        state_dict = defaultdict(dict)
        for model_chunk_id, model_chunk in enumerate(model):
            model_chunk_name = f"model_chunk{model_chunk_id}"
            unwrapped_model_chunk = unwrap_model(model_chunk)
            for param_name, param in unwrapped_model_chunk.named_parameters():
                if getattr(param, attr_name, None) is not None:
                    tensor_on_cpu = getattr(param, attr_name).cpu()
                    state_dict[model_chunk_name][param_name] = tensor_on_cpu

        # iteration is 0-indexed, move to 1-indexed for checkpoint name and logging.
        save_grads(args.save, state_dict, iteration + 1, label)

    # Checkpoint wgrads with parameter names.
    if save_wgrads_in_this_iteration:
        _save_state_dict(attr_name="main_grad", label="wgrads")

    should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
    if should_exit:
        return {}, True, should_checkpoint, should_exit, exit_code, None, None, 0

    # Per-step refits of the quantile-balancing bias, before the optimizer step (qb_refit.py).
    qb_refit.after_forward_backward(model, config, iteration + 1)

    # Empty unused memory.
    if args.empty_unused_memory_level >= 1:
        torch.cuda.empty_cache()

    # Vision gradients.
    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.cancel_gradients_last_layer(args.curr_iteration)

    # Update parameters.
    metagrad_enabled = moe_metagrad_enabled(args)
    metagrad_scalars = _compute_metagrad_scalars(optimizer, args) if metagrad_enabled else {}

    timers('optimizer', log_level=1).start(barrier=args.barrier_with_L1_time)
    update_successful, grad_norm, num_zeros_in_grad = optimizer.step()

    if metagrad_enabled:
        if update_successful:
            _apply_metagrad_scalar_updates(
                args, config, optimizer, opt_param_scheduler, metagrad_scalars
            )
            _save_current_metagrad_sensitivities(optimizer, args)
        else:
            clear_moe_metagrad_raw_sensitivities()
            clear_moe_metagrad_prev_sensitivities()

    # get max attention logit for logging and run clip_qk()
    # Part of MuonClip Optimizer step
    log_max_attention_logit = 0
    if args.qk_clip or args.log_max_attention_logit:
        log_max_attention_logit = clip_qk(model, log_max_only=not args.qk_clip)

    timers('optimizer').stop()

    # Checkpoint params with parameter names.
    if save_params_in_this_iteration:
        _save_state_dict(attr_name="data", label="params")

    # when freezing sub-models we may have a mixture of successful and unsucessful ranks,
    # so we must gather across mp ranks
    update_successful = logical_and_across_model_parallel_group(update_successful)
    # grad_norm and num_zeros_in_grad will be None on ranks without trainable params,
    # so we must gather across mp ranks
    grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm)
    if args.log_num_zeros_in_grad:
        num_zeros_in_grad = reduce_max_stat_across_model_parallel_group(num_zeros_in_grad)

    # Vision momentum.
    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.update_momentum(args.curr_iteration)

    # Update learning rate.
    if update_successful:
        increment = get_num_microbatches() * args.micro_batch_size * args.data_parallel_size
        opt_param_scheduler.step(increment=increment)
        skipped_iter = 0
    else:
        skipped_iter = 1

    # Empty unused memory.
    if args.empty_unused_memory_level >= 2:
        torch.cuda.empty_cache()

    if mpu.is_pipeline_last_stage(ignore_virtual=True):
        # Average loss across microbatches.
        loss_reduced = {}

        for key in losses_reduced[0].keys():
            val = [x[key].view(-1) for x in losses_reduced]
            if val[0].numel() == 2:
                # there is one dict per microbatch. in new reporting, we average
                # over the total number of tokens across the global batch.
                val = torch.vstack(val).sum(dim=0)
                torch.distributed.all_reduce(
                    val,
                    group=mpu.get_data_parallel_group(with_context_parallel=True)
                )
                loss_reduced[key] = val[0] / val[1]
            elif val[0].numel() == 1:
                # legacy behavior, we average over the number of microbatches
                val = torch.cat(val).mean()
                loss_reduced[key] = val
            else:
                raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")
        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        )
    return {}, skipped_iter, should_checkpoint, should_exit, exit_code, grad_norm, num_zeros_in_grad, log_max_attention_logit


def _get_num_moe_logging_layers(args):
    """Return the number of MoE layers represented in MoE logging trackers."""
    if is_hybrid_model(args):
        from operator import itemgetter

        from megatron.core.ssm.mamba_hybrid_layer_allocation import Symbols, get_hybrid_layer_counts

        return itemgetter(Symbols.MOE)(get_hybrid_layer_counts(args.hybrid_layer_pattern))
    return args.num_layers


def _clamp_moe_aux_loss_coeff(coeff):
    if isinstance(coeff, list):
        return [max(0.0, value) for value in coeff]
    return max(0.0, coeff)


def _shift_moe_aux_loss_coeff(coeff, delta):
    if isinstance(coeff, list):
        return _clamp_moe_aux_loss_coeff([value + delta for value in coeff])
    return _clamp_moe_aux_loss_coeff(coeff + delta)


def _scale_moe_aux_loss_coeff(coeff, factor):
    if isinstance(coeff, list):
        return [value * factor for value in coeff]
    return coeff * factor


def _set_moe_aux_loss_coeff(args, coeff):
    args.moe_aux_loss_coeff = coeff
    if getattr(args, 'tie_learnable_bias_lr_to_aux_loss_coeff', False):
        args.moe_learnable_bias_lr_mult = coeff


def _restore_tied_moe_aux_loss_coeff_for_resume(
    args, checkpointing_context, load_optimizer
):
    if (
        not _has_aux_loss_coeff_tied_parameter_lr(args)
        or args.load is None
        or args.moe_use_upcycling
        or args.finetune
    ):
        return None

    checkpoint_coeff = load_moe_aux_loss_coeff_from_checkpoint(
        args, checkpointing_context=checkpointing_context
    )
    if checkpoint_coeff is None:
        return None

    setup_coeff = (
        checkpoint_coeff if load_optimizer else _clamp_moe_aux_loss_coeff(checkpoint_coeff)
    )
    _set_moe_aux_loss_coeff(args, setup_coeff)
    print_rank_0(
        f"Restored moe_aux_loss_coeff={setup_coeff} from checkpoint before "
        "building auxiliary-coefficient-tied LR groups"
    )
    return checkpoint_coeff


def _clamp_restored_moe_aux_loss_coeff_after_load(
    args, unwrapped_model, optimizer, opt_param_scheduler, restored_coeff
):
    clamped_coeff = _clamp_moe_aux_loss_coeff(restored_coeff)
    if clamped_coeff == restored_coeff:
        return

    _set_moe_aux_loss_coeff(args, clamped_coeff)
    model_config_source = (
        unwrapped_model[0] if isinstance(unwrapped_model, list) else unwrapped_model
    )
    get_model_config(model_config_source).moe_aux_loss_coeff = clamped_coeff
    if _has_aux_loss_coeff_tied_parameter_lr(args):
        _update_tied_moe_learnable_bias_lr(
            args, optimizer, opt_param_scheduler, restored_coeff, clamped_coeff
        )
    print_rank_0(
        f"Clamped restored moe_aux_loss_coeff from {restored_coeff} to {clamped_coeff}"
    )


def _log_moe_aux_loss_coeff_to_wandb(wandb_writer, coeff, iteration):
    if not wandb_writer:
        return

    if isinstance(coeff, list):
        wandb_writer.log(
            {f"train/moe_aux_loss_coeff/{idx}": value for idx, value in enumerate(coeff)},
            iteration,
        )
    else:
        wandb_writer.log({"train/moe_aux_loss_coeff": coeff}, iteration)


def _log_moe_router_bias_update_rate_to_wandb(wandb_writer, update_rate, iteration):
    if wandb_writer:
        wandb_writer.log({"train/moe_router_bias_update_rate": update_rate}, iteration)


def _param_group_matches_tied_moe_learnable_bias_lr(param_group, old_max_lr, old_min_lr):
    if param_group.get('default_config', True) or param_group.get('is_decoupled_lr', False):
        return False

    group_max_lr = param_group.get('max_lr')
    if group_max_lr is None or not math.isclose(float(group_max_lr), old_max_lr):
        return False

    group_min_lr = param_group.get('min_lr')
    if old_min_lr is None:
        return group_min_lr is None
    return group_min_lr is not None and math.isclose(float(group_min_lr), old_min_lr)


def _update_tied_moe_learnable_bias_lr(
    args, optimizer, opt_param_scheduler, old_coeff, new_coeff
):
    if (
        optimizer is None
        or opt_param_scheduler is None
        or isinstance(old_coeff, list)
        or isinstance(new_coeff, list)
    ):
        return

    old_max_lr = args.lr * old_coeff
    new_max_lr = args.lr * new_coeff
    old_min_lr = args.min_lr * old_coeff if args.min_lr is not None else None
    new_min_lr = args.min_lr * new_coeff if args.min_lr is not None else None

    balance_only_bias_adder = _uses_balance_only_bias_adder(args)
    for param_group in optimizer.param_groups:
        if balance_only_bias_adder:
            if not param_group.get('is_aux_loss_coeff_tied', False):
                continue
        else:
            has_learnable_bias_param = any(
                getattr(param, 'is_moe_learnable_bias_parameter', False)
                for param in param_group.get('params', [])
            )
            if (
                not has_learnable_bias_param
                and not _param_group_matches_tied_moe_learnable_bias_lr(
                    param_group, old_max_lr, old_min_lr
                )
            ):
                continue

        param_group['max_lr'] = new_max_lr
        if args.min_lr is not None:
            param_group['min_lr'] = new_min_lr

        lr = opt_param_scheduler.get_lr(param_group)
        if isinstance(param_group.get('lr'), torch.Tensor):
            param_group['lr'].fill_(lr)
        else:
            param_group['lr'] = lr


def _metagrad_names(args):
    metagrad_params = getattr(args, 'metagrad_params', 'none')
    if metagrad_params == "width":
        return ("width",)
    if metagrad_params == "coeff":
        return ("coeff",)
    if metagrad_params == "width_and_coeff":
        return ("width", "coeff")
    return ()


def _current_sgd_approx_lr(args, optimizer):
    lr = get_canonical_lr_for_logging(optimizer.param_groups)
    if lr is None and optimizer.param_groups:
        lr = optimizer.param_groups[0].get('lr', args.lr)
    if isinstance(lr, torch.Tensor):
        return float(lr.detach().float().item())
    return float(lr if lr is not None else args.lr)


@torch.no_grad()
def _average_metagrad_raw_sensitivities():
    for raw_by_param in get_moe_metagrad_raw_state().values():
        for param, raw_sensitivity in raw_by_param.values():
            is_expert_parallel = not getattr(param, 'allreduce', True)
            if is_expert_parallel:
                dp_group = mpu.get_expert_data_parallel_group()
            else:
                dp_group = mpu.get_data_parallel_group(with_context_parallel=True)
            dp_size = torch.distributed.get_world_size(group=dp_group)
            if dp_size == 1:
                continue
            torch.distributed.all_reduce(
                raw_sensitivity, op=torch.distributed.ReduceOp.SUM, group=dp_group
            )
            raw_sensitivity.div_(dp_size)


def _get_optimizer_loss_scale(optimizer):
    loss_scale = optimizer.get_loss_scale()
    return float(loss_scale.detach().float().item())


@torch.no_grad()
def _unscale_metagrad_raw_sensitivities(optimizer):
    loss_scale = _get_optimizer_loss_scale(optimizer)
    if loss_scale == 1.0:
        return
    for raw_by_param in get_moe_metagrad_raw_state().values():
        for _, raw_sensitivity in raw_by_param.values():
            raw_sensitivity.div_(loss_scale)


def _get_unscaled_model_param_grad(param, loss_scale):
    grad = getattr(param, 'main_grad', None)
    if grad is None:
        grad = getattr(param, 'grad', None)
    if grad is None:
        return None
    if hasattr(grad, '_local_tensor'):
        grad = grad._local_tensor
    grad = grad.detach().float()
    if loss_scale != 1.0:
        grad = grad / loss_scale
    return grad


@torch.no_grad()
def _compute_metagrad_scalar(optimizer, name):
    loss_scale = _get_optimizer_loss_scale(optimizer)
    prev_sensitivities = get_moe_metagrad_prev_sensitivities(name)
    raw_aux_sensitivities = get_moe_metagrad_raw_sensitivities("aux")
    device = torch.device("cuda", torch.cuda.current_device())
    dense_reduced = torch.zeros(2, device=device)
    expert_reduced = torch.zeros(2, device=device)

    for param_id, (param, prev_sensitivity) in prev_sensitivities.items():
        if not param_is_not_shared(param):
            continue
        is_expert_parallel = not getattr(param, 'allreduce', True)
        tp_group = (
            mpu.get_expert_tensor_parallel_group()
            if is_expert_parallel
            else mpu.get_tensor_model_parallel_group()
        )
        if not tensor_parallel.param_is_not_tensor_parallel_duplicate(
            param, tp_group=tp_group
        ):
            continue

        grad = _get_unscaled_model_param_grad(param, loss_scale)
        if grad is None:
            continue

        raw_aux = raw_aux_sensitivities.get(param_id)
        if raw_aux is not None:
            grad = grad - raw_aux[1].detach().float()

        dot = torch.sum(grad * prev_sensitivity.detach().float())
        reduced = expert_reduced if is_expert_parallel else dense_reduced
        reduced[0].add_(dot)
        reduced[1] = 1.0

    dense_group = mpu.get_model_parallel_group()
    expert_group = mpu.get_expert_tensor_model_pipeline_parallel_group()
    if torch.distributed.get_process_group_ranks(
        dense_group
    ) == torch.distributed.get_process_group_ranks(expert_group):
        dense_reduced.add_(expert_reduced)
        torch.distributed.all_reduce(
            dense_reduced, op=torch.distributed.ReduceOp.SUM, group=dense_group
        )
        reduced = dense_reduced
    else:
        torch.distributed.all_reduce(
            dense_reduced, op=torch.distributed.ReduceOp.SUM, group=dense_group
        )
        torch.distributed.all_reduce(
            expert_reduced, op=torch.distributed.ReduceOp.SUM, group=expert_group
        )
        reduced = dense_reduced + expert_reduced

    if reduced[1].item() == 0:
        return None
    return float(reduced[0].item())


@torch.no_grad()
def _compute_metagrad_scalars(optimizer, args):
    _average_metagrad_raw_sensitivities()
    _unscale_metagrad_raw_sensitivities(optimizer)

    requested_names = _metagrad_names(args)
    metagrad_scalars = {}
    for name in requested_names:
        scalar = _compute_metagrad_scalar(optimizer, name)
        if scalar is not None:
            metagrad_scalars[name] = scalar
    return metagrad_scalars


def _metagrad_param_value(param):
    value = param.detach().cpu().tolist()
    if isinstance(value, list):
        return [float(item) for item in value]
    return float(value)


def _get_or_create_metagrad_optimizer(args):
    state = get_moe_metagrad_scalar_state()
    if state["scalar_optimizer"] is not None:
        return state

    device = torch.device("cuda", torch.cuda.current_device())
    requested_names = _metagrad_names(args)
    params = {}
    restored_params = state.pop("restored_scalar_params", {})
    if "width" in requested_names:
        initial_width = restored_params.get("width", args.moe_load_balance_ste_width)
        width = torch.as_tensor(
            initial_width, dtype=torch.float32, device=device
        )
        params["width"] = torch.nn.Parameter(width)
    if "coeff" in requested_names:
        initial_coeff = restored_params.get("coeff", args.moe_aux_loss_coeff)
        coeff = torch.as_tensor(initial_coeff, dtype=torch.float32, device=device)
        params["coeff"] = torch.nn.Parameter(coeff)

    optimizer = torch.optim.Adam(params.values(), lr=args.metagrad_lr, weight_decay=0.0)
    pending_optimizer_state = state.pop("pending_scalar_optimizer_state", None)
    if pending_optimizer_state is not None:
        optimizer.load_state_dict(pending_optimizer_state)
    state["scalar_params"] = params
    state["scalar_optimizer"] = optimizer
    return state


def _log_metagrad_update(args, metagrad_scalars, metagrad_parameters):
    iteration = getattr(args, "curr_iteration", 0) + 1
    if iteration % args.log_interval != 0 or torch.distributed.get_rank() != 0:
        return
    metrics = {}
    parts = [f"iteration {iteration}"]
    for name in _metagrad_names(args):
        scalar = metagrad_scalars.get(name)
        value = _metagrad_param_value(metagrad_parameters[name])
        parts.extend(
            (
                f"{name}_grad={scalar}",
                f"{name}={value}",
            )
        )
        metrics[f"train/metagrad_{name}_grad"] = scalar
        metrics[f"train/metagrad_{name}"] = value
    print(" metagrad | " + " | ".join(parts), flush=True)
    writer = get_tensorboard_writer()
    if writer:
        for key, value in metrics.items():
            writer.add_scalar(key, value, iteration)
    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.log(metrics, iteration)


def _apply_metagrad_scalar_updates(
    args, model_config, optimizer, opt_param_scheduler, metagrad_scalars
):
    if not metagrad_scalars:
        return

    metagrad_state = _get_or_create_metagrad_optimizer(args)
    metagrad_optimizer = metagrad_state["scalar_optimizer"]
    metagrad_parameters = metagrad_state["scalar_params"]

    metagrad_optimizer.zero_grad(set_to_none=True)
    for name, grad in metagrad_scalars.items():
        param = metagrad_parameters[name]
        param.grad = torch.full_like(param, float(grad))

    if "coeff" in metagrad_parameters:
        old_coeff = args.moe_aux_loss_coeff

    metagrad_optimizer.step()

    if "width" in metagrad_parameters:
        metagrad_parameters["width"].data.clamp_(min=0.0)
        new_width = _metagrad_param_value(metagrad_parameters["width"])
        args.moe_load_balance_ste_width = new_width
        if model_config is not None:
            model_config.moe_load_balance_ste_width = new_width

    if "coeff" in metagrad_parameters:
        metagrad_parameters["coeff"].data.clamp_(min=0.0)
        new_coeff = _metagrad_param_value(metagrad_parameters["coeff"])
        _set_moe_aux_loss_coeff(args, new_coeff)
        if model_config is not None:
            model_config.moe_aux_loss_coeff = new_coeff
        if _has_aux_loss_coeff_tied_parameter_lr(args):
            _update_tied_moe_learnable_bias_lr(
                args, optimizer, opt_param_scheduler, old_coeff, new_coeff
            )
    _log_metagrad_update(args, metagrad_scalars, metagrad_parameters)


@torch.no_grad()
def _save_current_metagrad_sensitivities(optimizer, args):
    train_lr = _current_sgd_approx_lr(args, optimizer)
    for name in _metagrad_names(args):
        prev_sensitivities = {}
        for param_id, (param, raw_sensitivity) in get_moe_metagrad_raw_sensitivities(
            name
        ).items():
            sensitivity = raw_sensitivity.detach().float().mul(-train_lr).clone()
            prev_sensitivities[param_id] = (param, sensitivity)
        set_moe_metagrad_prev_sensitivities(name, prev_sensitivities)

    clear_moe_metagrad_raw_sensitivities()


def _maybe_update_moe_balance_control_from_vio(
    args, model_config, optimizer, opt_param_scheduler, current_vio
):
    update_rate = getattr(args, 'moe_balance_update_rate', 0.0)
    target_vio = getattr(args, 'moe_balance_target_vio', 0.0)
    delta = update_rate if current_vio > target_vio else -update_rate
    multiplicative = getattr(args, 'moe_balance_update_mode', 'additive') == 'multiplicative'

    if getattr(args, 'moe_router_enable_expert_bias', False):
        if multiplicative:
            new_update_rate = args.moe_router_bias_update_rate * math.exp(delta)
        else:
            new_update_rate = max(0.0, args.moe_router_bias_update_rate + delta)
        args.moe_router_bias_update_rate = new_update_rate
        if model_config is not None:
            model_config.moe_router_bias_update_rate = new_update_rate
        return

    old_coeff = args.moe_aux_loss_coeff
    if multiplicative:
        new_coeff = _scale_moe_aux_loss_coeff(old_coeff, math.exp(delta))
    else:
        new_coeff = _shift_moe_aux_loss_coeff(old_coeff, delta)

    _set_moe_aux_loss_coeff(args, new_coeff)
    if model_config is not None:
        model_config.moe_aux_loss_coeff = new_coeff
    if _has_aux_loss_coeff_tied_parameter_lr(args):
        _update_tied_moe_learnable_bias_lr(
            args, optimizer, opt_param_scheduler, old_coeff, new_coeff
        )


def training_log(
    loss_dict,
    total_loss_dict,
    learning_rate: float | None,
    decoupled_learning_rate: float | None,
    iteration,
    loss_scale,
    report_memory_flag,
    skipped_iter,
    grad_norm,
    params_norm,
    num_zeros_in_grad,
    max_attention_logit,
    pg_collection=None,
    is_first_iteration=False,
    model_config=None,
    optimizer=None,
    opt_param_scheduler=None,
):
    """Log training information such as losses, timing, ...."""
    args = get_args()
    timers = get_timers()
    writer = get_tensorboard_writer()
    wandb_writer = get_wandb_writer()
    one_logger = get_one_logger()
    energy_monitor = get_energy_monitor()

    # On first iteration, log stats but don't reset accumulators so normal interval stats remain accurate.
    should_reset = not is_first_iteration

    # Advanced, skipped, and Nan iterations.
    advanced_iters_key = 'advanced iterations'
    skipped_iters_key = 'skipped iterations'
    nan_iters_key = 'nan iterations'
    # Advanced iterations.
    if not skipped_iter:
        total_loss_dict[advanced_iters_key] = total_loss_dict.get(advanced_iters_key, 0) + 1
    else:
        if advanced_iters_key not in total_loss_dict:
            total_loss_dict[advanced_iters_key] = 0
    # Skipped iterations.
    total_loss_dict[skipped_iters_key] = total_loss_dict.get(skipped_iters_key, 0) + skipped_iter
    # Update losses and set nan iterations
    got_nan = False
    for key in loss_dict:
        if not skipped_iter:
            total_loss_dict[key] = (
                total_loss_dict.get(key, torch.tensor([0.0], dtype=torch.float, device='cuda'))
                + loss_dict[key]
            )
        else:
            value = loss_dict[key].float().sum().item()
            is_nan = value == float('inf') or value == -float('inf') or value != value
            got_nan = got_nan or is_nan
    total_loss_dict[nan_iters_key] = total_loss_dict.get(nan_iters_key, 0) + int(got_nan)

    # Logging.
    timers_to_log = []
    if args.timing_log_level >= 1:
        timers_to_log.extend([
            'forward-backward',
            'layernorm-grads-all-reduce',
            'embedding-grads-all-reduce',
            'all-grads-sync',
            'params-all-gather',
            'optimizer-copy-to-main-grad',
            'optimizer-unscale-and-check-inf',
            'optimizer-clip-main-grad',
            'optimizer-count-zeros',
            'optimizer-inner-step',
            'optimizer-copy-main-to-model-params',
            'optimizer',
        ])
    if args.timing_log_level >= 2:
        timers_to_log.extend([
            'batch-generator',
            'forward-compute',
            'backward-compute',
            'forward-recv',
            'forward-send',
            'backward-recv',
            'backward-send',
            'forward-send-forward-recv',
            'forward-send-backward-recv',
            'backward-send-forward-recv',
            'backward-send-backward-recv',
            'forward-backward-send-forward-backward-recv',
        ])
    # Add timers from RL loop if needed.
    if getattr(args, 'perform_rl_step', False):
        timers_to_log.extend(RL_LOGGABLE_TIMER_NAMES)

    # Calculate batch size.
    batch_size = args.micro_batch_size * args.data_parallel_size * get_num_microbatches()

    # Track app tag & app tag ID
    one_logger_utils.track_app_tag(batch_size, args.world_size, args.seq_length)

    total_iterations = total_loss_dict[advanced_iters_key] + total_loss_dict[skipped_iters_key]

    # learning rate will be None on ranks without trainable params, so we must gather across mp ranks
    learning_rate: float | None = reduce_max_stat_across_model_parallel_group(learning_rate)
    decoupled_learning_rate: float | None = reduce_max_stat_across_model_parallel_group(
        decoupled_learning_rate
    )
    # TensorBoard and WandB values.
    if (writer or wandb_writer) and (iteration % args.tensorboard_log_interval == 0):
        if wandb_writer:
            wandb_writer.log({'samples vs steps': args.consumed_train_samples}, iteration)
        if learning_rate is not None:
            if writer:
                writer.add_scalar('learning-rate', learning_rate, iteration)
                writer.add_scalar('learning-rate vs samples', learning_rate, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'learning-rate': learning_rate}, iteration)
                wandb_writer.log({'train/learning_rate': learning_rate}, iteration)
        if decoupled_learning_rate is not None:
            if writer:
                writer.add_scalar('decoupled-learning-rate', decoupled_learning_rate, iteration)
                writer.add_scalar(
                    'decoupled-learning-rate vs samples',
                    decoupled_learning_rate,
                    args.consumed_train_samples,
                )
            if wandb_writer:
                wandb_writer.log({'decoupled_lr': decoupled_learning_rate}, iteration)
                wandb_writer.log({'train/decoupled_lr': decoupled_learning_rate}, iteration)
        if args.skipped_train_samples > 0:
            if writer:
                writer.add_scalar('skipped-train-samples', args.skipped_train_samples, iteration)
            if wandb_writer:
                wandb_writer.log({'skipped-train-samples': args.skipped_train_samples}, iteration)
        if writer:
            writer.add_scalar('batch-size', batch_size, iteration)
            writer.add_scalar('batch-size vs samples', batch_size, args.consumed_train_samples)
        if wandb_writer:
            wandb_writer.log({'batch-size': batch_size}, iteration)
        # Log bins for packed mode
        if has_rl_utils and args.rl_use_sequence_packing:
            packing_metrics = rl_utils.get_sequence_packing_tensorboard_metrics(args)
            if writer:
                for metric_name, metric_value in packing_metrics.items():
                    writer.add_scalar(metric_name, metric_value, iteration)
            if wandb_writer and packing_metrics:
                wandb_writer.log(packing_metrics, iteration)
        for key in loss_dict:
            if writer:
                writer.add_scalar(key, loss_dict[key], iteration)
                writer.add_scalar(key + ' vs samples', loss_dict[key], args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({key: loss_dict[key]}, iteration)
                wandb_writer.log({f"train/{key.replace(' ', '_')}": loss_dict[key]}, iteration)
        if args.log_loss_scale_to_tensorboard:
            if writer:
                writer.add_scalar('loss-scale', loss_scale, iteration)
                writer.add_scalar('loss-scale vs samples', loss_scale, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'loss-scale': loss_scale}, iteration)
        if args.log_world_size_to_tensorboard:
            if writer:
                writer.add_scalar('world-size', args.world_size, iteration)
                writer.add_scalar('world-size vs samples', args.world_size, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'world-size': args.world_size}, iteration)
        if grad_norm is not None:
            if writer:
                writer.add_scalar('grad-norm', grad_norm, iteration)
                writer.add_scalar('grad-norm vs samples', grad_norm, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'grad-norm': grad_norm}, iteration)
        if num_zeros_in_grad is not None:
            if writer:
                writer.add_scalar('num-zeros', num_zeros_in_grad, iteration)
                writer.add_scalar(
                    'num-zeros vs samples', num_zeros_in_grad, args.consumed_train_samples
                )
            if wandb_writer:
                wandb_writer.log({'num-zeros': num_zeros_in_grad}, iteration)
        if params_norm is not None:
            if writer:
                writer.add_scalar('params-norm', params_norm, iteration)
                writer.add_scalar('params-norm vs samples', params_norm, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'params-norm': params_norm}, iteration)
        if args.perform_rl_step:
            grpo_collection_iteration = iteration // (args.grpo_iterations * ( ( args.grpo_samples_per_iteration )// args.global_batch_size ))
            if writer:
                writer.add_scalar('grpo_collection_iteration', grpo_collection_iteration, iteration)
            if wandb_writer:
                wandb_writer.log({'grpo_collection_iteration': grpo_collection_iteration}, iteration)
        if writer and args.log_memory_to_tensorboard:
            mem_stats = torch.cuda.memory_stats()
            writer.add_scalar(
                "mem-reserved-bytes", mem_stats["reserved_bytes.all.current"], iteration
            )
            writer.add_scalar(
                "mem-allocated-bytes", mem_stats["allocated_bytes.all.current"], iteration
            )
            writer.add_scalar(
                "mem-max-allocated-bytes", mem_stats["allocated_bytes.all.peak"], iteration
            )
            writer.add_scalar("mem-allocated-count", mem_stats["allocation.all.current"], iteration)
        if args.log_max_attention_logit:
            if writer:
                writer.add_scalar('max_attention_logit', max_attention_logit, iteration)
            if wandb_writer:
                wandb_writer.log({'max_attention_logit': max_attention_logit}, iteration)

    # Log MoE metrics.
    if args.num_experts is not None:
        moe_loss_scale = 1 / get_num_microbatches()
        track_names = []
        moe_router_load_balancing_types = args.moe_router_load_balancing_type
        if isinstance(moe_router_load_balancing_types, str):
            moe_router_load_balancing_types = [moe_router_load_balancing_types]
        if (
            "aux_loss" in moe_router_load_balancing_types
            or getattr(args, "moe_additional_aux_loss_coeff", 0.0) > 0
        ):
            track_names.append("load_balancing_loss")
        for load_balancing_type in (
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
        ):
            if load_balancing_type in moe_router_load_balancing_types:
                track_names.append(f"{load_balancing_type}_load_balancing_loss")
        if "seq_aux_loss" in moe_router_load_balancing_types:
            track_names.append("seq_load_balancing_loss")
        if "global_aux_loss" in moe_router_load_balancing_types:
            track_names.append("global_load_balancing_loss")
        if "qb_projection_distillation" in moe_router_load_balancing_types:
            track_names.append("qb_projection_distillation_loss")
        if args.moe_z_loss_coeff is not None:
            track_names.append("z_loss")

        layers = _get_num_moe_logging_layers(args)

        track_moe_metrics(
            loss_scale=moe_loss_scale,
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            total_loss_dict=total_loss_dict,
            per_layer_logging=args.moe_per_layer_logging,
            force_initialize=True,
            track_names=track_names,
            num_layers=layers,
            moe_layer_freq=args.moe_layer_freq,
            mtp_num_layers=args.mtp_num_layers,
            pg_collection=pg_collection,
        )
        should_update_moe_balance_control = (
            getattr(args, 'moe_balance_update_rate', 0.0) != 0.0
            and not skipped_iter
            and iteration >= getattr(args, 'moe_balance_update_start_iter', 0)
        )
        router_metrics_log = track_moe_router_metrics(
            loss_scale=moe_loss_scale,
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            prefix="train",
            force_initialize=True,
            num_layers=layers,
            num_experts=args.num_experts,
            moe_router_load_balancing_type=args.moe_router_load_balancing_type,
            pg_collection=pg_collection,
            return_current_max_vio_global=should_update_moe_balance_control,
            # Step-to-step load dynamics, summarized once per eval interval (at the eval steps).
            load_dynamics_window=args.eval_interval or 0,
        )
        current_vio = router_metrics_log.get(MOE_ROUTER_CURRENT_MAX_VIO_GLOBAL_KEY)
        if should_update_moe_balance_control and current_vio is not None:
            _maybe_update_moe_balance_control_from_vio(
                args, model_config, optimizer, opt_param_scheduler, current_vio
            )
        _log_moe_aux_loss_coeff_to_wandb(wandb_writer, args.moe_aux_loss_coeff, iteration)
        if getattr(args, 'moe_router_enable_expert_bias', False):
            _log_moe_router_bias_update_rate_to_wandb(
                wandb_writer, args.moe_router_bias_update_rate, iteration
            )
        if wandb_writer:
            _, ste_bandwidth, _ = get_load_balance_ste_params(args)
            wandb_writer.log({"train/ste_bandwidth": ste_bandwidth}, iteration)

    # Log MTP metrics.
    if args.mtp_num_layers is not None:
        mtp_loss_scale = 1 / get_num_microbatches()
        MTPLossLoggingHelper.track_mtp_metrics(
            mtp_loss_scale, iteration, writer, wandb_writer, total_loss_dict
        )

    # Track sparse attention indexer loss.
    if args.dsa_indexer_loss_coeff is not None and args.dsa_indexer_loss_coeff > 0:
        indexer_loss_scale = 1 / get_num_microbatches()
        DSAIndexerLossLoggingHelper.track_indexer_metrics(
            loss_scale=indexer_loss_scale,
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            total_loss_dict=total_loss_dict,
        )

    # Dump memory snapshot and print metrics to stdout.
    if iteration % args.log_interval == 0 or is_first_iteration:
        if args.record_memory_history and (is_last_rank() or torch.distributed.get_backend() == 'fake'):
            snapshot = torch.cuda.memory._snapshot()
            from pickle import dump

            with open(args.memory_snapshot_path, 'wb') as f:
                dump(snapshot, f)

        elapsed_time = timers('interval-time').elapsed(barrier=True, reset=should_reset)
        elapsed_time_per_iteration = elapsed_time / total_iterations

        throughput = num_floating_point_operations(args, batch_size) / (
            elapsed_time_per_iteration * 10**12 * args.world_size
        )

        one_logger_utils.track_e2e_metrics(args.log_throughput, throughput)

        # We log to stdout after the first iteration (controlled by `is_first_iteration`)
        # to document initialization overhead. Log statistics to TensorBoard and
        # WandB according to the regular schedule.
        if args.log_timers_to_tensorboard and not is_first_iteration:
            if writer:
                writer.add_scalar('iteration-time', elapsed_time_per_iteration, iteration)
            if wandb_writer:
                wandb_writer.log({'iteration-time': elapsed_time_per_iteration}, iteration)
        log_string = f" [{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}]"
        log_string += ' iteration {:8d}/{:8d} |'.format(iteration, args.train_iters)
        log_string += ' consumed samples: {:12d} |'.format(args.consumed_train_samples)
        if has_rl_utils and args.rl_use_sequence_packing:
            log_string += rl_utils.get_sequence_packing_log_info(args)
        if args.skipped_train_samples > 0:
            log_string += ' skipped samples: {:12d} |'.format(args.skipped_train_samples)
        log_string += ' elapsed time per iteration (ms): {:.1f} |'.format(
            elapsed_time_per_iteration * 1000.0
        )
        if args.log_throughput:
            log_string += f' throughput per GPU (TFLOP/s/GPU): {throughput:.1f} |'
            if args.log_timers_to_tensorboard:
                if writer:
                    writer.add_scalar('throughput', throughput, iteration)
                if wandb_writer:
                    wandb_writer.log({'throughput': throughput}, iteration)
        if args.log_energy:
            energy = (energy_monitor.lap() / total_iterations) / args.world_size
            power = energy / elapsed_time_per_iteration
            log_string += f' energy per GPU (J/iter/GPU): {energy:.1f} |'
            log_string += f' power per GPU (W/GPU): {power:.1f} |'
            if writer:
                writer.add_scalar('iter-energy/gpu', energy, iteration)
                writer.add_scalar('power/gpu', power, iteration)
            if wandb_writer:
                wandb_writer.log({'iter-energy/gpu': energy}, iteration)
                wandb_writer.log({'power/gpu': power}, iteration)
        # Decoupled_learning_rate should be not None only on first and last pipeline stage.
        if learning_rate is not None:
            log_string += f' learning rate: {learning_rate:.6E} |'
        log_string += f' global batch size: {batch_size:5d} |'
        for key in total_loss_dict:
            if key not in [advanced_iters_key, skipped_iters_key, nan_iters_key]:
                avg = total_loss_dict[key].item() / float(
                    max(1, total_loss_dict[advanced_iters_key])
                )
                if avg >= 0.0:
                    log_string += ' {}: {:.6E} |'.format(key, avg)
                if should_reset:
                    total_loss_dict[key] = torch.tensor([0.0], dtype=torch.float, device='cuda')
        log_string += f' loss scale: {loss_scale:.1f} |'
        if grad_norm is not None:
            log_string += f' grad norm: {grad_norm:.3f} |'
        if num_zeros_in_grad is not None:
            log_string += f' num zeros: {num_zeros_in_grad} |'
        if params_norm is not None:
            log_string += f' params norm: {params_norm:.3f} |'
        log_string += ' number of skipped iterations: {:3d} |'.format(
            total_loss_dict[skipped_iters_key]
        )
        log_string += ' number of nan iterations: {:3d} |'.format(total_loss_dict[nan_iters_key])

        # RL token throughput metrics.
        if args.perform_rl_step:
            log_string += rl_utils.log_rl_throughput_metrics(
                args, batch_size, elapsed_time_per_iteration, iteration, wandb_writer,
            )

        if should_reset:
            total_loss_dict[advanced_iters_key] = 0
            total_loss_dict[skipped_iters_key] = 0
            total_loss_dict[nan_iters_key] = 0
        print_rank_last(log_string)
        reported_memory_in_this_iteration = False
        if report_memory_flag:
            # Report memory after optimizer state has been initialized.
            if torch.distributed.get_rank() == 0:
                num_microbatches = get_num_microbatches()
                report_theoretical_memory(args, num_microbatches=num_microbatches, verbose=True)
            report_memory(f'(after {iteration} iterations)')
            reported_memory_in_this_iteration = True
            loaded_iteration = max(get_loaded_iteration() or 0, 0)
            if iteration > (loaded_iteration + 1):
                # Make sure the memory after the second iteration is reported to include optimizer state memory.
                report_memory_flag = False
        if args.log_memory_interval is not None and iteration % args.log_memory_interval == 0 and \
            not reported_memory_in_this_iteration:
            report_memory(f'(after {iteration} iterations)')
        # Write timers to wandb, don't reset the counts.
        if args.log_timers_to_tensorboard:
            timers.write(timers_to_log, writer, iteration, normalizer=args.log_interval, reset=False)
            timers.write(timers_to_log, wandb_writer, iteration, normalizer=args.log_interval, reset=False)
        # Log timers to stdout
        timers.log(timers_to_log, normalizer=args.log_interval, reset=should_reset)

    return report_memory_flag


def compute_throughputs_and_append_to_progress_log(iteration, num_floating_point_operations_so_far):
    args = get_args()
    if args.save is None:
        return

    # Compute job throughput.
    # args.num_floating_point_operations_so_far keeps track of floating-point operations
    # completed at the start of job.
    global _TRAIN_START_TIME
    job_throughput = (
        num_floating_point_operations_so_far - args.num_floating_point_operations_so_far
    ) / ((time.time() - _TRAIN_START_TIME) * 10**12 * args.world_size)

    # Compute cumulative throughput since jobs of this world size were launched.
    # `get_start_time_from_progress_log` returns start time and number of floating-point
    # operations of first job of this world size.
    start_time, start_num_floating_point_operations = get_start_time_from_progress_log()
    elapsed_time = (datetime.now() - start_time).total_seconds()
    cumulative_throughput = (
        num_floating_point_operations_so_far - start_num_floating_point_operations
    ) / (elapsed_time * 10**12 * args.world_size)

    tokens_so_far = args.consumed_train_samples * args.seq_length
    saved_ckpt_prefix = 'Saving async checkpoint' if args.async_save else 'Saved checkpoint'
    append_to_progress_log(
        f"{saved_ckpt_prefix}\tIteration: {iteration}\t"
        f"Job throughput: {job_throughput:.1f} TFLOP/s/GPU\t"
        f"Cumulative throughput: {cumulative_throughput:.1f} TFLOP/s/GPU\t"
        f"Floating-point operations: {num_floating_point_operations_so_far:.2e}\t"
        f"Tokens (in billions): {tokens_so_far / 10**9:.2f}"
    )


def enable_forward_pre_hook(model_chunks):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks, param_sync=True):
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def force_param_sync(model_chunks: list[DDP]) -> None:
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.start_param_sync(force_sync=True)

# Only report memory for first 3 checkpoint saves.
num_checkpoints_memory_reported = 0
MAX_NUM_CHECKPOINTS_MEMORY_REPORTED = 3

def save_checkpoint_and_time(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpointing_context,
    non_persistent_ckpt=False,
    train_data_iterator=None,
):
    args = get_args()
    timers = get_timers()
    energy_monitor = get_energy_monitor()

    # Synchronize forward pre-hook state before checkpoint save to avoid race conditions
    if should_disable_forward_pre_hook(args):
        force_param_sync(model)

    # Stop timer to get accurate train interval time and exclude checkpointing duration
    timers('interval-time').stop()
    energy_monitor.pause()

    # Extra barrier is added to make sure all ranks report the max time.
    timer_key = 'save-checkpoint-non-persistent' if non_persistent_ckpt else 'save-checkpoint'
    timers(timer_key, log_level=0).start(barrier=True)

    # Log E2E metrics before save-checkpoint
    one_logger_utils.track_e2e_metrics()
    # Free overlap param-gather buffers and release cached GPU memory so
    # that the async checkpoint worker process has enough GPU headroom for
    # D2H tensor transfers.
    for model_chunk in model:
        if hasattr(model_chunk, 'free_overlap_buffers'):
            model_chunk.free_overlap_buffers()
    torch.cuda.empty_cache()

    global num_checkpoints_memory_reported, MAX_NUM_CHECKPOINTS_MEMORY_REPORTED
    should_report_memory = num_checkpoints_memory_reported < MAX_NUM_CHECKPOINTS_MEMORY_REPORTED

    if should_report_memory:
        # Track memory before checkpoint save.
        report_memory(f"(before save_checkpoint for iteration {iteration})")
    # Save checkpoint.
    save_checkpoint(
        iteration,
        model,
        optimizer,
        opt_param_scheduler,
        num_floating_point_operations_so_far,
        checkpointing_context,
        non_persistent_ckpt=non_persistent_ckpt,
        train_data_iterator=train_data_iterator,
        preprocess_common_state_dict_fn=preprocess_common_state_dict,
    )
    
    # Stop timer and compute time elapsed to save checkpoint. Stop timer before timers.log() call as it resets the timer.
    timers(timer_key).stop(barrier=True)
    save_checkpoint_duration = timers(timer_key).elapsed(reset=False)
    
    if should_report_memory:
        # Track memory after checkpoint save.
        report_memory(f"(after save_checkpoint for iteration {iteration})")
    num_checkpoints_memory_reported += 1

    if args.fp8:
        # Run garbage collection after checkpoint saving to free memory from
        # dequantized bf16 tensors that were temporarily created during fp8
        # model checkpoint saving.
        gc.collect()

    timers.log([timer_key])

    # Log E2E metrics after save-checkpoint
    one_logger_utils.track_e2e_metrics()

    one_logger_utils.on_save_checkpoint_end(save_checkpoint_duration, iteration, args.async_save)

    if args.log_progress and not non_persistent_ckpt:
        compute_throughputs_and_append_to_progress_log(
            iteration, num_floating_point_operations_so_far
        )

    # Recover timing
    energy_monitor.resume()
    timers('interval-time', log_level=0).start(barrier=True)


def post_training_step_callbacks(
    model,
    optimizer,
    opt_param_scheduler,
    iteration,
    prof,
    num_floating_point_operations_since_last_log_event,
    nsys_nvtx_context = None,
):
    """Run all post-training-step functions (e.g., FT heartbeats, GC)."""
    args = get_args()

    # Bring CPU and GPU back in sync if on right iteration.
    if args.train_sync_interval and iteration % args.train_sync_interval == 0:
        torch.cuda.synchronize()

    # Straggler detector.
    if iteration % args.log_interval == 0 and args.log_straggler:
        # Use FLOPs accumulated since last log event and then reset the counter
        stimer.report(num_floating_point_operations_since_last_log_event, args.log_interval)
        num_floating_point_operations_since_last_log_event = 0.0

    # Check weight hash across DP replicas.
    if (
        args.check_weight_hash_across_dp_replicas_interval is not None
        and iteration % args.check_weight_hash_across_dp_replicas_interval == 0
    ):
        if should_disable_forward_pre_hook(args):
            disable_forward_pre_hook(model)
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")
        if should_disable_forward_pre_hook(args):
            enable_forward_pre_hook(model)

    # Autoresume.
    if args.adlr_autoresume and (iteration % args.adlr_autoresume_interval == 0):
        check_adlr_autoresume_termination(iteration, model, optimizer, opt_param_scheduler)

    # Profiling.
    if (
        args.profile
        and iteration == args.profile_step_end
        and (len(args.profile_ranks) == 0 or
             torch.distributed.get_rank() in args.profile_ranks)
    ):
        # Disable NVTX range when profiling ends.
        if args.nvtx_ranges:
            configure_nvtx_profiling(False)
        if args.use_pytorch_profiler:
            assert prof is not None
            prof.stop()
            if prof.execution_trace_observer is not None:
                prof.execution_trace_observer.unregister_callback()
        else:
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
            if nsys_nvtx_context is not None:
                nsys_nvtx_context.__exit__(None, None, None)

    # Manual garbage collection.
    if args.manual_gc:
        if args.manual_gc_interval != 0 and iteration % args.manual_gc_interval == 0:
            gc.collect()

    # Return updated FLOPs accumulator so caller can persist the reset
    return num_floating_point_operations_since_last_log_event


def checkpoint_and_decide_exit(
    model,
    optimizer,
    opt_param_scheduler,
    iteration,
    num_floating_point_operations_so_far,
    checkpointing_context,
    train_data_iterator,
):
    """Save checkpoint and decide whether to exit based on arguments (e.g., if
    --exit-duration-in-mins is set). Actual exit happens in main training loop
    based on the return value of this function."""
    args = get_args()
    timers = get_timers()

    # Exit based on signal handler.
    saved_checkpoint = False
    if args.exit_signal_handler:
        signal_handler = get_signal_handler()
        if any(signal_handler.signals_received()):
            if args.save:
                save_checkpoint_and_time(
                    iteration,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpointing_context,
                    train_data_iterator=train_data_iterator,
                )
            print_datetime('exiting program after receiving SIGTERM.')

            return True

    # Regular save (persistent and non-persistent).
    if args.save and (
        (args.save_interval and iteration % args.save_interval == 0)
        or should_save_pre_decay_checkpoint(args, iteration)
        or iteration == getattr(args, 'save_keep_iter', None)
    ):
        save_checkpoint_and_time(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator=train_data_iterator,
        )
        saved_checkpoint = True

    elif (
        args.save
        and args.non_persistent_save_interval
        and iteration % args.non_persistent_save_interval == 0
    ):
        save_checkpoint_and_time(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpointing_context,
            non_persistent_ckpt=True,
            train_data_iterator=train_data_iterator,
        )
        saved_checkpoint = True

    # Exit based on duration.
    if args.exit_duration_in_mins:
        train_time = (time.time() - _TRAIN_START_TIME) / 60.0
        done_cuda = torch.tensor(
            [train_time > args.exit_duration_in_mins], dtype=torch.int, device='cuda'
        )
        torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
        done = done_cuda.item()
        if done:
            if args.save and not saved_checkpoint:
                save_checkpoint_and_time(
                    iteration,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpointing_context,
                    train_data_iterator=train_data_iterator,
                )
            print_datetime(f'exiting program after {train_time} minutes')

            return True

    # Exit based on iterations.
    if (
        args.exit_interval
        and iteration % args.exit_interval == 0
    ) or (
        args.phase_transition_iterations
        and iteration in args.phase_transition_iterations
    ):
        if args.save and not saved_checkpoint:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
            )
        print_datetime(f'exiting program at iteration {iteration}')

        return True

    return False


def _setup_single_batch_experiment(args, model, train_data_iterator):
    """--single-batch-experiment (repeat the first batch) and --routing-dump-dir."""
    if getattr(args, "single_batch_experiment", False):
        import itertools

        # RerunDataIterator reads `iterable`; get_batch copies to the GPU without changing it.
        first_batch = next(train_data_iterator.iterable)
        train_data_iterator.iterable = itertools.repeat(first_batch)

    if getattr(args, "routing_dump_dir", None):
        from megatron.core.transformer.moe import moe_utils
        from megatron.core.transformer.moe.router import TopKRouter

        os.makedirs(args.routing_dump_dir, exist_ok=True)
        # The QC surrogate then leaves this rank's window size; each dump adds it to its layer.
        moe_utils._RECORD_QC_WINDOW = True
        routers = [
            m for chunk in model for m in unwrap_model(chunk).modules() if isinstance(m, TopKRouter)
        ]
        pending = {}

        def dump_hook(module, inputs, output):
            if not (module.training and torch.is_grad_enabled()):
                return
            window_pairs = moe_utils._LAST_QC_WINDOW_PAIRS
            moe_utils._LAST_QC_WINDOW_PAIRS = None
            step = args.curr_iteration + 1
            interval = args.routing_dump_interval
            if step != 1 and not (interval > 0 and step % interval == 0):
                return
            probs, routing_map = output
            experts = routing_map.nonzero(as_tuple=True)[1].view(routing_map.shape[0], module.topk)
            pending[module.layer_number] = {
                'experts': experts.to(torch.int16).cpu(),
                'weights': probs.detach().gather(1, experts).to(torch.float16).cpu(),
            }
            if window_pairs is not None:
                pairs, tokens = window_pairs.tolist()
                pending[module.layer_number]['qc_window_pairs'] = int(pairs)
                pending[module.layer_number]['qc_window_tokens'] = int(tokens)
            if len(pending) == len(routers):
                path = os.path.join(
                    args.routing_dump_dir,
                    f"step{step:05d}_rank{torch.distributed.get_rank():03d}.pt",
                )
                torch.save(dict(pending), path)
                pending.clear()

        for router in routers:
            router.register_forward_hook(dump_hook)


def train(
    forward_step_func,
    model,
    optimizer,
    opt_param_scheduler,
    train_data_iterator,
    valid_data_iterator,
    process_non_loss_data_func,
    config,
    checkpointing_context,
    non_loss_data_func,
    inference_model=None,
):
    """Training function: run train_step desired number of times, run validation, checkpoint."""
    args = get_args()
    timers = get_timers()
    _setup_single_batch_experiment(args, model, train_data_iterator)
    fault_injector_kwargs = {}
    for f in dataclasses.fields(FaultInjectorConfig):
        if hasattr(args, f.name):
            fault_injector_kwargs[f.name] = getattr(args, f.name)
    fault_injector_config = FaultInjectorConfig(**fault_injector_kwargs)

    _maybe_raise_workload_exception = None
    if (
        fault_injector_config.fault_injector_ranks is not None
        or fault_injector_config.fault_injector_num_ranks is not None
    ):
        from megatron.core.fault_injector import (
            maybe_raise_workload_exception as _maybe_raise_workload_exception,
        )
        from megatron.core.fault_injector import (
            setup_fault_injection,
            should_setup_fault_injection_at_iteration,
            should_setup_fault_injection_at_start,
        )

        if should_setup_fault_injection_at_start(fault_injector_config):
            setup_fault_injection(fault_injector_config)

    if args.perform_rl_step:
        assert has_rl_utils, "RL cannot run without the megatron.rl package"

    # Additional variable initialization for RL training
    if args.perform_rl_step:
        if args.skip_train:
            # In inference-only mode, use current weights as reference.
            print_rank_0("> RL inference-only: using current weights as reference.")
            ref_state_dict = {
                k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()
            }
        else:
            print_rank_0("> Loading pretrained checkpoint for reference weights in RL training...")
            load, finetune, no_load_optim = args.load, args.finetune, args.no_load_optim
            args.no_load_optim = True

            # Load pretrained checkpoint
            args.load = None
            args.finetune = True
            load_checkpoint(
                    model,
                    None,  # Don't load optimizer state
                    None,  # Don't load scheduler state
                    checkpointing_context=checkpointing_context,
                    skip_load_to_model_and_opt=HAVE_FSDP2
                    and getattr(args, "use_torch_fsdp2", False)
                    and args.ckpt_format == "torch_dist",
                )
            ref_state_dict = {k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()}

            # Reload RL training checkpoint weights
            args.load = load
            args.finetune = finetune
            print_rank_0("> Reloading RL training checkpoint...")
            load_checkpoint(
                    model,
                    None,
                    None,
                    checkpointing_context=checkpointing_context,
                    skip_load_to_model_and_opt=HAVE_FSDP2
                    and getattr(args, "use_torch_fsdp2", False)
                    and args.ckpt_format == "torch_dist",
                )

            args.no_load_optim = no_load_optim

    # IMPORTANT FIX: For RL training, reinitialize the microbatch calculator with the correct configuration
    if args.perform_rl_step:
        print_rank_0("> Reinitializing microbatch calculator for GRPO training...")
        from megatron.core.num_microbatches_calculator import (
            destroy_num_microbatches_calculator,
            init_num_microbatches_calculator,
        )

        # First destroy the existing calculator
        destroy_num_microbatches_calculator()
        # Then initialize with the correct perform_rl_step=True context
        init_num_microbatches_calculator(
            rank=args.rank,
            global_batch_size=args.global_batch_size,
            micro_batch_size=args.micro_batch_size,
            data_parallel_size=mpu.get_data_parallel_world_size(),
            decrease_batch_size_if_needed=args.decrease_batch_size_if_needed,
            step_batch_size_schedule=args.step_batch_size_schedule,
            seq_length=args.seq_length,
        )
        print_rank_0(f"> GRPO training: num_microbatches set to {get_num_microbatches()}")

    energy_monitor = get_energy_monitor()
    one_logger = get_one_logger()

    if args.hybrid_context_parallel:
        train_data_iterator = iter(HybridCPDataLoaderWrapper(train_data_iterator, config))

    if args.run_workload_inspector_server:
        try:
            import threading

            from workload_inspector.utils.webserver import run_server

            threading.Thread(
                target=run_server, daemon=True, args=(torch.distributed.get_rank(),)
            ).start()
        except ModuleNotFoundError:
            print_rank_0("workload inspector module not found.")

    # Write args to tensorboard
    write_args_to_tensorboard()

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    model_pg_collection = get_attr_wrapped_model(model[0], "pg_collection")

    # Tracking loss.
    total_loss_dict = {}

    # Iterations.
    iteration = args.iteration
    config.curr_iteration = iteration
    config.train_iters = args.train_iters
    # Make sure rerun_state_machine has the right iteration loaded from checkpoint.
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != iteration:
        print_rank_0(f"Overwriting rerun_state_machine.current_iteration from "
                     f"{rerun_state_machine.current_iteration} to {iteration}...")
        rerun_state_machine.current_iteration = iteration

    # Track E2E metrics at the start of training.
    one_logger_utils.on_train_start(
        iteration=iteration,
        consumed_train_samples=args.consumed_train_samples,
        train_samples=args.train_samples,
        seq_length=args.seq_length,
        train_iters=args.train_iters,
        save=args.save,
        async_save=args.async_save,
        log_throughput=args.log_throughput,
        num_floating_point_operations_so_far=args.num_floating_point_operations_so_far,
    )

    num_floating_point_operations_so_far = args.num_floating_point_operations_so_far

    # Setup some training config params.
    config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
    config.timers = timers
    if isinstance(model[0], (megatron_FSDP, DDP)) and args.overlap_grad_reduce:
        assert config.no_sync_func is None, (
            'When overlap_grad_reduce is True, config.no_sync_func must be None; '
            'a custom no_sync_func is not supported when overlapping grad-reduce'
        )
        config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
        if len(model) == 1:
            config.no_sync_func = config.no_sync_func[0]
        if args.align_grad_reduce:
            config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
            if len(model) == 1:
                config.grad_sync_func = config.grad_sync_func[0]
    if args.overlap_param_gather and args.align_param_gather:
        config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
        if len(model) == 1:
            config.param_sync_func = config.param_sync_func[0]
    config.finalize_model_grads_func = finalize_model_grads

    if args.log_energy:
        energy_monitor.setup()
        energy_monitor.resume()

    timers('interval-time', log_level=0).start(barrier=True)
    print_datetime('before the start of training step')
    report_memory_flag = True
    pre_hook_enabled = False
    should_exit = False
    exit_code = 0
    is_first_iteration = True

    if args.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert (
            args.manual_gc_interval >= 0
        ), 'Manual garbage collection interval should be larger than or equal to 0'
        gc.disable()
        gc.collect()

    # Singleton initialization of straggler detector.
    if args.log_straggler:
        global stimer
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        mmcnt = args.straggler_minmax_count
        stimer.configure(
            world,
            rank,
            mmcnt=mmcnt,
            enabled=not args.disable_straggler_on_startup,
            port=args.straggler_ctrlr_port,
        )
    num_floating_point_operations_since_last_log_event = 0.0

    num_microbatches = get_num_microbatches()
    eval_duration = 0.0
    eval_iterations = 0
    # Wrap forward_backward_func for Full iteration CUDA graph
    forward_backward_func = get_forward_backward_func()
    if args.cuda_graph_impl == "local" and CudaGraphScope.full_iteration in args.cuda_graph_scope:
        forward_backward_func = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=args.cuda_graph_warmup_steps)
    if args.optimizer_cuda_graph:
        optimizer.step = OptimizerCudaGraphWrapper(optimizer.step, cuda_graph_warmup_steps=args.cuda_graph_warmup_steps)

    def get_e2e_base_metrics():
        """Get base metrics values for one-logger to calculate E2E tracking metrics."""
        num_floating_point_operations_since_current_train_start = (
            num_floating_point_operations_so_far - args.num_floating_point_operations_so_far
        )
        return {
            'iteration': iteration,
            'train_duration': timers('interval-time').active_time(),
            'eval_duration': eval_duration,
            'eval_iterations': eval_iterations,
            'total_flops_since_current_train_start': num_floating_point_operations_since_current_train_start,
            'num_floating_point_operations_so_far': num_floating_point_operations_so_far,
            'consumed_train_samples': args.consumed_train_samples,
            'world_size': args.world_size,
            'seq_length': args.seq_length,
        }

    # Cache into one-logger for callback.
    if one_logger:
        with one_logger.get_context_manager():
            one_logger.store_set('get_e2e_base_metrics', get_e2e_base_metrics)

    prof = None
    nsys_nvtx_context = None # reference to context for nsys profiling, so it can be cleaned up
    if (
        args.profile
        and (len(args.profile_ranks) == 0 or
             torch.distributed.get_rank() in args.profile_ranks)
        and args.use_pytorch_profiler
    ):
        if args.pytorch_profiler_collect_chakra:
            et_dir = Path(f"{args.tensorboard_dir}/../chakra")
            et_dir.mkdir(parents=True, exist_ok=True)
            et = torch.profiler.ExecutionTraceObserver().register_callback(f"{et_dir}/rank-{torch.distributed.get_rank()}.json.gz")
        else:
            et = None
        def trace_handler(p):
            profile_dir = Path(f"{args.tensorboard_dir}/../torch_profile")
            profile_dir.mkdir(parents=True, exist_ok=True)
            p.export_chrome_trace(f"{profile_dir}/rank-{torch.distributed.get_rank()}.json.gz")
        prof = torch.profiler.profile(
            schedule=torch.profiler.schedule(
                wait=max(args.profile_step_start - 1, 0),
                warmup=1 if args.profile_step_start > 0 else 0,
                active=args.profile_step_end - args.profile_step_start,
                repeat=1,
            ),
            on_trace_ready=trace_handler,
            record_shapes=args.pytorch_profiler_collect_shapes,
            with_stack=args.pytorch_profiler_collect_callstack,
            execution_trace_observer=et,
        )
        prof.start()

    start_iteration = iteration
    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False
    # Also, check weight hash across DP replicas to be very pedantic.
    if args.check_weight_hash_across_dp_replicas_interval is not None:
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")

    # Initialize CUDA Graphs helper.
    if args.cuda_graph_impl == "transformer_engine":
        cuda_graph_helper = TECudaGraphHelper(
            model=model,
            config=config,
            seq_length=args.seq_length,
            micro_batch_size=args.micro_batch_size,
            optimizers=[optimizer],
        )

    # Run training iterations till done.
    buffered_rollouts = None
    while iteration < args.train_iters:
        if (args.profile 
            and (len(args.profile_ranks) == 0 or
                 torch.distributed.get_rank() in args.profile_ranks)):
            # Enable NVTX range when profiling starts and nvtx_ranges is set.
            if iteration == args.profile_step_start and args.nvtx_ranges:
                configure_nvtx_profiling(True)
            if args.use_pytorch_profiler:
                prof.step()
            elif iteration == args.profile_step_start:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
                nsys_nvtx_context = torch.autograd.profiler.emit_nvtx(record_shapes=args.record_shapes)
                nsys_nvtx_context.__enter__()

        ft_integration.on_checkpointing_start()
        maybe_finalize_async_save(blocking=False)
        ft_integration.on_checkpointing_end(is_async_finalization=True)
        # Update the timeout for all process groups after initialization
        # We update the timeout after the first successful iteration,
        # which takes longer than others usually
        if args.distributed_timeout_seconds_after_init is not None and iteration == start_iteration+1:
            # TODO: some dynamic timeout setting is required
            # based on the iteration time considering interval-based steps (e.g. eval, checkpoint)
            # e.g. timeout for normal iterations vs timeout for iterations with checkpoint
            # this timeout is triggered when there's no collective communication
            # for the duration of timeout
            update_pg_timeout(timedelta(seconds=args.distributed_timeout_seconds_after_init))
        # Update number of microbatches first without consistency check to decide if a
        # checkpoint should be saved. If the number of microbatches is different
        # from the previous iteration, save a checkpoint. Then run consistency check
        # to make sure training configuration is still valid.
        # Standard microbatch update (sequence packing overrides this in rl_utils.py)
        update_num_microbatches(args.consumed_train_samples, consistency_check=False, verbose=True)
        # Skip automatic checkpoint on microbatch changes when sequence packing is active
        # as it intentionally reconfigures microbatches
        if get_num_microbatches() != num_microbatches and iteration != 0:
            if args.rl_use_sequence_packing:
                print_rank_0(
                    f"[Sequence Packing] Skipping automatic checkpoint at iteration {iteration} "
                    f"(microbatch change: {num_microbatches} -> {get_num_microbatches()})"
                )
            else:
                assert get_num_microbatches() > num_microbatches, (
                    f"Number of microbatches should not decrease; "
                    f"going from {num_microbatches} to {get_num_microbatches()}"
                )
                if args.save is not None:
                    save_checkpoint_and_time(
                        iteration,
                        model,
                        optimizer,
                        opt_param_scheduler,
                        num_floating_point_operations_so_far,
                        checkpointing_context,
                        train_data_iterator=train_data_iterator,
                    )
        num_microbatches = get_num_microbatches()
        update_num_microbatches(args.consumed_train_samples, consistency_check=True, verbose=True)

        # Capture CUDA Graphs.
        if (
            args.cuda_graph_impl == "transformer_engine"
            and not cuda_graph_helper.capture_finished()
            and iteration - start_iteration == args.cuda_graph_warmup_steps
        ):
            if args.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(args):
                disable_forward_pre_hook(model, param_sync=False)
            cuda_graph_helper.create_cudagraphs()
            if args.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                cuda_graph_helper.cuda_graph_set_manual_hooks()

        # Completely skip iteration if needed.
        if (iteration + 1) in args.iterations_to_skip:
            # Dummy train_step to fast forward train_data_iterator.
            dummy_train_step(train_data_iterator)
            if iteration == start_iteration:
                start_iteration = iteration + 1
            iteration += 1
            batch_size = (
                mpu.get_data_parallel_world_size() * args.micro_batch_size * get_num_microbatches()
            )
            args.consumed_train_samples += batch_size
            args.skipped_train_samples += batch_size
            continue

        args.curr_iteration = iteration
        config.curr_iteration = iteration
        config.train_iters = args.train_iters
        # For GRPO, we keep the data for a few epochs. DeepSeekMath paper calls this number $\mu$.
        # It is similar to a PPO epoch.

        if args.perform_rl_step:
            if optimizer is None:
                # Release stale CUDA cached memory before inference.
                torch.cuda.empty_cache()
            with torch.no_grad():
                train_data_iterator = rl_utils.get_grpo_data_iterator(
                    model, inference_model, optimizer, iteration, ref_state_dict,
                    grpo_iterations=args.grpo_iterations,
                    grpo_prompts_per_step=args.grpo_prompts_per_step,
                    grpo_group_size=args.grpo_group_size,
                    global_batch_size=args.global_batch_size,
                    sequence_packing=args.rl_use_sequence_packing,
                    buffered_rollouts=buffered_rollouts,
                    is_correction=args.rl_inference_logprobs_is_correction,
                    optimizer_is_on_cpu=args.rl_offload_optimizer_during_inference,
                )
                # Buffered rollouts are used as a state container for setups when
                # we use previously-generated data for an update.
                buffered_rollouts = train_data_iterator

        if args.skip_train:
            # RL inference-only mode: skip gradient updates, just collect rollouts.
            loss_dict = {}
            skipped_iter = 0
            should_checkpoint = False
            should_exit = False
            exit_code = 0
            grad_norm = 0.0
            num_zeros_in_grad = 0
            max_attention_logit = None
        else:
            qb_force.force_training_step(model, forward_step_func, config, iteration + 1)
            ft_integration.on_training_step_start()
            (
                loss_dict,
                skipped_iter,
                should_checkpoint,
                should_exit,
                exit_code,
                grad_norm,
                num_zeros_in_grad,
                max_attention_logit,
            ) = train_step(
                forward_step_func, train_data_iterator, model, optimizer, opt_param_scheduler, config, forward_backward_func, iteration=iteration
            )
            ft_integration.on_training_step_end()
            qb_force.dump_beta(model, iteration + 1)
            if _maybe_raise_workload_exception is not None and iteration != start_iteration:
                _maybe_raise_workload_exception()
            # Fault delay timing can start at the end of iteration N. Self-firing faults
            # (signals, GIL, GPU) may then manifest in iteration N or N+1 depending on the
            # configured delay; workload-exception faults manifest on a later poll.
            if _maybe_raise_workload_exception is not None and should_setup_fault_injection_at_iteration(
                fault_injector_config, iteration
            ):
                setup_fault_injection(fault_injector_config)
        if should_checkpoint:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
            )
        if should_exit:
            break

        # Enable forward pre-hooks after first set of forward and backward passes.
        # When running in fp16, skip all NaN iterations until steady-state loss scaling value
        # is reached.
        if iteration == start_iteration:
            if skipped_iter:
                # Only enable forward pre-hook after a training step has successfully run. Relevant
                # for fp16 codepath where first XX iterations are skipped until steady-state loss
                # scale value is reached.
                start_iteration = iteration + 1
            else:
                # Enable forward pre-hook after training step has successfully run. All subsequent
                # forward passes will use the forward pre-hook / `param_sync_func` in
                # `forward_backward_func`.
                if should_disable_forward_pre_hook(args):
                    enable_forward_pre_hook(model)
                    config.param_sync_func = param_sync_func
                    pre_hook_enabled = True
                    # Set the manual hooks here since it's not set right after the capturing.
                    if (
                        args.cuda_graph_impl == "transformer_engine"
                        and args.cuda_graph_warmup_steps == 0
                    ):
                        assert (
                            cuda_graph_helper.capture_finished()
                        ), "CUDA Graph capture should have been finished."
                        cuda_graph_helper.cuda_graph_set_manual_hooks()

        iteration += 1

        # If requested, manually register FSDP communication buffers after a short warmup.
        if (
            getattr(args, "fsdp_manual_registration", False)
            and getattr(args, "nccl_ub", False)
            and getattr(args, "use_megatron_fsdp", False)
            and iteration ==  start_iteration + 1
        ):
            for model_chunk in model:
                if isinstance(model_chunk, megatron_FSDP) and getattr(
                    model_chunk.ddp_config, "fsdp_manual_registration", False
                ):
                    param_and_grad_buffer = getattr(model_chunk, "param_and_grad_buffer", None)
                    if param_and_grad_buffer is not None:
                        param_and_grad_buffer.manual_buffer_registration()

        if args.perform_rl_step and args.rl_use_sequence_packing:
            iteration_sequences = rl_utils.get_iteration_sequence_count(args)
            # Track bins separately for packed mode
            bin_count = (
                mpu.get_data_parallel_world_size() * args.micro_batch_size * get_num_microbatches()
            )
            args.consumed_train_bins += bin_count
        else:
            batch_size = (
                mpu.get_data_parallel_world_size() * args.micro_batch_size * get_num_microbatches()
            )
            iteration_sequences = batch_size

        # Update consumed samples (always means sequences now)
        args.consumed_train_samples += iteration_sequences

        # Use iteration_sequences as batch_size for floating point operations
        batch_size = iteration_sequences

        num_skipped_samples_in_batch = (
            get_current_global_batch_size() - get_current_running_global_batch_size()
        )
        if args.decrease_batch_size_if_needed:
            assert num_skipped_samples_in_batch >= 0
        else:
            assert num_skipped_samples_in_batch == 0
        args.skipped_train_samples += num_skipped_samples_in_batch
        num_floating_point_operations_in_batch = num_floating_point_operations(args, batch_size)
        num_floating_point_operations_so_far += num_floating_point_operations_in_batch
        num_floating_point_operations_since_last_log_event += num_floating_point_operations_in_batch

        # Logging.
        if optimizer is not None and not optimizer.is_stub_optimizer:
            loss_scale = optimizer.get_loss_scale().item()
        else:
            loss_scale = 1.0
        params_norm = None

        if args.log_params_norm:
            params_norm = calc_params_l2_norm(model)
        if optimizer is not None:
            learning_rate = get_canonical_lr_for_logging(optimizer.param_groups)
            decoupled_learning_rate = get_decoupled_lr_for_logging(
                optimizer.param_groups, args.decoupled_lr
            )
        else:
            learning_rate = None
            decoupled_learning_rate = None
        report_memory_flag = training_log(
            loss_dict,
            total_loss_dict,
            learning_rate,
            decoupled_learning_rate,
            iteration,
            loss_scale,
            report_memory_flag,
            skipped_iter,
            grad_norm,
            params_norm,
            num_zeros_in_grad,
            max_attention_logit,
            pg_collection=model_pg_collection,
            is_first_iteration=is_first_iteration,
            model_config=config,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
        )
        is_first_iteration = False

        # Evaluation.
        if args.eval_interval and iteration % args.eval_interval == 0 and args.do_valid \
                and (args.start_eval_at_iter is None or iteration >= args.start_eval_at_iter):
            if args.log_energy:
                energy_monitor.pause()
            timers('interval-time').stop()
            if should_disable_forward_pre_hook(args):
                disable_forward_pre_hook(model)
                pre_hook_enabled = False
            if args.manual_gc and args.manual_gc_eval:
                # Collect all objects.
                gc.collect()
            prefix = f'iteration {iteration}'
            timers('eval-time', log_level=0).start(barrier=True)
            if args.perform_rl_step:
                rl_eval_model = model
                rl_training_model = None
                # If separate inference and training models, swap training weights
                # back to the inference model for RL evaluation.
                if inference_model is not None:
                    inf_core = unwrap_model(inference_model[0])
                    rl_utils._maybe_prefetch_separate_inference_model_weights(
                        inf_core, to_cpu=False
                    )
                    swap_model_weights(model, inference_model, args.refit_method)
                    rl_eval_model = inference_model
                    rl_training_model = model
                rl_utils.evaluate_and_print_results_rl(
                    valid_data_iterator,
                    rl_eval_model,
                    optimizer,
                    iteration,
                    write_to_tensorboard=True,
                    training_model=rl_training_model,
                )
            else:
                qb_force.force_before_eval(model, forward_step_func, config, iteration)
                evaluate_and_print_results(prefix, forward_step_func,
                                       valid_data_iterator, model,
                                       iteration, process_non_loss_data_func,
                                       config, verbose=False, write_to_tensorboard=True,
                                       non_loss_data_func=non_loss_data_func)

            eval_duration += timers('eval-time').elapsed()
            eval_iterations += sum(args.eval_iters) if isinstance(args.eval_iters, list) else args.eval_iters
            timers('eval-time').stop()
            one_logger_utils.track_e2e_metrics()

            if args.manual_gc and args.manual_gc_eval:
                # Collect only the objects created and used in evaluation.
                gc.collect(generation=0)
            if should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                pre_hook_enabled = True
            timers('interval-time', log_level=0).start(barrier=True)
            if args.log_energy:
                energy_monitor.resume()
            if args.num_experts is not None:
                clear_aux_losses_tracker()
                clear_moe_router_metrics_tracker()

        # Miscellaneous post-training-step functions (e.g., FT heartbeats, GC).
        # Some of these only happen at specific iterations. Capture updated FLOPs accumulator
        # (it is reset inside the callback after logging).
        num_floating_point_operations_since_last_log_event = post_training_step_callbacks(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            prof,
            num_floating_point_operations_since_last_log_event,
            nsys_nvtx_context,
        )

        # Checkpoint and decide whether to exit.
        should_exit = checkpoint_and_decide_exit(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator,
        )
        if should_exit:
            break

    # Destroy CUDA Graphs.
    if args.cuda_graph_impl == "transformer_engine" and cuda_graph_helper.graphs_created():
        cuda_graph_helper.delete_cuda_graphs()

    # Call OptimizerCudaGraph destructor to destroy optimizer CUDA graph
    if args.optimizer_cuda_graph:
        del optimizer.step

    one_logger_utils.track_e2e_metrics()

    # Flush TensorBoard, WandB writers and one-logger.
    writer = get_tensorboard_writer()
    if writer:
        writer.flush()

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model)

    ft_integration.on_checkpointing_start()
    # This will finalize all unfinalized async request and terminate
    # a persistent async worker if persistent ckpt worker is enabled
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    if args.log_energy:
        energy_monitor.lap()
        total_energy = energy_monitor.get_total()
        print_rank_0(f"Total training energy (GPU): {total_energy / 1e6:.3f} MJ")
        energy_monitor.shutdown()

    # If any exit conditions (signal handler, duration, iterations) have been reached, exit.
    if should_exit:
        wandb_writer = get_wandb_writer()
        if wandb_writer:
            wandb_writer.finish()
        ft_integration.shutdown()
        one_logger_utils.finish()
        if args.perform_rl_step:
            rl_utils.rl_inference_interface_shutdown()
        sys.exit(exit_code)

    return iteration, num_floating_point_operations_so_far


def _save_eval_expert_counts(snapshots, path, model):
    """Save each expert's running selection count after every eval batch, summed over ranks,
    and each layer's quantile-balancing bias (the bias this eval routed with)."""
    counts = torch.stack(snapshots).round().to(torch.int64)  # (eval batches, layers, experts)
    torch.distributed.all_reduce(counts, group=mpu.get_pipeline_model_parallel_group())
    torch.distributed.all_reduce(
        counts, group=mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)
    )
    if torch.distributed.get_rank() == 0:
        args = get_args()
        qb_beta, qb_beta_layer_numbers = [], []
        for model_chunk in unwrap_model(model):
            for module in model_chunk.modules():
                if getattr(module, "qb_beta", None) is not None and module.layer_number is not None:
                    qb_beta.append(module.qb_beta.detach().float().cpu())
                    qb_beta_layer_numbers.append(module.layer_number)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "cumulative_tokens_per_expert": counts.cpu(),
                "load": args.load,
                "iteration": args.iteration,
                "eval_global_batch_size": args.eval_global_batch_size,
                "seq_length": args.seq_length,
                "qb_beta": torch.stack(qb_beta) if qb_beta else None,
                "qb_beta_layer_numbers": qb_beta_layer_numbers,
            },
            path,
        )
        print_rank_0(f'Saved per-expert eval selection counts to {path}')


def evaluate(
    forward_step_func,
    data_iterator,
    model,
    process_non_loss_data_func,
    config,
    verbose=False,
    non_loss_data_func=None,
    eval_iters=None,
    expert_counts_path=None,
):
    """Evaluation.

    With `expert_counts_path`, also saves every expert's running selection count after each eval
    batch (see --eval-expert-counts-dir).
    """
    args = get_args()
    timers = get_timers()

    timers('evaluate', log_level=0).start(barrier=True)

    # Turn on evaluation mode which disables dropout.
    for model_module in model:
        model_module.eval()

    # Disable result validation during evaluation
    rerun_state_machine = get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)

    total_loss_dict = {}
    if args.num_experts is not None:
        clear_moe_router_metrics_tracker()

    # make validation batch size independent from training batch size
    eval_batch_size = args.eval_global_batch_size
    eval_micro_batch_size = args.eval_micro_batch_size
    eval_num_microbatches = eval_batch_size // (eval_micro_batch_size * args.data_parallel_size)
    forward_backward_func = get_forward_backward_func()
    if args.cuda_graph_impl == "local" and CudaGraphScope.full_iteration in args.cuda_graph_scope:
        forward_backward_func = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=args.cuda_graph_warmup_steps)

    if has_nvidia_modelopt:
        # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
        adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
            model,
            seq_length=args.seq_length,
            micro_batch_size=eval_micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
        )
    else:
        adjust_tensor_shapes_fn = None

    if eval_iters is None:
        eval_iters = args.eval_iters

    expert_count_snapshots = [] if expert_counts_path is not None else None

    with torch.no_grad():
        iteration = 0
        if verbose:
            print_rank_0(f'Evaluating on {eval_iters * eval_batch_size} samples')
        while iteration < eval_iters:
            iteration += 1
            if verbose:
                print_rank_0(f'Evaluating iter {iteration}/{eval_iters}')

            # Don't care about timing during evaluation
            config.timers = None
            ft_integration.on_eval_step_start()
            loss_dicts = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
            )
            ft_integration.on_eval_step_end()
            config.timers = get_timers()

            if expert_count_snapshots is not None:
                # The tracker was cleared at the start of this eval pass, so this is the running count.
                expert_count_snapshots.append(
                    get_moe_router_metrics_tracker()["tokens_per_expert"].clone()
                )

            # Empty unused memory
            if args.empty_unused_memory_level >= 1:
                torch.cuda.empty_cache()

            if mpu.is_pipeline_last_stage(ignore_virtual=True):
                # Reduce across processes.
                for key in loss_dicts[0].keys():
                    if key not in total_loss_dict:
                        total_loss_dict[key] = torch.tensor([0.0, 0.0], dtype=torch.float, device='cuda')
                    val = [x[key].view(-1) for x in loss_dicts]

                    if val[0].numel() == 2:
                        if args.sft:
                            # normalize over micro batch instead of global
                            val = torch.vstack(val)
                            val = val[:, 0] / val[:, 1].clamp(min=1)
                            val = val.mean()
                            torch.distributed.all_reduce(
                                val,
                                group=mpu.get_data_parallel_group(with_context_parallel=True)
                            )
                            val /= torch.distributed.get_world_size(
                                group=mpu.get_data_parallel_group(with_context_parallel=True)
                            )
                            total_loss_dict[key][0] += val
                            total_loss_dict[key][1] += 1
                        else :
                            val = torch.vstack(val).sum(dim=0)
                            torch.distributed.all_reduce(
                                val,
                                group=mpu.get_data_parallel_group(with_context_parallel=True)
                            )
                            total_loss_dict[key] += val
                    elif val[0].numel() == 1:
                        val = torch.cat(val).sum()
                        total_loss_dict[key][0] += val
                        total_loss_dict[key][1] += len(loss_dicts)
                    else:
                        raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")

            args.consumed_valid_samples += eval_batch_size

            if args.exit_duration_in_mins:
                train_time = (time.time() - _TRAIN_START_TIME) / 60.0
                done_cuda = torch.tensor(
                    [train_time > args.exit_duration_in_mins], dtype=torch.int, device='cuda'
                )
                torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
                done = done_cuda.item()
                if done:
                    rerun_state_machine.set_mode(rerun_mode)
                    print_rank_0('Exiting during evaluation, timelimit reached')
                    return None, None, True

        if expert_count_snapshots:
            _save_eval_expert_counts(expert_count_snapshots, expert_counts_path, model)

        collected_non_loss_data = None
        if non_loss_data_func is not None:
            collected_non_loss_data = non_loss_data_func(model)
        elif process_non_loss_data_func is not None and is_last_rank():
            collected_non_loss_data = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                collect_non_loss_data=True,
            )

    # Move model back to the train mode.
    for model_module in model:
        model_module.train()

    for key in total_loss_dict:
        numerator, denominator = total_loss_dict[key]
        total_loss_dict[key] = numerator / denominator

    timers('evaluate').stop()
    timers.log(['evaluate'])

    rerun_state_machine.set_mode(rerun_mode)

    return total_loss_dict, collected_non_loss_data, False


def evaluate_and_print_results(
    prefix,
    forward_step_func,
    data_iterator,
    model,
    iteration,
    process_non_loss_data_func,
    config,
    verbose=False,
    write_to_tensorboard=True,
    non_loss_data_func=None,
):
    """Helper function to evaluate and dump results on screen."""
    args = get_args()
    if write_to_tensorboard:
        writer = get_tensorboard_writer()
    else:
        writer = None

    wandb_writer = get_wandb_writer()

    multiple_validation_sets = args.multiple_validation_sets and isinstance(data_iterator, list)
    data_iterators = data_iterator if multiple_validation_sets else [data_iterator]

    if not multiple_validation_sets:
        eval_iters = [args.eval_iters[0] if isinstance(args.eval_iters, list) else args.eval_iters]
    else:
        eval_iters = args.eval_iters

    if args.full_validation:
        assert len(eval_iters) == len(data_iterators)

        # with full validation we need to distribute eval_iters to all ranks
        if mpu.get_tensor_model_parallel_rank() == 0:
            eval_iters = torch.tensor(eval_iters, dtype=torch.long, device='cuda')
        else:
            eval_iters = torch.tensor([0] * len(eval_iters), dtype=torch.long, device='cuda')
        torch.distributed.broadcast(eval_iters, 0)
        eval_iters = eval_iters.tolist()
        args.eval_iters = eval_iters[0] if not multiple_validation_sets else eval_iters
    elif not multiple_validation_sets:
        eval_iters = [args.eval_iters[0] if isinstance(args.eval_iters, list) else args.eval_iters]
    else:
        eval_iters = args.eval_iters

    if args.validation_set_names and multiple_validation_sets:
        assert multiple_validation_sets, \
            "--validation-set-names requires --multiple-validation-sets"
        assert len(args.validation_set_names) == len(data_iterators), \
            f"Number of --validation-set-names ({len(args.validation_set_names)}) must match " \
            f"the number of validation datasets ({len(data_iterators)})"

    task_loss_task_names = set(getattr(args, "task_loss_eval_task_names", []) or [])
    task_loss_values = []
    base_wandb_prefix = "test" if "test set" in prefix else "val"

    class _ValidationBatchRecorder:
        """Record CPU validation batches while forwarding an existing iterator."""

        def __init__(self, source):
            self.source = source
            self.batches = []

        def __next__(self):
            batch = next(self.source)
            self.batches.append(batch)
            return batch

    class _ValidationBatchReplay:
        """Replay batches captured by a _ValidationBatchRecorder."""

        def __init__(self, batches):
            self.batches = batches
            self.position = 0

        def __next__(self):
            if self.position >= len(self.batches):
                raise RuntimeError("alternate routing evaluation exhausted recorded batches")
            batch = self.batches[self.position]
            self.position += 1
            return batch

    def _record_validation_iterator(iterator):
        if isinstance(iterator, list):
            return [_record_validation_iterator(item) for item in iterator]
        if iterator is None:
            return None
        return _ValidationBatchRecorder(iterator)

    def _replay_validation_iterator(iterator):
        if isinstance(iterator, list):
            return [_replay_validation_iterator(item) for item in iterator]
        if iterator is None:
            return None
        return _ValidationBatchReplay(iterator.batches)

    for index, (iterator, iterations) in enumerate(zip(data_iterators, eval_iters)):
        suffix = ""
        validation_set_name = None
        if multiple_validation_sets:
            if args.validation_set_names:
                validation_set_name = args.validation_set_names[index]
                suffix = f"-{validation_set_name}"
            else:
                suffix = f"-{index}"
        collect_regular_validation_router_diagnostics = (
            base_wandb_prefix == "val"
            and validation_set_name not in task_loss_task_names
        )
        compare_router_and_weighter = (
            collect_regular_validation_router_diagnostics
            and getattr(args, "eval_split_router_with_weighter", False)
            and getattr(args, "moe_router_use_separate_weighter", False)
        )
        compare_router_both = (
            collect_regular_validation_router_diagnostics
            and getattr(args, "eval_split_router_with_router_weights", False)
            and getattr(args, "moe_router_use_separate_weighter", False)
        )
        eval_rank_sets = (
            [
                tuple(int(rank) for rank in rank_set.split(","))
                for rank_set in args.eval_router_selection_ranks.split()
            ]
            if collect_regular_validation_router_diagnostics
            and getattr(args, "eval_router_selection_ranks", None)
            and getattr(args, "moe_router_use_separate_weighter", False)
            else []
        )
        record_alternate_routing_batches = (
            compare_router_and_weighter or compare_router_both or bool(eval_rank_sets)
        )
        eval_iterator = (
            _record_validation_iterator(iterator)
            if record_alternate_routing_batches
            else iterator
        )
        expert_counts_path = None
        if (
            getattr(args, "eval_expert_counts_dir", None)
            and collect_regular_validation_router_diagnostics
        ):
            expert_counts_path = os.path.join(
                args.eval_expert_counts_dir, f"expert_counts_iter{iteration:07d}{suffix}.pt"
            )
        set_moe_router_regular_validation_diagnostics_enabled(
            collect_regular_validation_router_diagnostics
        )
        try:
            total_loss_dict, collected_non_loss_data, timelimit = evaluate(
                forward_step_func,
                eval_iterator,
                model,
                process_non_loss_data_func,
                config,
                verbose,
                non_loss_data_func,
                eval_iters=iterations,
                expert_counts_path=expert_counts_path,
            )
        finally:
            set_moe_router_regular_validation_diagnostics_enabled(False)
        # Timelimit hit during evaluation
        if timelimit:
            return
        string = f' validation{suffix} loss at {prefix} | '
        for key in total_loss_dict:
            string += '{} value: {:.6E} | '.format(key, total_loss_dict[key].item())
            ppl = math.exp(min(20, total_loss_dict[key].item()))
            string += '{} PPL: {:.6E} | '.format(key, ppl)
            if writer:
                writer.add_scalar('{} validation{}'.format(key, suffix), total_loss_dict[key].item(), iteration)
                writer.add_scalar(
                    '{} validation{} vs samples'.format(key, suffix),
                    total_loss_dict[key].item(),
                    args.consumed_train_samples,
                )
                if args.log_validation_ppl_to_tensorboard:
                    writer.add_scalar('{} validation{} ppl'.format(key, suffix), ppl, iteration)
                    writer.add_scalar(
                        '{} validation{} ppl vs samples'.format(key, suffix), ppl, args.consumed_train_samples
                    )
            if wandb_writer and is_last_rank():
                value = total_loss_dict[key].item()
                if key == "lm loss" and validation_set_name in task_loss_task_names:
                    task_loss_values.append(value)
                    wandb_writer.log({f"tasks/{validation_set_name}": value}, iteration)
                else:
                    if suffix:
                        val_prefix = f"{base_wandb_prefix}/{suffix.lstrip('-')}"
                    elif base_wandb_prefix == "val":
                        val_prefix = "val/regular"
                    else:
                        val_prefix = base_wandb_prefix
                    wandb_writer.log(
                        {
                            '{} validation{}'.format(key, suffix): value,
                            f"{val_prefix}/{key.replace(' ', '_')}": value,
                        },
                        iteration,
                    )

        if args.num_experts is not None:
            eval_num_microbatches = args.eval_global_batch_size // (
                args.eval_micro_batch_size * args.data_parallel_size
            )
            router_loss_scale = 1.0 / max(1, iterations * eval_num_microbatches)
            router_metrics_prefix = (
                base_wandb_prefix
                if suffix == ""
                else f"{base_wandb_prefix}/{suffix.lstrip('-')}"
            )
            router_metrics_log = track_moe_router_metrics(
                loss_scale=router_loss_scale,
                iteration=iteration,
                writer=writer,
                wandb_writer=wandb_writer,
                prefix=router_metrics_prefix,
                force_initialize=True,
                num_layers=_get_num_moe_logging_layers(args),
                num_experts=args.num_experts,
                moe_router_load_balancing_type=args.moe_router_load_balancing_type,
                include_weighter_diagnostics=(
                    collect_regular_validation_router_diagnostics
                    and getattr(args, "moe_router_use_separate_weighter", False)
                ),
            )
        else:
            router_metrics_log = {}

        comparison_log = {}

        def _evaluate_alternate_routing(setter):
            consumed_valid_samples = args.consumed_valid_samples
            setter(True)
            try:
                alternate_loss_dict, _, alternate_timelimit = evaluate(
                    forward_step_func,
                    _replay_validation_iterator(eval_iterator),
                    model,
                    None,
                    config,
                    verbose,
                    None,
                    eval_iters=iterations,
                )
            finally:
                setter(False)
                args.consumed_valid_samples = consumed_valid_samples

            if alternate_timelimit:
                return alternate_loss_dict, {}, True

            alternate_metrics_log = track_moe_router_metrics(
                loss_scale=router_loss_scale,
                iteration=iteration,
                writer=None,
                wandb_writer=None,
                prefix="val/regular",
                force_initialize=True,
                num_layers=_get_num_moe_logging_layers(args),
                num_experts=args.num_experts,
                moe_router_load_balancing_type=args.moe_router_load_balancing_type,
            )
            return alternate_loss_dict, alternate_metrics_log, alternate_timelimit

        if compare_router_and_weighter:
            weighter_loss_dict, weighter_metrics_log, weighter_timelimit = (
                _evaluate_alternate_routing(set_moe_weighter_routing_eval_enabled)
            )
            if weighter_timelimit:
                return

            if "lm loss" in weighter_loss_dict:
                comparison_log["val/weighter/lm_loss"] = weighter_loss_dict["lm loss"].item()
            for source_key, metric_name in (
                ("vio/MaxVioGlobal", "MaxVioGlobal"),
                ("vio/MaxVioGlobalWorstLayer", "MaxVioGlobalWorstLayer"),
            ):
                if source_key in weighter_metrics_log:
                    comparison_log[f"val/weighter/{metric_name}"] = weighter_metrics_log[source_key]

        if compare_router_both:
            router_both_loss_dict, router_both_metrics_log, router_both_timelimit = (
                _evaluate_alternate_routing(set_moe_router_weighting_eval_enabled)
            )
            if router_both_timelimit:
                return

            if "lm loss" in router_both_loss_dict:
                comparison_log["val/router_both/lm_loss"] = router_both_loss_dict[
                    "lm loss"
                ].item()
            for source_key, metric_name in (
                ("vio/MaxVioGlobal", "MaxVioGlobal"),
                ("vio/MaxVioGlobalWorstLayer", "MaxVioGlobalWorstLayer"),
            ):
                if source_key in router_both_metrics_log:
                    comparison_log[f"val/router_both/{metric_name}"] = (
                        router_both_metrics_log[source_key]
                    )

        for rank_set in eval_rank_sets:
            rank_loss_dict, _, rank_timelimit = _evaluate_alternate_routing(
                lambda enabled, rank_set=rank_set: set_moe_router_eval_selection_ranks(
                    rank_set if enabled else None
                )
            )
            if rank_timelimit:
                return
            if "lm loss" in rank_loss_dict:
                rank_name = "_".join(str(rank) for rank in rank_set)
                comparison_log[f"val/router_ranks_{rank_name}/lm_loss"] = rank_loss_dict[
                    "lm loss"
                ].item()

        if comparison_log:
            if writer:
                for key, value in comparison_log.items():
                    writer.add_scalar(key, value, iteration)
            if wandb_writer and comparison_log and is_last_rank():
                wandb_writer.log(comparison_log, iteration)

            for key, value in comparison_log.items():
                string += f"{key} value: {value:.6E} | "

        if process_non_loss_data_func is not None and writer and is_last_rank():
            process_non_loss_data_func(collected_non_loss_data, iteration, writer)

        length = len(string) + 1
        print_rank_last('-' * length)
        print_rank_last(string)
        print_rank_last('-' * length)

    if task_loss_values and wandb_writer and is_last_rank():
        wandb_writer.log({"tasks/average": sum(task_loss_values) / len(task_loss_values)}, iteration)


def cyclic_iter(iterable):
    while True:
        iterator = iter(iterable)
        count = 0
        for x in iterator:
            count += 1
            yield x
        if count == 0:
            # No data was yielded, the iterable is empty
            raise RuntimeError(
                "cyclic_iter: iterable produced no data. "
                "This may indicate the validation dataloader is empty or eval_iters is incorrectly set. "
                "Check that your validation dataset has data and that the dataloader is properly configured."
            )


def _cap_eval_iters_to_dataloader(eval_iters, dataloader):
    """Cap eval iterations to the number of full batches available from a dataloader."""
    if eval_iters is None:
        return 0

    available_iters = None
    batch_sampler = getattr(dataloader, "batch_sampler", None)
    if batch_sampler is not None:
        total_samples = getattr(batch_sampler, "total_samples", None)
        consumed_samples = getattr(batch_sampler, "consumed_samples", 0)
        batch_size = getattr(batch_sampler, "global_batch_size", None)
        if batch_size is None:
            batch_size = getattr(batch_sampler, "micro_batch_times_data_parallel_size", None)
        if total_samples is not None and batch_size:
            remaining_samples = max(0, int(total_samples) - int(consumed_samples))
            if getattr(batch_sampler, "drop_last", True):
                available_iters = remaining_samples // int(batch_size)
            else:
                available_iters = math.ceil(remaining_samples / int(batch_size))

    if available_iters is None:
        try:
            available_iters = len(dataloader)
        except TypeError:
            return eval_iters

    return min(int(eval_iters), int(available_iters))


def get_train_valid_test_num_samples():
    """Train/valid/test num samples."""

    args = get_args()

    # Number of train/valid/test samples.
    if args.train_samples:
        train_samples = args.train_samples
    else:
        train_samples = args.train_iters * args.global_batch_size
    if args.full_validation:
        eval_samples = None
    else:
        if args.skip_train:
            eval_iters = args.eval_iters
        else:
            assert args.train_iters is not None
            total_eval_points = args.train_iters // args.eval_interval + 1
            if args.start_eval_at_iter is not None:
                skipped_eval_points = args.start_eval_at_iter // args.eval_interval
                total_eval_points = max(0, total_eval_points - skipped_eval_points)
            eval_iters = total_eval_points * args.eval_iters
        eval_samples = eval_iters * getattr(args, 'eval_global_batch_size', args.global_batch_size)
    test_samples = args.eval_iters * getattr(args, 'eval_global_batch_size', args.global_batch_size)

    # Get train_samples in current phase.
    if args.phase_transition_iterations:
        phase_transition_samples = [0] + [t * args.global_batch_size for t in args.phase_transition_iterations] + [args.train_samples]
        current_sample = args.iteration * args.global_batch_size
        last_transition_sample = max(s for s in phase_transition_samples if s <= current_sample)
        next_transition_sample = min(s for s in phase_transition_samples if s > current_sample)
        train_samples_in_current_phase = next_transition_sample - last_transition_sample
    else:
        train_samples_in_current_phase = train_samples

    return (train_samples_in_current_phase, eval_samples, test_samples)


def build_train_valid_test_datasets(build_train_valid_test_datasets_provider, train_valid_test_num_samples=None):
    """Build pretraining datasets."""
    if train_valid_test_num_samples is None:
        train_valid_test_num_samples = get_train_valid_test_num_samples()
    print_rank_0(' > datasets target sizes (minimum size):')
    print_rank_0('    train:      {}'.format(train_valid_test_num_samples[0]))
    print_rank_0('    validation: {}'.format(train_valid_test_num_samples[1]))
    print_rank_0('    test:       {}'.format(train_valid_test_num_samples[2]))
    return build_train_valid_test_datasets_provider(train_valid_test_num_samples)


def build_train_valid_test_data_loaders(build_train_valid_test_datasets_provider):
    """Build pretraining data loaders."""

    args = get_args()

    (train_dataloader, valid_dataloaders, test_dataloader) = (None, None, None)

    print_rank_0('> building train, validation, and test datasets ...')

    # Backward compatibility, assume fixed batch size.
    if args.iteration > 0 and args.consumed_train_samples == 0:
        assert (
            args.train_samples is None
        ), 'Only backward compatiblity support for iteration-based training'

        args.consumed_train_samples = args.iteration * args.global_batch_size
    if args.iteration > 0 and args.consumed_valid_samples == 0:
        if args.train_samples is None:
            effective_start = args.start_eval_at_iter if args.start_eval_at_iter is not None else 0
            skipped_intervals = effective_start // args.eval_interval
            args.consumed_valid_samples = (
                max(0, args.iteration // args.eval_interval - skipped_intervals)
                * args.eval_iters
                * getattr(args, 'eval_global_batch_size', args.global_batch_size)
            )

    # Get consumed train samples in this phase.
    if args.phase_transition_iterations:
        last_transition = max(iteration for iteration in (0, *args.phase_transition_iterations) if iteration <= args.iteration)
        consumed_train_samples_in_current_phase = (args.iteration - last_transition) * args.global_batch_size
    else:
        consumed_train_samples_in_current_phase = args.consumed_train_samples

    # Rely on distributed-aware core datasets, temporary
    is_distributed = getattr(build_train_valid_test_datasets_provider, "is_distributed", False)

    # Construct the data pipeline
    if is_distributed or mpu.get_tensor_model_parallel_rank() == 0:

        # Build datasets and dataloders.
        if args.perform_rl_step:
            # we don't need to build any dataloaders for RL training
            train_dataloader = None
            valid_dataloaders = None
            test_dataloader = None
            do_train = (args.train_iters or 0) > 0
            do_valid = (args.full_validation or args.eval_iters > 0)
            do_test = (args.full_validation or args.eval_iters > 0)

        else:
            # Build datasets.
            train_ds, valid_ds, test_ds = build_train_valid_test_datasets(build_train_valid_test_datasets_provider)
            valid_ds = [valid_ds] if not isinstance(valid_ds, list) else valid_ds
            if args.skip_train:
                train_dataloader = None
            else:
                train_dataloader = build_pretraining_data_loader(train_ds, consumed_train_samples_in_current_phase)
            valid_dataloaders = []
            for valid_d in valid_ds:
                if args.skip_train or args.full_validation:
                    valid_dataloaders.append(build_pretraining_data_loader(valid_d, 0))
                else:
                    # Mod by dataset size so resume works when consumed_valid_samples
                    # has exceeded the valid set (treat valid as cyclic).
                    # Task-loss datasets always start at 0: consumed_valid_samples is
                    # estimated from the regular valid set, and a bogus offset can leave
                    # fewer than one eval batch, silently dropping the task on resume.
                    if isinstance(valid_d, PreparedTaskLossGPTDataset):
                        consumed = 0
                    else:
                        consumed = args.consumed_valid_samples % len(valid_d)
                    valid_dataloaders.append(build_pretraining_data_loader(valid_d, consumed))
            if not args.multiple_validation_sets:
                assert len(valid_dataloaders) == 1
            test_dataloader = build_pretraining_data_loader(test_ds, 0)
            do_train = train_dataloader is not None and (args.skip_train or args.train_iters > 0)
            do_valid = valid_dataloaders is not None and (args.full_validation or args.eval_iters > 0)
            do_test = test_dataloader is not None and (args.full_validation or args.eval_iters > 0)

        flags = torch.tensor(
            [int(do_train), int(do_valid), int(do_test)], dtype=torch.long, device='cuda'
        )
    else:
        flags = torch.tensor([0, 0, 0], dtype=torch.long, device='cuda')

    torch.distributed.broadcast(flags, 0)

    args.do_train = getattr(args, "do_train", False) or flags[0].item()
    args.do_valid = getattr(args, "do_valid", False) or flags[1].item()
    args.do_test = getattr(args, "do_test", False) or flags[2].item()
    return train_dataloader, valid_dataloaders, test_dataloader


def build_train_valid_test_data_iterators(build_train_valid_test_datasets_provider):
    """Build pretraining data iterators."""

    args = get_args()

    # Build loaders.
    train_dataloader, valid_dataloaders, test_dataloader = build_train_valid_test_data_loaders(
        build_train_valid_test_datasets_provider
    )

    # Build iterators.
    dl_type = args.dataloader_type
    assert dl_type in ['single', 'cyclic', 'external']

    def _get_iterator(dataloader_type, dataloader):
        """Return dataset iterator."""
        if dataloader_type == "single":
            return RerunDataIterator(iter(dataloader))
        elif dataloader_type == "cyclic":
            return RerunDataIterator(iter(cyclic_iter(dataloader)))
        elif dataloader_type == "external":
            # External dataloader is passed through. User is expected to define how to iterate.
            if isinstance(dataloader, list):
                return [RerunDataIterator(d) for d in dataloader]
            else:
                return RerunDataIterator(dataloader)
        else:
            raise RuntimeError("unexpected dataloader type")

    if train_dataloader is not None:
        train_data_iterator = _get_iterator(dl_type, train_dataloader)
    else:
        train_data_iterator = None

    if valid_dataloaders is not None:
        # when using full validation, we need to override eval iters with the
        # MAX length across DP ranks so all ranks run the same number of steps
        if args.full_validation:
            if args.multiple_validation_sets:
                if valid_dataloaders[0] is None:
                    args.eval_iters = [None] * len(valid_dataloaders)
                else:
                    local_eval_iters = [len(dl) for dl in valid_dataloaders]
                    eval_iters_tensor = torch.tensor(local_eval_iters, dtype=torch.long, device='cuda')
                    torch.distributed.all_reduce(
                        eval_iters_tensor,
                        op=torch.distributed.ReduceOp.MAX,
                        group=mpu.get_data_parallel_group(with_context_parallel=True),
                    )
                    args.eval_iters = eval_iters_tensor.tolist()
            else:
                local_eval_iters = len(valid_dataloaders[0])
                eval_iters_tensor = torch.tensor([local_eval_iters], dtype=torch.long, device='cuda')
                torch.distributed.all_reduce(
                    eval_iters_tensor,
                    op=torch.distributed.ReduceOp.MAX,
                    group=mpu.get_data_parallel_group(with_context_parallel=True),
                )
                args.eval_iters = eval_iters_tensor.item()
        elif args.multiple_validation_sets and valid_dataloaders[0] is not None:
            requested_eval_iters = args.eval_iters
            if not isinstance(requested_eval_iters, list):
                requested_eval_iters = [requested_eval_iters] * len(valid_dataloaders)
            args.eval_iters = [
                _cap_eval_iters_to_dataloader(iterations, dataloader)
                for iterations, dataloader in zip(requested_eval_iters, valid_dataloaders)
            ]

        if args.multiple_validation_sets:
            if valid_dataloaders[0] is None:
                valid_data_iterators = [None] * len(valid_dataloaders)
            else:
                valid_dl_type = "cyclic" if args.full_validation or args.multiple_validation_sets else dl_type
                valid_data_iterators = [
                    _get_iterator(valid_dl_type, dl) for dl in valid_dataloaders
                ]
        elif valid_dataloaders[0] is not None:
            valid_dl_type = "cyclic" if args.full_validation else dl_type
            valid_data_iterators = _get_iterator(valid_dl_type, valid_dataloaders[0])
        else:
            valid_data_iterators = None
    else:
        valid_data_iterators = None

    if test_dataloader is not None:
        test_data_iterator = _get_iterator(dl_type, test_dataloader)
    else:
        test_data_iterator = None

    return train_data_iterator, valid_data_iterators, test_data_iterator


def should_disable_forward_pre_hook(args):
    """Block forward pre-hook for certain configurations."""
    # Typically, --skip-train is the only thing needed to disable the optimizer.
    has_normal_optimizer = not args.skip_train
    # Even with --skip-train, RL still creates an optimizer unless --no-load-optim is set.
    has_rl_optimizer = args.perform_rl_step and not args.no_load_optim
    # The forward pre-hooks are part of the distributed optimizer's overlapped param-gather;
    # so in order to disable them, we must check that the optimizer actually exists.
    has_optimizer = has_normal_optimizer or has_rl_optimizer
    return (
        not args.use_megatron_fsdp
        and has_optimizer
        and (args.use_distributed_optimizer or args.use_layer_wise_distributed_optimizer)
        and args.overlap_param_gather
    )
