# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.enums import AttnBackend, CudaGraphScope
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

from .._rank_utils import log_single_rank
from ..fusions.fused_bias_geglu import quick_gelu
from ..model_parallel_config import ModelParallelConfig
from ..utils import (
    get_te_version,
    init_method_normal,
    is_te_min_version,
    is_torch_min_version,
    mup_scaled_init_method_normal,
    scaled_init_method_normal,
)

logger = logging.getLogger(__name__)

try:
    from packaging.version import Version as PkgVersion

    HAVE_PACKAGING = True
except ImportError:
    HAVE_PACKAGING = False


@dataclass
class TransformerConfig(ModelParallelConfig):
    """Configuration object for megatron-core transformers.

    The initialization function has an argument for each parameter,
    including those in ModelParallelConfig.
    """

    ####################
    # model architecture
    ####################

    num_layers: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer layers in a transformer block."""

    mtp_num_layers: Optional[int] = None
    """Number of Multi-Token Prediction (MTP) Layers.
    MTP extends the prediction scope to multiple future tokens at each position.
    This MTP implementation sequentially predict additional tokens
    by using D sequential modules to predict D additional tokens.
    """

    mtp_loss_scaling_factor: Optional[float] = 0.1
    """Weighting factor of Multi-Token Prediction (MTP) loss.
    We compute the average of the MTP losses across all depths, 
    and multiply it the scaling factor to obtain the overall MTP loss, 
    which serves as an additional training objective.
    """

    mtp_use_repeated_layer: bool = False
    """Use a single MTP layer repeatedly instead of multiple separate layers."""

    mtp_hybrid_override_pattern: Optional[str] = None
    """DEPRECATED: Use unified hybrid_layer_pattern instead.
    Legacy argument for loading old checkpoints.
    Force a specific hybrid layer pattern for MTP layers.
    """

    num_layers_in_first_pipeline_stage: Optional[int] = None
    """Number of transformer layers on first pipeline stage.
    None implies equal layer division across PP ranks."""

    num_layers_in_last_pipeline_stage: Optional[int] = None
    """Number of transformer layers on last pipeline stage.
    None implies equal layer division across PP ranks."""

    pipeline_model_parallel_layout: Optional[Union[str, list, PipelineParallelLayerLayout]] = None
    """Custom definition of the pipeline parallel partitioning.
    Support type:
    - str: e.g., 'Et*3|(tt|)*29,m|L'. Stages are split by '|', replicated stages or layers
    can be described with multiplication. Commas can be used cosmetically.
    - list: e.g., [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']].
    - PipelineParallelLayerLayout: a PipelineParallelLayerLayout object.
    If given either a string or a list, it will be transferred into a PipelineParallelLayerLayout
    in post init. Let i = a * pp_size + b, then layout[i] gives a list of the layers 
    in the a-th vpp stage and the b-th pp stage, i.e., vpp(0)pp(0), vpp(0)pp(1), ..., 
    vpp(i)pp(j), vpp(i)pp(j+1), ..., vpp(-1)pp(-2), vpp(-1)pp(-1).
    In the inner lists of layers, 'embedding' or 'E' denotes the embedding layer, 'loss' or 'L'
    denotes the loss function, and 'decoder' or 't' denotes the transformer decoder layer.
    Examples:
        [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']]:
        pp = 2, vpp = None
        pp rank 0 holds: embedding, decoder
        pp rank 1 holds: decoder*3, loss
        'E|(tt|)*2,(t|)*4,mL':
        pp = 2, vpp = 4
        vpp rank 0 pp rank 0 holds: embedding
        vpp rank 0 pp rank 1~2 holds: decoder*2
        vpp rank 0 pp rank 3 holds: decoder
        vpp rank 1 pp rank 0~2 holds: decoder
        vpp rank 1 pp rank 3 holds: mtp, loss"""

    account_for_embedding_in_pipeline_split: bool = False
    """If set, the embedding layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    account_for_loss_in_pipeline_split: bool = False
    """If set, the loss layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    hidden_size: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Transformer hidden size."""

    num_attention_heads: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer attention heads."""

    attention_backend: AttnBackend = AttnBackend.auto
    """Attention backend to run. By default we let transformer engine
    decide the best backend to run (except in the case of local).
    If attention backend is local we use the local pytorch implementation in mcore.
    Users can specify exact backend by changing this config. """

    softmax_scale: Optional[float] = None
    """Softmax scale for attention scaling."""

    softmax_type: Literal['vanilla', 'off-by-one', 'learnable'] = 'vanilla'
    """Applies modified softmax from https://www.evanmiller.org/attention-is-off-by-one.html. 
       Supports both TE FusedAttention and local unfused attention. Supports both a fixed offset and 
       and learnable offset."""

    num_query_groups: Optional[int] = field(
        default=None, metadata={"argparse_meta": {"default": 1}}
    )
    """Number of query groups for group query attention. If None, normal attention is used."""

    ffn_hidden_size: Optional[int] = None
    """Transformer Feed-Forward Network hidden size. This is set to 4*hidden_size
    if not provided."""

    kv_channels: Optional[int] = None
    """Projection weights dimension in multi-head attention. This is set to hidden_size //
    num_attention_heads if not provided."""

    hidden_dropout: float = 0.1
    """Dropout probability for transformer hidden state."""

    attention_dropout: float = 0.1
    """Post attention dropout probability."""

    fp32_residual_connection: bool = False
    """If true, move residual connections to fp32."""

    # @jcasper should we keep this option?
    apply_residual_connection_post_layernorm: bool = False
    """If True, uses the original BERT residule connection ordering."""

    layernorm_epsilon: float = field(
        default=1e-5, metadata={"argparse_meta": {"arg_names": ["--norm-epsilon"]}}
    )
    """Epsilon value for any LayerNorm/RMSNorm operations."""

    layernorm_zero_centered_gamma: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--apply-layernorm-1p"]}}
    )
    """If set to True, the LayerNorm is adjusted to center the gamma values around 0. This improves
    numerical stability."""

    add_bias_linear: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-bias-linear"]}}
    )
    """Include/exclude a bias term in all linear layers (QKV projections, after core attention,
    and two in MLP layer)."""

    add_qkv_bias: bool = False
    """Add a bias term only for QKV projections."""

    gated_linear_unit: bool = False
    """Use a gated linear unit for the first linear layer in the MLP."""

    activation_func: Callable[[torch.Tensor], torch.Tensor] = F.gelu
    """Activation function to use for the non-linearity in the MLP."""

    activation_func_fp8_input_store: bool = False
    """Store the input of MLP activation function in FP8 for backprop to save memory.
    The stored input is casted back to the original precision before backprop compuatation."""

    glu_linear_offset: float = 0.0
    """Offset term in the GLU activation function: activation_func(x[0]) * (x[1] + offset). Only 
    used when gated_linear_unit is True"""

    activation_func_clamp_value: Optional[float] = None
    """Clamp the output of the linear_fc1 in the activation function. Only used when activation_func
    is quick_gelu."""

    num_moe_experts: Optional[int] = None
    """Number of experts to use for MoE layer. When set, it replaces MLP with MoE layer. Set to None
    for no MoE."""

    rotary_interleaved: bool = False
    """True is rotate pairs of even and odd dimensions (RoFormer style), False is rotate pairs of
    first half and second half (LLaMa style). Default to False."""

    window_size: Optional[Tuple[int, int]] = None
    """If not None, then will use sliding window attention. The size of the window is specified by
    the numbers inside the tuple; -1 is special value meaning "infinite window size"."""

    window_attn_skip_freq: Optional[Union[int, List[int]]] = None
    """Frequency of full attention layers among sliding window attention layers. Accepts either:
    - An integer N: Represents a (N-1):1 ratio, one full attention layer after (N-1) SWA layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,1,0,0,0,0], where 1 represents SWA. """

    normalization: Literal['LayerNorm', 'RMSNorm'] = "LayerNorm"
    """Which norm to use for normalization layers, valid options are `LayerNorm` and `RMSNorm`."""

    qk_layernorm: bool = False
    """Whether to apply `normalization` type of normalization to the query and key embeddings."""

    qk_l2_norm: bool = False
    """Whether to apply llama 4-style qk L2 norm."""

    qk_clip: bool = False
    """Whether to clip the query and key weights. Needed for Muon MLA Model training."""

    qk_clip_alpha: float = 0.5
    """The balancing alpha for qk-clip. Q = Q * (eta ** alpha)"""

    qk_clip_threshold: float = 100
    """The balancing threshold for qk-clip. eta = min(threshold / max_attention_logits, 1.0)"""

    log_max_attention_logit: bool = False
    """Whether to log the max attention logit across whole model. Decoupled from qk_clip,
    defualts to False. Setting qk_clip will automatically log the max logit"""

    attention_output_gate: bool = False
    """Whether to apply output gate to the attention layers."""

    test_mode: bool = False
    """Whether to run real-time tests."""

    calculate_per_token_loss: bool = False
    """Whether cross entropy loss is calculated over the actual number of non-padded tokens in the
    global batch, versus the default behavior of assuming all tokens are non-padded."""

    multi_latent_attention: bool = False
    """Whether to use multi-latent attention."""

    no_rope_freq: Optional[Union[int, List[int]]] = None
    """Controls which layers perform Rotary Position Embedding (RoPE). Accepts either:
    An integer N: Creates a pattern where RoPE is skipped every N-1 layers. For example,
    no_rope=4 means RoPE is applied for 3 layers, then skipped for 1 layer, repeating this pattern.
    A list of integers: Defines a custom pattern where 1 means skip RoPE and 0 means apply RoPE.
    For example, [0,1,1,0] means: apply RoPE, skip RoPE, skip RoPE, apply RoPE."""

    ####################
    # attention variant
    ####################
    experimental_attention_variant: Optional[Literal['gated_delta_net', 'dsa']] = None
    """Type of attention variant to use. Currently support gated_delta_net and dsa."""

    ####################
    # DSA
    ####################
    dsa_indexer_n_heads: Optional[int] = None
    """Number of DSA indexer heads."""

    dsa_indexer_head_dim: Optional[int] = None
    """Dimension per DSA indexer head."""

    dsa_indexer_topk: Optional[int] = None
    """Number of top-k tokens to select in DSA indexer."""

    dsa_indexer_loss_coeff: Optional[float] = None
    """Coefficient for the DSA indexer KL divergence loss. Set to 0 to disable indexer loss."""

    dsa_indexer_use_sparse_loss: bool = False
    """Whether to use sparse DSA indexer loss. If True, the indexer loss will be computed using the
    top-k indices."""

    ####################
    # linear attention
    ####################
    linear_attention_freq: Optional[Union[int, List[int]]] = None
    """Frequency between LA (linear attention) layers 
    and SDPA (scaled dot-product attention) layers.
    Accepts either:
    - An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    linear_conv_kernel_dim: Optional[int] = 4
    """Conv kernel dimension for the gated delta net."""

    linear_key_head_dim: Optional[int] = 128
    """Query and key head dimension for the gated delta net."""

    linear_value_head_dim: Optional[int] = 128
    """Value and gate head dimension for the gated delta net."""

    linear_num_key_heads: Optional[int] = 16
    """Number of query and key heads for the gated delta net."""

    linear_num_value_heads: Optional[int] = 32
    """Number of value and gate heads for the gated delta net."""

    ####################
    # initialization
    ####################
    init_method: Optional[Callable] = None
    """Method to initialize weights. Note that bias is always set to zero. Should be a function that
    takes a single Tensor and initializes it. If None, will be set to
    megatron.core.utils.init_method_normal(init_method_std) which is torch nn init normal with
    mean=0.0 and std=init_method_std."""

    output_layer_init_method: Optional[Callable] = None
    """Method to initialize weights of the output layer of both attention and MLP blocks. If None,
    will be set to megatron.core.utils.scaled_init_method_normal(init_method_std) which is torch nn
    init normal with mean=0.0 and std=init_method_std / math.sqrt(2.0 * num_layers).
    Note: this does not control vocab readout/unembedding initialization."""

    init_method_std: float = 0.02
    """Standard deviation of the zero mean normal for the default initialization method, not used if
    init_method and output_layer_init_method are provided."""

    embedding_init_method: Optional[Callable] = None
    """
    Method to initialize weights of the embedding layer. If None, will be set as described 
    in init_method above.
    """

    embedding_init_method_std: Optional[float] = None
    """
    Standard deviation of the zero mean normal for the default initialization method for the 
    embedding layer. If None, will be set to init_method_std. Setting this to a value around
    1.0 may avoid loss spikes in training. Setting this to any value will also skip applying
    weight decay on embedding weights to avoid shrinkage towards zero.
    See https://arxiv.org/abs/2312.16903 for more details.
    """

    init_model_with_meta_device: bool = False
    """
    If True, initializes the model with the meta device. This is helpful for
    training of very large models. This feature is only works when megatron fsdp is turned on.
    """

    ####################
    # MuP (Maximal Update Parameterization)
    ####################
    use_mup: bool = False
    """
    Enable Maximal Update Parameterization (MuP) for hyperparameter transfer across
    model widths. When enabled, learning rates and initialization are scaled according
    to the width multiplier to ensure consistent training dynamics.
    """

    mup_width_mult: float = 1.0
    """
    Width multiplier for MuP scaling, computed as hidden_size / mup_base_hidden_size.
    This value is automatically computed in __post_init__ when use_mup is enabled.
    """

    mup_base_hidden_size: Optional[int] = None
    """
    Base hidden size for MuP width scaling. This is the reference width from which
    scaling factors are computed. Defaults to hidden_size if not specified (base model
    case where width_mult=1.0). Set this to your base/proxy model's hidden size when
    scaling up.
    """

    mup_embedding_mult: float = 1.0
    """
    Multiplier for embedding layer output. Applied after the embedding lookup.
    Default: 1.0 (no scaling).
    """

    mup_output_mult: float = 1.0
    """
    Multiplier for output logits before softmax. When MuP is enabled and this is left
    at 1.0, it is auto-set to 1/mup_width_mult to keep output variance stable across
    widths. Override to customize output scaling.
    Default: 1.0.
    """

    mup_base_head_dim: Optional[float] = None
    """
    Base head dimension for MuP attention scaling. When set,
    softmax_scale = sqrt(mup_base_head_dim) / (kv_channels ** mup_attn_scale_power).
    Set to base model's d_head (e.g., 64) to match standard 1/sqrt(d_head) scaling
    at the base width, ensuring non-MuP compatibility for that specific value.
    """

    mup_attn_scale_power: float = 1.0
    """
    Power for attention scaling: softmax_scale = 1 / (kv_channels ** mup_attn_scale_power).
    0.5 = standard attention (1/sqrt(d_head)), 1.0 = MuP attention (1/d_head).
    Default: 1.0 (MuP scaling when use_mup is True). Set to 0.5 for standard scaling.
    """

    ####################
    # mixed-precision
    ####################
    apply_query_key_layer_scaling: bool = False
    """If true, scale Q * K^T by 1 / layer-number. This improve numeric stability when training with
    fp16. Also sets `attention_softmax_in_fp32` to True."""

    attention_softmax_in_fp32: bool = True
    """If True, run attention masking and softmax in fp32. This should be True if
    apply_query_key_layer_scaling is True."""

    disable_bf16_reduced_precision_matmul: bool = False
    """If True, sets torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False to
    prevent matmul from using reduced precision accumulation when using BF16."""

    ####################
    # fusion
    ####################
    bias_activation_fusion: bool = False
    """If True, fuses bias addition and the activation function when possible."""

    masked_softmax_fusion: bool = False
    """If True, uses softmax fusion."""

    persist_layer_norm: bool = False
    """If True, uses the persistent fused layer norm kernel. This kernel only supports a fixed set
    of hidden sizes."""

    memory_efficient_layer_norm: bool = False
    """If True, and using local layers (not from TransformerEngine), tells Apex to use the memory
    efficient fused LayerNorm kernel. Ignored if not using LayerNorm."""

    bias_dropout_fusion: bool = False  # TODO: this should be bias_dropout_add_fusion?
    """If True, uses bias dropout fusion."""

    apply_rope_fusion: bool = False
    """If True, use fused RoPE kernel."""

    use_fused_weighted_squared_relu: bool = False
    """If True, uses fused weighted squared relu kernel when using MoE."""

    fused_single_qkv_rope: bool = False
    """If set, avoid splitting QKV before ROPE forward and avoid concatenating ROPE dgrads."""

    fused_residual_rmsnorm: bool = False
    """If True, fuses residual connection and RMSNorm backward pass when TE is used."""

    ####################
    # activation recomputation
    ####################
    recompute_granularity: Optional[Literal['full', 'selective']] = None
    """Determines which type of activation recompute to use.  Megatron-core supports 'selective'
    activation checkpointing where the submodules set in --recompute-modules is checkpointed.
    The default is "core_attn" which is the memory intensive part of attention.
    These memory intensive activations are also less compute intensive which makes activation
    checkpointing more efficient for LLMs (20B+).  See Reducing Activation Recomputation in Large
    Transformer Models (https://arxiv.org/abs/2205.05198) for more details.  'full' will checkpoint
    the entire transformer layer.  If None, no recompute is performed and all activations are saved.
    If set, must be 'selective' or 'full'. 'selective' always uses all layers.
    """

    recompute_method: Optional[Literal['uniform', 'block']] = None
    """Determines which transformer layers will be recomputed. uniform will uniformly divide the
    total number of transformer layers in a transformer block and recompute the input activation of
    each divided chunk at the specified granularity.  block will recompute the input activations for
    only a set number of transformer layers per pipeline stage.  The rest of the layers in the
    pipeline stage will not have any activations recomputed.  If None, and recompute is enabled, all
    layers will do recomputation. If set, must be 'uniform' or 'block'."""

    recompute_num_layers: Optional[int] = None
    """When recompute_method is uniform, recompute_num_layers is the number of transformer layers in
    each uniformly divided recompute unit.  When recompute_method is block, recompute_num_layers is
    the number of transformer layers to recompute within each pipeline stage.  Must be None for
    'selective' activation checkpointing."""

    distribute_saved_activations: Optional[bool] = False
    """If True, distribute recomputed activations across the model parallel group."""

    recompute_modules: Optional[List[str]] = None
    """The submodules to recompute.
    choices: "core_attn", "moe_act", "layernorm", "mla_up_proj", "mlp", "moe", "shared_experts".
    default: ["core_attn"].
    "core_attn": recompute the core attention part of the transformer layer.
    "moe_act": recompute the MoE MLP activation function.
    "layernorm": recompute the input_layernorm and pre_mlp_layernorm.
    "mla_up_proj": recompute the MLA up projection and RoPE applying parts.
    "mlp": recompute the dense MLP submodule.
    "moe": recompute the MoE layer.
    "shared_experts": recompute the shared experts in the MoE layer.
    "moe_act", "layernorm", and "mla_up_proj" use output-discarding checkpointing,
    "core_attn", "mlp", "moe", and "shared_experts" use normal checkpointing.
    """

    ####################
    # fp8 related
    ####################
    fp8: Optional[Literal['e4m3', 'hybrid']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp8-format"]}}
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 2 predefined
    choices (1) 'e4m3' uniformly uses e4m3 for all FP8 tensors, (2) 'hybrid' uses e4m3 for all FP8
    activation and weight tensors and e5m2 for all FP8 output activation gradient tensors."""

    fp8_recipe: Optional[Literal['tensorwise', 'delayed', 'mxfp8', 'blockwise', 'custom']] = (
        "delayed"
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 5 predefined
    choices (1) 'tensorwise' uses per tensor current scaling recipe, (2) 'delayed'
    uses delayed scaling recipe, 3) 'mxfp8' for Blackwell architecture only,
    4) 'blockwise' for blockwise scaling recipe, 5) 'custom' for custom quantization recipe."""

    fp8_param: bool = False
    """If set, keep the parameters in fp8 precision to save memory. This option must be used
    together with fp8 mode (i.e., TransformerConfig.fp8 is not None). Note that not all parameters
    will be converted to fp8; for example, biases will remain unchanged. The parameters affected are
    primarily the weights of GEMMs. The specific parameters that will be converted to fp8 are
    determined by TE."""

    fp8_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp8_recipe is custom."""

    fp8_margin: int = 0
    """Margin for the scaling factor computation."""

    fp8_interval: int = 1
    """DEPRECATED from TransformerEngine v1.8.0. This flag is ignored.
    Controls how often the scaling factor is recomputed.
    """

    fp8_amax_history_len: int = 1
    """The length of the amax history window used for scaling factor computation."""

    fp8_amax_compute_algo: Literal['most_recent', 'max'] = "most_recent"
    """Algorithm used for choosing the `amax` value for the scaling factor computation. There are 2
    predefined choices: `max` chooses the largest `amax` in the history window, while `most_recent`
    always chooses the most recently seen value.

    """

    fp8_wgrad: bool = True
    """When set to False, override FP8 config options and do the wgrad computation
    in higher precision."""

    fp8_dot_product_attention: bool = False
    """When set to True, use the FP8 implementation of Dot Product Attention."""

    fp8_multi_head_attention: bool = False
    """When set to True, use the FP8 implementation of Multi Head Attention."""

    tp_only_amax_red: bool = False
    """When set to True, reduce the FP8 AMAX only in the TP or TP-CP domain"""

    first_last_layers_bf16: bool = False
    """If True, retains first and last N TransformerBlocks in BF16 as opposed to FP8."""

    num_layers_at_start_in_bf16: int = 1
    """Number of layers at the start of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    num_layers_at_end_in_bf16: int = 1
    """Number of layers at the end of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    use_kitchen: bool = False
    """Use the kitchen extension for transformer quantization."""

    use_kitchen_attention: bool = False
    """Use the kitchen extension for attention (instead of TE's attention)."""

    kitchen_attention_backend: Literal["sdpa", "fa"] = "sdpa"
    """Which kitchen attention backend to use when use_kitchen_attention=True.
    "sdpa" for KitchenDotProductAttention, "fa" for KitchenFlashAttention."""

    ####################
    # fp4 related
    ####################
    fp4: Optional[Literal['e2m1']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp4-format"]}}
    )
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only 
    supports 'nvfp4' which uses NVFP4BlockScaling recipe (requires TE >= 2.7.0.dev0)."""

    fp4_recipe: Optional[Literal['nvfp4', 'custom']] = "nvfp4"
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only
    'nvfp4' is supported which uses NVFP4BlockScaling recipe for Blackwell+ architecture."""

    fp4_param: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--fp4-param-gather"]}}
    )
    """If set, keep the parameters in fp4 precision to save memory. This option must be used
    together with fp4 mode (i.e., TransformerConfig.fp4 is not None). Note that not all parameters
    will be converted to fp4; for example, biases will remain unchanged."""

    fp4_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp4_recipe is custom."""

    ####################
    # MoE related
    ####################
    moe_shared_expert_intermediate_size: Optional[int] = None
    """Shared expert total ffn hidden size.
    It should be equal to 'num_shared_experts * ffn_size_of_each_shared_expert' if
    there are multiple shared experts.
    None means no shared expert.
    By default, the shared experts execute before the router. However, when
    moe_shared_expert_overlap or overlap_moe_expert_parallel_comm is set,
    the shared experts execute after the router, before the routed experts.
    This makes the gradients from the router and the shared experts added in
    different orders to the hidden_states, causing minor numerical differences
    in the hidden_states gradient."""

    moe_shared_expert_gate: bool = False
    """Enable gate for shared expert. Only effective when 
    moe-shared-expert-intermediate-size is set."""

    moe_shared_expert_overlap: bool = False
    """Enable overlapping between shared expert computations and dispatcher communications.
    Without this, the shared experts execute before the router. 
    Only effective when moe-shared-expert-intermediate-size is set.
    """

    moe_layer_freq: Union[int, List[int]] = 1
    """Frequency between MoE layers and Dense layers. Accepts either:
    - An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    moe_ffn_hidden_size: Optional[int] = None
    """MoE Feed-Forward Network hidden size. If not specified, defaults to the ffn_hidden_size."""

    moe_router_load_balancing_type: Union[str, List[str]] = "aux_loss"
    """The load balancing strategy for the router.
    Options:
    - "aux_loss": Load balancing loss used in GShard and SwitchTransformer, calculated at
    micro-batch level.
    - "fsq": Fractional-squared routed-load loss with optional STE.
    - "centered_fsq": Centered fractional-squared routed-load loss with optional STE.
    - "exact_jump_ste": Centered fractional-squared routed-load loss whose backward pass
      uses the exact discrete-loss jump weight for each assignment margin.
    - "coordinate_perturbation_ste": Centered fractional-squared routed-load loss whose
      backward pass uses exact one-score perturbation loss differences.
    - "quantile_correction_ste": Centered fractional-squared routed-load loss whose
      backward pass uses the batch's per-expert Quantile Balancing correction.
    - "fixed_number_boundary_ste": Centered fractional-squared routed-load loss whose
      backward pass uses the M closest boundary tokens for every expert.
    - "centered_fsq_and_var": Centered fractional-squared routed-load loss plus a hard
      load-variance penalty, both differentiated through the load-balance STE.
    - "noisy_centered_fsq": Analytic uniformly noised centered fractional-squared
      routed-load loss.
    - "maxvio": Maximum routed-load violation loss with optional STE.
    - "maxviosq": Squared maximum routed-load violation loss with optional STE.
    - "totalvio": Total routed-load violation loss with optional STE.
    - "seq_aux_loss": Load balancing loss used in DeepSeekV2 and DeepSeekV3, computes loss
    for each individual sample.
    - "global_aux_loss": Load balancing loss calculated at global batch level.
    - "sinkhorn": Balancing algorithm used in S-BASE.
    - "quantile_balancing": Dual coordinate-descent quantile balancing. Load balance is
    handled by an internal per-expert bias update; auxiliary losses must be disabled
    (`moe_aux_loss_coeff` = 0) when QB is selected.
    - "qb_projection_distillation": Distills a stopped-gradient QB-corrected Top-K target
      into the raw router logits.
    - "none": No load balancing.
    A list of strings can be provided to combine multiple aux-loss load balancing types.
    The default is "aux_loss".
    """

    moe_router_topk: int = 2
    """Number of experts to route to for each token."""

    moe_enable_routing_replay: bool = False
    """If True, enable the routing replay feature for MoE layers."""

    moe_router_topk_limited_devices: Optional[int] = None
    """Number of EP ranks to consider for each token in group-limited routing,
    DEPRECATED and replaced by moe_router_num_groups and moe_router_group_topk.
    """

    moe_router_padding_for_quantization: Optional[bool] = False
    """Whether to pad the routing_map to make sure the number of tokens each expert receives
    is a multiple of 16/32 for quantized precision (e.g., FP8, FP4). This can remove the explicit
    padding in the GroupedMLP layer."""

    moe_router_padding_for_fp8: Optional[bool] = False
    """[Compatibility alias for moe_router_padding_for_quantization]
    Enabling this will also enable moe_router_padding_for_quantization."""

    moe_router_num_groups: Optional[int] = None
    """Number of groups to divide experts into for group-limited routing.
    When using group-limited routing:
    1. Experts are divided into 'moe_router_num_groups' equal-sized groups
    2. For each token, 'moe_router_group_topk' groups are selected based on sum of
    top-('moe_router_topk'/'moe_router_group_topk') routing scores within each group
    3. From these selected groups, 'moe_router_topk' individual experts are chosen
    Two common use cases:
    - Device-limited routing: Set 'moe_router_num_groups' equal to expert parallel size (EP)
    to limit each token to experts on a subset of devices
    (See DeepSeek-V2: https://arxiv.org/pdf/2405.04434)
    - Node-limited routing: Set 'moe_router_num_groups' equal to number of nodes in EP group
    to limit each token to experts on a subset of nodes
    (See DeepSeek-V3: https://arxiv.org/pdf/2412.19437)
    """

    moe_router_group_topk: Optional[int] = None
    """Number of selected groups for group-limited routing."""

    moe_router_pre_softmax: bool = False
    """Enable pre-softmax(pre-sigmoid) routing for MoE, which means softmax is before the
    top-k selection.
    By default, softmax is done after top-k."""

    moe_router_topk_scaling_factor: Optional[float] = None
    """Scaling factor for routing score in top-k selection, only works when moe_router_pre_softmax
    enabled. Defaults to None, which means no scaling."""

    moe_router_score_function: Literal['softmax', 'sigmoid', 'sqrtsoftplus'] = "softmax"
    """Score function for MoE routing. Can be "softmax", "sigmoid" or "sqrtsoftplus"."""

    moe_router_use_separate_weighter: bool = False
    """Use separate linear layers for hard expert selection and expert combine weights."""

    moe_router_extra_computation: int = 0
    """Width of a residual bottleneck MLP applied before the router projection.
    Zero disables the MLP and preserves the standard linear router."""

    moe_router_init_identical_to_weighter: bool = False
    """Initialize split-router weights from the independently initialized weighter weights.
    When disabled, preserve the existing near-zero split-router initialization."""

    moe_router_selection_activation: Literal['none', 'softmax', 'sigmoid', 'sqrtsoftplus'] = "none"
    """Activation applied to split-router scores before hard expert selection and its STE."""

    moe_weighter_activation: Literal['softmax', 'sigmoid', 'sqrtsoftplus'] = "softmax"
    """Activation used by the split weighter for the selected experts' combine weights."""

    moe_router_enable_bias: bool = False
    """Add a trainable per-expert bias to the split router linear layer. The weighter is bias-free."""

    moe_router_pass_grad_to_input: bool = False
    """Allow split-router losses to backpropagate through the router input representation."""

    moe_router_lr_mult: float = 1.0
    """Learning-rate multiplier for split-router weight and bias parameters."""

    moe_lm_loss_ste_normalized_relative: bool = False
    """Use a rect-independent normalized-relative LM assignment STE for split routing.
    Every selected expert receives the local signal `p_e * grad_y dot (h_e - y)`."""

    moe_lm_loss_ste_post_activation: bool = False
    """Send the normalized-relative LM STE gradient (`moe_lm_loss_ste_normalized_relative`) into
    the split router's normalized scores, the ones the aux loss uses (softmax of the logits for
    selection activation none or softmax, s / sum(s) for sigmoid and sqrtsoftplus), instead of
    the selection scores (the logits, or the activated scores s). The per-expert signal
    `p_e * grad_y dot (h_e - y)` is unchanged; through the normalization it also reaches the
    unselected experts. The LM-side counterpart of `moe_load_balance_ste_post_activation`, with
    the same bias handling: with a selection bias added to the logits, the gradient enters at the
    softmax of the biased logits; with a bias added to scores the flag has no effect. Other LM
    STEs ignore it."""

    moe_router_lm_loss_extra_experts: int = 0
    """Number of extra split-router experts to execute for the counterfactual LM routing STE.
    The regular top-k experts determine the forward output. Extra experts are used only to
    estimate the LM-loss routing signal chosen by moe_router_lm_loss_extra_experts_signal.
    Zero disables it."""

    moe_router_lm_loss_extra_experts_signal: Literal[
        'replacement', 'weighted_replacement', 'addition'
    ] = 'replacement'
    """Counterfactual LM routing signal computed from the extra split-router experts.
    'replacement' averages the pairwise swap signal `grad_y dot (h_extra - h_selected)` over all
    selected-extra pairs, without weighter values. 'weighted_replacement' averages
    `grad_y dot (y_swap - y)` instead, the first-order change in the LM loss when the weighter
    mixture uses the extra expert in place of the selected one. 'addition' gives every selected
    expert `g_i * grad_y dot (h_i - y)`, the derivative of softly including it in the weighter
    mixture, and every extra expert `q_j / (Z + q_j) / m * grad_y dot (h_j - y)`, the change when
    it is added at full weight (q are the weighter weights, Z their total over the selected
    experts). This is the rect STE signal on a fixed set of extra experts, with a unit slope in
    place of 1/width."""

    moe_learnable_bias_sqrtsoftplus: bool = False
    """Apply sqrtsoftplus activation to learnable MoE routing bias outputs."""

    moe_router_dtype: Optional[Literal['fp32', 'fp64']] = None
    """Data type for routing and expert output weighted averaging. Using fp32 or fp64 can
    improve stability especially when the number of experts is large (e.g. finegrained-moe).
    None means no changes for dtype."""

    init_moe_router_zero: bool = False
    """Initialize MoE router weights to zero instead of using init_method."""

    moe_router_enable_expert_bias: bool = False
    """TopK routing with dynamic per-expert bias in the aux-loss-free load balancing strategy.
    The routing decision is based on the sum of the routing scores and the expert bias.
    See https://arxiv.org/abs/2408.15664 for details."""

    moe_router_bias_update_rate: float = 1e-3
    """The expert bias is updated based on the number of assigned tokens to each expert
    in a global batch, where the bias is increased for the experts with less assigned tokens
    and decreased for the experts with more assigned tokens.
    The default value 1e-3 is same as that used in DeepSeekV3."""

    moe_router_bias_update_type: Literal['sign', 'id', 'proportional', 'zaya1'] = 'sign'
    """Expert-bias update rule used with `moe_router_enable_expert_bias`, once per global batch.
    "sign" is DeepSeek's b += rate * sign(e). "proportional" is the b += rate * e variant of
    Loss-Free Balancing (https://arxiv.org/abs/2408.15664, Sec. 4.3 and App. C), with e =
    mean_load - load in assigned-token counts of the global batch, as in their Algorithm 1.
    It is also LongCat-Flash's rule (https://arxiv.org/abs/2509.01322, Eq. 2, without
    zero-computation experts), whose mu = rate * topk * tokens in the global batch.
    "id" is ID Balancing (https://arxiv.org/abs/2609.39137):
    b += rate * e + derivative_rate * g * (e - e_prev),
    then b -= mean(b), where e = (mean_load - load) / mean_load is the normalized load error and
    g = 1[e_prev * (e - e_prev) > 0] opens only while the imbalance is growing.
    "zaya1" is ZAYA1-8B's rule (https://arxiv.org/abs/2605.05365, Eq. 5): an AdamW step on b
    with the gradient load_share - 1/num_experts, where load_share is each expert's share of the
    global batch's assigned tokens. Its learning rate is `moe_router_bias_update_rate` (constant),
    its other settings are `moe_router_bias_adam_*`, and its state is kept per router. The model's
    optimizer is not involved."""

    moe_router_bias_derivative_rate: float = 0.0
    """Derivative gain K_d of ID Balancing (`moe_router_bias_update_type` "id"). The integral gain
    K_i is `moe_router_bias_update_rate`. The paper uses K_i = K_d = 6e-3 with sigmoid scores."""

    moe_router_bias_adam_beta1: float = 0.9
    """beta1 of the bias AdamW of `moe_router_bias_update_type` "zaya1"."""

    moe_router_bias_adam_beta2: float = 0.95
    """beta2 of the bias AdamW of `moe_router_bias_update_type` "zaya1"."""

    moe_router_bias_adam_eps: float = 1e-8
    """epsilon of the bias AdamW of `moe_router_bias_update_type` "zaya1"."""

    moe_router_bias_adam_weight_decay: float = 0.0
    """Decoupled weight decay of the bias AdamW of `moe_router_bias_update_type` "zaya1"."""

    moe_router_expert_bias_post_softmax: bool = False
    """With the softmax score function, add the expert bias of `moe_router_enable_expert_bias` to
    the softmax probabilities over all experts before top-k, as Loss-Free Balancing does
    (https://arxiv.org/abs/2408.15664, Eq. 3 with a softmax gate), instead of to the logits.
    The bias then has probability units. Sigmoid and sqrtsoftplus always add it to the scores.
    Plain router only; the split router keeps its own selection rule."""

    moe_router_init_bias_path: Optional[str] = None
    """A .pt file with one constant selection bias b per MoE layer and expert (keys `qb_beta`,
    [layers, experts], and `qb_beta_layer_numbers`, as saved with `eval_expert_counts_dir`), e.g.
    the quantile-balancing bias fitted on a few batches at init. Each router centers its layer's b
    and picks its top-k on logits - b; b is never updated and does not enter the combine weights.
    The load balancing then works on logits - b: the expert bias of
    `moe_router_enable_expert_bias` adds to it, quantile balancing fits its bias there, quantile
    correction takes its margins and window there, and the aux loss counts the load and takes its
    probabilities there. b is in logit units: plain router with softmax, bias on the logits."""

    moe_router_quantile_balancing_ema: float = 0.0
    """EMA coefficient for the quantile-balancing per-expert bias (`qb_beta`), used only when
    `moe_router_load_balancing_type` is "quantile_balancing". At each global batch the bias is
    updated as `qb_beta = ema * qb_beta + (1 - ema) * local_quantile`. The default 0.0 means
    no memory: the bias is replaced by the latest global-batch quantile estimate each step."""

    moe_router_quantile_balancing_on_scores: bool = False
    """Quantile balancing on the activated router scores instead of the logits: top-k is taken
    on `score_function(logits) - qb_beta`, and the margins and bias are in score units. With
    sigmoid this is Kimi K3's recipe (bias added to the sigmoid scores). The combine weights stay
    the unbiased scores either way. Plain router only; the split router always uses its
    selection scores."""

    moe_router_qb_lm_ste_width: float = 0.0
    """With quantile balancing, pass the LM-loss gradient through QB's hard top-k with a one-sided
    rect STE of this width and height 1/width over the selected pairs whose margin to the token's
    (k+1)-th biased score is below it (in QB's units: probabilities with
    `moe_router_quantile_balancing_on_scores`). Each pair's routing push is c = -dL/dA, and the
    bias is differentiated as set by `moe_router_qb_lm_ste_bias_grad`, so the push trades an
    expert's slots between tokens without changing its load. The forward is unchanged; 0 turns it
    off. Plain router only."""

    moe_router_qb_lm_ste_bias_grad: Literal['window_mean', 'edge_token'] = 'window_mean'
    """How the STE of `moe_router_qb_lm_ste_width` differentiates the QB bias b_e. "window_mean"
    (implicit function theorem): grad b_e = -mean grad z over the window, so every window pair
    gets c - mean(c). "edge_token" (order statistic): grad b_e = -grad z of the expert's edge
    token, its selected pair with the smallest margin, which then takes minus the window's total
    push."""

    moe_quantile_estimator: Literal['legacy', 'histogram', 'exact'] = 'legacy'
    """How per-expert quantiles of the global batch are computed for quantile balancing
    (`qb_beta`), quantile correction (delta_b) and the fixed-number boundary radius.
    "legacy" keeps each method's previous estimate: quantile balancing averages per-rank
    quantiles; quantile correction gathers every margin or, with
    `quantile_correction_mean_local`, averages per-rank quantiles; the boundary radius gathers
    every margin. "histogram" pools per-expert histograms over the load-balancing group and
    interpolates inside the selected bin (Kimi K3, App. D; error at most one bin width).
    "exact" pools two 256-bin histograms over the bfloat16 bit pattern and returns the exact
    quantile of the bfloat16-rounded values (Exact Quantile Balancing, arXiv 2609.28053). Both
    are partition invariant and all-reduce only histogram counts."""

    moe_quantile_histogram_bins: int = 1000
    """Number of uniform bins for `moe_quantile_estimator` "histogram". Kimi K3 uses 1000. With
    sigmoid-score quantile balancing the bins span [min(qb_beta) - 1, max(qb_beta) + 1], as in
    Kimi K3; otherwise they span each expert's global min/max (one extra small all-reduce)."""

    moe_quantile_bias_iterations: int = 1
    """Number of dual steps that compute the balancing bias of a batch: quantile balancing's
    `qb_beta` update ("histogram" or "exact" `moe_quantile_estimator`) and quantile correction's
    delta_b. Step 1 is the usual one, from the batch's routing. Each further step re-routes the
    batch's tokens to their top-k under the bias found so far and takes the per-expert quantile
    of the new margins: quantile balancing sets the bias to it, quantile correction adds it to
    delta_b. The diagnostics that compare the shift to balance across methods (qb_shift) keep
    step 1. 1 keeps the single step."""

    moe_qb_layerwise_refit: bool = False
    """Quantile balancing: set the bias each step by a layer-by-layer refit instead of the update
    on the forward's scores (megatron/training/qb_refit.py). Where that update runs (after the
    backward pass, before the optimizer step: the weights the step's batch was routed with), a
    forward pass without gradients over the step's batch, plus `moe_qb_refit_extra_batches`
    extra batches, goes through the layers in order. Each QB router takes QB's update on the
    pass's scores at its layer (the `moe_quantile_bias_iterations` dual steps from its current
    bias, the EMA and the centering, quantiles pooled over the data-parallel group), sets the new
    bias and routes the pass with it, so each layer's scores come from inputs routed with the
    earlier layers' new biases, not with their old ones as in the update on the forward's
    scores. The pass replays the step's dropout masks, stops after the last QB router, and
    changes nothing else (data, RNG, logged router metrics). The new biases route the next step.
    One model chunk (no virtual pipeline), every QB router on this rank."""

    moe_qb_refit_extra_batches: int = 0
    """With `moe_qb_layerwise_refit`: global batches added to each step's refit pass after the
    step's own batch, so 1, 2, 3 refit on 2x, 3x, 4x the batch. They come from the train split
    shuffled with `qb_force_data_seed`, a stream separate from the training data, read in order
    from `qb_force_data_offset` (at step s from offset + (s - 1) * extra * global batch size, so a
    resumed run reads the same batches) by `qb_force_num_workers` workers."""

    moe_qb_stored_inputs: int = 0
    """Quantile balancing: each QB router keeps its inputs from the last N training micro-batches
    (N steps with one micro-batch per step), this step's included, and each step's bias update
    (QB's `moe_quantile_bias_iterations` dual steps, EMA and centering) runs on all of them
    pooled, scored with the current router weights, instead of on the step's own scores. Only the
    router is recomputed: the kept inputs are what the earlier layers produced at their step. The
    inputs take N * tokens * hidden_size bf16 per router; they are not checkpointed, so after a
    resume the window fills again. 0 turns it off."""

    moe_qb_projection_temperature: float = 1.0
    """Temperature used only by the QB projection distillation probability transform."""

    moe_qb_projection_score_function: Literal['softmax', 'sigmoid', 'sqrtsoftplus'] = "softmax"
    """Probability transform used only by QB projection distillation. Positive sigmoid and
    sqrtsoftplus scores are normalized across experts before the distillation loss."""

    moe_router_force_load_balancing: bool = False
    """[Experimental] Force load balancing with random logits for MoE router, supports naive topk 
    and group-limited topk. This is an experimental feature and only for benchmark."""

    moe_router_force_biased: Optional[float] = None
    """Apply random expert bias in normal distribution with specified std
    to router logits. Shared seed across all ranks ensures identical bias.
    If positive, generates new random bias each forward pass.
    If negative, generates bias once per layer and reuses it (abs value is std).
    This is an experimental feature for benchmarking purposes."""

    moe_grouped_gemm: bool = False
    """When there are multiple experts per rank, compress multiple local (potentially small) gemms
    in a single kernel launch to improve the utilization and performance by leveraging the Grouped
    GEMM feature introduced since CUTLASS 2.8 (https://github.com/fanshiqing/grouped_gemm).
    """

    moe_stacked_experts: bool = False
    """With `moe_grouped_gemm`: hold each expert linear's local expert weights as one stacked
    [local experts, out, in] tensor and run all local experts with one `torch._grouped_mm`, instead
    of TE's GroupedLinear (one weight tensor and one GEMM per expert). Same model: expert i's slice
    has TE's `weight{i}` orientation, initialization and checkpoint key/global shape (checkpoints
    load either way), and Muon orthogonalizes each expert matrix as before. The cost per local
    expert (GEMM launches, per-tensor optimizer and gradient bookkeeping) becomes a cost per layer.
    Numerics differ slightly: other matmul kernels, and the weight gradient is rounded to bf16
    before it is added to the fp32 main_grad (TE accumulates it in fp32). Only for what our runs
    use: bf16, no bias, no FP8/FP4, expert tensor parallel size 1. Off by default: TE's path,
    bit-identical to before (2026-12-06)."""

    moe_aux_loss_coeff: Union[float, List[float]] = 0.0
    """Scaling coefficient for the aux loss. A starting value of 1e-2 is recommended.
    If a list of load balancing types is provided for `moe_router_load_balancing_type`,
    a corresponding list of coefficients should be provided here."""

    moe_additional_aux_loss_coeff: float = 0.0
    """Coefficient of an aux loss (the "aux_loss" type, with the global counts of
    `moe_use_global_lb`) added on top of `moe_router_load_balancing_type`, for combinations
    such as quantile balancing + aux. Its counts come from the router's own top-k, before any
    routing bias, as for the aux loss alone. Ignored when "aux_loss" is already one of the
    load-balancing types. 0 (default) turns it off."""

    moe_load_balance_bias_counting: Literal["default", "pre_bias", "post_bias"] = "default"
    """Which top-k the load-balancing losses count while a selection bias routes the tokens
    (DeepSeek's expert bias, `moe_router_enable_expert_bias`, or quantile balancing's bias).
    "pre_bias": the router's own top-k before the bias, and QC takes its margins on the router's
    own scores. "post_bias": the actual, biased selection. "default" keeps each loss's own rule:
    the aux losses (aux, sequence-wise, global) count pre-bias, as Megatron and the DeepSeek-V3
    report (Eq. 18) do, and QC counts post-bias. So "pre_bias" changes only QC, and "post_bias"
    only the aux losses, whose probability term stays the router's own scores. Plain router only.
    With QC + QB routing (`quantile_correction_qb_routing`), "default" and "pre_bias" have QC
    count the router's own top-k, and "post_bias" the actual, biased selection: QC then takes its
    margins on the scores the batch was routed with, the margin scores plus the routing bias. The
    routing bias itself is updated the same way in both cases."""

    moe_load_balance_ste_width: float = field(
        default=0.0,
        metadata={
            "argparse_meta": {
                "arg_names": ["--moe-load-balance-ste-width", "--load-balance-ste-width"]
            }
        },
    )
    """Constant width of finite-window STEs used by direct routed-load balancing losses.
    This is not used by the `full` STE, `quantile_correction_ste`, or
    `fixed_number_boundary_ste`."""

    moe_load_balance_ste_boundary_fraction: float = field(
        default=0.0,
        metadata={
            "argparse_meta": {
                "arg_names": [
                    "--moe-load-balance-ste-boundary-fraction",
                    "--load-balance-ste-boundary-fraction",
                ]
            }
        },
    )
    """Fraction of tokens closest to each expert boundary used by
    `fixed_number_boundary_ste`. The resulting M is `ceil(fraction * valid_tokens)`."""

    moe_load_balance_ste_detach_threshold: bool = field(
        default=False,
        metadata={
            "argparse_meta": {
                "arg_names": [
                    "--moe-load-balance-ste-detach-threshold",
                    "--load-balance-ste-detach-threshold",
                ]
            }
        },
    )
    """Stop gradients through the token-dependent Top-K threshold used to construct
    margin-based load-balancing STEs. Forward margins and routing are unchanged."""

    moe_load_balance_detach_router_input: bool = False
    """Keep the load-balancing gradient out of the network below the router. The load-balancing
    losses still train the router weights (and bias), but their gradient stops at the router
    input, so everything below the router gets only the LM gradient through it. The router gate
    returns its logits twice: the copy used for routing and the combine weights passes its gradient
    to the input and the weights, the copy used by the load-balancing losses only to the weights.
    Forward values are unchanged, and there is no extra matmul. Plain router only (not the split
    router, learnable biases or the bias adder)."""

    quantile_correction_mean_local: bool = False
    """Compute each rank's quantile-correction bias locally and average the resulting
    per-expert biases over the load-balancing group instead of gathering all margins."""

    quantile_correction_unnormalized: bool = False
    """Give the quantile-correction STE derivative height 1 inside each expert's window instead
    of 1/|delta_b_e|, so the window width (the per-expert QB shift) does not change the scale."""

    quantile_correction_extended_window: bool = False
    """Extend each expert's quantile-correction STE window from the tokens whose assignment the QB
    shift flips to every token on the far side of the QB-corrected boundary: all tokens selected
    after the correction for underloaded experts, all tokens unselected after it for overloaded
    experts. Independent of quantile_correction_unnormalized: the normalized height is
    1/width, where the width spans from the corrected boundary to the farthest token in the
    window over the load-balancing batch."""

    quantile_correction_symmetric_window: bool = False
    """Center each expert's quantile-correction STE window on the current boundary: besides the
    tokens the QB shift flips (margins between 0 and -delta_b_e), it takes their mirror image, the
    tokens within |delta_b_e| on the other side of the boundary, whose assignment already agrees
    with the correction. The window is then the rect |margin| <= |delta_b_e|, and the gradient
    options apply as for the flip window (margins, post-activation, detached threshold). The
    heights follow the wider window: 1/width uses the width 2|delta_b_e|, and mass and count
    normalization divide by the tokens in both halves. No effect with
    quantile_correction_extended_window."""

    quantile_correction_count_normalized: bool = False
    """Scale each expert's quantile-correction STE height by q / (tokens in its window), with q
    its fair share of the load-balancing batch, so every expert's window carries a total weight
    of q. Combines with quantile_correction_unnormalized and quantile_correction_extended_window."""

    moe_router_shared_lb_topk: bool = False
    """Let the plain router's dispatch top-k and score-function pass also serve the
    load-balancing loss and the router metrics, which otherwise take their own pass and their own
    top-k of the normalized scores; quantile correction then also reads its delta_b margins at the
    top-k indices and reuses them in the loss. Off by default: results are then bit-identical to
    runs from before 2026-11-19. On, the two paths differ only on exact score ties and in the
    rounding of the router gradient, which is enough for a run to drift from its off twin.
    Measured gain: none at E=768 and about 1% at E=2048 on 16 GPUs. Ignored (off) with a selection
    bias, split weighter, router replay, groups, a padding mask or token dropping."""

    quantile_correction_exact_margin: bool = False
    """Measure quantile-correction margins against the expert each pair would swap with: the
    runner-up for selected pairs and the token's weakest selected expert for unselected pairs
    (the `exact_margin` position), instead of against the runner-up for every pair. Then each
    expert's window holds exactly the |n_e - q| tokens that a bias on that expert alone would
    flip. Against the runner-up, every token's runner-up sits at margin exactly 0, and an
    underloaded expert short by fewer tokens than it is runner-up for gets delta_b = 0 and no
    window."""

    quantile_correction_microbatch_pool: bool = False
    """With several micro-batches per step (gradient accumulation), give quantile correction a
    running pool over the step's micro-batches, as `global_aux_loss` does for the aux loss.
    Micro-batch i takes delta_b (the exact quantile) and the expert loads from micro-batches 1 to i
    of the step, over the load-balancing group, and the pool is emptied after every step. So the
    last micro-batch gets the delta_b and the loads of the whole global batch. The windows, their
    mass normalization and the gradient stay on the current micro-batch. Earlier micro-batches
    are kept as each expert's top margins on each rank, which is enough for the exact quantile of
    the whole step. Only with `moe_quantile_estimator` "exact", `moe_quantile_bias_iterations` 1
    and without `quantile_correction_mean_local`; otherwise quantile correction stays per
    micro-batch. With one micro-batch per step it changes nothing."""

    quantile_correction_post_margin: bool = False
    """Run quantile correction fully post: take its margins, the shift delta_b and the windows on
    the normalized scores that `moe_load_balance_ste_post_activation` sends the gradient into
    (softmax probabilities), instead of on the logits. delta_b is then a shift of the
    probabilities, so the 1/|delta_b| height is in probability units; mass normalization does not
    depend on units. Needs `moe_load_balance_ste_post_activation`."""

    quantile_correction_coordinate_coefficient: bool = False
    """Weight each pair (t, e) in a quantile-correction window by the coordinate estimator's
    coefficient n_e^{-t} - n_m^{-t} instead of n_e - 1/a: the loads without token t of expert e and
    of the expert m it would swap with (its threshold expert at the exact margin). The windows,
    heights and entry point are unchanged, and the scale matches the default coefficient's. Needs
    `quantile_correction_exact_margin`, which defines the threshold expert."""

    quantile_correction_midpoint_coefficient: bool = False
    """Add 1/2 - A_e^t (A_e^t = 1 if token t selects expert e) to the coefficient n_e - 1/a of each
    pair (t, e) in a quantile-correction window, making it n_e^{-t} + 1/2 - 1/a: the jump of the
    squared load when token t flips (its slope midway through the flip) instead of the slope at
    the current load. In the one-sided flip window A_e^t is the same for all of expert e's tokens,
    so this shrinks |n_e - 1/a| by half a token. Windows, heights and entry point are unchanged.
    No effect with `quantile_correction_coordinate_coefficient`, whose coefficient has no
    self-term."""

    quantile_correction_squared_loss: bool = False
    """Give every quantile-correction window the fixed height T / q (T tokens in the load-balancing
    batch, q = T*K/E an expert's fair share, so T / q = E/K). Each window pair's push is then
    proportional to its expert's load error n_e - q: the selected STE of the squared load error.
    Mass normalization (height T / |W_e|, with |W_e| = |n_e - q| at the exact margin and quantile)
    gives every window pair the same push instead: the selected STE of the L1 error. The two
    heights agree at |n_e - q| = q. Replaces the other height options, mass normalization
    included. No effect with `quantile_correction_coordinate_coefficient` or
    `quantile_correction_logistic_tau`."""

    quantile_correction_window_scale: float = 1.0
    """Footprint dial of `quantile_correction_ste` (single-batch experiments, with
    `moe_load_balance_ste_mass_normalized`). Every expert's window becomes the
    round(scale * |W_e|) (token, expert) pairs whose margin is nearest the middle of its flip band,
    -delta_b / 2 (|W_e| = its usual window, the pairs the QB correction flips), counted over the
    load-balancing batch. Below 1 it keeps the middle of the usual window, above 1 it widens it to
    both sides until it holds every token, the identity kernel's support. Mass normalization keeps
    each window's total push at T. 1 keeps the usual window and code path."""

    quantile_correction_window_all_biases: bool = False
    """Window with all biases, for `quantile_correction_ste`: each expert's window becomes the
    tokens whose assignment to it differs between the router's top-k and the top-k of the margin
    scores + delta_b (the logits, or the normalized scores with `quantile_correction_post_margin`),
    with every expert's shift applied at once. QC's usual window applies each expert's shift alone,
    with no shift on the other experts. delta_b is QC's shift (after `moe_quantile_bias_iterations`
    steps). Every pair in an expert's window gets the same push, as before: heights, mass
    normalization and the entry point (detached or attached threshold) are unchanged. Replaces the
    extended, symmetric and window-scale windows. No effect with
    `quantile_correction_diff_from_biased`."""

    quantile_correction_diff_from_biased: bool = False
    """Diff from biased, for `quantile_correction_ste`: the gradient is A - B instead of QC's window
    push. A is the router's top-k and B the top-k of the margin scores + delta_b (the logits, or the
    normalized scores with `quantile_correction_post_margin`), with every expert's shift applied at
    once (delta_b after `moe_quantile_bias_iterations` steps). Each pair that B removes from an
    expert is pushed down and each pair that B adds is pushed up, with the push of a
    mass-normalized QC window pair (2E*T/denom^2 per pair), so lambda keeps its scale. An expert's
    total push is n_e minus its load under B. A - B is the gradient of Phi(0) - Phi(delta_b), with
    Phi(b) = sum_t topK-sum(scores_t + b) - q sum_e b_e (Kimi K3's dual with the token variables
    solved out): a lower bound on the joint price of balance that is exact when B is balanced. The
    gradient enters at the normalized scores with `moe_load_balance_ste_post_activation`, else at
    the logits. The threshold (attached or detached) and the window, height, coordinate, midpoint,
    logistic and deadband options have no effect. The loss value is QC's."""

    quantile_correction_qb_routing: bool = False
    """QC + QB: `quantile_correction_ste` that routes with a quantile-balancing bias b, updated the
    way quantile balancing updates its bias. Each token goes to its top-k of (margin scores + b),
    where the margin scores are what QC takes its margins on: the logits, or the normalized scores
    with `quantile_correction_post_margin`. The combine weights stay unbiased. At finalize
    b <- b + delta_b, then b is centered (mean 0 over experts, as QB does). delta_b is QC's shift
    measured on the scores the batch was routed with (margin scores + b) and its actual, biased
    top-k, taken like EQB over the whole global batch (the step's microbatches pooled). That is
    QB's dual step: each expert's new bias gives it its share with every other expert at its
    current bias. A batch is never routed with its own quantile. Eval routes with the last
    training step's bias. What QC's own loss counts is set by `moe_load_balance_bias_counting`.
    Plain router only (not the split router).

    BUG, fixed 2026-12-09: before that date the bias was set to the step's delta_b of the router's
    own, unbiased scores and top-k. That finds and scores each token's competitor without its bias,
    as if every other expert had no bias, so it is not QB's update. Every run with this flag that
    started before 2026-12-09 used the buggy bias: do not use their results, and do not bring the
    old update back as an option."""

    moe_lb_deadband_vio: float = 0.0
    """Fixed per-expert deadband on the load-balancing signal: an expert whose load error in the
    load-balancing batch, |Vio_e| = |n_e - q| / q (q = T*K/E, the mean load), is below this value
    gets no load-balancing push of its own. One sampling-noise standard deviation of Vio_e is
    1/sqrt(q) (0.044 at q = 512). In `aux_loss` the expert's load is replaced by q; in the direct
    losses built on the per-expert load (quantile correction, the `centered_fsq` family,
    `fixed_number_boundary_ste`) its load carries no gradient. Through a softmax it still moves
    with the other experts' pushes. Not applied to the coordinate, midpoint or logistic
    quantile-correction terms. 0 turns it off; it is used instead of `moe_lb_deadband_noise_z` when
    both are set."""

    moe_lb_deadband_noise_z: float = 0.0
    """Per-expert noise deadband on the load-balancing signal: no load-balancing push of its own for
    an expert while |n_e - q| < z * sigma_e. sigma_e^2 is an exponential moving average of the
    variance of the expert's load n_e around its own moving-average load (decay
    `moe_lb_deadband_noise_ema_decay`, one update per training forward, after the expert's
    deadband test). Both averages start from a balanced expert with sampling noise only: mean q,
    variance q. The push is removed as with `moe_lb_deadband_vio`. 0 turns it off."""

    moe_lb_deadband_noise_ema_decay: float = 0.99
    """Decay of the moving averages behind `moe_lb_deadband_noise_z` (0.99: about 100 steps)."""

    moe_lb_deadband_rescale: bool = False
    """With a load-balancing deadband, multiply the push of every expert outside it by
    sum_e |n_e - q| / sum_{e outside} |n_e - q|, so the total push (each expert's push grows with
    its load error) is the one without the deadband: the silenced experts' push moves to the rest
    instead of disappearing. In `aux_loss` this scales the expert's load deviation n_e - q."""

    quantile_correction_logistic_tau: float = 0.0
    """If > 0, replace quantile correction's window push by a logistic margin loss around each
    expert's QB-corrected boundary z = -delta_b_e: every pair (t, e) is pushed up if
    z_e^t + delta_b_e > 0 (the N*K/E tokens QB would give expert e) and down otherwise, with weight
    2 * sigmoid(-|z_e^t + delta_b_e| / tau), the push of 2 * tau * log(1 + exp(-|z + delta_b| / tau)).
    tau is in margin units: logits, or probabilities with `quantile_correction_post_margin`. A pair
    at the boundary gets the push of a mass-normalized quantile-correction window pair at the same
    lambda. Window, height, coordinate and midpoint options have no effect. 0 turns it off."""

    moe_load_balance_ste_post_activation: bool = False
    """Send the STE load-balancing gradient into the normalized router scores (the aux-loss
    scores: softmax probabilities, or sigmoid/sqrtsoftplus scores divided by their sum over
    experts) instead of the logits. Which tokens get gradient, and how much, still comes from the
    logit-space margins; with a margin kernel the gradient goes to the score margin against the
    same threshold expert (detached with `moe_load_balance_ste_detach_threshold`). With the full
    STE and `centered_fsq` this is exactly the aux loss (at top-k 2; 2/k times it otherwise).
    Applies to `centered_fsq` (rect, triangle, tanh, higher_order_rect, full),
    `quantile_correction_ste` and `fixed_number_boundary_ste`. With a selection bias (DeepSeek or
    a selection-only learnable bias) added to the logits under softmax selection, the gradient
    enters at the softmax of the biased logits instead, so it also reaches the bias. With a bias
    added to scores (sigmoid, sqrtsoftplus, post-softmax expert bias) the flag has no effect."""

    moe_load_balance_ste_full_attach_threshold: bool = False
    """Make the full STE differentiate the margin u_e - m(u_{-e}) instead of u_e alone, with the
    gradient through the threshold m(u_{-e}), the K-th largest of the token's other scores: its
    runner-up for a selected expert, its K-th expert for an unselected one (the `exact_margin`
    position). u is the normalized scores with `moe_load_balance_ste_post_activation`, otherwise
    the logits. The kernel stays 1 on every token. Off, the full STE drops m(u_{-e}), as the aux
    loss does. Applies to the direct losses (`centered_fsq`); with the centered load error the
    threshold term adds no push that is independent of the balance. Not used by
    `moe_aux_loss_load_ste`."""

    moe_load_balance_ste_mass_normalized: bool = False
    """Scale each expert's STE kernel to a total mass of T, the number of tokens in the
    load-balancing batch (the mass of the full STE). Every kernel then gives each expert the same
    total push for the same load error, and the kernel only decides how it is spread over tokens.
    For windowed kernels the height becomes T / (tokens in the window). Applies to the same
    load-balancing types as `moe_load_balance_ste_post_activation`. For quantile correction it
    replaces the height options (unnormalized, count-normalized, 1/|delta_b|)."""

    moe_aux_loss_load_ste: bool = False
    """Differentiate the `aux_loss` E * sum_i f_i * P_i through the load f_i as well, instead of
    treating f_i as a constant: f_i gets the routed-load STE of the direct load-balancing losses
    (`moe_load_balance_ste_type`, `moe_load_balance_ste_width`, `moe_ste_rect_poistion`,
    `moe_load_balance_ste_detach_threshold`, `moe_load_balance_ste_post_activation`,
    `moe_load_balance_ste_mass_normalized`). The loss value is unchanged; the extra gradient is
    E * sum_i P_i * df_i, with P_i over the load-balancing group."""

    metagrad_params: str = "none"
    """Meta-gradient-controlled load-balance parameters: none, width, coeff, or width_and_coeff."""

    metagrad_lr: float = 0.0
    """Adam learning rate for scalar meta-gradient load-balance parameters."""

    moe_z_loss_coeff: Optional[float] = None  # 1e-3 would be a good start value for z-loss
    """Scaling coefficient for the z-loss. A starting value of 1e-3 is recommended."""

    moe_input_jitter_eps: Optional[float] = None
    """Add noise to the input tensor by applying jitter with a specified epsilon value."""

    moe_token_dropping: bool = False
    """This feature involves selectively dropping and padding tokens for each expert to achieve a
    specified capacity, similar to GShard, Switch-Transformer, and DeepSpeed-MoE. Note that this is
    currently unsupported so should remain False."""

    moe_token_dispatcher_type: Literal['allgather', 'alltoall', 'flex'] = "allgather"
    """The type of token dispatcher to use. The default is 'allgather'.
    Options are 'allgather','alltoall' and 'flex'."""

    moe_enable_deepep: bool = False
    """[Experimental] Enable DeepEP for efficient token dispatching and combine in MoE models."""

    moe_flex_dispatcher_backend: Literal['deepep', 'hybridep'] = "deepep"
    """[Experimental] The backend to use for flex token dispatcher. The default is "deepep".
    Options are "deepep" and "hybridep". Currently only "hybridep" backend supports 
    the MNNVL case."""

    moe_permute_fusion_into_hybridep: bool = False
    """Fuse token rearrangement ops during token dispatching for HybridEP."""

    moe_per_layer_logging: bool = False
    """Enable per-layer logging for MoE, currently supports auxiliary loss and z loss."""

    moe_expert_capacity_factor: Optional[float] = None
    """moe_expert_capacity_factor (float): The capacity factor for each expert, None means no token
    will be dropped. The default is None."""

    moe_pad_expert_input_to_capacity: bool = False
    """moe_pad_expert_input_to_capacity (bool): If True, pads the input for each expert to match
    the expert capacity length, effective only after the moe_expert_capacity_factor is set. The
    default setting is False."""

    moe_pad_experts_for_cuda_graph_inference: bool = False
    """moe_pad_experts_for_cuda_graph_inference (bool): If True, the router will switch to dropping
    and padding during decode time which does not have a D2H sync. The capacity factor is set to the
    max that an expert could see during inference so no tokens are actually dropped. The default
    setting is False."""

    moe_token_drop_policy: Literal['probs', 'position'] = "probs"
    """The policy to drop tokens. Can be either "probs" or "position". If "probs", the tokens with
    the lowest probabilities will be dropped. If "position", tokens at the end of each batch will
    be dropped.
    """

    moe_layer_recompute: bool = False
    """Memory optimization: checkpointing moe_layer to save actiavtion memory."""

    moe_fused_sort_chunks: bool = False
    """With the alltoall dispatcher: sort the received tokens by local expert after the all-to-all
    (and back before the combine) with TE's fused kernel, while the permutation before the
    all-to-all stays as `moe_permute_fusion` says. `moe_permute_fusion` turns on both, and at
    E=2048 its fused permutation builds a [tokens, experts] map that costs more GPU time than the
    fused sort saves; the unfused sort splits into ep_size * num_local_experts chunks in Python,
    which leaves the GPU idle. Same permutation either way, so same results. Off by default
    (2026-12-07)."""

    moe_permute_fusion: bool = False
    """Fuse token rearrangement ops during token dispatching."""

    moe_router_fusion: bool = False
    """Enable fusion for MoE TopK routing and aux-loss computation. This is only
    supported in TransformerEngine 2.7.0 and above.
    """

    moe_apply_probs_on_input: bool = False
    """Apply probs on input of experts instead of applying after activation and glu."""

    moe_latent_size: Optional[int] = None
    """Latent projection dimension for MoE. If None, MoE latent projections are not used."""

    moe_deepep_num_sms: int = 20
    """Number of SMs to use for DeepEP."""

    moe_hybridep_num_sms: Optional[int] = None
    """Number of SMs to use for HybridEP. None uses the default from DeepEP.
    In pure NVL scenarios, 16 SMs can generally achieve good bandwidth."""

    moe_hybridep_num_blocks_permute: Optional[int] = None
    """Number of CUDA thread blocks for the permute part in HybridEP.
    When permute_fusion_into_hybridep is True, this sets the number
    of SMs for the permute part (only 1 block per SM)."""

    moe_hybridep_num_blocks_unpermute: Optional[int] = None
    """Number of CUDA thread blocks for the unpermute part in HybridEP.
    When permute_fusion_into_hybridep is True, this sets the number
    of SMs for the unpermute part (only 1 block per SM)."""

    ##################
    # Context Parallel
    ##################
    cp_comm_type: Optional[Union[str, List[str]]] = None
    """Inter-gpu communication type for context parallelism.
    str: all layers share same communication type.
    List[str]: each layer has its separate communication type.
    cp_comm_type of each layer can be "p2p" or "all_gather" or "a2a" or "a2a+p2p".
    "p2p": Exchange KV chunks with P2P communications in ring topology. P2P is async and can be
    overlapped with attention compute.
    "all_gather": All-gather to get full sequence of KV before attention. The all-gather is not
    async, and cannot be overlapped.
    "a2a": Like DeepSpeed Ulysses, scatter attention heads across the CP group, and gather to get
    full sequence of QKV.
    "a2a+p2p": A hierarchical implementation of context parallelism to attention.
    It uses A2A communications in low-level CP groups (e.g., via NVLink),
    and P2P communications in high-level CP groups (e.g., via IBLink).
    """

    ##################
    # Cuda Graphs
    ##################
    enable_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, either partial CUDA graph (1/many CUDA graph per layer) or full iteration
    CUDA graph (1 CUDA graph for whole iteration excluding optimizer) is enabled. --cuda-graph-scope
    determines the scope of graph capture."""

    cuda_graph_use_single_mempool: bool = False
    """[For `local` implementation only] When set to true, cudagraphs will be captured inside a
    single mempool, in which all cudagraphs may only be used once per step. If false, cudagraphs may
    be reused across microbatches. Enabling may reduce cudagraph memory overheads due to memory
    fragmentation, however may greatly increase the number of cudagraphs created when the number of
    microbatches is high."""

    cuda_graph_retain_backward_graph: bool = False
    """When set to true, cudagraph backward passes will be graph captured with 'retain_grad=True'
    This may enable cudagraphs for certain modules that are not completely cudagraph safe. For
    more details, see: https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html."""

    cuda_graph_warmup_steps: int = 3
    """Number of warmup steps for CUDA graphs"""

    external_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, TransformerLayer layers are swapped with user provided CUDA graphs."""

    cuda_graph_impl: Literal['none', 'local', 'transformer_engine'] = "none"
    """Determines the CUDA graph capture implementation.
    "none": no CUDA graph.
    "local": capture the CUDA graph using MCore local implementation. Either partial CUDA graph
    (1/many CUDA graph per layer) or full iteration CUDA graph (1 CUDA graph for whole iteration
    excluding optimizer) is enabled.
    "transformer_engine": capture the CUDA graph using TE make_graphed_callables()."""

    cuda_graph_scope: Union[str, CudaGraphScope, List[str], List[CudaGraphScope]] = "full"
    """Determines the CUDA graphs capturing scope.
    When cuda_graph_impl is set to "transformer_engine", valid values are "attn", "mlp", "moe",
    "moe_router", "moe_preprocess", "mamba". "full" or an empty list means the full layer. "full"
    is actually deprecated, but for backward compatibility, we still use "full" as the default
    value. It will be transformed to an empty list in __post_init__.
    When cuda_graph_impl is set to "local", "full_iteration" can be specified as cuda_graph_scope
    to enable whole iteration CUDA graph. All other values enable layerwise CUDA graph."""

    ####################
    # miscellaneous
    ####################
    clone_scatter_output_in_embedding: bool = True
    """When set to True, clone the output of scatter_to_sequence_parallel_region in embedding layer
    to facilitate garbage collection of input."""

    disable_parameter_transpose_cache: bool = False
    """When set to true, the parameter transposes are not cached for subsequent iterations."""

    config_logger_dir: str = ""
    """When non-empty, dumps entry-point configs to config_logger_dir"""

    flash_decode: bool = False
    """ Use the optimized flash decoding kernel during inference. """

    batch_invariant_mode: bool = False
    """If true, uses batch-invariant kernels that provide deterministic forward execution regardless
       of batch size. This ensures bitwise identical results when the same inputs are processed
       in different batch configurations. This will significantly affect speed of 
       training and inference as the kernels are not full optimized.
       Defaults to False."""

    use_te_activation_func: bool = False
    """Whether to use ffn activation functions implemented by TransformerEngine"""

    use_te_rng_tracker: bool = False
    """ Whether to use the TE or MCore version of the RNG tracker. """

    inference_rng_tracker: bool = False
    """ Whether we should instantiate a separate RNG tracker for inference. """

    inference_sampling_seed: int = 42
    """ Random seed to use for sampling during inference. """

    symmetric_ar_type: Optional[Literal['two_shot', "one_shot", "multimem_all_reduce"]] = None
    """What type of symmetric all reduce to use. The default is None
    which is no use of symmetric memory.
    """

    nccl_all_reduce_for_prefill: bool = False
    """If True, use NCCL all-reduce kernels when symmetric all-reduce is enabled."""

    use_inference_optimized_layers: bool = False
    """If True, use inference optimized transformer layers during inference."""

    inference_fuse_tp_communication: bool = False
    """ If true, uses a fused reduce-scatter-residual-norm-allgather kernel during inference. """

    inference_disable_triton_nvls_kernels: bool = False
    """ If true, disables the use of Triton NVLS kernels during inference. """

    inference_grouped_gemm_backend: Literal['flashinfer', 'torch', 'vllm'] = "vllm"
    """Specifies the backend to use for grouped GEMM operations during inference.
    Options:
    - 'flashinfer': Uses FlashInfer cutlass_fused_moe. Not compatible with MXFP8.
    - 'torch': Uses torch.nn.functional.grouped_mm (mcore_fused_moe with Triton kernels).
      Supports both BF16 and MXFP8.
    - 'vllm': Uses vLLM's Triton fused MoE kernel (BF16). Avoids physical token
      permutation via indirect addressing.
    """

    inference_moe_disable_fused_quant_kernels: bool = False
    """When False (default), use fused kernels that combine permute/activation with
    MXFP8 quantization + swizzle into a single kernel launch. Only applies when
    fp8_recipe='mxfp8'. Set to True to disable fusion and use separate kernel
    launches (useful for debugging)."""

    inference_moe_token_dispatcher_type: Literal['nccl', 'nvls'] = 'nvls'
    """Token dispatcher to use for MoE expert parallelism during inference.
    - 'nccl': AllGather/ReduceScatter via NCCL. Fixed token counts per rank; requires
      decode-only CUDA graphs (forced automatically).
    - 'nvls': Variable-count AllGather-V/ReduceScatter-V via NVLS multimem kernels.
      Requires Hopper+ GPUs with NVLink and symmetric memory. Default.
    Only applies when transformer_impl='inference_optimized' and EP > 1."""

    mrope_section: Optional[List[int]] = None
    """ Multimodal rope section is for channel dimension of temporal, height and width
    in rope calculation. """

    is_hybrid_model: bool = False
    """ Indicates whether this is a hybrid model. """

    mamba_state_dim: int = 128
    """The dimensionality of the state representation in Mamba layers."""

    mamba_head_dim: int = 64
    """The dimensionality of the heads in the Mamba layers."""

    mamba_num_groups: int = 8
    """The number of groups used in Mamba layers."""

    mamba_num_heads: Optional[int] = None
    """The number of heads used in Mamba layers.
    If None, the number of heads will be hidden_size * expand // mamba_head_dim."""

    use_mamba_mem_eff_path: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-mamba-mem-eff-path"]}}
    )
    """Controls usage of the memory efficient path for Mamba layers."""

    mlp_chunks_for_prefill: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during prefill."""
    mlp_chunks_for_training: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during training."""

    heterogeneous_block_specs: bool = False
    """Whether to use heterogeneous block specs (nemotron-nas architecture)."""

    hetereogenous_dist_checkpoint: bool = False
    """Whether to use heterogenous layers in distributed checkpoint."""

    ####################
    # Quantization
    ####################
    quant_recipe: Optional[RecipeConfig] = None
    """Configuration of any per-module quantization settings to be applied to the model"""

    transformer_impl: Literal['local', 'transformer_engine', 'inference_optimized'] = (
        "transformer_engine"
    )
    """Transformer implementation to use.
    Options are 'transformer_engine' for Transformer Engine and 'local' for MCore."""

    #####################################
    # Fine-grained Activation Offloading
    #####################################
    fine_grained_activation_offloading: bool = False
    """If True, offload the input of the specified modules to the CPU.
    Fine-grained activation offloading is a module-level offloading method
    instead of a layer-level offloading method like cpu_offloading."""

    offload_modules: Optional[list[str]] = field(default_factory=list)
    """The submodules to offload its input.
    choices: "attn_norm", "qkv_linear", "core_attn", "attn_proj",
             "mlp_norm", "expert_fc1", "moe_act".
    "attn_norm": offload the input of the normalization in the attention part.
    "qkv_linear": offload the input of the qkv linear part.
    "core_attn": offload the input of the core attention part.
    "attn_proj": offload the input of the attn linear projection part.
    "mlp_norm": offload the input of the normalization in the mlp part.
    "expert_fc1": offload the input of the expert fc1 part.
    "moe_act": offload the input of the moe act part.
    """
    min_offloaded_tensor_size: int = 1024 * 1024
    """The minimum size of the tensor to be offloaded."""

    def __post_init__(self):
        """Python dataclass method that is used to modify attributes after initialization.
        See https://docs.python.org/3/library/dataclasses.html#post-init-processing for more
        details.
        """
        super().__post_init__()

        # When fp32 residual connections are enabled, pipeline parallel communication must
        # use fp32 to match the dtype of the residual stream between pipeline stages.
        if self.fp32_residual_connection and self.pipeline_dtype is not None:
            if self.pipeline_dtype != torch.float:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"fp32_residual_connection is enabled, overriding pipeline_dtype "
                    f"from {self.pipeline_dtype} to torch.float to match the "
                    f"residual stream dtype between pipeline stages.",
                )
            self.pipeline_dtype = torch.float

        if self.fp16 and self.bf16:
            raise ValueError(
                f"Only one of self.fp16: {self.fp16} and self.bf16 {self.bf16} should be True."
            )

        # Apply BF16 matmul precision setting if needed
        if self.bf16 and self.disable_bf16_reduced_precision_matmul:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        if self.num_attention_heads % self.tensor_model_parallel_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size

        if self.kv_channels is None:
            self.kv_channels = self.hidden_size // self.num_attention_heads

        if self.num_query_groups is None:
            self.num_query_groups = self.num_attention_heads

        if (
            self.num_query_groups % self.tensor_model_parallel_size != 0
            and self.tensor_model_parallel_size % self.num_query_groups != 0
        ):
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be a multiple or divisor of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.experimental_attention_variant == "gated_delta_net":
            assert (
                self.linear_attention_freq is not None
            ), f"linear_attention_freq must be set for linear gated_delta_net."

            # Check required parameters
            assert (
                self.linear_conv_kernel_dim is not None
            ), "linear_conv_kernel_dim must be set for gated delta net."
            assert (
                self.linear_key_head_dim is not None
            ), "linear_key_head_dim must be set for gated delta net."
            assert (
                self.linear_value_head_dim is not None
            ), "linear_value_head_dim must be set for gated delta net."
            assert (
                self.linear_num_key_heads is not None
            ), "linear_num_key_heads must be set for gated delta net."
            assert (
                self.linear_num_value_heads is not None
            ), "linear_num_value_heads must be set for gated delta net."
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, (
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.linear_num_key_heads})."
            )

            # Check tensor parallelism compatibility
            tp_cp_size = self.tensor_model_parallel_size * self.context_parallel_size
            assert self.linear_num_key_heads % tp_cp_size == 0, (
                f"{self.linear_num_key_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
            assert self.linear_num_value_heads % tp_cp_size == 0, (
                f"{self.linear_num_value_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
        elif self.experimental_attention_variant == "dsa":
            pass

        if self.fp8:
            # cannot support first last layer bf16 with delayed scaling
            if self.first_last_layers_bf16 and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("Delayed scaling does not support first / last layer in BF16.")

            # max bf16 layers per pipeline stage
            max_bf16_layers_per_pipeline_stage = (
                self.num_layers // self.pipeline_model_parallel_size
            )

            # check start/end bf16 layer counts are valid
            if self.first_last_layers_bf16:
                if (
                    self.num_layers_at_start_in_bf16 < 0
                    or self.num_layers_at_start_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_start_in_bf16 ({self.num_layers_at_start_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )
                if (
                    self.num_layers_at_end_in_bf16 < 0
                    or self.num_layers_at_end_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_end_in_bf16 ({self.num_layers_at_end_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )

            if self.fp8_recipe == Fp8Recipe.custom:
                if not self.fp8_quantizer_factory:
                    raise ValueError(
                        "fp8_quantizer_factory must be provided when fp8_recipe is 'custom'. "
                        "Specify a Python import path (e.g., package.module.quantizer_factory) "
                        "via --fp8-quantizer-factory."
                    )

        if self.fp8_param and not self.fp8:
            raise ValueError("fp8_param must be used together with fp8 mode.")

        # FP4 validation
        if self.fp4_param and not self.fp4:
            raise ValueError("fp4_param must be used together with fp4 mode.")

        if self.fp4 and self.fp8:
            raise ValueError("fp4 and fp8 cannot be used simultaneously. Please choose one.")

        if self.fp4 and self.fp4_recipe == Fp4Recipe.custom:
            if not self.fp4_quantizer_factory:
                raise ValueError(
                    "fp4_quantizer_factory must be provided when fp4_recipe is 'custom'. "
                    "Specify a Python import path (e.g., package.module.quantizer_factory) "
                    "via --fp4-quantizer-factory."
                )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.expert_model_parallel_size > 1 and self.num_moe_experts is None:
            raise ValueError("num_moe_experts must be non None to use expert-parallel.")

        if self.transformer_impl == "inference_optimized" and self.num_moe_experts is not None:
            if self.expert_tensor_parallel_size > 1:
                raise ValueError(
                    "Inference-optimized MoE layers does not support expert tensor parallelism."
                )
            if self.moe_expert_capacity_factor is not None:
                raise ValueError("Inference-optimized MoE layers only support dropless MoE ")
            if self.moe_router_padding_for_quantization:
                raise ValueError(
                    "Inference-optimized MoE layers do not support padded "
                    "routing map for quantization."
                )
            if self.moe_router_dtype != "fp32":
                raise ValueError(
                    "--transformer-impl='inference_optimized' requires --moe-router-dtype=fp32 "
                    "to avoid costly dtype conversions during decode."
                )

            if self.gated_linear_unit:
                raise ValueError(
                    "--transformer-impl='inference_optimized' does not yet support "
                    "gated linear units (SwiGLU/GeGLU)."
                )

            if self.fp8 == "mxfp8":
                if not self.fp8_param:
                    raise ValueError(
                        "fp8_param must be enabled when using "
                        "--transformer-impl='inference_optimized' with --fp8-recipe='mxfp8'. "
                        "Please set --fp8-param-gather."
                    )

            try:
                self.inference_grouped_gemm_backend = InferenceGroupedGemmBackend(
                    self.inference_grouped_gemm_backend
                )
            except ValueError:
                raise ValueError(
                    f"inference_grouped_gemm_backend must be 'flashinfer', 'torch', or 'vllm', "
                    f"got '{self.inference_grouped_gemm_backend}'"
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
                and self.fp8 == "mxfp8"
            ):
                raise ValueError(
                    "FlashInfer is not compatible with MXFP8 quantization. "
                    "Set inference_grouped_gemm_backend to 'torch'."
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.VLLM
                and self.fp8 == "mxfp8"
            ):
                raise ValueError(
                    "vLLM Triton fused MoE only supports BF16. "
                    "Set inference_grouped_gemm_backend to 'torch' for MXFP8."
                )

        if self.num_moe_experts is not None and self.num_moe_experts <= 0:
            raise ValueError("num_moe_experts must be non-negative.")

        if self.num_moe_experts is not None and self.moe_ffn_hidden_size is None:
            self.moe_ffn_hidden_size = self.ffn_hidden_size
            warnings.warn("moe_ffn_hidden_size is not set, using ffn_hidden_size instead.")

        if self.num_moe_experts is None and self.moe_ffn_hidden_size is not None:
            is_mixed_model = (
                isinstance(self.moe_layer_freq, list) and 0 in self.moe_layer_freq
            ) or (isinstance(self.moe_layer_freq, int) and self.moe_layer_freq > 1)
            if is_mixed_model:
                warnings.warn(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "This is expected for dense layers in a mixed dense/MoE model "
                    "(moe_layer_freq indicates some layers remain dense). "
                    "moe_ffn_hidden_size will be ignored for this layer."
                )
                self.moe_ffn_hidden_size = None
            else:
                raise ValueError(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "Please set num_moe_experts or remove moe_ffn_hidden_size."
                )

        if self.moe_enable_deepep:
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError("DeepEP backend is only supported with flex token dispatcher.")
            if self.moe_flex_dispatcher_backend == "hybridep":
                raise ValueError("Only one backend is supported for flex token dispatcher.")
            self.moe_flex_dispatcher_backend = "deepep"
            warnings.warn(
                "moe_enable_deepep is deprecated."
                "Please use --moe-flex-dispatcher-backend=deepep instead."
            )

        if self.moe_token_dispatcher_type == "flex":
            if self.moe_pad_expert_input_to_capacity and (
                self.moe_enable_deepep or self.moe_flex_dispatcher_backend == "deepep"
            ):
                raise ValueError(
                    "Flex token dispatcher with deepep backend does not support "
                    "moe_pad_expert_input_to_capacity"
                )

        if self.moe_shared_expert_intermediate_size is not None:
            if self.moe_shared_expert_intermediate_size <= 0:
                raise ValueError(
                    f"moe_shared_expert_intermediate_size must be "
                    f"num_shared_experts * ffn_size_of_each_shared_expert, "
                    f"but got {self.moe_shared_expert_intermediate_size}"
                )
            if self.moe_shared_expert_overlap and self.moe_token_dispatcher_type not in [
                "alltoall",
                "flex",
            ]:
                raise ValueError(
                    f"moe_shared_expert_overlap only works with alltoall or flex token dispatcher."
                )

        if isinstance(self.moe_router_load_balancing_type, list):
            assert isinstance(self.moe_aux_loss_coeff, list) and len(
                self.moe_aux_loss_coeff
            ) == len(self.moe_router_load_balancing_type), (
                "moe_aux_loss_coeff must be a list of the same length as "
                "moe_router_load_balancing_type"
            )

        if self.moe_load_balance_ste_width < 0.0:
            raise ValueError("moe_load_balance_ste_width must be non-negative")
        if not 0.0 <= self.moe_load_balance_ste_boundary_fraction <= 1.0:
            raise ValueError(
                "moe_load_balance_ste_boundary_fraction must be between 0 and 1"
            )
        if (
            self.moe_load_balance_ste_width > 0.0
            and self.moe_load_balance_ste_boundary_fraction > 0.0
        ):
            raise ValueError(
                "moe_load_balance_ste_width and moe_load_balance_ste_boundary_fraction are "
                "mutually exclusive"
            )

        load_balancing_types = (
            self.moe_router_load_balancing_type
            if isinstance(self.moe_router_load_balancing_type, list)
            else [self.moe_router_load_balancing_type]
        )
        if (
            "fixed_number_boundary_ste" in load_balancing_types
            and self.moe_load_balance_ste_boundary_fraction == 0.0
        ):
            raise ValueError(
                "fixed_number_boundary_ste requires "
                "moe_load_balance_ste_boundary_fraction to be positive"
            )
        if (
            "qb_projection_distillation" in load_balancing_types
            and self.moe_qb_projection_temperature <= 0.0
        ):
            raise ValueError("moe_qb_projection_temperature must be positive")

        if self.moe_expert_capacity_factor is not None:
            if self.moe_expert_capacity_factor < 0:
                self.moe_expert_capacity_factor = None
            if isinstance(self.moe_router_load_balancing_type, list):
                for load_balancing_type in self.moe_router_load_balancing_type:
                    if load_balancing_type not in [
                        "aux_loss",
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
                        "seq_aux_loss",
                        "global_aux_loss",
                        "quantile_balancing",
                        "qb_projection_distillation",
                        "none",
                    ]:
                        raise ValueError(
                            "moe_expert_capacity_factor only works with aux_loss, "
                            "fsq, centered_fsq, exact_jump_ste, "
                            "coordinate_perturbation_ste, quantile_correction_ste, "
                            "fixed_number_boundary_ste, centered_fsq_and_var, "
                            "noisy_centered_fsq, maxvio, maxviosq, totalvio, seq_aux_loss, "
                            "global_aux_loss, quantile_balancing, qb_projection_distillation or "
                            "none load balancing"
                        )
            elif self.moe_router_load_balancing_type not in [
                "aux_loss",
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
                "seq_aux_loss",
                "global_aux_loss",
                "quantile_balancing",
                "qb_projection_distillation",
                "none",
            ]:
                raise ValueError(
                    "moe_expert_capacity_factor only works with aux_loss, "
                    "fsq, centered_fsq, exact_jump_ste, coordinate_perturbation_ste, "
                    "quantile_correction_ste, fixed_number_boundary_ste, "
                    "centered_fsq_and_var, noisy_centered_fsq, maxvio, maxviosq, totalvio, "
                    "seq_aux_loss, global_aux_loss, quantile_balancing, "
                    "qb_projection_distillation or none load balancing"
                )

        if self.moe_pad_expert_input_to_capacity:
            if self.moe_expert_capacity_factor is None:
                raise ValueError(
                    "moe_expert_capacity_factor must be set to use moe_pad_expert_input_to_capacity"
                )

        if self.cpu_offloading and (
            self.cpu_offloading_num_layers < 0 or self.cpu_offloading_num_layers >= self.num_layers
        ):
            raise ValueError(
                f"CPU offloading can be done only for layers less than {self.num_layers}"
            )

        if self.cpu_offloading and self.pipeline_model_parallel_size > 1:
            raise ValueError(
                "Currently there is no support for Pipeline parallelism with CPU offloading"
            )

        if self.cpu_offloading and self.recompute_granularity is not None:
            raise ValueError(
                "CPU offloading does not work when activation recomputation is enabled"
            )

        if self.recompute_granularity is not None:
            if self.recompute_granularity not in ["full", "selective"]:
                raise ValueError(
                    f'When using recompute_granuarlity: {self.recompute_granularity} must be "full"'
                    'or "selective".'
                )

            if self.recompute_method is not None:
                if self.recompute_method not in ["block", "uniform"]:
                    raise ValueError(
                        f'recompute_method: {self.recompute_method} must be "block" or "uniform".'
                    )
            elif self.recompute_granularity != "selective":
                raise ValueError(
                    f"Using recompute_granularity: {self.recompute_granularity} so "
                    'recompute_method must be "block" or "uniform"'
                )

            if self.recompute_granularity != "selective" and self.recompute_num_layers is None:
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be between "
                    "1 and num_layers_per_pipeline_rank: "
                    f"{self.num_layers // self.pipeline_model_parallel_size}"
                )
            elif (
                self.recompute_granularity == "selective" and self.recompute_num_layers is not None
            ):
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be None."
                )

            if self.distribute_saved_activations and self.sequence_parallel:
                raise ValueError(
                    f"distribute_saved_activations: {self.distribute_saved_activations} must be "
                    f"false when sequence parallel is enabled: {self.sequence_parallel}"
                )

        if self.recompute_modules is None:
            self.recompute_modules = ["core_attn"]

        if self.recompute_granularity == "selective":
            if len(self.recompute_modules) > 0:
                allowed_modules = {
                    "core_attn",
                    "moe_act",
                    "layernorm",
                    "mla_up_proj",
                    "mlp",
                    "moe",
                    "shared_experts",
                }
                invalid_modules = set(self.recompute_modules) - allowed_modules
                assert not invalid_modules, (
                    f"Invalid choices for recompute_modules: {invalid_modules}. "
                    f"Allowed modules are: {allowed_modules}"
                )

            if "moe_act" in self.recompute_modules and not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_act in recompute_modules is only supported with moe_grouped_gemm."
                )

            if "mla_up_proj" in self.recompute_modules and not self.multi_latent_attention:
                raise ValueError(
                    "mla_up_proj in recompute_modules is only supported with "
                    "multi_latent_attention."
                )

            if "core_attn" in self.recompute_modules:
                warnings.warn(
                    "If you are using transformer_engine as the transformer implementation, "
                    "the core_attn is from transformer_engine and may be the fused version. "
                    "For fused attention, you have no need to set 'core_attn' to recompute. "
                    "Please check that the core_attn recompute is really needed."
                )

            if "shared_experts" in self.recompute_modules:
                if (
                    self.moe_shared_expert_intermediate_size is not None
                    and self.moe_shared_expert_overlap
                ):
                    raise ValueError(
                        "shared_experts recompute cannot work with --moe-shared-expert-overlap."
                    )

            if self.fp8:
                if "moe_act" in self.recompute_modules or "layernorm" in self.recompute_modules:
                    if self.fp8_recipe == 'delayed':
                        raise ValueError(
                            "Delayed scaling does not support moe_act and layernorm recompute "
                            "for fp8."
                        )
                    if not is_te_min_version("2.6.0dev0"):
                        raise ValueError(
                            "moe_act and layernorm recompute for fp8 needs "
                            "transformer-engine>=2.6.0dev0, "
                            f"but your version is {get_te_version()}."
                        )

        if self.moe_layer_recompute:
            warnings.warn(
                "--moe-layer-recompute is deprecated. "
                "Use --recompute-granularity selective --recompute-modules moe_layer instead."
            )
            if self.recompute_granularity == "full":
                raise ValueError(
                    "Do not set --moe-layer-recompute with full recompute granularity. "
                )
            self.recompute_granularity = "selective"
            if "moe" not in self.recompute_modules:
                self.recompute_modules.append("moe")

        if self.fine_grained_activation_offloading:
            assert (
                not self.cpu_offloading
            ), "fine_grained_activation_offloading cannot be enabled with cpu_offloading."
            assert self.offload_modules is not None and len(self.offload_modules) > 0
            allowed_modules = {
                "core_attn",
                "attn_proj",
                "expert_fc1",
                "moe_act",
                "attn_norm",
                "mlp_norm",
                "qkv_linear",
            }
            invalid_modules = set(self.offload_modules) - allowed_modules
            assert not invalid_modules, (
                f'Invalid choices for offload_modules: {invalid_modules}. '
                f'Allowed modules are: {allowed_modules}'
            )
            if "attn_proj" in self.offload_modules and "core_attn" not in self.offload_modules:
                raise ValueError(
                    "attn_proj cannot be set to offload_modules alone without core_attn "
                    "because the input of attn_proj is the output of core_attn, "
                    "which is needed in core_attn.backward()."
                )

        if (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ) and (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            raise ValueError(
                "num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage cannot be"
                "set at the same time with account_for_embedding_in_pipeline_split"
                "and account_for_loss_in_pipeline_split"
            )

        # PP layout
        if self.pipeline_model_parallel_layout is not None:
            # If pipeline layout is set, we will check the conflicts
            # with other pipeline layout arguments.
            any_conflict = (
                self.num_layers_in_first_pipeline_stage is not None
                or self.num_layers_in_last_pipeline_stage is not None
                or self.account_for_embedding_in_pipeline_split
                or self.account_for_loss_in_pipeline_split
            )
            if any_conflict:
                raise ValueError(
                    "pipeline_model_parallel_layout cannot be set"
                    " with other pipeline layout arguments."
                    f" {self.num_layers_in_first_pipeline_stage=},"
                    f" {self.num_layers_in_last_pipeline_stage=},"
                    f" {self.account_for_embedding_in_pipeline_split=},"
                    f" {self.account_for_loss_in_pipeline_split=}."
                )

            # Transfer pipeline_model_parallel_layout from str or list to
            # PipelineParallelLayerLayout
            if isinstance(self.pipeline_model_parallel_layout, str):
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout.from_str(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )
            elif isinstance(self.pipeline_model_parallel_layout, list):
                # Since list is not hashable, the initialization will not be cached.
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )

            # Check whether the input VPP size conflicts with the PP layout
            detected_vpp_size = (
                self.pipeline_model_parallel_layout.virtual_pipeline_model_parallel_size
            )
            if self.virtual_pipeline_model_parallel_size is not None:
                assert self.virtual_pipeline_model_parallel_size == detected_vpp_size, (
                    f"virtual_pipeline_model_parallel_size conflicts with"
                    f" pipeline_model_parallel_layout,"
                    f" ({self.virtual_pipeline_model_parallel_size=}, "
                    f" {detected_vpp_size=})"
                )
            elif detected_vpp_size > 1:
                self.virtual_pipeline_model_parallel_size = detected_vpp_size

            # Check whether the layout is valid.
            self.mtp_standalone = self.pipeline_model_parallel_layout.validate_layer_layout(
                num_layers=self.num_layers, mtp_num_layers=self.mtp_num_layers
            )

        # Uneven PP
        elif (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ):
            pipeline_parallel_size = self.pipeline_model_parallel_size
            num_layers = self.num_layers

            if self.num_layers_in_first_pipeline_stage is not None:
                if self.num_layers_in_first_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_first_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_first_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at first stage: "
                            f"{self.num_layers_in_first_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_first_pipeline_stage
                pipeline_parallel_size -= 1

            if self.num_layers_in_last_pipeline_stage is not None:
                if self.num_layers_in_last_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_last_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_last_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at last stage: "
                            f"{self.num_layers_in_last_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_last_pipeline_stage
                pipeline_parallel_size -= 1

            # Ensure you either have middle pp stages and layers or none of them.
            if bool(num_layers) != bool(pipeline_parallel_size):
                raise ValueError(
                    f"Mismatch: {num_layers} middle layers remaining but {pipeline_parallel_size} "
                    f"middle PP stages available."
                )

            # Here pipeline_parallel_size is the number of middle PP stages. If there are middle
            # PP stages, check number of layers at middle stage is divisible by middle PP size.
            if pipeline_parallel_size and not num_layers % pipeline_parallel_size == 0:
                raise ValueError(
                    f"number of layers at middle stage: {num_layers} must be divisible by"
                    f"the middle pipeline model parallel size {pipeline_parallel_size}"
                )

            # If there are middle PP stages, check number of layers
            # on each middle PP rank is divisible by VPP size.
            if pipeline_parallel_size and self.virtual_pipeline_model_parallel_size is not None:
                num_layers_per_middle_pipeline_rank = num_layers // pipeline_parallel_size
                if (
                    not num_layers_per_middle_pipeline_rank
                    % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each middle pipeline rank:"
                        f"{num_layers_per_middle_pipeline_rank} must be divisible by virtual"
                        f"pipeline parallel degree {self.virtual_pipeline_model_parallel_size}"
                    )

        elif (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            if self.virtual_pipeline_model_parallel_size is None:
                num_layers = self.num_layers

                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"number of middle layers: {num_layers} must be divisible by "
                        f"middle pipeline_model_parallel_size {self.pipeline_model_parallel_size}"
                    )
            else:
                num_layers = self.num_layers
                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"num_layers: {num_layers} after enable"
                        f"account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split must be divisible"
                        f"by pipeline_model_parallel_size "
                        f"{self.pipeline_model_parallel_size}"
                    )

                num_layers_per_pipeline_rank = num_layers // self.pipeline_model_parallel_size
                if (
                    not num_layers_per_pipeline_rank % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each pipeline rank: {num_layers_per_pipeline_rank}"
                        f"(after enable account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split) must be divisible by"
                        f"virtual_pipeline_model_parallel_size"
                        f"{self.virtual_pipeline_model_parallel_size}"
                    )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.bias_activation_fusion:
            if self.activation_func not in [F.gelu, F.silu, quick_gelu]:
                raise ValueError(
                    "When bias_activation_fusion is True, activation function should be either "
                    "gelu, swiglu, or quick_geglu"
                )
            if (
                self.activation_func == F.gelu
                and not self.gated_linear_unit
                and not self.add_bias_linear
            ):
                raise ValueError(
                    "When bias_activation_fusion is True, gated_linear_unit is False "
                    "and activation function is gelu, add_bias_linear must also be True."
                )
            if self.activation_func == quick_gelu and not self.gated_linear_unit:
                raise ValueError(
                    "When bias_activation_fusion is True and activation function is quick_gelu, "
                    "gated_linear_unit must be True."
                )
            if self.glu_linear_offset != 0.0 and self.activation_func != quick_gelu:
                raise ValueError(
                    "When bias_activation_fusion is True and glu_linear_offset is non-zero, "
                    "activation function must be quick_gelu."
                )

            if self.use_te_activation_func:
                raise ValueError(
                    "bias_activation_fusion and use_te_activation_func cannot be both true. "
                    "If you use bias in MLP FC1, we recommend setting bias_activation_fusion "
                    "to True and use_te_activation_func to False."
                )

        if self.fused_residual_rmsnorm:
            if self.normalization != "RMSNorm":
                raise ValueError(
                    "fused_residual_rmsnorm is only supported when normalization is RMSNorm."
                )

        if self.use_te_activation_func:
            if self.activation_func not in (F.gelu, F.silu, F.relu):
                raise ValueError(
                    "TransformerEngine only support gelu, geglu, silu, swiglu, relu, reglu. "
                    "If you don't want to use TransformerEngine activation function, set "
                    "use_te_activation_func to False"
                )

        if self.activation_func_fp8_input_store:
            if self.activation_func != F.silu or not self.gated_linear_unit:
                raise ValueError("Storing activation input in FP8 is supported only for SwiGLU.")

        if self.apply_rope_fusion:
            if self.multi_latent_attention:
                warnings.warn(
                    "apply_rope_fusion for multi-latent attention only supports training. "
                    "It is experimental and may change in future versions."
                )
            else:
                if self.rotary_interleaved:
                    if not is_te_min_version("2.3.0"):
                        raise ValueError(
                            "rotary_interleaved does not work with apply_rope_fusion for "
                            "TE < 2.3.0. Please install TE >= 2.3.0"
                        )

                from megatron.core.models.common.embeddings.rope_utils import (
                    fused_apply_rotary_pos_emb,
                    fused_apply_rotary_pos_emb_thd,
                )

                if fused_apply_rotary_pos_emb is None and fused_apply_rotary_pos_emb_thd is None:
                    raise ValueError(
                        "apply_rope_fusion is not available. Please install TE >= 1.4."
                    )

        if self.fused_single_qkv_rope:
            if self.attention_output_gate:
                raise ValueError("fused_single_qkv_rope does not support gated attention for now.")

        if self.multi_latent_attention and self.rotary_interleaved:
            raise ValueError("rotary_interleaved does not work with multi_latent_attention.")

        # MuP (Maximal Update Parameterization) configuration
        if self.use_mup:
            # Default base_hidden_size to hidden_size (base model case, width_mult=1.0)
            if self.mup_base_hidden_size is None:
                self.mup_base_hidden_size = self.hidden_size
            assert self.mup_base_hidden_size > 0, "--mup-base-hidden-size must be positive."
            # Compute width multiplier
            self.mup_width_mult = self.hidden_size / self.mup_base_hidden_size

            # MuP attention scaling: 1/d_head instead of 1/sqrt(d_head).
            if self.softmax_scale is None:
                base_head_scale = (
                    1.0 if self.mup_base_head_dim is None else self.mup_base_head_dim**0.5
                )
                self.softmax_scale = base_head_scale / (self.kv_channels**self.mup_attn_scale_power)

            # MuP output scaling: scale logits by 1/width_mult to keep outputs O(1).
            # Only auto-set if user hasn't explicitly configured it.
            if self.mup_output_mult == 1.0 and self.mup_width_mult != 1.0:
                self.mup_output_mult = 1.0 / self.mup_width_mult

            overridden_init_methods = []
            if self.init_method is not None:
                overridden_init_methods.append("init_method")
            if self.output_layer_init_method is not None:
                overridden_init_methods.append("output_layer_init_method")
            if overridden_init_methods:
                overridden_init_methods_text = " and ".join(overridden_init_methods)
                verb = "is" if len(overridden_init_methods) == 1 else "are"
                warnings.warn(
                    "use_mup is enabled, but custom "
                    + overridden_init_methods_text
                    + f" {verb} set. This may break MuP initialization assumptions.",
                    UserWarning,
                )

        # Set the embedding init method.
        # NOTE: This block must run AFTER the MuP block above but BEFORE the init_method
        # block below. When MuP is enabled and init_method is None (the common case),
        # embedding_init_method is set here using the unscaled init_method_std, while
        # init_method (set below) gets MuP width-scaling. This ordering ensures embeddings
        # use the base (unscaled) initialization as required by MuP.
        if self.embedding_init_method_std is None:
            # By default, use the same init std as you use for every other non-output layer.
            self.embedding_init_method_std = self.init_method_std

        if self.embedding_init_method is None:
            if self.init_method is None or (self.embedding_init_method_std != self.init_method_std):
                # In this case, we set both the init method and the embedding init method to
                #  whatever std value requested (or defaulted) for the embedding_init_layer
                self.embedding_init_method = init_method_normal(self.embedding_init_method_std)
            else:
                # Replicate the current behavior where if you are not changing the std of the
                #  embedding init differently and the init method is set, we fallback to the
                #  init method for this layer. Since we are here after an OR we know that
                #  init_method is not None
                self.embedding_init_method = self.init_method

        if self.init_method is None:
            if self.use_mup:
                # MuP: scale std by 1/sqrt(width_mult).
                self.init_method = init_method_normal(
                    self.init_method_std / math.sqrt(self.mup_width_mult)
                )
            else:
                self.init_method = init_method_normal(self.init_method_std)

        if self.output_layer_init_method is None:
            if self.use_mup:
                # MuP: depth and width scaling for output layers.
                self.output_layer_init_method = mup_scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    self.mup_width_mult,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )
            else:
                self.output_layer_init_method = scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )

        if self.num_moe_experts is not None and self.add_bias_linear:
            assert (
                self.expert_tensor_parallel_size == 1
            ), "Bias in Moe is only supported when ETP==1"

        if self.moe_router_enable_expert_bias and self.moe_router_score_function not in (
            "sigmoid",
            "sqrtsoftplus",
            "softmax",
        ):
            raise ValueError(
                "Expert bias for aux-loss-free routing only supports 'sigmoid', 'sqrtsoftplus', "
                "and 'softmax' score functions. Please set --moe-router-score-function to one "
                "of these, or unset --moe-router-enable-expert-bias."
            )

        if self.num_moe_experts and self.fp8:
            # TE version below 1.7.0 will raise Error when handle zeros tokens for expert
            if not is_te_min_version("1.7.0.dev0"):
                raise ValueError(
                    "Only transformer-engine>=1.7.0 supports MoE FP8 training, "
                    f"but your version is {get_te_version()}."
                )

            if self.moe_grouped_gemm and not is_te_min_version("1.11.0"):
                raise ValueError(
                    "Only transformer-engine>=1.11.0 supports FP8 grouped gemm, "
                    f"but your version is {get_te_version()}."
                )

        if self.moe_router_padding_for_fp8:
            # enable moe_router_padding_for_quantization
            warnings.warn(
                "--moe-router-padding-for-fp8 is going to be deprecated. "
                "Use --moe-router-padding-for-quantization instead."
            )
            self.moe_router_padding_for_quantization = True

        if self.moe_router_padding_for_quantization:
            if self.fp8 is None and self.fp4 is None:
                raise ValueError(
                    "fp8/fp4 must be specified when moe_router_padding_for_quantization is True."
                )

            if self.moe_token_dispatcher_type in ["allgather", "alltoall_seq"]:
                raise ValueError(
                    "allgather and alltoall_seq dispatcher does not support "
                    "moe_router_padding_for_quantization."
                )

        if (
            self.moe_router_topk == 1
            and self.moe_router_score_function == "softmax"
            and not self.moe_router_pre_softmax
            and self.moe_router_load_balancing_type != "sinkhorn"
        ):
            # Requires applying softmax before selecting the top-k when k is 1,
            # since softmax on a [num_tokens, 1] would yield a zero gradient.
            raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")

        if self.moe_router_group_topk:
            if self.moe_router_topk_limited_devices:
                raise ValueError(
                    "moe_router_topk_limited_devices is deprecated and replaced by "
                    "moe_router_group_topk and moe_router_num_groups."
                )
            if not self.moe_router_num_groups:
                raise ValueError(
                    "When using group limited routing, moe_router_num_groups must be specified."
                )
            else:
                assert self.num_moe_experts % self.moe_router_num_groups == 0, (
                    f"num_moe_experts ({self.num_moe_experts}) should be divisible by "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
                assert self.moe_router_group_topk <= self.moe_router_num_groups, (
                    f"moe_router_group_topk ({self.moe_router_group_topk}) should be smaller than "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
        elif self.moe_router_topk_limited_devices:
            warnings.warn(
                "moe_router_topk_limited_devices is deprecated. Use moe_router_group_topk and "
                "moe_router_num_groups instead."
            )
            self.moe_router_group_topk = self.moe_router_topk_limited_devices
            self.moe_router_num_groups = self.expert_model_parallel_size

        if self.enable_cuda_graph or self.external_cuda_graph:
            assert (
                self.cuda_graph_impl == "none"
            ), "Do not use enable_cuda_graph or external_cuda_graph with cuda_graph_impl."
            assert (
                not self.enable_cuda_graph or not self.external_cuda_graph
            ), "enable_cuda_graph and external_cuda_graph cannot be enabled at the same time."

            if self.enable_cuda_graph:
                warnings.warn('enable_cuda_graph is deprecated, use cuda_graph_impl=local instead.')
                self.cuda_graph_impl = "local"
            if self.external_cuda_graph:
                warnings.warn(
                    'external_cuda_graph is deprecated, '
                    'use cuda_graph_impl=transformer_engine instead.'
                )
                self.cuda_graph_impl = "transformer_engine"

        if self.cuda_graph_scope is None:
            self.cuda_graph_scope = []
        elif not isinstance(self.cuda_graph_scope, list):
            if isinstance(self.cuda_graph_scope, CudaGraphScope):
                self.cuda_graph_scope = [self.cuda_graph_scope]
            else:
                assert isinstance(self.cuda_graph_scope, str), (
                    "cuda_graph_scope must be a string that can be converted to a list of "
                    f"CudaGraphScope, got {self.cuda_graph_scope}."
                )
                self.cuda_graph_scope = self.cuda_graph_scope.split(',')
        if all(isinstance(scope, str) for scope in self.cuda_graph_scope):
            # Backward compatibility for "full" scope. Now we use an empty list instead.
            if "full" in self.cuda_graph_scope:
                assert self.cuda_graph_scope == [
                    "full"
                ], "full scope cannot be used with other scopes."
                warnings.warn(
                    "full scope is deprecated. "
                    "Use empty cuda_graph_scope to capture the whole layer."
                )
                self.cuda_graph_scope = []
            else:
                self.cuda_graph_scope = [CudaGraphScope[scope] for scope in self.cuda_graph_scope]
        assert all(
            isinstance(scope, CudaGraphScope) for scope in self.cuda_graph_scope
        ), f"cuda_graph_scope must be a list of CudaGraphScope, got {self.cuda_graph_scope}."

        if self.cuda_graph_impl != "none":
            assert self.cuda_graph_impl in [
                "transformer_engine",
                "local",
            ], f"Invalid cuda graph implementation: {self.cuda_graph_impl}"

            if self.cpu_offloading and self.cuda_graph_scope != [CudaGraphScope.full_iteration]:
                raise ValueError("CUDA graphs not supported with CPU offloading.")

            if self.cuda_graph_impl == "local":
                # local impl doesn't currently distinguish between moe_preproocess or moe_router
                # so just set both if either is specified.
                if (
                    CudaGraphScope.moe_router in self.cuda_graph_scope
                    or CudaGraphScope.moe_preprocess in self.cuda_graph_scope
                ):
                    if CudaGraphScope.moe_router not in self.cuda_graph_scope:
                        self.cuda_graph_scope.append(CudaGraphScope.moe_router)
                    if CudaGraphScope.moe_preprocess not in self.cuda_graph_scope:
                        self.cuda_graph_scope.append(CudaGraphScope.moe_preprocess)

            # Check cuda graph scopes
            if self.cuda_graph_impl == "transformer_engine":
                assert CudaGraphScope.full_iteration not in self.cuda_graph_scope, (
                    "To use full iteration cuda graph, please use "
                    "cuda_graph_impl=local instead of cuda_graph_impl=transformer_engine."
                )
            assert (
                CudaGraphScope.moe not in self.cuda_graph_scope
                or CudaGraphScope.moe_router not in self.cuda_graph_scope
            ), 'cuda_graph_scope must not contain both moe and moe_router.'
            if CudaGraphScope.moe_preprocess in self.cuda_graph_scope:
                assert (
                    CudaGraphScope.moe_router in self.cuda_graph_scope
                ), 'moe_preprocess cuda graph is only supported with moe_router cuda graph.'
            if self.num_moe_experts is None or self.num_moe_experts <= 1:
                assert (
                    CudaGraphScope.moe not in self.cuda_graph_scope
                    and CudaGraphScope.moe_router not in self.cuda_graph_scope
                ), 'moe cuda graph is only supported for MoE.'
            else:
                if self.moe_layer_freq == 1 or (
                    isinstance(self.moe_layer_freq, list) and 0 not in self.moe_layer_freq
                ):
                    assert CudaGraphScope.mlp not in self.cuda_graph_scope, (
                        'mlp cuda graph is only supported for dense layers, '
                        'but not found in the model.'
                    )
                if (
                    self.moe_expert_capacity_factor is None
                    or not self.moe_pad_expert_input_to_capacity
                ):
                    assert (
                        CudaGraphScope.moe not in self.cuda_graph_scope
                    ), 'moe cuda graph is only supported with drop-padding MoE.'
                    if self.moe_token_dispatcher_type == 'alltoall' and (
                        self.moe_expert_capacity_factor is not None
                        or self.moe_router_padding_for_fp8
                    ):
                        assert CudaGraphScope.moe_preprocess not in self.cuda_graph_scope, (
                            'moe_preprocess cuda graph is not supported when there are '
                            'DtoH copies and synchronizations in the preprocess step.'
                        )

            if self.recompute_granularity:
                if self.recompute_granularity != "selective":
                    assert self.cuda_graph_scope == [
                        CudaGraphScope.full_iteration
                    ], "full recompute is only supported with full iteration CUDA graph."
                else:
                    # The recompute module should be inside or outside of the graph scope.
                    # Recompute module coverring graph scope is not allowed.
                    if (
                        self.cuda_graph_impl == "transformer_engine"
                        and "moe" in self.recompute_modules
                    ):
                        assert (
                            CudaGraphScope.moe_router not in self.cuda_graph_scope
                        ), "moe recompute is not supported with moe_router CUDA graph with: "
                        "--cuda-graph-impl transformer_engine."

                    # Graphed recompute module doesn't accept random number.
                    if (
                        not self.cuda_graph_scope
                        or CudaGraphScope.full_iteration in self.cuda_graph_scope
                    ):
                        full_cudagraph = True
                    else:
                        full_cudagraph = False
                    if self.attention_dropout != 0.0:
                        assert (
                            not full_cudagraph and CudaGraphScope.attn not in self.cuda_graph_scope
                        ) or "core_attn" not in self.recompute_modules, (
                            "attention dropout is not supported with graphed attention "
                            "recomputation."
                        )
                    if self.hidden_dropout != 0.0:
                        assert (
                            (not full_cudagraph and CudaGraphScope.mlp not in self.cuda_graph_scope)
                            or "mlp" not in self.recompute_modules
                        ) and (
                            (not full_cudagraph and CudaGraphScope.moe not in self.cuda_graph_scope)
                            or "moe" not in self.recompute_modules
                        ), "hidden dropout is not supported with graphed MLP/MoE recomputation."
                    if self.moe_input_jitter_eps is not None:
                        assert (
                            not full_cudagraph and CudaGraphScope.moe not in self.cuda_graph_scope
                        ) or "moe" not in self.recompute_modules, (
                            "moe_input_jitter_eps is not supported with graphed moe recomputation."
                        )

        if self.moe_token_dispatcher_type in ["allgather"]:
            if self.variable_seq_lengths is True:
                raise ValueError(
                    f"Token dispatcher type: {self.moe_token_dispatcher_type} does not support "
                    f"variable sequence length, please use alltoall dispatcher instead."
                )

        if self.moe_permute_fusion:
            from megatron.core.transformer.moe.moe_utils import (
                fused_permute,
                fused_permute_with_probs,
                fused_sort_chunks_by_index,
                fused_sort_chunks_by_index_with_probs,
                fused_unpermute,
            )

            if (
                fused_permute is None
                or fused_permute_with_probs is None
                or fused_sort_chunks_by_index is None
                or fused_sort_chunks_by_index_with_probs is None
                or fused_unpermute is None
            ):
                raise ValueError("fused permutation is not available. Please install TE >= 2.1.0.")

        if self.overlap_moe_expert_parallel_comm:
            # TODO: remove this after we fix the hang issue with torch version < 2.6.0
            assert is_torch_min_version(
                "2.6.0"
            ), "A2A Overlap encounters hang issue with torch version < 2.6.0"
            if self.pipeline_model_parallel_size > 1:
                assert self.virtual_pipeline_model_parallel_size is not None, (
                    "If enabling EP A2A overlap, virtual_pipeline_model_parallel_size "
                    "must be specified when pipeline_model_parallel_size > 1"
                )
            # Expert model parallelism requirements
            assert (
                self.expert_model_parallel_size > 1
            ), 'overlap_moe_expert_parallel_comm is only supported with expert model parallelism'
            assert self.moe_token_dispatcher_type in [
                'alltoall',
                'flex',
            ], 'overlap_moe_expert_parallel_comm is supported with alltoall/flex token dispatcher'

            assert (
                self.recompute_granularity != 'full'
            ), 'disable full recomputation when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_method is None
            ), 'disable recomputation method when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_num_layers is None
            ), 'recompute_num_layers must be None when enabling overlap_moe_expert_parallel_comm'
            assert (
                "moe" not in self.recompute_modules
            ), 'disable moe in recompute_modules when enabling overlap_moe_expert_parallel_comm'

            # Check if bf16 or fp16 is used
            assert (
                self.bf16 or self.fp16
            ), 'overlap_moe_expert_parallel_comm is only supported with bf16 or fp16 model'

            assert (
                not self.moe_shared_expert_overlap
            ), 'disable moe_shared_expert_overlap when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.mtp_num_layers is None or self.mtp_num_layers == 1
            ), 'MTP layernum only supports 1 when enabling overlap_moe_expert_parallel_comm.'
            if self.mtp_num_layers == 1:
                assert self.pipeline_model_parallel_size > 1, (
                    'Pipeline model parallel size must be larger than 1 '
                    'when enabling overlap_moe_expert_parallel_comm with MTP layer.'
                )

            if self.cuda_graph_impl != "none":
                assert (
                    self.cuda_graph_impl == "transformer_engine"
                    and CudaGraphScope.moe not in self.cuda_graph_scope
                    and CudaGraphScope.mlp not in self.cuda_graph_scope
                ), (
                    'CUDA graph scope on moe and mlp is not '
                    'supported with overlap_moe_expert_parallel_comm'
                )

        # Check delay_wgrad_compute compatibility
        if self.delay_wgrad_compute:
            assert (
                self.overlap_moe_expert_parallel_comm
            ), 'overlap_moe_expert_parallel_comm must be enabled when enabling delay_wgrad_compute'
            if self.cuda_graph_impl == "transformer_engine":
                assert is_te_min_version("2.10.0"), (
                    'TE version >= 2.10.0 is required for delay_wgrad_compute with '
                    'partial cuda graph'
                )

        if self.overlap_dispatch_backward_with_experts_wgrad:
            assert not self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be disabled when enabling '
                'overlap_dispatch_backward_with_experts_wgrad.'
            )
            assert is_te_min_version(
                "2.3.0"
            ), 'TE version >= 2.3.0 is required for overlap_dispatch_backward_with_experts_wgrad'
            assert not self.delay_wgrad_compute, (
                'delay_wgrad_compute and overlap_dispatch_backward_with_experts_wgrad '
                'are mutually exclusive; use only one'
            )

        if self.ep_overlap_early_attn_memory_release:
            assert self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be enabled when enabling '
                'ep_overlap_early_attn_memory_release'
            )

        if self.context_parallel_size > 1 and self.cp_comm_type is not None:
            if isinstance(self.cp_comm_type, list):
                assert len(self.cp_comm_type) == self.num_layers, (
                    f"Length of cp_comm_type ({len(self.cp_comm_type)}) should equal to "
                    f"the total number of transformer layers ({self.num_layers})!"
                )
            else:
                assert isinstance(
                    self.cp_comm_type, str
                ), "Unsupported communication type for context parallelism!"

        assert (
            self.pipeline_model_parallel_size > 0
        ), f"Pipeline model parallel size must be larger than 0 \
            when enable --standalone-embedding-stage and --standalone-loss-stage"

        if (
            self.num_moe_experts is not None
            and self.num_moe_experts >= 32
            and not self.moe_router_dtype
        ):
            warnings.warn(
                "Using a large number of experts (e.g. >=32) without fp32 routing. "
                "Consider enabling moe_router_dtype for better numerical stability."
            )
        if self.symmetric_ar_type is not None:
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"

        if self.no_rope_freq:
            assert not self.flash_decode, "flash_decode cannot be used with no_rope."
            if isinstance(self.no_rope_freq, int):
                assert self.num_layers % self.no_rope_freq == 0, (
                    f"no_rope_freq={self.no_rope_freq} should be "
                    f"divisible by num_layers={self.num_layers}."
                )
                # Convert integer pattern to list pattern
                # e.g. no_rope=4 with num_layers=8 becomes [0,0,0,1,0,0,0,1]
                pattern = [0] * (self.no_rope_freq - 1) + [1]
                self.no_rope_freq = pattern * (self.num_layers // self.no_rope_freq)
            else:
                assert len(self.no_rope_freq) == self.num_layers, (
                    f"Length of no_rope list ({len(self.no_rope_freq)}) must match "
                    f"the number of layers ({self.num_layers})"
                )

        if self.transformer_impl == "inference_optimized":
            assert self.normalization == "RMSNorm"
            assert not self.layernorm_zero_centered_gamma
            assert not self.add_bias_linear
            assert not self.add_qkv_bias
            assert not self.use_kitchen

        if self.experimental_attention_variant == "dsa":
            assert (
                self.context_parallel_size == 1
            ), "Currently context parallelism is not supported by DSAttention!"
            assert not self.apply_rope_fusion, "RoPE fusion is not supported for DSAttention"

        if self.inference_fuse_tp_communication:
            assert self.transformer_impl == "inference_optimized", (
                "inference_fuse_tp_communication is only supported "
                "for inference_optimized transformer implementation."
            )
            assert (
                self.num_moe_experts is None
            ), "--inference-fuse-tp-communication is not supported for MoE models."

        if self.inference_disable_triton_nvls_kernels:
            assert self.transformer_impl == "inference_optimized", (
                "inference_disable_triton_nvls_kernels is only supported "
                "for inference_optimized transformer implementation."
            )

        if self.batch_invariant_mode:
            assert (
                self.attention_backend == AttnBackend.flash
            ), "Batch invariant mode only supports FlashAttention"


@dataclass
class MLATransformerConfig(TransformerConfig):
    """Configuration object for megatron-core Multi-Latent Attention (MLA) transformers.

    The initialization function has an argument for each parameter, including those in
    ModelParallelConfig. Included YaRN RoPE parameters that is fused in MLA.
    """

    multi_latent_attention: bool = True
    """Whether to use Multi-Latent Attention."""

    q_lora_rank: int = 512
    """Rank of Query tensor's low rank representation."""

    kv_lora_rank: int = 512
    """Rank of Key and Value tensors' low rank representation."""

    qk_head_dim: int = 128
    """Dimension of the head in the QK projection. q_head_dim = qk_head_dim + qk_pos_emb_head_dim"""

    qk_pos_emb_head_dim: int = 64
    """Dimension of the position embedding in the QK projection."""

    v_head_dim: int = 128
    """Dimension of the head in the V projection."""

    normalization: str = "RMSNorm"
    """Default normalization layer for MLA models is RMSNorm."""

    rope_type: str = "yarn"
    """Type of RoPE to use. Default to yarn, options are rope and yarn."""

    rotary_base: float = 10000
    """Rotary base for the rotary embeddings, used by rope and yarn."""

    rotary_percent: float = 1.0
    """Rotary percent for the rotary embeddings, used by rope."""

    rotary_scaling_factor: float = 40
    """Rotary scaling factor for the rotary embeddings, used by yarn."""

    original_max_position_embeddings: int = 4096
    """Original maximum position embeddings for the original model, used by yarn."""

    beta_fast: float = 32
    """Beta fast for YaRN RoPE, used by yarn."""

    beta_slow: float = 1
    """Beta slow for YaRN RoPE, used by yarn."""

    mscale: float = 1.0
    """Mscale for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    mscale_all_dim: float = 0.0
    """Mscale all dimensions for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    cache_mla_latents: bool = False
    """Cache the low dimensional tensors for MLA rather than full KV cache.
       This is only for the dynamic inference backend and requires that 
       Flash MLA is installed."""

    mla_down_proj_fusion: bool = False
    """Enable fused q/kv down-projection and fused input layernorm when backend supports.
       Otherwise fall back to the unfused MLA.
    """

    def __post_init__(self):
        super().__post_init__()
        if self.multi_latent_attention and self.apply_rope_fusion and self.rope_type != "yarn":
            raise ValueError("apply_rope_fusion for MLA only works with YARN RoPE.")

        if self.attention_output_gate:
            raise NotImplementedError("Output gate is not supported for MLA yet.")

        if self.cache_mla_latents:
            assert (
                self.apply_rope_fusion is False
            ), "Rope Fusion is not compatible with caching latents"
