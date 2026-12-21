# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Optional CUDA kernels for the MoE load-balancing code (qc_kernels.cu).

The library is built with nvcc the first time it is needed and loaded with ctypes. Every function
here returns None when the kernels cannot be used (CPU tensors, no nvcc, a failed build, or
MEGATRON_QC_KERNELS=0); the caller then runs its PyTorch implementation, which gives the same result.

The build lands next to this file in `_qc_kernels_build/` (or in MEGATRON_QC_KERNELS_DIR), named by
the hash of the source, so it happens once per source version; ranks that find it just load it.
"""

import ctypes
import hashlib
import os
import shutil
import socket
import subprocess
import warnings
from typing import Optional

import torch

_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qc_kernels.cu")
_library = None
_load_attempted = False


def _build_and_load():
    with open(_SOURCE, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    build_dir = os.environ.get(
        "MEGATRON_QC_KERNELS_DIR", os.path.join(os.path.dirname(_SOURCE), "_qc_kernels_build")
    )
    library_path = os.path.join(build_dir, f"libqc_kernels_{tag}.so")
    if not os.path.exists(library_path):
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        os.makedirs(build_dir, exist_ok=True)
        # Build under a name of this process, then rename: ranks may build at the same time.
        temporary = f"{library_path}.{socket.gethostname()}.{os.getpid()}.tmp"
        subprocess.run(
            [nvcc, "-O3", "-shared", "-Xcompiler", "-fPIC", "-o", temporary, _SOURCE],
            check=True,
            capture_output=True,
            timeout=600,
        )
        os.replace(temporary, library_path)
    library = ctypes.CDLL(library_path)
    library.qc_bf16_byte_counts.restype = ctypes.c_int
    library.qc_bf16_byte_counts.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    void_p, int64 = ctypes.c_void_p, ctypes.c_int64
    library.qc_select_high_byte.restype = ctypes.c_int
    library.qc_select_high_byte.argtypes = [void_p, int64, void_p, void_p, void_p, void_p]
    library.qc_select_low_value.restype = ctypes.c_int
    library.qc_select_low_value.argtypes = [void_p, int64, void_p, void_p, void_p, void_p]
    library.qc_xlogx_row_sums.restype = ctypes.c_int
    library.qc_xlogx_row_sums.argtypes = [void_p, int64, int64, ctypes.c_float, void_p, void_p]
    library.qc_column_tile_sums.restype = ctypes.c_int
    library.qc_column_tile_sums.argtypes = [void_p, int64, int64, void_p, void_p]
    library.qc_topk_indices.restype = ctypes.c_int
    library.qc_topk_indices.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    library.qc_window.restype = ctypes.c_int
    library.qc_window.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    library.qc_bf16_byte_counts_offset.restype = ctypes.c_int
    library.qc_bf16_byte_counts_offset.argtypes = [
        void_p, int64, int64, void_p, void_p, void_p, void_p
    ]
    library.qc_qb_alpha.restype = ctypes.c_int
    library.qc_qb_alpha.argtypes = [void_p, int64, int64, void_p, ctypes.c_int, void_p, void_p, void_p]
    library.qc_window_grad.restype = ctypes.c_int
    library.qc_window_grad.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return library


def _load():
    global _library, _load_attempted
    if not _load_attempted:
        _load_attempted = True
        if os.environ.get("MEGATRON_QC_KERNELS", "1") != "0":
            try:
                _library = _build_and_load()
            except Exception as error:  # no nvcc, read-only tree, compile error, ...
                detail = getattr(error, "stderr", b"") or b""
                warnings.warn(
                    "MoE load-balancing CUDA kernels are unavailable, using the PyTorch "
                    f"implementations: {error!r} {detail[-500:]!r}"
                )
    return _library


def available() -> bool:
    """Whether the kernel library is loaded (building it if needed)."""
    return _load() is not None


def bf16_byte_counts(
    values: torch.Tensor,
    raw_high_byte: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.int64,
    row_offset: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Per-column counts of one byte of the bfloat16 bit pattern of [rows, cols] float32 values.

    Without `raw_high_byte`: the high byte of every value. With it ([cols], 0..255): the low byte
    of the values whose high byte equals their column's `raw_high_byte`. Bytes are those of the
    raw bit pattern (not of the order key). With `row_offset` ([rows] float32) the values counted
    are values[row, col] - row_offset[row], the float32 differences torch computes, without
    materializing them. Returns [cols, 256] counts of `dtype` (int64, or int32 as the kernel
    writes them), or None if the kernels are unavailable for this tensor.
    """
    if not values.is_cuda or values.dtype != torch.float32 or values.dim() != 2:
        return None
    if row_offset is not None and (
        not row_offset.is_cuda or row_offset.dtype != torch.float32 or row_offset.numel() != values.size(0)
    ):
        return None
    library = _load()
    if library is None:
        return None
    values = values.contiguous()
    rows, cols = values.shape
    counts = torch.zeros(cols * 256, dtype=torch.int32, device=values.device)
    wanted = None
    if raw_high_byte is not None:
        wanted = raw_high_byte.to(device=values.device, dtype=torch.uint8).contiguous()
    with torch.cuda.device(values.device):
        if row_offset is None:
            error = library.qc_bf16_byte_counts(
                values.data_ptr(),
                rows,
                cols,
                None if wanted is None else wanted.data_ptr(),
                counts.data_ptr(),
                torch.cuda.current_stream(values.device).cuda_stream,
            )
        else:
            offset = row_offset.reshape(-1).contiguous()
            error = library.qc_bf16_byte_counts_offset(
                values.data_ptr(),
                rows,
                cols,
                offset.data_ptr(),
                None if wanted is None else wanted.data_ptr(),
                counts.data_ptr(),
                _stream(values.device),
            )
    if error != 0:
        raise RuntimeError(f"qc_bf16_byte_counts failed with CUDA error {error}")
    return counts.view(cols, 256).to(dtype)


def select_high_byte(
    counts: torch.Tensor, kth: torch.Tensor
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Exact quantile, first radix step: for [cols, 256] int32 high-byte counts in raw order and
    the 1-based ranks `kth` ([cols] int64), the raw high byte of each column's kth-smallest value
    in order-key order ([cols] uint8) and the rank left inside that byte's bin ([cols] int64).
    The same selection as `_select_bin` on the key-ordered counts. None if unavailable."""
    if not counts.is_cuda or counts.dtype != torch.int32 or kth.dtype != torch.int64:
        return None
    library = _load()
    if library is None:
        return None
    counts = counts.contiguous()
    kth = kth.contiguous()
    cols = counts.size(0)
    raw_high = torch.empty(cols, dtype=torch.uint8, device=counts.device)
    kth_in_bin = torch.empty(cols, dtype=torch.int64, device=counts.device)
    with torch.cuda.device(counts.device):
        error = library.qc_select_high_byte(
            counts.data_ptr(),
            cols,
            kth.data_ptr(),
            raw_high.data_ptr(),
            kth_in_bin.data_ptr(),
            _stream(counts.device),
        )
    if error != 0:
        raise RuntimeError(f"qc_select_high_byte failed with CUDA error {error}")
    return raw_high, kth_in_bin


def select_low_value(
    counts: torch.Tensor, raw_high_byte: torch.Tensor, kth_in_bin: torch.Tensor
) -> Optional[torch.Tensor]:
    """Exact quantile, second radix step: for [cols, 256] int32 low-byte counts in raw order (of
    the values with high byte `raw_high_byte`) and the rank inside that bin, each column's
    kth-smallest bfloat16 value as float32 ([cols]). None if unavailable."""
    if (
        not counts.is_cuda
        or counts.dtype != torch.int32
        or raw_high_byte.dtype != torch.uint8
        or kth_in_bin.dtype != torch.int64
    ):
        return None
    library = _load()
    if library is None:
        return None
    counts = counts.contiguous()
    raw_high_byte = raw_high_byte.contiguous()
    kth_in_bin = kth_in_bin.contiguous()
    cols = counts.size(0)
    value = torch.empty(cols, dtype=torch.float32, device=counts.device)
    with torch.cuda.device(counts.device):
        error = library.qc_select_low_value(
            counts.data_ptr(),
            cols,
            raw_high_byte.data_ptr(),
            kth_in_bin.data_ptr(),
            value.data_ptr(),
            _stream(counts.device),
        )
    if error != 0:
        raise RuntimeError(f"qc_select_low_value failed with CUDA error {error}")
    return value


def xlogx_row_sums_and_column_sums(
    scores: torch.Tensor, eps: float
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """For [rows, cols] float32 `scores`: (sum over columns of s * log(s + eps) per row [rows],
    sum over rows per column [cols]), each in one pass, as float32. The float32 terms are added in
    float64 in a fixed order, which is not torch.sum's order: the results are reproducible and
    agree with the PyTorch expressions up to float32 rounding. None if unavailable."""
    if not scores.is_cuda or scores.dtype != torch.float32 or scores.dim() != 2:
        return None
    library = _load()
    if library is None:
        return None
    scores = scores.contiguous()
    rows, cols = scores.shape
    row_sums = torch.empty(rows, dtype=torch.float32, device=scores.device)
    tiles = (rows + 1023) // 1024  # kRowsPerBlock in qc_kernels.cu
    tile_sums = torch.empty((tiles, cols), dtype=torch.float64, device=scores.device)
    with torch.cuda.device(scores.device):
        error = library.qc_xlogx_row_sums(
            scores.data_ptr(), rows, cols, eps, row_sums.data_ptr(), _stream(scores.device)
        )
        if error == 0:
            error = library.qc_column_tile_sums(
                scores.data_ptr(), rows, cols, tile_sums.data_ptr(), _stream(scores.device)
            )
    if error != 0:
        raise RuntimeError(f"router score sums failed with CUDA error {error}")
    return row_sums, tile_sums.sum(dim=0).to(torch.float32)


TOPK_MAX = 16  # kTopkMax in qc_kernels.cu


def _stream(device: torch.device):
    return torch.cuda.current_stream(device).cuda_stream


def topk_indices(values: torch.Tensor, k: int) -> Optional[torch.Tensor]:
    """[rows, k] int64 indices of each row's k largest values of [rows, cols] float32 `values`,
    largest first; among equal values the lower index comes first (torch.topk leaves that order
    unspecified). None if the kernels are unavailable for this tensor or k."""
    if (
        not values.is_cuda
        or values.dtype != torch.float32
        or values.dim() != 2
        or not 1 <= k <= min(TOPK_MAX, values.size(1))
    ):
        return None
    library = _load()
    if library is None:
        return None
    values = values.contiguous()
    rows, cols = values.shape
    indices = torch.empty((rows, k), dtype=torch.int64, device=values.device)
    with torch.cuda.device(values.device):
        error = library.qc_topk_indices(
            values.data_ptr(), rows, cols, k, indices.data_ptr(), _stream(values.device)
        )
    if error != 0:
        raise RuntimeError(f"qc_topk_indices failed with CUDA error {error}")
    return indices


QB_ALPHA_KK_MAX = 9  # the largest k + 1 qc_qb_alpha is instantiated for


def qb_alpha(
    values: torch.Tensor, beta: torch.Tensor, kk: int, with_indices: bool = False
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Quantile balancing's dual step on [rows, cols] float32 scores and their [cols] bias: each
    row's kk-th largest value of values - beta ([rows] float32, the value of
    (values - beta).topk(kk).values[:, -1]) and, with `with_indices`, the columns of its kk - 1
    largest ([rows, kk - 1] int64, largest first; among equal values the lower column first, where
    torch.topk leaves the order unspecified). One read of `values`, no temporaries. None if the
    kernels are unavailable for these tensors or kk."""
    if (
        not values.is_cuda
        or values.dtype != torch.float32
        or values.dim() != 2
        or not 2 <= kk <= min(QB_ALPHA_KK_MAX, values.size(1))
    ):
        return None
    library = _load()
    if library is None:
        return None
    values = values.contiguous()
    rows, cols = values.shape
    bias = beta.to(device=values.device, dtype=torch.float32).reshape(-1).contiguous()
    alpha = torch.empty(rows, dtype=torch.float32, device=values.device)
    indices = (
        torch.empty((rows, kk - 1), dtype=torch.int64, device=values.device)
        if with_indices
        else None
    )
    with torch.cuda.device(values.device):
        error = library.qc_qb_alpha(
            values.data_ptr(),
            rows,
            cols,
            bias.data_ptr(),
            kk,
            alpha.data_ptr(),
            None if indices is None else indices.data_ptr(),
            _stream(values.device),
        )
    if error != 0:
        raise RuntimeError(f"qc_qb_alpha failed with error {error}")
    return alpha, indices


def qc_window(
    margin: torch.Tensor, delta_bias: torch.Tensor
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Quantile correction's plain window for [rows, cols] float32 margins and [cols] delta_b:
    (window [rows, cols] bool, window size per column [cols] int64). The window is
    ((margin + delta_b > 0) != (margin > 0)) & (delta_b != 0). None if unavailable."""
    if not margin.is_cuda or margin.dtype != torch.float32 or margin.dim() != 2:
        return None
    library = _load()
    if library is None:
        return None
    margin = margin.contiguous()
    rows, cols = margin.shape
    delta = delta_bias.to(device=margin.device, dtype=torch.float32).contiguous()
    window = torch.empty((rows, cols), dtype=torch.bool, device=margin.device)
    counts = torch.zeros(cols, dtype=torch.int32, device=margin.device)
    with torch.cuda.device(margin.device):
        error = library.qc_window(
            margin.data_ptr(),
            rows,
            cols,
            delta.data_ptr(),
            window.data_ptr(),
            counts.data_ptr(),
            _stream(margin.device),
        )
    if error != 0:
        raise RuntimeError(f"qc_window failed with CUDA error {error}")
    return window, counts.to(torch.int64)


def qc_window_grad(
    window: torch.Tensor, grad_output: torch.Tensor, height: torch.Tensor
) -> Optional[torch.Tensor]:
    """grad_output[col] * (window[row, col] * height[col]) as [rows, cols] float32, for a bool
    window and float32 [cols] vectors. None if unavailable."""
    if (
        not window.is_cuda
        or window.dtype != torch.bool
        or window.dim() != 2
        or grad_output.dtype != torch.float32
        or height.dtype != torch.float32
    ):
        return None
    library = _load()
    if library is None:
        return None
    window = window.contiguous()
    rows, cols = window.shape
    upstream = grad_output.contiguous()
    height = height.contiguous()
    grad = torch.empty((rows, cols), dtype=torch.float32, device=window.device)
    with torch.cuda.device(window.device):
        error = library.qc_window_grad(
            window.data_ptr(),
            rows,
            cols,
            upstream.data_ptr(),
            height.data_ptr(),
            grad.data_ptr(),
            _stream(window.device),
        )
    if error != 0:
        raise RuntimeError(f"qc_window_grad failed with CUDA error {error}")
    return grad
