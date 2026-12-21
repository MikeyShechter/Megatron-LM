// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// CUDA kernels for the MoE load-balancing code. Built with nvcc on first use and called through
// ctypes by qc_kernels.py; every kernel has a PyTorch implementation with the same result, used
// when the library is unavailable.
//
// - Per-expert byte histograms of bfloat16-rounded values: the two counting passes of the exact
//   global quantile (EQB / quantile correction's delta_b), without temporaries; also of values
//   minus a per-row offset (quantile balancing's margins scores - alpha, never materialized).
// - The quantile's bin selection on those counts.
// - Row-wise top-k indices for small k.
// - Quantile balancing's dual step: each row's (k+1)-th largest of scores - bias, with the top-k.
// - Quantile correction's STE window with its per-expert sizes, and the window STE's backward.
// - Row sums of s * log(s + eps) and column sums of the normalized scores (router metrics).

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

const int kColsPerBlock = 32;  // one column (expert) per thread, one warp per block
const int kRowsPerBlock = 1024;  // per-thread counters are uint16: must stay below 65536

// float32 -> bfloat16 bit pattern, round to nearest even: c10::detail::round_to_nearest_even.
__device__ __forceinline__ uint32_t bf16_bits(float value) {
    const uint32_t u = __float_as_uint(value);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0u;  // NaN
    }
    return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
}

// counts[col * 256 + b] += number of rows whose value in column `col` has
//   high byte b                                  (raw_high == nullptr)
//   low byte b, among those with high byte raw_high[col]   (otherwise)
// of its bfloat16 bit pattern. Each thread owns one column of the block's tile and a private
// 256-bin histogram in shared memory; only the merge into `counts` is atomic.
__global__ void bf16_byte_counts_kernel(
    const float* __restrict__ values,
    const int64_t rows,
    const int64_t cols,
    const uint8_t* __restrict__ raw_high,
    int32_t* __restrict__ counts) {
    __shared__ uint16_t histogram[kColsPerBlock * 256];
    uint16_t* mine = histogram + threadIdx.x * 256;
    for (int b = 0; b < 256; ++b) {
        mine[b] = 0;
    }
    const int64_t col = (int64_t)blockIdx.x * kColsPerBlock + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int64_t row_begin = (int64_t)blockIdx.y * kRowsPerBlock;
    const int64_t row_end = row_begin + kRowsPerBlock < rows ? row_begin + kRowsPerBlock : rows;
    const float* p = values + row_begin * cols + col;
    if (raw_high == nullptr) {
        for (int64_t row = row_begin; row < row_end; ++row, p += cols) {
            mine[bf16_bits(*p) >> 8]++;
        }
    } else {
        const uint32_t wanted = raw_high[col];
        for (int64_t row = row_begin; row < row_end; ++row, p += cols) {
            const uint32_t bits = bf16_bits(*p);
            if ((bits >> 8) == wanted) {
                mine[bits & 0xffu]++;
            }
        }
    }
    int32_t* out = counts + col * 256;
    for (int b = 0; b < 256; ++b) {
        if (mine[b] != 0) {
            atomicAdd(out + b, (int32_t)mine[b]);
        }
    }
}

// The same counts for the values values[row, col] - row_offset[row] (float32 differences, as torch
// computes values - row_offset[:, None]), without materializing them: quantile balancing's margins
// scores - alpha.
__global__ void bf16_byte_counts_offset_kernel(
    const float* __restrict__ values,
    const int64_t rows,
    const int64_t cols,
    const float* __restrict__ row_offset,
    const uint8_t* __restrict__ raw_high,
    int32_t* __restrict__ counts) {
    __shared__ uint16_t histogram[kColsPerBlock * 256];
    uint16_t* mine = histogram + threadIdx.x * 256;
    for (int b = 0; b < 256; ++b) {
        mine[b] = 0;
    }
    const int64_t col = (int64_t)blockIdx.x * kColsPerBlock + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int64_t row_begin = (int64_t)blockIdx.y * kRowsPerBlock;
    const int64_t row_end = row_begin + kRowsPerBlock < rows ? row_begin + kRowsPerBlock : rows;
    const float* p = values + row_begin * cols + col;
    if (raw_high == nullptr) {
        for (int64_t row = row_begin; row < row_end; ++row, p += cols) {
            mine[bf16_bits(*p - row_offset[row]) >> 8]++;
        }
    } else {
        const uint32_t wanted = raw_high[col];
        for (int64_t row = row_begin; row < row_end; ++row, p += cols) {
            const uint32_t bits = bf16_bits(*p - row_offset[row]);
            if ((bits >> 8) == wanted) {
                mine[bits & 0xffu]++;
            }
        }
    }
    int32_t* out = counts + col * 256;
    for (int b = 0; b < 256; ++b) {
        if (mine[b] != 0) {
            atomicAdd(out + b, (int32_t)mine[b]);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Row-wise top-k indices for small k: indices[row * k + i] is the column of the row's i-th largest
// value; among equal values the lower column comes first. One warp per row: every thread keeps the
// k best of its columns (col = thread, thread + 32, ...), then each of the 32 * k candidates takes
// as its position the number of candidates that beat it.
const int kTopkMax = 16;

__device__ __forceinline__ bool beats(float value, int32_t index, float other, int32_t other_index) {
    return value > other || (value == other && index < other_index);
}

__global__ void topk_indices_kernel(
    const float* __restrict__ values,
    const int64_t cols,
    const int k,
    int64_t* __restrict__ indices) {
    __shared__ float candidate_value[32 * kTopkMax];
    __shared__ int32_t candidate_index[32 * kTopkMax];
    const float* p = values + (int64_t)blockIdx.x * cols;
    float best_value[kTopkMax];
    int32_t best_index[kTopkMax];
    int count = 0;
    for (int64_t col = threadIdx.x; col < cols; col += 32) {
        const float value = p[col];
        if (count < k || value > best_value[k - 1]) {
            // Columns grow within a thread, so an equal value never moves ahead of an earlier one.
            int position = count < k ? count : k - 1;
            while (position > 0 && value > best_value[position - 1]) {
                best_value[position] = best_value[position - 1];
                best_index[position] = best_index[position - 1];
                --position;
            }
            best_value[position] = value;
            best_index[position] = (int32_t)col;
            if (count < k) {
                ++count;
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        const bool filled = i < count;
        candidate_value[threadIdx.x * k + i] = filled ? best_value[i] : -__int_as_float(0x7f800000);
        candidate_index[threadIdx.x * k + i] = filled ? best_index[i] : 0x7fffffff;
    }
    __syncthreads();
    int64_t* out = indices + (int64_t)blockIdx.x * k;
    for (int i = 0; i < count; ++i) {
        const float value = best_value[i];
        const int32_t index = best_index[i];
        int rank = 0;
        for (int j = 0; j < 32 * k; ++j) {
            rank += beats(candidate_value[j], candidate_index[j], value, index) ? 1 : 0;
        }
        if (rank < k) {
            out[rank] = index;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Quantile balancing's dual step: for each row, the KK largest values of values[row, :] - beta
// (float32 differences, as torch computes values - beta). alpha[row] is the KK-th largest, and, if
// `indices` is given, indices[row * (KK - 1) + i] is the column of the i-th largest, i < KK - 1
// (among equal values the lower column first). alpha is the value of
// (values - beta).topk(KK).values[:, -1]; only the order of equal values can differ from torch.topk.
// One warp per row: every thread keeps the KK best of its columns (col = lane, lane + 32, ...) in
// registers, then each of the 32 * KK candidates takes as its rank the number of candidates that
// beat it.
const int kAlphaRowsPerBlock = 4;

template <int KK>
__global__ void qb_alpha_kernel(
    const float* __restrict__ values,
    const int64_t rows,
    const int64_t cols,
    const float* __restrict__ beta,
    float* __restrict__ alpha,
    int64_t* __restrict__ indices) {
    __shared__ float candidate_value[kAlphaRowsPerBlock * 32 * KK];
    __shared__ int32_t candidate_index[kAlphaRowsPerBlock * 32 * KK];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t row = (int64_t)blockIdx.x * kAlphaRowsPerBlock + warp;
    if (row >= rows) {
        return;
    }
    const float* p = values + row * cols;
    float best_value[KK];
    int32_t best_index[KK];
#pragma unroll
    for (int i = 0; i < KK; ++i) {
        best_value[i] = -__int_as_float(0x7f800000);
        best_index[i] = 0x7fffffff;
    }
    for (int64_t col = lane; col < cols; col += 32) {
        const float value = p[col] - beta[col];
        if (value > best_value[KK - 1]) {
            // Sorted insert; columns grow within a thread, so an equal value stays behind.
            const int32_t index = (int32_t)col;
#pragma unroll
            for (int i = KK - 1; i > 0; --i) {
                if (value > best_value[i - 1]) {
                    best_value[i] = best_value[i - 1];
                    best_index[i] = best_index[i - 1];
                } else if (value > best_value[i]) {
                    best_value[i] = value;
                    best_index[i] = index;
                }
            }
            if (value > best_value[0]) {
                best_value[0] = value;
                best_index[0] = index;
            }
        }
    }
    float* my_value = candidate_value + warp * 32 * KK;
    int32_t* my_index = candidate_index + warp * 32 * KK;
#pragma unroll
    for (int i = 0; i < KK; ++i) {
        my_value[lane * KK + i] = best_value[i];
        my_index[lane * KK + i] = best_index[i];
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < KK; ++i) {
        if (best_index[i] == 0x7fffffff) {
            break;
        }
        const float value = best_value[i];
        const int32_t index = best_index[i];
        int rank = 0;
        for (int j = 0; j < 32 * KK; ++j) {
            rank += beats(my_value[j], my_index[j], value, index) ? 1 : 0;
        }
        if (rank == KK - 1) {
            alpha[row] = value;
        } else if (indices != nullptr && rank < KK - 1) {
            indices[row * (KK - 1) + rank] = index;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Quantile correction's plain window: pair (row, col) is in it when adding delta_bias[col] to its
// margin changes the sign test margin > 0, and delta_bias[col] != 0. Writes the window (one byte
// per pair, 0 or 1) and adds each column's window size to counts[col]. Column tiles as above.
__global__ void qc_window_kernel(
    const float* __restrict__ margin,
    const int64_t rows,
    const int64_t cols,
    const float* __restrict__ delta_bias,
    uint8_t* __restrict__ window,
    int32_t* __restrict__ counts) {
    const int64_t col = (int64_t)blockIdx.x * kColsPerBlock + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int64_t row_begin = (int64_t)blockIdx.y * kRowsPerBlock;
    const int64_t row_end = row_begin + kRowsPerBlock < rows ? row_begin + kRowsPerBlock : rows;
    const float delta = delta_bias[col];
    const bool active = delta != 0.0f;
    const float* p = margin + row_begin * cols + col;
    uint8_t* w = window + row_begin * cols + col;
    int32_t count = 0;
    for (int64_t row = row_begin; row < row_end; ++row, p += cols, w += cols) {
        const float m = *p;
        const bool inside = active && (((m + delta) > 0.0f) != (m > 0.0f));
        *w = inside ? 1 : 0;
        count += inside ? 1 : 0;
    }
    if (count != 0) {
        atomicAdd(counts + col, count);
    }
}

// The window STE's backward: grad[row, col] = grad_output[col] * (window[row, col] * height[col]),
// with the two float32 products taken in that order, as the PyTorch expression takes them.
__global__ void qc_window_grad_kernel(
    const uint8_t* __restrict__ window,
    const int64_t rows,
    const int64_t cols,
    const float* __restrict__ grad_output,
    const float* __restrict__ height,
    float* __restrict__ grad) {
    const int64_t col = (int64_t)blockIdx.x * kColsPerBlock + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int64_t row_begin = (int64_t)blockIdx.y * kRowsPerBlock;
    const int64_t row_end = row_begin + kRowsPerBlock < rows ? row_begin + kRowsPerBlock : rows;
    const float upstream = grad_output[col];
    const float h = height[col];
    const uint8_t* w = window + row_begin * cols + col;
    float* g = grad + row_begin * cols + col;
    for (int64_t row = row_begin; row < row_end; ++row, w += cols, g += cols) {
        const float ste = (*w ? 1.0f : 0.0f) * h;
        *g = upstream * ste;
    }
}

// ---------------------------------------------------------------------------------------------
// Bin selection of the exact quantile, on byte counts in raw (bit pattern) order. In order-key
// order the high bytes run 255, 254, ..., 128 (negative values, most negative first), then
// 0, 1, ..., 127; the low bytes of a negative value run backwards. Each expert takes the first bin
// whose cumulative count reaches its rank kth (the last bin if none does), as searchsorted on the
// cumulative counts does, and the rank left inside that bin.
__global__ void select_high_byte_kernel(
    const int32_t* __restrict__ counts,
    const int64_t cols,
    const int64_t* __restrict__ kth,
    uint8_t* __restrict__ raw_high,
    int64_t* __restrict__ kth_in_bin) {
    const int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int32_t* c = counts + col * 256;
    const int64_t rank = kth[col];
    int64_t cumulative = 0;
    int64_t before = 0;
    int selected = 255;
    bool found = false;
    for (int key = 0; key < 256; ++key) {
        const int64_t n = c[key < 128 ? 255 - key : key - 128];
        if (!found && cumulative + n >= rank) {
            selected = key;
            before = cumulative;
            found = true;
        }
        cumulative += n;
    }
    if (!found) {
        before = cumulative - c[127];  // key 255 is raw byte 127
    }
    raw_high[col] = (uint8_t)(selected < 128 ? 255 - selected : selected - 128);
    kth_in_bin[col] = rank - before;
}

// The same selection among the low bytes of the values whose high byte is raw_high[col], and the
// selected value itself: the float32 whose bfloat16 bit pattern is (raw_high, selected low byte).
__global__ void select_low_value_kernel(
    const int32_t* __restrict__ counts,
    const int64_t cols,
    const uint8_t* __restrict__ raw_high,
    const int64_t* __restrict__ kth_in_bin,
    float* __restrict__ value) {
    const int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int32_t* c = counts + col * 256;
    const uint32_t high = raw_high[col];
    const bool negative = high >= 128u;
    const int64_t rank = kth_in_bin[col];
    int64_t cumulative = 0;
    int selected = 255;
    bool found = false;
    for (int key = 0; key < 256; ++key) {
        const int64_t n = c[negative ? 255 - key : key];
        if (!found && cumulative + n >= rank) {
            selected = key;
            found = true;
        }
        cumulative += n;
    }
    const uint32_t low = (uint32_t)(negative ? 255 - selected : selected);
    value[col] = __uint_as_float(((high << 8) | low) << 16);
}

// ---------------------------------------------------------------------------------------------
// Router metrics on the normalized scores, one pass each. The float32 terms are added in float64
// in a fixed order, so the sums are reproducible and within a rounding of the exact sum.
// Row sums of s * log(s + eps): one warp per row, each thread sums its columns (thread,
// thread + 32, ...) in order, then the 32 partial sums are added in thread order.
__global__ void xlogx_row_sums_kernel(
    const float* __restrict__ scores,
    const int64_t cols,
    const float eps,
    float* __restrict__ row_sums) {
    __shared__ double partial[32];
    const float* p = scores + (int64_t)blockIdx.x * cols;
    double sum = 0.0;
    for (int64_t col = threadIdx.x; col < cols; col += 32) {
        const float s = p[col];
        const float term = s * logf(s + eps);
        sum += (double)term;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double total = 0.0;
        for (int i = 0; i < 32; ++i) {
            total += partial[i];
        }
        row_sums[blockIdx.x] = (float)total;
    }
}

// Column sums over tiles of kRowsPerBlock rows: tile_sums[tile * cols + col]. The caller adds the
// tiles. Each thread owns one column and adds its rows in order.
__global__ void column_tile_sums_kernel(
    const float* __restrict__ scores,
    const int64_t rows,
    const int64_t cols,
    double* __restrict__ tile_sums) {
    const int64_t col = (int64_t)blockIdx.x * kColsPerBlock + threadIdx.x;
    if (col >= cols) {
        return;
    }
    const int64_t row_begin = (int64_t)blockIdx.y * kRowsPerBlock;
    const int64_t row_end = row_begin + kRowsPerBlock < rows ? row_begin + kRowsPerBlock : rows;
    const float* p = scores + row_begin * cols + col;
    double sum = 0.0;
    for (int64_t row = row_begin; row < row_end; ++row, p += cols) {
        sum += (double)*p;
    }
    tile_sums[(int64_t)blockIdx.y * cols + col] = sum;
}

}  // namespace

extern "C" {

// counts: [cols * 256] int32 in raw byte order; kth: [cols] int64. Outputs: raw_high [cols] bytes,
// kth_in_bin [cols] int64.
int qc_select_high_byte(
    const int32_t* counts,
    int64_t cols,
    const int64_t* kth,
    uint8_t* raw_high,
    int64_t* kth_in_bin,
    void* stream) {
    if (cols <= 0) {
        return 0;
    }
    select_high_byte_kernel<<<(unsigned)((cols + 127) / 128), 128, 0, (cudaStream_t)stream>>>(
        counts, cols, kth, raw_high, kth_in_bin);
    return (int)cudaGetLastError();
}

// counts: [cols * 256] int32 low-byte counts in raw order; value: [cols] float32.
int qc_select_low_value(
    const int32_t* counts,
    int64_t cols,
    const uint8_t* raw_high,
    const int64_t* kth_in_bin,
    float* value,
    void* stream) {
    if (cols <= 0) {
        return 0;
    }
    select_low_value_kernel<<<(unsigned)((cols + 127) / 128), 128, 0, (cudaStream_t)stream>>>(
        counts, cols, raw_high, kth_in_bin, value);
    return (int)cudaGetLastError();
}

// scores: [rows, cols] float32. row_sums: [rows] float32 = sum over cols of s * log(s + eps).
int qc_xlogx_row_sums(const float* scores, int64_t rows, int64_t cols, float eps, float* row_sums, void* stream) {
    if (rows <= 0) {
        return 0;
    }
    xlogx_row_sums_kernel<<<(unsigned)rows, 32, 0, (cudaStream_t)stream>>>(scores, cols, eps, row_sums);
    return (int)cudaGetLastError();
}

// scores: [rows, cols] float32. tile_sums: [ceil(rows / 1024) * cols] float64.
int qc_column_tile_sums(const float* scores, int64_t rows, int64_t cols, double* tile_sums, void* stream) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    const dim3 grid(
        (unsigned)((cols + kColsPerBlock - 1) / kColsPerBlock),
        (unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock));
    column_tile_sums_kernel<<<grid, kColsPerBlock, 0, (cudaStream_t)stream>>>(scores, rows, cols, tile_sums);
    return (int)cudaGetLastError();
}

// values: [rows, cols] float32, contiguous; 1 <= k <= 16, k <= cols. indices: [rows * k] int64.
int qc_topk_indices(const float* values, int64_t rows, int64_t cols, int k, int64_t* indices, void* stream) {
    if (rows <= 0) {
        return 0;
    }
    topk_indices_kernel<<<(unsigned)rows, 32, 0, (cudaStream_t)stream>>>(values, cols, k, indices);
    return (int)cudaGetLastError();
}

// margin: [rows, cols] float32; delta_bias: [cols] float32; window: [rows * cols] bytes;
// counts: [cols] int32, zeroed by the caller.
int qc_window(
    const float* margin,
    int64_t rows,
    int64_t cols,
    const float* delta_bias,
    uint8_t* window,
    int32_t* counts,
    void* stream) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    const dim3 grid(
        (unsigned)((cols + kColsPerBlock - 1) / kColsPerBlock),
        (unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock));
    qc_window_kernel<<<grid, kColsPerBlock, 0, (cudaStream_t)stream>>>(
        margin, rows, cols, delta_bias, window, counts);
    return (int)cudaGetLastError();
}

// window: [rows * cols] bytes; grad_output, height: [cols] float32; grad: [rows * cols] float32.
int qc_window_grad(
    const uint8_t* window,
    int64_t rows,
    int64_t cols,
    const float* grad_output,
    const float* height,
    float* grad,
    void* stream) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    const dim3 grid(
        (unsigned)((cols + kColsPerBlock - 1) / kColsPerBlock),
        (unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock));
    qc_window_grad_kernel<<<grid, kColsPerBlock, 0, (cudaStream_t)stream>>>(
        window, rows, cols, grad_output, height, grad);
    return (int)cudaGetLastError();
}

// values: [rows, cols] float32, contiguous. raw_high: [cols] uint8 or null. counts: [cols * 256]
// int32, zeroed by the caller. Returns the CUDA error code of the launch (0 on success).
int qc_bf16_byte_counts(
    const float* values,
    int64_t rows,
    int64_t cols,
    const uint8_t* raw_high,
    int32_t* counts,
    void* stream) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    const dim3 grid(
        (unsigned)((cols + kColsPerBlock - 1) / kColsPerBlock),
        (unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock));
    bf16_byte_counts_kernel<<<grid, kColsPerBlock, 0, (cudaStream_t)stream>>>(
        values, rows, cols, raw_high, counts);
    return (int)cudaGetLastError();
}


// values: [rows, cols] float32, contiguous; row_offset: [rows] float32. The counts of
// qc_bf16_byte_counts for the values values[row, col] - row_offset[row].
int qc_bf16_byte_counts_offset(
    const float* values,
    int64_t rows,
    int64_t cols,
    const float* row_offset,
    const uint8_t* raw_high,
    int32_t* counts,
    void* stream) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    const dim3 grid(
        (unsigned)((cols + kColsPerBlock - 1) / kColsPerBlock),
        (unsigned)((rows + kRowsPerBlock - 1) / kRowsPerBlock));
    bf16_byte_counts_offset_kernel<<<grid, kColsPerBlock, 0, (cudaStream_t)stream>>>(
        values, rows, cols, row_offset, raw_high, counts);
    return (int)cudaGetLastError();
}

// values: [rows, cols] float32, contiguous; beta: [cols] float32; 2 <= kk <= 9, kk <= cols.
// alpha: [rows] float32; indices: [rows * (kk - 1)] int64 or null. Returns -1 for an unsupported kk.
int qc_qb_alpha(
    const float* values,
    int64_t rows,
    int64_t cols,
    const float* beta,
    int kk,
    float* alpha,
    int64_t* indices,
    void* stream) {
    if (rows <= 0) {
        return 0;
    }
    const unsigned blocks = (unsigned)((rows + kAlphaRowsPerBlock - 1) / kAlphaRowsPerBlock);
    const unsigned threads = 32 * kAlphaRowsPerBlock;
    const cudaStream_t s = (cudaStream_t)stream;
    switch (kk) {
        case 2: qb_alpha_kernel<2><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 3: qb_alpha_kernel<3><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 4: qb_alpha_kernel<4><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 5: qb_alpha_kernel<5><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 6: qb_alpha_kernel<6><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 7: qb_alpha_kernel<7><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 8: qb_alpha_kernel<8><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        case 9: qb_alpha_kernel<9><<<blocks, threads, 0, s>>>(values, rows, cols, beta, alpha, indices); break;
        default: return -1;
    }
    return (int)cudaGetLastError();
}

}  // extern "C"
