// =============================================================================
//  flash_attention.cuh
//
//  Shared declarations, configuration, and small utilities used across the
//  project. Kept header-only and dependency-free so every translation unit
//  agrees on the problem shape and the launch entry points.
// =============================================================================
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
//  Error checking
//
//  Every CUDA API call can fail silently if you forget to inspect its return
//  code. CUDA_CHECK wraps a call, prints a readable message, and aborts so we
//  never run benchmarks on top of a broken launch.
// -----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s:%d: '%s'\n", __FILE__,         \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// -----------------------------------------------------------------------------
//  Problem description
//
//  We use the standard multi-head attention layout. Tensors are laid out
//  contiguously as [batch, heads, seq_len, head_dim] in row-major order, which
//  means the head_dim axis is the fastest moving. This is the natural layout
//  for streaming a query/key/value row into shared memory.
// -----------------------------------------------------------------------------
struct AttentionShape {
    int batch;     // number of sequences in the batch
    int heads;     // number of attention heads
    int seq_len;   // sequence length (queries == keys == values here)
    int head_dim;  // per-head feature dimension

    // Total number of (q or k or v) vectors across the whole tensor.
    long long num_vectors() const {
        return (long long)batch * heads * seq_len;
    }

    // Total number of scalar elements in a Q/K/V/O tensor.
    long long num_elements() const {
        return num_vectors() * head_dim;
    }
};

// -----------------------------------------------------------------------------
//  Tiling configuration for the FlashAttention kernel.
//
//  BLOCK_M : number of query rows handled by one thread block (the "outer"
//            loop tile). One thread is responsible for one query row.
//  BLOCK_N : number of key/value rows streamed per inner iteration (the tile
//            that lives in shared memory at any moment).
//  MAX_HEAD_DIM : compile-time upper bound on head_dim so per-row accumulators
//            can live in registers / fixed-size shared memory.
// -----------------------------------------------------------------------------
constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int MAX_HEAD_DIM = 128;

// -----------------------------------------------------------------------------
//  Kernel launch entry points (defined in their respective .cu files).
//  All pointers are device pointers. `scale` is the 1/sqrt(head_dim) factor
//  applied to the raw QK^T scores before softmax.
// -----------------------------------------------------------------------------

// Naive baseline: materializes the full score matrix in global memory.
void launch_attention_naive(const float* Q, const float* K, const float* V,
                            float* O, const AttentionShape& shape, float scale);

// FlashAttention: online softmax + shared-memory tiling, no N x N matrix.
void launch_attention_flash(const float* Q, const float* K, const float* V,
                            float* O, const AttentionShape& shape, float scale);

// -----------------------------------------------------------------------------
//  CPU reference (defined in reference.cpp). Computes attention in double
//  precision internally for a trustworthy correctness oracle.
// -----------------------------------------------------------------------------
void attention_reference(const float* Q, const float* K, const float* V,
                         float* O, const AttentionShape& shape, float scale);
