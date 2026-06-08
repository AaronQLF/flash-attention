// =============================================================================
//  attention_naive.cu
//
//  A straightforward GPU implementation that mirrors the textbook three-pass
//  softmax. It is intentionally NOT clever: each thread handles one query row,
//  loops over all keys to find the max, loops again to build the normalizer,
//  and loops a third time to accumulate the output.
//
//  Why keep a naive version around?
//    * It is obviously correct, so it documents the math the fast kernel
//      must reproduce.
//    * It gives us an honest baseline for the benchmark: the speedup of the
//      FlashAttention kernel is only meaningful relative to a reasonable
//      starting point.
//
//  This kernel never stores the full N x N score matrix in global memory; it
//  recomputes dot products on the fly. That keeps memory usage low but reads Q,
//  K and V from global memory many times -- exactly the bandwidth problem that
//  FlashAttention's shared-memory tiling sets out to fix.
// =============================================================================
#include "flash_attention.cuh"

#include <cfloat>

// One thread == one query row. Blocks are 1-D; grid.y selects the (batch, head).
__global__ void attention_naive_kernel(const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       float* __restrict__ O, int seq_len,
                                       int head_dim, float scale) {
    const int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_idx >= seq_len) return;

    // Locate this (batch, head) slice. gridDim.y == batch * heads.
    const int bh = blockIdx.y;
    const long long head_off = (long long)bh * seq_len * head_dim;
    const float* Qh = Q + head_off;
    const float* Kh = K + head_off;
    const float* Vh = V + head_off;
    float* Oh = O + head_off;

    const float* qi = Qh + (long long)query_idx * head_dim;

    // --- Pass 1: find the maximum score for numerical stability -------------
    float max_score = -FLT_MAX;
    for (int j = 0; j < seq_len; ++j) {
        const float* kj = Kh + (long long)j * head_dim;
        float dot = 0.0f;
        for (int t = 0; t < head_dim; ++t) dot += qi[t] * kj[t];
        dot *= scale;
        max_score = fmaxf(max_score, dot);
    }

    // --- Pass 2: accumulate the softmax denominator -------------------------
    float sum_exp = 0.0f;
    for (int j = 0; j < seq_len; ++j) {
        const float* kj = Kh + (long long)j * head_dim;
        float dot = 0.0f;
        for (int t = 0; t < head_dim; ++t) dot += qi[t] * kj[t];
        dot *= scale;
        sum_exp += __expf(dot - max_score);
    }
    const float inv_sum = 1.0f / sum_exp;

    // --- Pass 3: weighted sum of value vectors ------------------------------
    // Output accumulator lives in a local array (registers / local memory).
    float acc[MAX_HEAD_DIM];
    for (int t = 0; t < head_dim; ++t) acc[t] = 0.0f;

    for (int j = 0; j < seq_len; ++j) {
        const float* kj = Kh + (long long)j * head_dim;
        float dot = 0.0f;
        for (int t = 0; t < head_dim; ++t) dot += qi[t] * kj[t];
        dot *= scale;
        const float w = __expf(dot - max_score) * inv_sum;

        const float* vj = Vh + (long long)j * head_dim;
        for (int t = 0; t < head_dim; ++t) acc[t] += w * vj[t];
    }

    float* oi = Oh + (long long)query_idx * head_dim;
    for (int t = 0; t < head_dim; ++t) oi[t] = acc[t];
}

void launch_attention_naive(const float* Q, const float* K, const float* V,
                            float* O, const AttentionShape& shape,
                            float scale) {
    const int threads = 128;
    dim3 grid((shape.seq_len + threads - 1) / threads, shape.batch * shape.heads);
    attention_naive_kernel<<<grid, threads>>>(Q, K, V, O, shape.seq_len,
                                              shape.head_dim, scale);
    CUDA_CHECK(cudaGetLastError());
}
