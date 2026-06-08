// =============================================================================
//  attention_flash.cu
//
//  A didactic reimplementation of the FlashAttention forward pass
//  (Dao et al., 2022, "FlashAttention: Fast and Memory-Efficient Exact
//  Attention with IO-Awareness").
//
//  The single big idea: never materialize the N x N attention score matrix.
//  Instead, stream the keys/values in tiles that fit in fast on-chip shared
//  memory, and fold each tile into a running result using the *online softmax*
//  recurrence. This turns attention from a memory-bandwidth-bound operation
//  (reading/writing an N x N matrix to global memory) into a tiled,
//  largely on-chip computation.
//
//  ---------------------------------------------------------------------------
//  Online softmax in one paragraph
//  ---------------------------------------------------------------------------
//  Softmax needs the max (for numerical stability) and the sum of exponentials
//  over ALL scores. FlashAttention computes these incrementally. For each new
//  tile of scores we track three running quantities per query row:
//
//      m  -- the running maximum score seen so far
//      l  -- the running sum of exp(score - m)
//      acc[] -- the running, UN-normalized weighted sum of value vectors
//
//  When a new tile arrives with local max m_new, we form the combined max
//  m' = max(m, m_new). The previously accumulated l and acc were computed
//  relative to the old m, so we rescale them by exp(m - m') before adding the
//  new tile's contribution (which is computed relative to m'). At the very end
//  we divide acc by l to get the normalized attention output. The result is
//  bit-for-bit the same softmax, just computed in a streaming fashion.
//
//  ---------------------------------------------------------------------------
//  Parallelization strategy
//  ---------------------------------------------------------------------------
//    * grid.x  -> tiles of query rows         (each block owns BLOCK_M queries)
//    * grid.y  -> (batch * head) slices       (independent attention problems)
//    * Within a block, thread t owns query row (tile_start + t). It keeps its
//      own m, l, and acc[] entirely in registers.
//    * Each inner iteration cooperatively loads a BLOCK_N x head_dim tile of K
//      and V into shared memory, then every thread reuses that shared tile for
//      its own query row -- this is the data reuse that saves bandwidth.
// =============================================================================
#include "flash_attention.cuh"

#include <cfloat>

// One thread per query row; BLOCK_M threads per block.
__global__ void attention_flash_kernel(const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       float* __restrict__ O, int seq_len,
                                       int head_dim, float scale) {
    // ---- Locate this block's work --------------------------------------
    const int tile_start = blockIdx.x * BLOCK_M;  // first query row of the tile
    const int row = tile_start + threadIdx.x;     // query row owned by this thread
    const int bh = blockIdx.y;                    // which (batch, head) slice

    const long long head_off = (long long)bh * seq_len * head_dim;
    const float* Qh = Q + head_off;
    const float* Kh = K + head_off;
    const float* Vh = V + head_off;
    float* Oh = O + head_off;

    // ---- Shared memory tiles for K and V -------------------------------
    // Layout: [BLOCK_N][head_dim] each, packed back to back in one buffer.
    extern __shared__ float smem[];
    float* Ks = smem;                          // BLOCK_N * head_dim floats
    float* Vs = smem + BLOCK_N * head_dim;     // BLOCK_N * head_dim floats

    // ---- Per-thread (per query row) private state ----------------------
    // Load this thread's query vector into registers once; it is reused across
    // every key/value tile.
    float q_reg[MAX_HEAD_DIM];
    const bool active = (row < seq_len);
    if (active) {
        const float* qi = Qh + (long long)row * head_dim;
        for (int t = 0; t < head_dim; ++t) q_reg[t] = qi[t];
    }

    float m_i = -FLT_MAX;   // running max score
    float l_i = 0.0f;       // running sum of exp(score - m_i)
    float acc[MAX_HEAD_DIM];                 // running unnormalized output
    for (int t = 0; t < head_dim; ++t) acc[t] = 0.0f;

    // ---- Stream over key/value tiles -----------------------------------
    for (int kv_start = 0; kv_start < seq_len; kv_start += BLOCK_N) {
        // Cooperatively load a tile of K and V into shared memory. The block
        // has BLOCK_M threads but the tile has BLOCK_N rows; we stride so every
        // element gets loaded regardless of how BLOCK_M and BLOCK_N relate.
        for (int idx = threadIdx.x; idx < BLOCK_N * head_dim; idx += blockDim.x) {
            const int r = idx / head_dim;   // row within the tile
            const int c = idx % head_dim;   // feature within the row
            const int kv_row = kv_start + r;
            if (kv_row < seq_len) {
                Ks[idx] = Kh[(long long)kv_row * head_dim + c];
                Vs[idx] = Vh[(long long)kv_row * head_dim + c];
            } else {
                // Pad out-of-range rows so the math below can run branch-free.
                Ks[idx] = 0.0f;
                Vs[idx] = 0.0f;
            }
        }
        __syncthreads();  // tile is now fully resident in shared memory

        if (active) {
            // Number of valid key rows in this (possibly partial) tile.
            const int tile_rows = min(BLOCK_N, seq_len - kv_start);

            // -- Step 1: scores for this tile + the tile's local max --------
            // We stash the scores in a small register array so we only compute
            // each dot product once.
            float scores[BLOCK_N];
            float m_tile = -FLT_MAX;
            for (int r = 0; r < tile_rows; ++r) {
                const float* kr = Ks + r * head_dim;
                float dot = 0.0f;
                for (int t = 0; t < head_dim; ++t) dot += q_reg[t] * kr[t];
                dot *= scale;
                scores[r] = dot;
                m_tile = fmaxf(m_tile, dot);
            }

            // -- Step 2: merge this tile's max into the running max ---------
            const float m_new = fmaxf(m_i, m_tile);

            // Rescale the previously accumulated sum and output so they are
            // expressed relative to the new max m_new.
            const float correction = __expf(m_i - m_new);
            l_i *= correction;
            for (int t = 0; t < head_dim; ++t) acc[t] *= correction;

            // -- Step 3: fold this tile's contribution into l and acc -------
            for (int r = 0; r < tile_rows; ++r) {
                const float p = __expf(scores[r] - m_new);  // softmax weight (unnormalized)
                l_i += p;
                const float* vr = Vs + r * head_dim;
                for (int t = 0; t < head_dim; ++t) acc[t] += p * vr[t];
            }

            m_i = m_new;  // adopt the new running max
        }
        __syncthreads();  // ensure all threads are done reading smem before reload
    }

    // ---- Finalize: normalize by the softmax denominator ----------------
    if (active) {
        const float inv_l = 1.0f / l_i;
        float* oi = Oh + (long long)row * head_dim;
        for (int t = 0; t < head_dim; ++t) oi[t] = acc[t] * inv_l;
    }
}

void launch_attention_flash(const float* Q, const float* K, const float* V,
                            float* O, const AttentionShape& shape,
                            float scale) {
    // One block per query tile, one block-row per (batch, head).
    dim3 grid((shape.seq_len + BLOCK_M - 1) / BLOCK_M, shape.batch * shape.heads);
    dim3 block(BLOCK_M);

    // Shared memory holds a K tile and a V tile: 2 * BLOCK_N * head_dim floats.
    const size_t smem_bytes =
        (size_t)2 * BLOCK_N * shape.head_dim * sizeof(float);

    attention_flash_kernel<<<grid, block, smem_bytes>>>(
        Q, K, V, O, shape.seq_len, shape.head_dim, scale);
    CUDA_CHECK(cudaGetLastError());
}
