// =============================================================================
//  reference.cpp
//
//  A deliberately simple, single-threaded CPU implementation of scaled
//  dot-product attention. This is our "ground truth": correctness of the GPU
//  kernels is judged by how closely they match this routine.
//
//  For each query vector q_i we compute
//
//        scores_j = (q_i . k_j) * scale
//        weights  = softmax(scores)            (numerically stabilized)
//        o_i      = sum_j weights_j * v_j
//
//  We accumulate in `double` so the reference is not itself a source of
//  meaningful floating-point error when comparing against the float kernels.
// =============================================================================
#include "flash_attention.cuh"

#include <cmath>
#include <vector>

void attention_reference(const float* Q, const float* K, const float* V,
                         float* O, const AttentionShape& shape, float scale) {
    const int N = shape.seq_len;
    const int d = shape.head_dim;

    // Scratch buffer holding one full row of attention scores at a time.
    std::vector<double> scores(N);

    // Iterate over every (batch, head) pair independently: attention does not
    // mix information across heads or across batch elements.
    for (int b = 0; b < shape.batch; ++b) {
        for (int h = 0; h < shape.heads; ++h) {
            // Base offset (in elements) of this head's [seq_len, head_dim] block.
            const long long head_off =
                (((long long)b * shape.heads) + h) * N * d;

            const float* Qh = Q + head_off;
            const float* Kh = K + head_off;
            const float* Vh = V + head_off;
            float* Oh = O + head_off;

            for (int i = 0; i < N; ++i) {
                const float* qi = Qh + (long long)i * d;

                // --- Pass 1: raw scores and running max (for stability) ------
                double max_score = -INFINITY;
                for (int j = 0; j < N; ++j) {
                    const float* kj = Kh + (long long)j * d;
                    double dot = 0.0;
                    for (int t = 0; t < d; ++t) dot += (double)qi[t] * kj[t];
                    dot *= scale;
                    scores[j] = dot;
                    if (dot > max_score) max_score = dot;
                }

                // --- Pass 2: exponentiate shifted scores and accumulate sum --
                double sum_exp = 0.0;
                for (int j = 0; j < N; ++j) {
                    scores[j] = std::exp(scores[j] - max_score);
                    sum_exp += scores[j];
                }
                const double inv_sum = 1.0 / sum_exp;

                // --- Pass 3: weighted sum of value vectors -------------------
                float* oi = Oh + (long long)i * d;
                for (int t = 0; t < d; ++t) oi[t] = 0.0f;
                for (int j = 0; j < N; ++j) {
                    const double w = scores[j] * inv_sum;
                    const float* vj = Vh + (long long)j * d;
                    for (int t = 0; t < d; ++t) oi[t] += (float)(w * vj[t]);
                }
            }
        }
    }
}
