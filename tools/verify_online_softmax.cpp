// =============================================================================
//  tools/verify_online_softmax.cpp
//
//  A tiny, CUDA-FREE sanity check for the *math* used by the FlashAttention
//  kernel. It reproduces the exact online-softmax + tiling recurrence from
//  src/attention_flash.cu on the CPU and compares it against a plain,
//  all-at-once softmax attention.
//
//  This lets you validate the algorithm on any machine (including one without
//  an NVIDIA GPU) before compiling the real kernel. It is NOT part of the GPU
//  build; compile it on its own:
//
//      c++ -O2 -std=c++17 tools/verify_online_softmax.cpp -o verify
//      ./verify
//
//  It exits with code 0 and prints "[OK]" if the tiled result matches the
//  reference to within a tight tolerance.
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Mirror the kernel's tile size so we exercise partial-tile handling too.
static constexpr int BLOCK_N = 64;

// Plain reference: softmax(QK^T * scale) @ V for a single (N, d) head.
static std::vector<float> reference_attention(const std::vector<float>& Q,
                                              const std::vector<float>& K,
                                              const std::vector<float>& V,
                                              int N, int d, float scale) {
    std::vector<float> O((size_t)N * d, 0.0f);
    std::vector<double> s(N);
    for (int i = 0; i < N; ++i) {
        double mx = -INFINITY;
        for (int j = 0; j < N; ++j) {
            double dot = 0.0;
            for (int t = 0; t < d; ++t)
                dot += (double)Q[i * d + t] * K[j * d + t];
            dot *= scale;
            s[j] = dot;
            mx = std::max(mx, dot);
        }
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            s[j] = std::exp(s[j] - mx);
            sum += s[j];
        }
        for (int j = 0; j < N; ++j) {
            const double w = s[j] / sum;
            for (int t = 0; t < d; ++t) O[i * d + t] += (float)(w * V[j * d + t]);
        }
    }
    return O;
}

// The online-softmax + tiling recurrence, exactly as the GPU kernel does it,
// but sequentially on the CPU (one "thread" = the i-loop body).
static std::vector<float> flash_attention_cpu(const std::vector<float>& Q,
                                              const std::vector<float>& K,
                                              const std::vector<float>& V,
                                              int N, int d, float scale) {
    std::vector<float> O((size_t)N * d, 0.0f);
    for (int i = 0; i < N; ++i) {
        float m_i = -INFINITY;     // running max
        float l_i = 0.0f;          // running sum of exp(score - m_i)
        std::vector<float> acc(d, 0.0f);  // running unnormalized output

        for (int kv = 0; kv < N; kv += BLOCK_N) {
            const int tile_rows = std::min(BLOCK_N, N - kv);

            // Step 1: tile scores + local max.
            std::vector<float> scores(tile_rows);
            float m_tile = -INFINITY;
            for (int r = 0; r < tile_rows; ++r) {
                float dot = 0.0f;
                for (int t = 0; t < d; ++t)
                    dot += Q[i * d + t] * K[(kv + r) * d + t];
                dot *= scale;
                scores[r] = dot;
                m_tile = std::max(m_tile, dot);
            }

            // Step 2: merge maxima and rescale prior accumulators.
            const float m_new = std::max(m_i, m_tile);
            const float corr = std::exp(m_i - m_new);
            l_i *= corr;
            for (int t = 0; t < d; ++t) acc[t] *= corr;

            // Step 3: fold tile contribution into l and acc.
            for (int r = 0; r < tile_rows; ++r) {
                const float p = std::exp(scores[r] - m_new);
                l_i += p;
                for (int t = 0; t < d; ++t)
                    acc[t] += p * V[(kv + r) * d + t];
            }
            m_i = m_new;
        }

        const float inv = 1.0f / l_i;
        for (int t = 0; t < d; ++t) O[i * d + t] = acc[t] * inv;
    }
    return O;
}

int main() {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // A few shapes, including ones whose N is not a multiple of BLOCK_N to
    // exercise the partial last tile.
    const int shapes[][2] = {{1, 8}, {64, 64}, {100, 32}, {200, 64}, {513, 48}};
    double worst = 0.0;

    for (auto& sh : shapes) {
        const int N = sh[0], d = sh[1];
        const float scale = 1.0f / std::sqrt((float)d);
        std::vector<float> Q(N * d), K(N * d), V(N * d);
        for (auto& x : Q) x = dist(gen);
        for (auto& x : K) x = dist(gen);
        for (auto& x : V) x = dist(gen);

        auto ref = reference_attention(Q, K, V, N, d, scale);
        auto fla = flash_attention_cpu(Q, K, V, N, d, scale);

        double max_abs = 0.0;
        for (size_t i = 0; i < ref.size(); ++i)
            max_abs = std::max(max_abs, std::fabs((double)ref[i] - fla[i]));
        worst = std::max(worst, max_abs);
        std::printf("N=%4d d=%3d  max_abs_err=%.3e\n", N, d, max_abs);
    }

    const bool ok = worst < 1e-5;
    std::printf("\nworst error = %.3e  %s\n", worst, ok ? "[OK]" : "[FAIL]");
    return ok ? 0 : 1;
}
