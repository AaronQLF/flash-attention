// =============================================================================
//  main.cu
//
//  Host driver for the FlashAttention demo. It:
//    1. Builds a multi-head attention problem of a given shape.
//    2. Fills Q, K, V with reproducible pseudo-random data.
//    3. Runs the CPU reference, the naive GPU kernel, and the Flash kernel.
//    4. Checks the GPU outputs against the CPU reference (correctness).
//    5. Benchmarks the two GPU kernels and reports latency, throughput
//       (GFLOP/s), and the speedup of Flash over the naive baseline.
//
//  Usage:
//      ./flash_attention                 # runs a built-in benchmark sweep
//      ./flash_attention B H N D         # runs a single custom shape
//
//  where B=batch, H=heads, N=seq_len, D=head_dim.
// =============================================================================
#include "flash_attention.cuh"

#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
//  Small helpers
// -----------------------------------------------------------------------------

// Fill a host buffer with deterministic values in [-1, 1]. A fixed seed keeps
// runs reproducible so correctness numbers are comparable across machines.
static void fill_random(std::vector<float>& buf, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : buf) x = dist(gen);
}

// Maximum absolute and relative error between two equally sized buffers.
struct ErrorStats {
    double max_abs;
    double max_rel;
};

static ErrorStats compare(const std::vector<float>& a,
                          const std::vector<float>& b) {
    ErrorStats s{0.0, 0.0};
    for (size_t i = 0; i < a.size(); ++i) {
        const double abs_err = std::fabs((double)a[i] - (double)b[i]);
        const double denom = std::fabs((double)b[i]) + 1e-6;
        s.max_abs = std::max(s.max_abs, abs_err);
        s.max_rel = std::max(s.max_rel, abs_err / denom);
    }
    return s;
}

// Number of multiply-add FLOPs in one attention forward pass. The two matmuls
// (QK^T and the weighted V sum) dominate; each is 2*N*N*d FLOPs per head.
static double attention_flops(const AttentionShape& s) {
    const double bh = (double)s.batch * s.heads;
    const double N = s.seq_len;
    const double d = s.head_dim;
    return bh * (2.0 * N * N * d /* QK^T */ + 2.0 * N * N * d /* P*V */);
}

// -----------------------------------------------------------------------------
//  A single GPU kernel runner: handles H2D copy, warm-up, timed runs, and D2H
//  copy of the result. Returns average milliseconds per launch.
// -----------------------------------------------------------------------------
using LaunchFn = void (*)(const float*, const float*, const float*, float*,
                          const AttentionShape&, float);

static float run_kernel(LaunchFn launch, const float* dQ, const float* dK,
                        const float* dV, float* dO, const AttentionShape& shape,
                        float scale, std::vector<float>& host_out,
                        int warmup, int iters) {
    // Warm-up launches (kick the clocks, populate caches, JIT if needed).
    for (int i = 0; i < warmup; ++i)
        launch(dQ, dK, dV, dO, shape, scale);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i)
        launch(dQ, dK, dV, dO, shape, scale);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Copy the last result back so the caller can verify correctness.
    CUDA_CHECK(cudaMemcpy(host_out.data(), dO,
                          host_out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

    return ms_total / iters;
}

// -----------------------------------------------------------------------------
//  Run one problem shape end to end: correctness + timing for both kernels.
// -----------------------------------------------------------------------------
static void run_shape(const AttentionShape& shape, bool verify) {
    const float scale = 1.0f / std::sqrt((float)shape.head_dim);
    const size_t n = (size_t)shape.num_elements();
    const size_t bytes = n * sizeof(float);

    // ---- Host buffers ----
    std::vector<float> hQ(n), hK(n), hV(n);
    std::vector<float> hO_ref(n), hO_naive(n), hO_flash(n);
    fill_random(hQ, 1234);
    fill_random(hK, 5678);
    fill_random(hV, 9012);

    // ---- Device buffers ----
    float *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, bytes));
    CUDA_CHECK(cudaMalloc(&dK, bytes));
    CUDA_CHECK(cudaMalloc(&dV, bytes));
    CUDA_CHECK(cudaMalloc(&dO, bytes));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), bytes, cudaMemcpyHostToDevice));

    // ---- Correctness vs CPU reference ----
    if (verify) {
        attention_reference(hQ.data(), hK.data(), hV.data(), hO_ref.data(),
                            shape, scale);
    }

    const int warmup = 5, iters = 20;
    const float ms_naive = run_kernel(launch_attention_naive, dQ, dK, dV, dO,
                                      shape, scale, hO_naive, warmup, iters);
    const float ms_flash = run_kernel(launch_attention_flash, dQ, dK, dV, dO,
                                      shape, scale, hO_flash, warmup, iters);

    // ---- Throughput ----
    const double flops = attention_flops(shape);
    const double gflops_naive = flops / (ms_naive * 1e-3) / 1e9;
    const double gflops_flash = flops / (ms_flash * 1e-3) / 1e9;

    // ---- Report ----
    std::printf("| %4d | %3d | %5d | %4d | %9.3f | %9.3f | %8.1f | %8.1f | %6.2fx |",
                shape.batch, shape.heads, shape.seq_len, shape.head_dim,
                ms_naive, ms_flash, gflops_naive, gflops_flash,
                ms_naive / ms_flash);

    if (verify) {
        const ErrorStats e_naive = compare(hO_naive, hO_ref);
        const ErrorStats e_flash = compare(hO_flash, hO_ref);
        const bool ok = e_naive.max_abs < 1e-3 && e_flash.max_abs < 1e-3;
        std::printf(" naive_err=%.2e flash_err=%.2e %s",
                    e_naive.max_abs, e_flash.max_abs, ok ? "[OK]" : "[FAIL]");
    }
    std::printf("\n");

    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV));
    CUDA_CHECK(cudaFree(dO));
}

static void print_header() {
    std::printf("\n");
    std::printf("| %4s | %3s | %5s | %4s | %9s | %9s | %8s | %8s | %7s |\n",
                "B", "H", "N", "D", "naive ms", "flash ms", "naiveGF",
                "flashGF", "speedup");
    std::printf("|------|-----|-------|------|-----------|-----------|"
                "----------|----------|---------|\n");
}

static void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s  (SM %d.%d, %d SMs, %.1f GB)\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf("Peak shared mem/block: %zu KB\n",
                prop.sharedMemPerBlock / 1024);
}

int main(int argc, char** argv) {
    print_device_info();

    if (argc == 5) {
        // Custom single-shape run.
        AttentionShape shape;
        shape.batch = std::atoi(argv[1]);
        shape.heads = std::atoi(argv[2]);
        shape.seq_len = std::atoi(argv[3]);
        shape.head_dim = std::atoi(argv[4]);
        if (shape.head_dim > MAX_HEAD_DIM) {
            std::fprintf(stderr,
                         "head_dim %d exceeds MAX_HEAD_DIM %d; raise the "
                         "constant and rebuild.\n",
                         shape.head_dim, MAX_HEAD_DIM);
            return EXIT_FAILURE;
        }
        print_header();
        run_shape(shape, /*verify=*/true);
        return 0;
    }

    // Built-in sweep: fixed batch/heads/head_dim, growing sequence length.
    // Correctness is verified on the smaller shapes (CPU reference is O(N^2)).
    print_header();
    const int B = 8, H = 8, D = 64;
    const int seqs[] = {128, 256, 512, 1024, 2048};
    for (int s : seqs) {
        AttentionShape shape{B, H, s, D};
        const bool verify = (s <= 512);  // keep CPU reference time reasonable
        run_shape(shape, verify);
    }

    std::printf("\nNotes:\n");
    std::printf("  * GF = GFLOP/s (higher is better). speedup = naive_ms / flash_ms.\n");
    std::printf("  * Correctness is checked against a double-precision CPU "
                "reference on shapes with N <= 512.\n");
    std::printf("  * FLOP count uses 4*B*H*N^2*D (the two matmuls).\n");
    return 0;
}
