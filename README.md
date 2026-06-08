# FlashAttention in CUDA — a didactic reimplementation

A clean, heavily-commented C++/CUDA reimplementation of the **FlashAttention**
forward pass: **tiled attention with online softmax and shared-memory tiling**,
following Dao et al., 2022, *["FlashAttention: Fast and Memory-Efficient Exact
Attention with IO-Awareness"](https://arxiv.org/abs/2205.14135)*.

The goal here is **clarity, not record-breaking speed**. Every step is
commented so you can read the kernel top-to-bottom and understand exactly how
the online-softmax recurrence lets us compute exact attention without ever
materializing the `N × N` score matrix.

The repo ships three implementations of the same math so you can compare them:

| Implementation | File | Role |
|---|---|---|
| CPU reference (double precision) | `src/reference.cpp` | correctness oracle |
| Naive CUDA (3-pass softmax) | `src/attention_naive.cu` | honest baseline |
| **FlashAttention CUDA** | `src/attention_flash.cu` | the main event |

---

## ⚠️ Hardware note: CUDA runs on NVIDIA GPUs, not on TPUs

This is CUDA code, so it runs **only on NVIDIA GPUs**. It **cannot run on a
Google TPU** — TPUs use a completely different software stack (XLA via JAX or
PyTorch/XLA) and do not execute CUDA kernels. To run and benchmark this project
you need an NVIDIA GPU, for example:

- a local NVIDIA card (RTX 30/40-series, etc.), or
- a cloud GPU instance (e.g. an NVIDIA T4, L4, A100, or H100 on GCP, AWS, Lambda,
  Colab, …).

If you specifically want to run *attention* on a TPU, that would be a separate
JAX/XLA implementation (e.g. using `jax.nn.dot_product_attention` or Pallas) —
happy to provide that as a companion, just ask.

---

## The idea in 60 seconds

Standard attention computes, per head,

```
S = (Q · Kᵀ) · scale        # N × N  scores
P = softmax(S, axis=-1)      # N × N  weights
O = P · V                    # N × d  output
```

The expensive part on a GPU is not the FLOPs — it's the **memory traffic** of
writing and re-reading that `N × N` matrix `S`/`P` to global memory (HBM). For
long sequences this dominates the runtime.

**FlashAttention never stores `S`.** It streams the keys/values in tiles that
fit in fast on-chip **shared memory**, and folds each tile into the result using
the **online softmax** recurrence.

### Online softmax

Softmax needs the max (for numerical stability) and the sum of exponentials over
*all* scores. FlashAttention maintains, **per query row**, three running values:

- `m` — running max score so far
- `l` — running sum of `exp(score − m)`
- `acc[]` — running, *unnormalized* weighted sum of value vectors

When a new tile of scores arrives with local max `m_tile`, we update the max to
`m' = max(m, m_tile)`. The previously accumulated `l` and `acc` were computed
relative to the *old* `m`, so we rescale them by a correction factor
`exp(m − m')` before adding the new tile's contribution:

```
m'   = max(m, m_tile)
l    = l   · exp(m − m')   +  Σ_j exp(s_j − m')
acc  = acc · exp(m − m')   +  Σ_j exp(s_j − m') · v_j
```

After the last tile we normalize once: `O = acc / l`. The result is **exactly**
the same as the textbook softmax — just computed in a single streaming pass with
`O(N)` extra memory per row instead of `O(N²)`.

### Tiling / parallelization

```
grid.x  → tiles of query rows      (each block owns BLOCK_M query rows)
grid.y  → (batch · head) slices    (independent attention problems)
thread  → one query row; keeps its m, l, acc[] in registers
inner   → cooperatively load a BLOCK_N × d tile of K and V into shared memory,
          then every thread reuses that shared tile for its own query row
```

That shared-memory reuse is the whole point: each K/V tile is read from global
memory **once per query tile** instead of once per query row.

---

## Project layout

```
flash-attention/
├── README.md                  # you are here
├── CMakeLists.txt             # primary build
├── Makefile                   # simple nvcc build
├── include/
│   └── flash_attention.cuh    # shapes, config (BLOCK_M/N), launch declarations
├── src/
│   ├── reference.cpp          # CPU reference attention (double precision)
│   ├── attention_naive.cu     # naive baseline kernel
│   ├── attention_flash.cu     # FlashAttention kernel (online softmax + tiling)
│   └── main.cu                # init, correctness check, benchmark harness
└── tools/
    └── verify_online_softmax.cpp  # CUDA-free math check (runs on any machine)
```

Tuning knobs live at the top of `include/flash_attention.cuh`:

```cpp
constexpr int BLOCK_M = 64;        // query rows per block (== threads per block)
constexpr int BLOCK_N = 64;        // key/value rows streamed per inner iteration
constexpr int MAX_HEAD_DIM = 128;  // compile-time cap so per-row state fits in registers
```

---

## Build & run (on a machine with an NVIDIA GPU + CUDA Toolkit)

### Option A — CMake

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
./build/flash_attention
```

If your toolkit is too old for `native`, pass your GPU's arch explicitly
(`75` = T4, `80` = A100, `86` = RTX 30xx, `89` = RTX 40xx, `90` = H100):

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
```

### Option B — Makefile

```bash
make            # auto-detect GPU arch
make run        # build + run the benchmark sweep
# or pin the arch:
make ARCH=sm_80 run
```

### Running

```bash
# Built-in sweep over sequence lengths (with correctness checks on small N):
./flash_attention

# A single custom shape:  batch heads seq_len head_dim
./flash_attention 8 8 1024 64
```

Sample output (numbers are placeholders — fill in with your GPU):

```
Device: NVIDIA A100-SXM4-40GB  (SM 8.0, 108 SMs, 39.6 GB)
Peak shared mem/block: 48 KB

|    B |   H |     N |    D |  naive ms |  flash ms |  naiveGF |  flashGF | speedup |
|------|-----|-------|------|-----------|-----------|----------|----------|---------|
|    8 |   8 |   128 |   64 |     0.123 |     0.041 |    ...   |    ...   |   3.00x | naive_err=2.4e-05 flash_err=2.7e-05 [OK]
|    8 |   8 |   256 |   64 |     ...   |     ...   |    ...   |    ...   |   ...   | naive_err=... flash_err=... [OK]
...
```

The harness reports, for each shape: latency for both kernels, achieved
GFLOP/s, the **speedup** of Flash over the naive baseline, and the max absolute
error of each GPU kernel against the CPU reference.

---

## How correctness is verified

Two independent layers:

1. **GPU vs CPU (needs a GPU).** `src/main.cu` runs the double-precision CPU
   reference and compares both GPU kernels element-wise, reporting the **max
   absolute error**. A run is flagged `[OK]` when both kernels are within `1e-3`
   of the reference (comfortable for `float32` accumulation with the fast
   `__expf` intrinsic). Correctness is checked on shapes with `N ≤ 512` to keep
   the `O(N²·d)` CPU reference fast; the larger shapes are timing-only.

2. **Algorithm check (no GPU required).** `tools/verify_online_softmax.cpp`
   re-implements the *exact* online-softmax + tiling recurrence from the GPU
   kernel in plain C++ and checks it against an all-at-once softmax — so you can
   validate the math on any machine, including one without CUDA:

   ```bash
   c++ -O2 -std=c++17 tools/verify_online_softmax.cpp -o verify && ./verify
   ```

   It exercises partial tiles (e.g. `N=513` with `BLOCK_N=64`) and prints
   `[OK]` when the tiled result matches the reference to ~`1e-7` (pure
   floating-point rounding), confirming the recurrence is exact.

---

## Benchmarks

> **These tables are intentionally left as templates** because the numbers are
> hardware-specific and this code was authored on a machine without a local
> NVIDIA GPU. Run `./flash_attention` on your card and paste the table here.
> The expected qualitative result: the gap between *naive* and *flash* **widens
> as `N` grows**, because the naive kernel's repeated global-memory reads of K/V
> scale with `N²` while FlashAttention keeps the working set in shared memory.

**Setup:** `float32`, `batch = 8`, `heads = 8`, `head_dim = 64`,
`BLOCK_M = BLOCK_N = 64`. Timing via CUDA events, 5 warm-up + 20 measured
iterations, latency averaged per launch.

| Seq len `N` | Naive (ms) | Flash (ms) | Naive GFLOP/s | Flash GFLOP/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 128  |  |  |  |  |  |
| 256  |  |  |  |  |  |
| 512  |  |  |  |  |  |
| 1024 |  |  |  |  |  |
| 2048 |  |  |  |  |  |

**Correctness (max abs error vs. double-precision CPU reference):**

| Seq len `N` | Naive err | Flash err |
|---:|---:|---:|
| 128 |  |  |
| 256 |  |  |
| 512 |  |  |

---

## What this implementation deliberately does *not* do

To stay readable and didactic, this version omits several things the production
FlashAttention kernels include:

- **No causal masking** — every query attends to every key (encoder-style). The
  online-softmax structure makes adding a causal mask straightforward (skip
  tiles strictly in the future, mask the diagonal tile).
- **No backward pass / training** — forward inference only.
- **`float32` only** — no `half`/`bfloat16` or tensor-core (WMMA/MMA) paths,
  which is where the real hardware FLOPs live.
- **One thread per query row** — simple and clear, but it leaves performance on
  the table compared to warp-cooperative tiling with register/shared-memory
  blocking of `head_dim`.
- **`head_dim ≤ MAX_HEAD_DIM` (128)** — bounded so per-row accumulators fit in
  registers.

These are natural next steps if you want to push it from "I understand the
algorithm" toward "this is fast." The current code optimizes for the former.

---

## References

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré.
  *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.*
  NeurIPS 2022. https://arxiv.org/abs/2205.14135
- Maxim Milakov, Natalia Gimelshein. *Online normalizer calculation for
  softmax.* 2018. https://arxiv.org/abs/1805.02867
