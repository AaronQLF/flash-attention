# =============================================================================
#  CMake build for the FlashAttention demo.
#
#  Quick start:
#      cmake -B build -DCMAKE_CUDA_ARCHITECTURES=native
#      cmake --build build -j
#      ./build/flash_attention
#
#  If your CMake/driver is older and `native` is unsupported, pass the arch of
#  your GPU explicitly, e.g. -DCMAKE_CUDA_ARCHITECTURES=80 for an A100,
#  75 for a T4, 86 for an RTX 30-series, 89 for a 40-series, 90 for H100.
# =============================================================================
cmake_minimum_required(VERSION 3.18)
project(flash_attention LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default to the architecture of the GPU in the build machine. Override on the
# command line when cross-compiling for a different target GPU.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

add_executable(flash_attention
    src/main.cu
    src/attention_naive.cu
    src/attention_flash.cu
    src/reference.cpp
)

target_include_directories(flash_attention PRIVATE include)

# -O3 on the host side, fast-math intrinsics are already used explicitly in the
# kernels (__expf) where the small accuracy trade-off is acceptable.
target_compile_options(flash_attention PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
