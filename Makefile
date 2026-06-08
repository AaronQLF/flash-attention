# =============================================================================
#  Plain Makefile alternative to CMake.
#
#  Usage:
#      make                 # build (auto-detects GPU arch if possible)
#      make run             # build then run the benchmark sweep
#      make ARCH=sm_80      # force a specific GPU architecture
#      make clean
#
#  Requires the CUDA toolkit (nvcc) on PATH.
# =============================================================================
NVCC    ?= nvcc
ARCH    ?= native                 # e.g. sm_75 (T4), sm_80 (A100), sm_90 (H100)
TARGET  := flash_attention
INCLUDE := -Iinclude

# Translate a friendly ARCH into the right nvcc flag. `native` asks nvcc to
# detect the local GPU; otherwise we pass the explicit sm_XX gencode.
ifeq ($(ARCH),native)
    GENCODE := -arch=native
else
    GENCODE := -gencode arch=compute_$(patsubst sm_%,%,$(ARCH)),code=$(ARCH)
endif

NVCCFLAGS := -O3 -std=c++17 $(GENCODE) $(INCLUDE)

SRCS := src/main.cu src/attention_naive.cu src/attention_flash.cu src/reference.cpp

$(TARGET): $(SRCS) include/flash_attention.cuh
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $@

.PHONY: run clean
run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
