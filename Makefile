CXX      ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
BUILD    := build

ARCH := $(shell uname -m)
ifeq ($(ARCH),arm64)
  ARCH_FLAGS := -mcpu=native
else
  ARCH_FLAGS :=
endif

BINS := $(BUILD)/nlambdaphone_sort_bench \
        $(BUILD)/backhaul_sort_bench \
        $(BUILD)/binning_vs_neon_sort

.PHONY: all bench clean

all: $(BINS)

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/nlambdaphone_sort_bench: benchmarks/nlambdaphone_sort_bench.cpp | $(BUILD)
	$(CXX) -O2 -std=c++20 -Wall -Wextra $(ARCH_FLAGS) $< -o $@

$(BUILD)/backhaul_sort_bench: benchmarks/backhaul_sort_bench.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) $< -o $@

$(BUILD)/binning_vs_neon_sort: benchmarks/binning_vs_neon_sort.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(ARCH_FLAGS) $< -o $@

bench: all
	@echo ">>> 1/3 N-Eidophone / N-Lambdaphone Sort Benchmark"
	./$(BUILD)/nlambdaphone_sort_bench
	@echo "\n>>> 2/3 Backhaul 1-Sweep LSD Radix Benchmark"
	./$(BUILD)/backhaul_sort_bench
	@echo "\n>>> 3/3 Frequency Binning vs ARM64 NEON SIMD vs Circle vs Wave-FFT"
	./$(BUILD)/binning_vs_neon_sort

clean:
	rm -rf $(BUILD)
