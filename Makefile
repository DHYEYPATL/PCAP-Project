# ============================================================================
# Makefile — GPU Image Stylization Pipeline
# ============================================================================
# Authors:
#   Rayansh Shukla  (230962240) — rotation.cu, pipeline.cu
#   Dhyey Patel     (230962188) — convolution.cu, benchmark.cpp
#   Anugrah Mamgain (230962276) — adaptive_filter.cu
#
# Compiler: NVIDIA CUDA Compiler (nvcc)
# ============================================================================

NVCC = nvcc
NVCC_FLAGS = -O2 -lm

# Source files per module
ROTATION_SRC     = rotation.cu
CONVOLUTION_SRC  = convolution.cu
ADAPTIVE_SRC     = adaptive_filter.cu

# ---- Individual module tests ----

test_rotation: test_rotation.cpp $(ROTATION_SRC)
	$(NVCC) $(NVCC_FLAGS) -o test_rotation test_rotation.cpp $(ROTATION_SRC)

test_convolution: test_convolution.cpp $(CONVOLUTION_SRC)
	$(NVCC) $(NVCC_FLAGS) -o test_convolution test_convolution.cpp $(CONVOLUTION_SRC)

test_adaptive: test_adaptive.cpp $(ADAPTIVE_SRC) $(CONVOLUTION_SRC)
	$(NVCC) $(NVCC_FLAGS) -o test_adaptive test_adaptive.cpp $(ADAPTIVE_SRC) $(CONVOLUTION_SRC)

# ---- Full pipeline ----

pipeline: pipeline.cu $(ROTATION_SRC) $(CONVOLUTION_SRC) $(ADAPTIVE_SRC)
	$(NVCC) $(NVCC_FLAGS) -o pipeline pipeline.cu $(ROTATION_SRC) $(CONVOLUTION_SRC) $(ADAPTIVE_SRC)

# ---- Benchmark harness ----

benchmark: benchmark.cpp $(ROTATION_SRC) $(CONVOLUTION_SRC) $(ADAPTIVE_SRC)
	$(NVCC) $(NVCC_FLAGS) -o benchmark benchmark.cpp $(ROTATION_SRC) $(CONVOLUTION_SRC) $(ADAPTIVE_SRC)

# ---- Build everything ----

all: test_rotation test_convolution test_adaptive pipeline benchmark

# ---- Run all tests ----

test: all
	@echo ""
	@echo "============ Running Rotation Test ============"
	./test_rotation
	@echo ""
	@echo "============ Running Convolution Test ============"
	./test_convolution
	@echo ""
	@echo "============ Running Adaptive Filter Test ============"
	./test_adaptive

# ---- Run full pipeline ----

run: pipeline
	./pipeline

# ---- Run benchmarks ----

bench: benchmark
	./benchmark

# ---- Clean build artifacts ----

clean:
	rm -f test_rotation test_convolution test_adaptive pipeline benchmark
	rm -f *.pgm benchmark_results.csv
	rm -f *.o *.obj *.exe

.PHONY: all test run bench clean
