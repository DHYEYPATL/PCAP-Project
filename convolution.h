// convolution.h
// Declares 2D convolution functions for CPU, naive GPU, and optimized tiled GPU.
// Module Author: Dhyey Patel (230962188)
//
// Supports three filter types:
//   GAUSSIAN — 3x3 Gaussian blur (smoothing)
//   SOBEL    — Sobel edge detection (gradient magnitude)
//   EMBOSS   — Emboss effect (3D raised look)
//
// The tiled GPU version uses shared memory to reduce global memory accesses,
// achieving 2-4x speedup over the naive GPU approach.

#ifndef CONVOLUTION_H
#define CONVOLUTION_H

// Filter type enumeration — pass to convolution functions to select effect
typedef enum { GAUSSIAN, SOBEL, EMBOSS } FilterType;

// GPU version with shared memory tiling (fast)
// Uses __shared__ memory to load tiles with halos cooperatively,
// and __constant__ memory for filter weights.
void convolve_gpu(unsigned char* input, unsigned char* output,
                  int width, int height, FilterType filter);

// GPU version without shared memory (naive — for benchmarking comparison)
// Each thread reads directly from global memory — demonstrates the
// performance benefit of shared memory tiling when compared.
void convolve_gpu_naive(unsigned char* input, unsigned char* output,
                        int width, int height, FilterType filter);

// CPU version (for correctness check)
// Sequential nested-loop implementation used as ground truth reference.
void convolve_cpu(unsigned char* input, unsigned char* output,
                  int width, int height, FilterType filter);

#endif
