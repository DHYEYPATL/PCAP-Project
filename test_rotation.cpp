/*******************************************************************************
 * test_rotation.cpp
 * Test and Benchmark for the Rotation Module
 * 
 * Author:  Rayansh Shukla (Roll No. 230962240)
 * 
 * What this file does:
 *   1. Loads a PGM test image (or generates a synthetic one)
 *   2. Runs the CPU rotation function and times it
 *   3. Runs the GPU rotation function and times it
 *   4. Calculates PSNR between CPU and GPU output (must be > 40 dB)
 *   5. Prints: CPU time, GPU time, speedup, PSNR
 *   6. Saves output images to disk for visual verification
 *   7. Tests on 512x512 and 1024x1024 images
 * 
 * Compilation:
 *   nvcc -o test_rotation test_rotation.cpp rotation.cu -lm
 * 
 * Usage:
 *   ./test_rotation [optional_image.pgm]
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include "rotation.h"
#include "pgm_utils.h"

/* ---------------------------------------------------------------------------
 * PSNR (Peak Signal-to-Noise Ratio) — Image similarity metric
 * ---------------------------------------------------------------------------
 * Measures how similar two images are:
 *   PSNR > 40 dB  → nearly identical (GPU result is CORRECT)
 *   PSNR 30-40 dB → minor differences visible
 *   PSNR < 30 dB  → significant errors (GPU result is WRONG)
 * 
 * Formula:
 *   MSE  = (1/N) × Σ(img1[i] - img2[i])²
 *   PSNR = 10 × log10(255² / MSE)
 * 
 * If MSE=0 (perfect match), PSNR is defined as 100 dB.
 * --------------------------------------------------------------------------*/
double compute_psnr(unsigned char* img1, unsigned char* img2, int N) {
    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        double diff = (double)img1[i] - (double)img2[i];
        mse += diff * diff;
    }
    mse /= N;
    if (mse == 0) return 100.0;  // perfect match
    return 10.0 * log10((255.0 * 255.0) / mse);
}

/* ---------------------------------------------------------------------------
 * Run a single rotation test at a given image size
 * --------------------------------------------------------------------------*/
void test_rotation_at_size(int W, int H, unsigned char* base_image, int base_w, int base_h) {
    printf("\n=== Rotation Test: %dx%d ===\n", W, H);

    // Create test image of the required size
    unsigned char* input;
    if (base_image && W == base_w && H == base_h) {
        input = base_image;
    } else {
        input = generate_test_image(W, H);
    }

    int N = W * H;
    unsigned char* cpu_output = (unsigned char*)malloc(N);
    unsigned char* gpu_output = (unsigned char*)malloc(N);

    float angle = 45.0f;  // Rotate by 45 degrees

    // ---- Time CPU rotation ----
    clock_t cpu_start = clock();
    rotate_cpu(input, cpu_output, W, H, angle);
    clock_t cpu_end = clock();
    double cpu_ms = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000.0;

    // ---- Time GPU rotation using CUDA events ----
    // CUDA events provide microsecond-precision GPU timing,
    // more accurate than clock() for GPU operations
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warm-up run (first GPU call has extra overhead for context initialization)
    rotate_gpu(input, gpu_output, W, H, angle);

    // Timed run
    cudaEventRecord(start);
    rotate_gpu(input, gpu_output, W, H, angle);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_ms = 0;
    cudaEventElapsedTime(&gpu_ms, start, stop);

    // ---- Calculate PSNR ----
    double psnr = compute_psnr(cpu_output, gpu_output, N);

    // ---- Print results ----
    printf("  CPU time:  %.2f ms\n", cpu_ms);
    printf("  GPU time:  %.2f ms\n", gpu_ms);
    printf("  Speedup:   %.2fx\n", cpu_ms / gpu_ms);
    printf("  PSNR:      %.2f dB %s\n", psnr, psnr > 40.0 ? "[PASS]" : "[FAIL]");

    // ---- Save output images ----
    char cpu_fname[64], gpu_fname[64];
    snprintf(cpu_fname, sizeof(cpu_fname), "rotation_cpu_%dx%d.pgm", W, H);
    snprintf(gpu_fname, sizeof(gpu_fname), "rotation_gpu_%dx%d.pgm", W, H);
    write_pgm(cpu_fname, cpu_output, W, H);
    write_pgm(gpu_fname, gpu_output, W, H);

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (input != base_image) free(input);
    free(cpu_output);
    free(gpu_output);
}


int main(int argc, char** argv) {
    printf("============================================\n");
    printf("  Rotation Module — Test & Benchmark\n");
    printf("  Author: Rayansh Shukla (230962240)\n");
    printf("============================================\n");

    // Try to load user-provided image
    unsigned char* base_image = NULL;
    int base_w = 0, base_h = 0;
    if (argc > 1) {
        base_image = read_pgm(argv[1], &base_w, &base_h);
    }

    // Run tests at required sizes
    test_rotation_at_size(512, 512, base_image, base_w, base_h);
    test_rotation_at_size(1024, 1024, base_image, base_w, base_h);

    // Print summary table
    printf("\n============================================\n");
    printf("  Results Summary\n");
    printf("============================================\n");
    printf("  Image Size  |  CPU (ms)  |  GPU (ms)  |  Speedup  |  PSNR\n");
    printf("  ------------|------------|------------|-----------|-------\n");
    printf("  (See individual test results above)\n");
    printf("\n  All PSNR values must be > 40 dB for correctness.\n");
    printf("  Save these numbers for the final report!\n");

    if (base_image) free(base_image);

    return 0;
}
