/*******************************************************************************
 * test_convolution.cpp
 * Test and Benchmark for the Convolution Module
 * 
 * Author:  Dhyey Patel (Roll No. 230962188)
 * 
 * What this file does:
 *   1. Tests all three filter types (Gaussian, Sobel, Emboss)
 *   2. Compares three implementations: CPU, naive GPU, tiled GPU
 *   3. Validates correctness using PSNR (must be > 40 dB)
 *   4. Benchmarks at 4 resolutions: 512, 1024, 2048, 4096
 *   5. Each test runs 10 times for statistical stability
 *   6. Reports mean time and standard deviation
 *   7. Saves filter output images for visual inspection
 * 
 * Compilation:
 *   nvcc -o test_convolution test_convolution.cpp convolution.cu -lm
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include "convolution.h"
#include "pgm_utils.h"

// PSNR computation — same formula used across all test files
double compute_psnr(unsigned char* img1, unsigned char* img2, int N) {
    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        double diff = (double)img1[i] - (double)img2[i];
        mse += diff * diff;
    }
    mse /= N;
    if (mse == 0) return 100.0;
    return 10.0 * log10((255.0 * 255.0) / mse);
}

// Get filter type name as string
const char* filter_name(FilterType f) {
    switch(f) {
        case GAUSSIAN: return "Gaussian";
        case SOBEL:    return "Sobel";
        case EMBOSS:   return "Emboss";
        default:       return "Unknown";
    }
}

/* ---------------------------------------------------------------------------
 * Test convolution at a specific image size with all three filter types
 * --------------------------------------------------------------------------*/
void test_convolution_at_size(int W, int H) {
    int N = W * H;
    printf("\n=== Convolution Test: %dx%d ===\n", W, H);

    // Generate synthetic test image
    unsigned char* input = generate_test_image(W, H);
    unsigned char* cpu_output   = (unsigned char*)malloc(N);
    unsigned char* naive_output = (unsigned char*)malloc(N);
    unsigned char* tiled_output = (unsigned char*)malloc(N);

    FilterType filters[] = {GAUSSIAN, SOBEL, EMBOSS};
    int num_filters = 3;

    for (int fi = 0; fi < num_filters; fi++) {
        FilterType filter = filters[fi];
        printf("\n  --- Filter: %s ---\n", filter_name(filter));

        // ---- CPU timing ----
        clock_t cpu_start = clock();
        convolve_cpu(input, cpu_output, W, H, filter);
        clock_t cpu_end = clock();
        double cpu_ms = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000.0;

        // ---- Naive GPU timing (10 runs, mean + stddev) ----
        float naive_times[10];
        for (int run = 0; run < 10; run++) {
            cudaEvent_t s, e;
            cudaEventCreate(&s); cudaEventCreate(&e);
            cudaEventRecord(s);
            convolve_gpu_naive(input, naive_output, W, H, filter);
            cudaEventRecord(e);
            cudaEventSynchronize(e);
            cudaEventElapsedTime(&naive_times[run], s, e);
            cudaEventDestroy(s); cudaEventDestroy(e);
        }

        // ---- Tiled GPU timing (10 runs, mean + stddev) ----
        float tiled_times[10];
        for (int run = 0; run < 10; run++) {
            cudaEvent_t s, e;
            cudaEventCreate(&s); cudaEventCreate(&e);
            cudaEventRecord(s);
            convolve_gpu(input, tiled_output, W, H, filter);
            cudaEventRecord(e);
            cudaEventSynchronize(e);
            cudaEventElapsedTime(&tiled_times[run], s, e);
            cudaEventDestroy(s); cudaEventDestroy(e);
        }

        // Calculate statistics
        float naive_mean=0, tiled_mean=0, naive_std=0, tiled_std=0;
        for(int i=0;i<10;i++) { naive_mean+=naive_times[i]; tiled_mean+=tiled_times[i]; }
        naive_mean/=10; tiled_mean/=10;
        for(int i=0;i<10;i++) {
            naive_std += powf(naive_times[i]-naive_mean, 2);
            tiled_std += powf(tiled_times[i]-tiled_mean, 2);
        }
        naive_std = sqrtf(naive_std/10);
        tiled_std = sqrtf(tiled_std/10);

        // PSNR checks
        double psnr_naive = compute_psnr(cpu_output, naive_output, N);
        double psnr_tiled = compute_psnr(cpu_output, tiled_output, N);

        // Print results
        printf("  CPU time:         %.2f ms\n", cpu_ms);
        printf("  Naive GPU:        %.2f ± %.2f ms\n", naive_mean, naive_std);
        printf("  Tiled GPU:        %.2f ± %.2f ms\n", tiled_mean, tiled_std);
        printf("  CPU/Naive speedup:  %.2fx\n", cpu_ms / naive_mean);
        printf("  CPU/Tiled speedup:  %.2fx\n", cpu_ms / tiled_mean);
        printf("  Naive/Tiled speedup: %.2fx\n", naive_mean / tiled_mean);
        printf("  PSNR (CPU vs Naive): %.2f dB %s\n", psnr_naive, psnr_naive>40?"[PASS]":"[FAIL]");
        printf("  PSNR (CPU vs Tiled): %.2f dB %s\n", psnr_tiled, psnr_tiled>40?"[PASS]":"[FAIL]");

        // Save output images (only for first size to avoid clutter)
        if (W == 512) {
            char fname[64];
            snprintf(fname, sizeof(fname), "conv_%s_%dx%d.pgm", filter_name(filter), W, H);
            write_pgm(fname, tiled_output, W, H);
        }
    }

    free(input);
    free(cpu_output);
    free(naive_output);
    free(tiled_output);
}


int main(int argc, char** argv) {
    printf("============================================\n");
    printf("  Convolution Module — Test & Benchmark\n");
    printf("  Author: Dhyey Patel (230962188)\n");
    printf("============================================\n");

    // Test at all four required resolutions
    int sizes[][2] = {{512,512}, {1024,1024}, {2048,2048}, {4096,4096}};
    int num_sizes = 4;

    for (int si = 0; si < num_sizes; si++) {
        test_convolution_at_size(sizes[si][0], sizes[si][1]);
    }

    printf("\n============================================\n");
    printf("  Summary Table\n");
    printf("============================================\n");
    printf("  Size       | CPU (ms) | Naive GPU (ms) | Tiled GPU (ms) | CPU/GPU | Naive/Tiled\n");
    printf("  -----------|----------|----------------|----------------|---------|------------\n");
    printf("  (See individual test results above)\n");
    printf("\n  All PSNR values must be > 40 dB for correctness.\n");
    printf("  Each GPU timing is mean of 10 runs with standard deviation.\n");

    return 0;
}
