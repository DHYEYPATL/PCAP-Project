/*******************************************************************************
 * test_adaptive.cpp
 * Test and Benchmark for the Adaptive Filter Module
 * 
 * Author:  Anugrah Mamgain (Roll No. 230962276)
 * 
 * What this file does:
 *   1. Loads a test image (or generates synthetic)
 *   2. Generates Gaussian-blurred version using convolution module
 *   3. Tests pencil-sketch mode (tanh blend): CPU vs GPU, PSNR check
 *   4. Tests emboss mode: CPU vs GPU, PSNR check
 *   5. Benchmarks at all 4 resolutions: 512, 1024, 2048, 4096
 *   6. Saves pencil-sketch and emboss output images for visual inspection
 * 
 * Compilation:
 *   nvcc -o test_adaptive test_adaptive.cpp adaptive_filter.cu convolution.cu -lm
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include "adaptive_filter.h"
#include "convolution.h"
#include "pgm_utils.h"

// PSNR computation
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

const char* mode_name(int mode) {
    return mode == 0 ? "Pencil-Sketch" : "Emboss";
}

/* ---------------------------------------------------------------------------
 * Test adaptive filter at a specific image size
 * --------------------------------------------------------------------------*/
void test_adaptive_at_size(int W, int H) {
    int N = W * H;
    float alpha = 0.05f;  // Default edge sensitivity

    printf("\n=== Adaptive Filter Test: %dx%d ===\n", W, H);

    // Generate or use test image
    unsigned char* input = generate_test_image(W, H);

    // Generate Gaussian-blurred version using convolution module
    // This is the "paper texture" used in the pencil-sketch blend
    unsigned char* blurred = (unsigned char*)malloc(N);
    convolve_gpu(input, blurred, W, H, GAUSSIAN);

    // Allocate output buffers
    unsigned char* cpu_output = (unsigned char*)malloc(N);
    unsigned char* gpu_output = (unsigned char*)malloc(N);

    // Test both modes: 0=pencil-sketch, 1=emboss
    for (int mode = 0; mode <= 1; mode++) {
        printf("\n  --- Mode: %s ---\n", mode_name(mode));

        // ---- CPU timing ----
        clock_t cpu_start = clock();
        adaptive_filter_cpu(input, blurred, cpu_output, W, H, alpha, mode);
        clock_t cpu_end = clock();
        double cpu_ms = (double)(cpu_end - cpu_start) / CLOCKS_PER_SEC * 1000.0;

        // ---- GPU timing (10 runs for stability) ----
        float gpu_times[10];
        for (int run = 0; run < 10; run++) {
            cudaEvent_t s, e;
            cudaEventCreate(&s); cudaEventCreate(&e);
            cudaEventRecord(s);
            adaptive_filter_gpu(input, blurred, gpu_output, W, H, alpha, mode);
            cudaEventRecord(e);
            cudaEventSynchronize(e);
            cudaEventElapsedTime(&gpu_times[run], s, e);
            cudaEventDestroy(s); cudaEventDestroy(e);
        }

        // Statistics
        float gpu_mean = 0, gpu_std = 0;
        for(int i=0;i<10;i++) gpu_mean += gpu_times[i];
        gpu_mean /= 10;
        for(int i=0;i<10;i++) gpu_std += powf(gpu_times[i]-gpu_mean, 2);
        gpu_std = sqrtf(gpu_std/10);

        // PSNR check
        double psnr = compute_psnr(cpu_output, gpu_output, N);

        // Print results
        printf("  CPU time:     %.2f ms\n", cpu_ms);
        printf("  GPU time:     %.2f ± %.2f ms\n", gpu_mean, gpu_std);
        printf("  Speedup:      %.2fx\n", cpu_ms / gpu_mean);
        printf("  PSNR:         %.2f dB %s\n", psnr, psnr > 40.0 ? "[PASS]" : "[FAIL]");

        // Save output images for visual quality verification
        if (W <= 1024) {
            char cpu_fname[64], gpu_fname[64];
            snprintf(cpu_fname, sizeof(cpu_fname), "adaptive_%s_cpu_%dx%d.pgm",
                     mode == 0 ? "sketch" : "emboss", W, H);
            snprintf(gpu_fname, sizeof(gpu_fname), "adaptive_%s_gpu_%dx%d.pgm",
                     mode == 0 ? "sketch" : "emboss", W, H);
            write_pgm(cpu_fname, cpu_output, W, H);
            write_pgm(gpu_fname, gpu_output, W, H);
        }
    }

    free(input);
    free(blurred);
    free(cpu_output);
    free(gpu_output);
}


int main(int argc, char** argv) {
    printf("============================================\n");
    printf("  Adaptive Filter Module — Test & Benchmark\n");
    printf("  Author: Anugrah Mamgain (230962276)\n");
    printf("============================================\n");

    // Test at all four required resolutions
    int sizes[][2] = {{512,512}, {1024,1024}, {2048,2048}, {4096,4096}};
    int num_sizes = 4;

    for (int si = 0; si < num_sizes; si++) {
        test_adaptive_at_size(sizes[si][0], sizes[si][1]);
    }

    printf("\n============================================\n");
    printf("  Results Summary Table\n");
    printf("============================================\n");
    printf("  Size      | Mode     | CPU (ms) | GPU (ms) | Speedup | PSNR (dB)\n");
    printf("  ----------|----------|----------|----------|---------|----------\n");
    printf("  (See individual test results above)\n");
    printf("\n  All PSNR values must be > 40 dB for correctness.\n");
    printf("  Visual quality: compare CPU and GPU .pgm output images.\n");

    return 0;
}
