/*******************************************************************************
 * benchmark.cpp
 * Full Pipeline Benchmarking Harness
 * 
 * Author:  Dhyey Patel (Roll No. 230962188) — Shared Task
 * 
 * Description:
 *   Runs the complete GPU pipeline (rotation → convolution → adaptive filter)
 *   on all 4 required image resolutions:
 *     512×512, 1024×1024, 2048×2048, 4096×4096
 * 
 *   Each test runs 10 times to obtain statistically stable results.
 *   Reports: mean time, standard deviation, and speedup ratio (CPU vs GPU).
 *   Saves results to benchmark_results.csv for inclusion in the final report.
 * 
 *   Also benchmarks individual modules separately to isolate per-stage timing.
 * 
 * Compilation:
 *   nvcc -o benchmark benchmark.cpp rotation.cu convolution.cu adaptive_filter.cu -lm
 * 
 * Output:
 *   benchmark_results.csv — CSV file with columns:
 *     resolution, gpu_pipeline_mean_ms, gpu_pipeline_stddev_ms,
 *     cpu_pipeline_mean_ms, speedup
 ******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <cuda_runtime.h>
#include "rotation.h"
#include "convolution.h"
#include "adaptive_filter.h"
#include "pgm_utils.h"

#define NUM_RUNS 10

/* ---------------------------------------------------------------------------
 * Benchmark one image size: run full pipeline 10 times, report mean + stddev
 * --------------------------------------------------------------------------*/
void benchmark_one_size(int W, int H, FILE* csv) {
    int N = W * H;
    printf("\n=== Benchmarking %dx%d (%d pixels) ===\n", W, H, N);

    // Allocate buffers
    unsigned char* img  = (unsigned char*)malloc(N);
    unsigned char* buf1 = (unsigned char*)malloc(N);
    unsigned char* buf2 = (unsigned char*)malloc(N);
    unsigned char* out  = (unsigned char*)malloc(N);

    // Fill image with synthetic data (deterministic pattern for reproducibility)
    for(int i=0; i<N; i++) img[i] = i % 256;

    // ======== GPU Pipeline Benchmark ========
    float gpu_times[NUM_RUNS];

    // Warm-up run (first CUDA call has context initialization overhead)
    rotate_gpu(img, buf1, W, H, 45.0f);
    convolve_gpu(buf1, buf2, W, H, GAUSSIAN);
    adaptive_filter_gpu(buf1, buf2, out, W, H, 0.05f, 0);

    for(int run = 0; run < NUM_RUNS; run++) {
        cudaEvent_t s, e;
        cudaEventCreate(&s);
        cudaEventCreate(&e);
        cudaEventRecord(s);

        // Full pipeline: rotation → convolution → adaptive filter
        rotate_gpu(img, buf1, W, H, 45.0f);
        convolve_gpu(buf1, buf2, W, H, GAUSSIAN);
        adaptive_filter_gpu(buf1, buf2, out, W, H, 0.05f, 0);

        cudaEventRecord(e);
        cudaEventSynchronize(e);
        cudaEventElapsedTime(&gpu_times[run], s, e);
        cudaEventDestroy(s);
        cudaEventDestroy(e);
    }

    // GPU statistics
    float gpu_mean = 0, gpu_stddev = 0;
    for(int i=0; i<NUM_RUNS; i++) gpu_mean += gpu_times[i];
    gpu_mean /= NUM_RUNS;
    for(int i=0; i<NUM_RUNS; i++) gpu_stddev += powf(gpu_times[i] - gpu_mean, 2);
    gpu_stddev = sqrtf(gpu_stddev / NUM_RUNS);

    // ======== CPU Pipeline Benchmark ========
    float cpu_times[NUM_RUNS];

    for(int run = 0; run < NUM_RUNS; run++) {
        clock_t start = clock();

        rotate_cpu(img, buf1, W, H, 45.0f);
        convolve_cpu(buf1, buf2, W, H, GAUSSIAN);
        adaptive_filter_cpu(buf1, buf2, out, W, H, 0.05f, 0);

        clock_t end = clock();
        cpu_times[run] = (float)(end - start) / CLOCKS_PER_SEC * 1000.0f;
    }

    // CPU statistics
    float cpu_mean = 0, cpu_stddev = 0;
    for(int i=0; i<NUM_RUNS; i++) cpu_mean += cpu_times[i];
    cpu_mean /= NUM_RUNS;
    for(int i=0; i<NUM_RUNS; i++) cpu_stddev += powf(cpu_times[i] - cpu_mean, 2);
    cpu_stddev = sqrtf(cpu_stddev / NUM_RUNS);

    // Speedup
    float speedup = cpu_mean / gpu_mean;

    // ======== Individual Module Timing (GPU only) ========
    float rot_time=0, conv_time=0, adapt_time=0;

    // Rotation
    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    rotate_gpu(img, buf1, W, H, 45.0f);
    cudaEventRecord(e); cudaEventSynchronize(e);
    cudaEventElapsedTime(&rot_time, s, e);

    // Convolution
    cudaEventRecord(s);
    convolve_gpu(buf1, buf2, W, H, GAUSSIAN);
    cudaEventRecord(e); cudaEventSynchronize(e);
    cudaEventElapsedTime(&conv_time, s, e);

    // Adaptive filter
    cudaEventRecord(s);
    adaptive_filter_gpu(buf1, buf2, out, W, H, 0.05f, 0);
    cudaEventRecord(e); cudaEventSynchronize(e);
    cudaEventElapsedTime(&adapt_time, s, e);

    cudaEventDestroy(s); cudaEventDestroy(e);

    // Print results
    printf("  GPU Pipeline:      %.2f ± %.2f ms\n", gpu_mean, gpu_stddev);
    printf("  CPU Pipeline:      %.2f ± %.2f ms\n", cpu_mean, cpu_stddev);
    printf("  Speedup (CPU/GPU): %.2fx\n", speedup);
    printf("  --- Per-module GPU timing ---\n");
    printf("    Rotation:        %.2f ms\n", rot_time);
    printf("    Convolution:     %.2f ms\n", conv_time);
    printf("    Adaptive Filter: %.2f ms\n", adapt_time);

    // Write to CSV
    fprintf(csv, "%dx%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
            W, H, gpu_mean, gpu_stddev, cpu_mean, cpu_stddev, speedup,
            rot_time, conv_time, adapt_time);

    free(img); free(buf1); free(buf2); free(out);
}


int main() {
    printf("============================================\n");
    printf("  Full Pipeline Benchmark\n");
    printf("  Author: Dhyey Patel (230962188)\n");
    printf("  Pipeline: Rotation → Convolution → Adaptive Filter\n");
    printf("  Runs: %d per size, Angle: 45°, Alpha: 0.05\n", NUM_RUNS);
    printf("============================================\n");

    // Open CSV output file
    FILE* csv = fopen("benchmark_results.csv", "w");
    if (!csv) {
        fprintf(stderr, "Error: Cannot create benchmark_results.csv\n");
        return 1;
    }

    // CSV header
    fprintf(csv, "resolution,gpu_mean_ms,gpu_stddev_ms,cpu_mean_ms,cpu_stddev_ms,"
                 "speedup,rotation_ms,convolution_ms,adaptive_ms\n");

    // Run benchmarks at all four required sizes
    benchmark_one_size(512,  512,  csv);
    benchmark_one_size(1024, 1024, csv);
    benchmark_one_size(2048, 2048, csv);
    benchmark_one_size(4096, 4096, csv);

    fclose(csv);

    printf("\n============================================\n");
    printf("  Results saved to benchmark_results.csv\n");
    printf("============================================\n");
    printf("\n  CSV format:\n");
    printf("  resolution, gpu_mean, gpu_stddev, cpu_mean, cpu_stddev,\n");
    printf("  speedup, rotation_ms, convolution_ms, adaptive_ms\n");
    printf("\n  Use these numbers for the final report Results section.\n");

    return 0;
}
