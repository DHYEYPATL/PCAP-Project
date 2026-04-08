/*******************************************************************************
 * pipeline.cu
 * Full GPU Image Stylization Pipeline — Main Entry Point
 * 
 * Author:  Rayansh Shukla (Roll No. 230962240) — Shared Task
 * 
 * Description:
 *   This is the "main" file that integrates all three CUDA modules into a
 *   complete image processing pipeline:
 * 
 *   Stage 1: ROTATION      → Rotates image by specified angle (bilinear interp.)
 *   Stage 2: CONVOLUTION    → Applies Gaussian blur (shared memory tiled)
 *   Stage 3: ADAPTIVE FILTER → Produces pencil-sketch OR emboss effect
 * 
 *   Data flow:
 *     input.pgm → [Rotation] → rotated → [Gaussian Blur] → blurred
 *                                     ↘                        ↓
 *                                      [Adaptive Filter] ← blurred
 *                                            ↓
 *                                      output_sketch.pgm / output_emboss.pgm
 * 
 *   The adaptive filter takes TWO inputs:
 *     1. The rotated image (for Sobel gradient computation)
 *     2. The blurred image (for the paper texture in the blend)
 * 
 * Compilation:
 *   nvcc -o pipeline pipeline.cu rotation.cu convolution.cu adaptive_filter.cu -lm
 * 
 * Usage:
 *   ./pipeline input.pgm [angle_degrees] [mode: 0=sketch, 1=emboss]
 *   Default: angle=45, mode=0 (pencil-sketch), alpha=0.05
 ******************************************************************************/

#include "rotation.h"
#include "convolution.h"
#include "adaptive_filter.h"
#include "pgm_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

int main(int argc, char** argv) {
    printf("============================================\n");
    printf("  GPU Image Stylization Pipeline\n");
    printf("  Rayansh | Dhyey | Anugrah\n");
    printf("============================================\n\n");

    // Parse command-line arguments
    float angle = 45.0f;        // Default rotation angle
    float alpha = 0.05f;        // Default edge sensitivity
    int mode = 0;               // Default: pencil-sketch (0=sketch, 1=emboss)

    if (argc < 2) {
        printf("Usage: %s <input.pgm> [angle_deg] [mode: 0=sketch, 1=emboss]\n", argv[0]);
        printf("\nNo input image provided. Using synthetic 512x512 test image.\n\n");
    }

    if (argc >= 3) angle = atof(argv[2]);
    if (argc >= 4) mode = atoi(argv[3]);

    // 1. Load image from file or generate synthetic
    int W, H;
    unsigned char* image;

    if (argc >= 2) {
        image = read_pgm(argv[1], &W, &H);
        if (!image) {
            fprintf(stderr, "Failed to load image '%s'. Using synthetic image.\n", argv[1]);
            W = 512; H = 512;
            image = generate_test_image(W, H);
        }
    } else {
        W = 512; H = 512;
        image = generate_test_image(W, H);
    }

    printf("Image:    %dx%d pixels\n", W, H);
    printf("Angle:    %.1f degrees\n", angle);
    printf("Alpha:    %.3f\n", alpha);
    printf("Mode:     %s\n\n", mode == 0 ? "Pencil-Sketch" : "Emboss");

    // 2. Allocate buffers for each pipeline stage output
    unsigned char* after_rotation    = (unsigned char*)malloc(W*H);
    unsigned char* after_convolution = (unsigned char*)malloc(W*H);
    unsigned char* final_output      = (unsigned char*)malloc(W*H);

    if (!after_rotation || !after_convolution || !final_output) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        return 1;
    }

    // ---- CUDA Event timing for the full pipeline ----
    cudaEvent_t pipeline_start, pipeline_stop;
    cudaEventCreate(&pipeline_start);
    cudaEventCreate(&pipeline_stop);
    cudaEventRecord(pipeline_start);

    // 3. Stage 1: Rotate by specified angle
    //    Uses bilinear interpolation for smooth output
    printf("[Stage 1] Rotating image by %.1f degrees...\n", angle);
    rotate_gpu(image, after_rotation, W, H, angle);
    printf("[Stage 1] Rotation done.\n");

    // 4. Stage 2: Apply Gaussian blur convolution
    //    Uses shared memory tiling for optimal performance
    //    The blurred result serves as "paper texture" for the sketch
    printf("[Stage 2] Applying Gaussian blur convolution...\n");
    convolve_gpu(after_rotation, after_convolution, W, H, GAUSSIAN);
    printf("[Stage 2] Convolution done.\n");

    // 5. Stage 3: Apply gradient-adaptive blending
    //    Takes the rotated image (for gradients) and blurred image (for texture)
    //    Produces pencil-sketch or emboss output
    printf("[Stage 3] Applying adaptive filter (%s mode)...\n",
           mode == 0 ? "pencil-sketch" : "emboss");
    adaptive_filter_gpu(after_rotation, after_convolution, final_output, W, H, alpha, mode);
    printf("[Stage 3] Adaptive filter done.\n");

    // Stop timing
    cudaEventRecord(pipeline_stop);
    cudaEventSynchronize(pipeline_stop);
    float pipeline_ms = 0;
    cudaEventElapsedTime(&pipeline_ms, pipeline_start, pipeline_stop);

    printf("\n[Pipeline] Total GPU time: %.2f ms\n", pipeline_ms);

    // 6. Save all stage outputs to files
    write_pgm("output_rotated.pgm", after_rotation, W, H);
    write_pgm("output_blurred.pgm", after_convolution, W, H);

    if (mode == 0) {
        write_pgm("output_sketch.pgm", final_output, W, H);
        printf("\n✓ Pipeline complete! Pencil-sketch saved to output_sketch.pgm\n");
    } else {
        write_pgm("output_emboss.pgm", final_output, W, H);
        printf("\n✓ Pipeline complete! Emboss output saved to output_emboss.pgm\n");
    }

    // Also save original for comparison
    write_pgm("output_original.pgm", image, W, H);

    // Cleanup
    cudaEventDestroy(pipeline_start);
    cudaEventDestroy(pipeline_stop);
    free(image);
    free(after_rotation);
    free(after_convolution);
    free(final_output);

    printf("\nAll outputs saved. Compare with output_original.pgm.\n");
    return 0;
}
