/*******************************************************************************
 * rotation.cu
 * GPU-Accelerated Image Rotation using Bilinear Interpolation
 * 
 * Author:  Rayansh Shukla (Roll No. 230962240)
 * Module:  Rotation (Stage 1 of the 3-module pipeline)
 * 
 * Description:
 *   This file implements image rotation on both CPU and NVIDIA GPU using CUDA.
 *   For each pixel in the OUTPUT image, we compute where it "came from" in
 *   the INPUT image using inverse rotation math. Since the source coordinates
 *   are typically non-integer, we use bilinear interpolation to blend the
 *   4 nearest neighbour pixels, producing a smooth, alias-free result.
 * 
 * Key Concepts:
 *   - Inverse rotation:  Instead of pushing input pixels to output positions
 *     (which causes holes), we PULL from input for every output position.
 *   - Bilinear interpolation: Weighted average of the 4 neighbours surrounding
 *     a non-integer source coordinate, using fractional distances as weights.
 *   - CUDA parallelism: Each GPU thread handles exactly ONE output pixel.
 *     With a 16x16 block size, 256 threads run per block simultaneously.
 * 
 * Performance:
 *   Block size 16x16 = 256 threads/block is chosen because:
 *     1. 256 is a multiple of the GPU warp size (32), ensuring full utilisation
 *     2. 16x16 provides good 2D spatial locality for image operations
 *     3. Leaves enough registers/shared memory for multiple blocks per SM
 * 
 * Compilation:
 *   nvcc -o test_rotation test_rotation.cpp rotation.cu -lm
 * 
 * Usage:
 *   ./test_rotation lena.pgm
 ******************************************************************************/

#include "rotation.h"
#include <math.h>       // for cosf, sinf, floorf, sqrtf
#include <cuda_runtime.h>

/* ===========================================================================
 * CPU VERSION — Sequential reference implementation
 * ===========================================================================
 * This function processes pixels one at a time using nested for-loops.
 * It serves as the ground-truth reference: the GPU result is compared against
 * this output using PSNR to verify correctness.
 * 
 * Time complexity: O(W * H) — processes each pixel sequentially.
 * On a 1024x1024 image (~1M pixels), this typically takes 50-200ms on CPU.
 * =========================================================================*/
void rotate_cpu(unsigned char* input, unsigned char* output,
                int W, int H, float angle_deg) {

    // Convert degrees to radians: radians = degrees × (π / 180)
    // We use single-precision (float) throughout for consistency with GPU
    float angle = angle_deg * 3.14159265f / 180.0f;

    // Image centre coordinates — rotation pivot point
    // Using float division so centre is between pixels for even-sized images
    float cx = W / 2.0f;  // centre x
    float cy = H / 2.0f;  // centre y

    // Pre-compute trig values once (reused for every pixel)
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    // Process every pixel in the output image
    for (int oy = 0; oy < H; oy++) {
        for (int ox = 0; ox < W; ox++) {

            // STEP 1: Translate to origin-centred coordinates
            // We subtract the centre so rotation happens around the image centre,
            // not the top-left corner (which would cause the image to swing wildly)
            float dx = ox - cx;
            float dy = oy - cy;

            // STEP 2: Inverse rotation — find where this output pixel came from
            // Forward rotation:  x' = x*cos - y*sin,  y' = x*sin + y*cos
            // Inverse rotation:  x  = x'*cos + y'*sin, y = -x'*sin + y'*cos
            // We use INVERSE because we want: "for this OUTPUT pixel, where in INPUT?"
            float ix = dx * cos_a + dy * sin_a + cx;
            float iy = -dx * sin_a + dy * cos_a + cy;

            // STEP 3: Bilinear interpolation
            // ix and iy are floating-point (e.g., 34.7, 12.3)
            // We need to sample between the 4 surrounding integer coordinates:
            //
            //   (x0,y0)----(x1,y0)      p00 ---- p10
            //      |   (ix,iy)  |    =    |  blend  |
            //   (x0,y1)----(x1,y1)      p01 ---- p11
            //
            int x0 = (int)floorf(ix);  int x1 = x0 + 1;
            int y0 = (int)floorf(iy);  int y1 = y0 + 1;

            // Fractional parts: how far between the two neighbours
            // fx=0.0 means exactly at x0, fx=1.0 means exactly at x1
            float fx = ix - x0;
            float fy = iy - y0;

            // Read 4 neighbouring pixels — use 0 (black) if outside image bounds
            // This boundary check ensures we don't access memory out of range
            float p00 = (x0>=0&&x0<W&&y0>=0&&y0<H) ? input[y0*W+x0] : 0;
            float p10 = (x1>=0&&x1<W&&y0>=0&&y0<H) ? input[y0*W+x1] : 0;
            float p01 = (x0>=0&&x0<W&&y1>=0&&y1<H) ? input[y1*W+x0] : 0;
            float p11 = (x1>=0&&x1<W&&y1>=0&&y1<H) ? input[y1*W+x1] : 0;

            // Bilinear blend formula:
            // val = (1-fx)*(1-fy)*p00   (contribution from top-left)
            //     + fx*(1-fy)*p10       (contribution from top-right)
            //     + (1-fx)*fy*p01       (contribution from bottom-left)
            //     + fx*fy*p11           (contribution from bottom-right)
            //
            // The weights (1-fx)*(1-fy), fx*(1-fy), etc. always sum to 1.0,
            // ensuring the output value stays in valid [0, 255] range.
            float val = (1-fx)*(1-fy)*p00 + fx*(1-fy)*p10
                      + (1-fx)*fy*p01     + fx*fy*p11;

            output[oy*W+ox] = (unsigned char)val;
        }
    }
}

/* ===========================================================================
 * GPU KERNEL — Parallel rotation (one thread per output pixel)
 * ===========================================================================
 * __global__ keyword: this function runs ON the GPU, called FROM the CPU.
 * 
 * Instead of nested for-loops, each CUDA thread computes exactly ONE pixel.
 * The GPU runs thousands of these threads simultaneously across its cores.
 * 
 * Thread mapping to pixels:
 *   ox = blockIdx.x * blockDim.x + threadIdx.x  (column in image)
 *   oy = blockIdx.y * blockDim.y + threadIdx.y  (row in image)
 * 
 * With blockDim = (16, 16) and an image of 1024x1024:
 *   gridDim = (64, 64) = 4096 blocks
 *   Total threads = 4096 * 256 = 1,048,576 (one per pixel)
 * 
 * Parameters:
 *   cos_a, sin_a: pre-computed trig values (computed on CPU to avoid
 *                 redundant computation by each of the million+ threads)
 * =========================================================================*/
__global__ void rotate_kernel(unsigned char* input, unsigned char* output,
                              int W, int H, float cos_a, float sin_a) {

    // Each thread calculates which pixel it is responsible for
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;

    // Guard clause: threads beyond the image boundary do nothing
    // This is necessary because grid dimensions are rounded UP to the nearest
    // multiple of block size, so edge blocks may have "extra" threads
    if (ox >= W || oy >= H) return;

    // Centre of rotation
    float cx = W / 2.0f, cy = H / 2.0f;
    float dx = ox - cx, dy = oy - cy;

    // Inverse rotation — identical math to CPU version
    float ix = dx * cos_a + dy * sin_a + cx;
    float iy = -dx * sin_a + dy * cos_a + cy;

    // Bilinear interpolation — identical to CPU version
    int x0 = (int)floorf(ix); int x1 = x0 + 1;
    int y0 = (int)floorf(iy); int y1 = y0 + 1;
    float fx = ix - x0, fy = iy - y0;

    float p00 = (x0>=0&&x0<W&&y0>=0&&y0<H) ? input[y0*W+x0] : 0;
    float p10 = (x1>=0&&x1<W&&y0>=0&&y0<H) ? input[y0*W+x1] : 0;
    float p01 = (x0>=0&&x0<W&&y1>=0&&y1<H) ? input[y1*W+x0] : 0;
    float p11 = (x1>=0&&x1<W&&y1>=0&&y1<H) ? input[y1*W+x1] : 0;

    float val = (1-fx)*(1-fy)*p00 + fx*(1-fy)*p10
              + (1-fx)*fy*p01     + fx*fy*p11;

    output[oy*W+ox] = (unsigned char)val;
}

/* ===========================================================================
 * GPU WRAPPER — Manages GPU memory and launches the kernel
 * ===========================================================================
 * This is the public API function that external code (tests, pipeline) calls.
 * It encapsulates all CUDA-specific operations:
 *   1. cudaMalloc   — allocate memory on the GPU (device)
 *   2. cudaMemcpy   — transfer data from CPU (host) to GPU (device)
 *   3. kernel<<<>>> — launch the parallel kernel on 256 threads per block
 *   4. cudaMemcpy   — transfer results back from GPU to CPU
 *   5. cudaFree     — release GPU memory
 * 
 * Memory flow:
 *   CPU RAM (h_input) → GPU VRAM (d_input) → kernel processes → 
 *   GPU VRAM (d_output) → CPU RAM (h_output)
 * =========================================================================*/
void rotate_gpu(unsigned char* h_input, unsigned char* h_output,
                int W, int H, float angle_deg) {

    // Pre-compute trigonometry on CPU (done once, not per-thread)
    float angle = angle_deg * 3.14159265f / 180.0f;
    float cos_a = cosf(angle), sin_a = sinf(angle);

    // Total bytes needed: width × height × 1 byte per pixel (grayscale)
    int size = W * H * sizeof(unsigned char);

    // Allocate GPU memory for input and output images
    // d_ prefix = "device" (GPU) memory, h_ prefix = "host" (CPU) memory
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);

    // Copy input image from CPU RAM to GPU VRAM
    // Direction: HostToDevice (CPU → GPU)
    cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

    // Set up the 2D thread/block layout:
    // block(16, 16) = 256 threads per block — a standard choice because:
    //   - 256 is a multiple of warp size (32), preventing warp divergence
    //   - 16x16 provides good 2D cache locality for image pixels
    // grid = ceiling(width/16, height/16) = enough blocks to cover image
    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16);

    // Launch the kernel — this runs on the GPU
    // <<<grid, block>>> syntax is CUDA-specific: specifies the parallel layout
    rotate_kernel<<<grid, block>>>(d_input, d_output, W, H, cos_a, sin_a);

    // Wait for all GPU threads to complete before reading results
    cudaDeviceSynchronize();

    // Copy result back from GPU VRAM to CPU RAM
    // Direction: DeviceToHost (GPU → CPU)
    cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost);

    // Free GPU memory (important to prevent memory leaks)
    cudaFree(d_input);
    cudaFree(d_output);
}
