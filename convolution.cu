/*******************************************************************************
 * convolution.cu
 * 2D Convolution with Shared Memory Tiling Optimization
 * 
 * Author:  Dhyey Patel (Roll No. 230962188)
 * Module:  Convolution (Stage 2 of the 3-module pipeline)
 * 
 * Description:
 *   Implements 2D image convolution using three approaches:
 *     1. CPU sequential (reference)
 *     2. GPU naive (global memory only)
 *     3. GPU tiled (shared memory optimization — the KEY contribution)
 * 
 *   Supports three filter types:
 *     - Gaussian blur: Smooths the image using a 3x3 weighted average
 *     - Sobel edge detection: Computes gradient magnitude |∇I| = √(Gx²+Gy²)
 *     - Emboss: Creates a 3D raised effect using directional gradient + 128 offset
 * 
 * Shared Memory Tiling — Why It Matters:
 *   Without tiling: each thread reads 9 values from GLOBAL memory (400+ cycle latency)
 *   With tiling:    256 threads cooperatively load a (TILE+2)x(TILE+2) region into
 *                   SHARED memory (5 cycle latency), then each thread reads from shared.
 * 
 *   Memory access improvement:
 *     Naive:  9 global reads per pixel
 *     Tiled:  (18×18)/(16×16) ≈ 1.27 global reads per pixel (7x fewer!)
 * 
 * Constant Memory:
 *   Filter weights are stored in __constant__ memory, which is:
 *     - Cached in a dedicated read-only cache
 *     - Broadcast to all threads reading the same address simultaneously
 *     - Perfect for small, read-only data like 3x3 filter kernels
 * 
 * Compilation:
 *   nvcc -o test_convolution test_convolution.cpp convolution.cu -lm
 ******************************************************************************/

#include "convolution.h"
#include <math.h>
#include <string.h>
#include <cuda_runtime.h>

/* ---------------------------------------------------------------------------
 * Constant Memory — Filter weights stored on GPU in cached read-only memory
 *
 * We store up to 75 floats:
 *   - [0..24]  : 5x5 Gaussian kernel (primary) OR 3x3 in first 9 slots
 *   - [25..49] : Sobel Gy (if needed)
 *   - We keep the 3×3 kernels as first 9 slots for backward compat.
 * --------------------------------------------------------------------------*/
__constant__ float d_filter[75];   // 25 for 5×5 kernel + 25 for Gy + 25 spare
__constant__ int   d_ksize;        // kernel size: 3 or 5

/* ---------------------------------------------------------------------------
 * Build a Gaussian kernel of given size with given sigma on CPU
 * --------------------------------------------------------------------------*/
static void make_gaussian(float* k, int ksize, float sigma) {
    int R = ksize / 2;
    float sum = 0;
    for (int ky = -R; ky <= R; ky++)
        for (int kx = -R; kx <= R; kx++) {
            float v = expf(-(kx*kx + ky*ky) / (2*sigma*sigma));
            k[(ky+R)*ksize+(kx+R)] = v;
            sum += v;
        }
    int n = ksize*ksize;
    for (int i = 0; i < n; i++) k[i] /= sum;
}


/* ===========================================================================
 * CPU VERSION — Sequential reference implementation
 * ===========================================================================
 * Standard 2D convolution: for each pixel (x,y), sum the products of
 * its 3x3 neighbourhood with the corresponding filter weights.
 * 
 * Mathematical definition:
 *   output(x,y) = ΣΣ input(x+kx, y+ky) × kernel(kx+1, ky+1)
 *   where kx, ky ∈ {-1, 0, +1}
 * 
 * Sobel is special: requires TWO convolutions (Gx and Gy), then
 * computes gradient magnitude = sqrt(Gx² + Gy²).
 * =========================================================================*/
void convolve_cpu(unsigned char* input, unsigned char* output,
                  int W, int H, FilterType filter) {

    // ---- 5×5 Gaussian (sigma=2.0) for strong visible smoothing ----
    float gauss5[25];
    make_gaussian(gauss5, 5, 2.0f);

    // ---- 3×3 kernels for Sobel and Emboss ----
    // Emboss: stronger directional kernel for clear 3D effect
    //   | -2  -1   0 |
    //   | -1   1   1 |
    //   |  0   1   2 |
    float e3[9] = {-2,-1,0, -1,1,1, 0,1,2};
    (void)e3;  // used below

    // Process every pixel
    for (int y=0; y<H; y++) {
        for (int x=0; x<W; x++) {

            if (filter == SOBEL) {
                // Sobel Gx / Gy — 3×3 directional gradient kernels
                float gx_k[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
                float gy_k[3][3]={{-1,-2,-1},{0,0,0},{1,2,1}};
                float Gx=0, Gy=0;
                for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
                    int ix=x+kx, iy=y+ky;
                    float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
                    Gx += p * gx_k[ky+1][kx+1];
                    Gy += p * gy_k[ky+1][kx+1];
                }
                // Normalize gradient to [0,255] range
                float mag = sqrtf(Gx*Gx + Gy*Gy);
                // Contrast-stretch: scale so full [0,max] maps to [0,255]
                output[y*W+x] = (unsigned char)fminf(mag, 255.0f);

            } else if (filter == GAUSSIAN) {
                // 5×5 Gaussian (sigma=2.0) — stronger visible smoothing
                int R = 2;
                float sum = 0;
                for(int ky=-R;ky<=R;ky++) for(int kx=-R;kx<=R;kx++) {
                    int ix=x+kx, iy=y+ky;
                    float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
                    sum += p * gauss5[(ky+R)*5+(kx+R)];
                }
                output[y*W+x] = (unsigned char)fminf(fmaxf(sum,0),255);

            } else {  // EMBOSS — stronger 3×3 directional kernel
                float emb[3][3] = {{-2,-1,0},{-1,1,1},{0,1,2}};
                float sum = 0;
                for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
                    int ix=x+kx, iy=y+ky;
                    float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
                    sum += p * emb[ky+1][kx+1];
                }
                sum += 128;  // shift to visible range
                output[y*W+x] = (unsigned char)fminf(fmaxf(sum,0),255);
            }
        }
    }
}


/* ===========================================================================
 * NAIVE GPU KERNEL — Global memory only, no optimization
 * ===========================================================================
 * Each thread computes one output pixel by reading its 9 neighbours
 * directly from global GPU memory. This is functionally correct but slow
 * because global memory has ~400 cycle latency.
 * 
 * This version exists purely to demonstrate the performance gap between
 * unoptimized and shared-memory-tiled GPU code.
 * 
 * Parameters:
 *   mode: 0=Gaussian, 1=Sobel, 2=Emboss (matches FilterType enum)
 * =========================================================================*/
__global__ void convolve_naive_kernel(unsigned char* input, unsigned char* output,
                                     int W, int H, int mode) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    if (mode == 1) {  // Sobel
        float gx_k[9] = {-1,0,1,-2,0,2,-1,0,1};
        float gy_k[9] = {-1,-2,-1,0,0,0,1,2,1};
        float Gx=0, Gy=0;
        int ki=0;
        for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
            int ix=x+kx, iy=y+ky;
            float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
            Gx += p * gx_k[ki];
            Gy += p * gy_k[ki];
            ki++;
        }
        float mag = sqrtf(Gx*Gx + Gy*Gy);
        output[y*W+x] = (unsigned char)fminf(mag, 255.0f);

    } else if (mode == 0) {  // Gaussian — reads 5×5 kernel from constant memory
        float sum = 0;
        int ki = 0;
        int R = d_ksize / 2;
        for(int ky=-R;ky<=R;ky++) for(int kx=-R;kx<=R;kx++) {
            int ix=x+kx, iy=y+ky;
            float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
            sum += p * d_filter[ki++];
        }
        output[y*W+x] = (unsigned char)fminf(fmaxf(sum,0),255);

    } else {  // Emboss — stronger directional kernel
        float emb[9] = {-2,-1,0,-1,1,1,0,1,2};
        float sum = 0;
        int ki = 0;
        for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
            int ix=x+kx, iy=y+ky;
            float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
            sum += p * emb[ki++];
        }
        sum += 128;
        output[y*W+x] = (unsigned char)fminf(fmaxf(sum,0),255);
    }
}


/* ===========================================================================
 * TILED GPU KERNEL — Shared Memory Optimization (THE KEY CONTRIBUTION)
 * ===========================================================================
 * 
 * Shared memory tiling explained:
 * --------------------------------
 * Problem: In the naive kernel, each of the 256 threads in a block independently
 *          reads 9 pixels from slow global memory = 2,304 global reads per block.
 *          But many of these reads are REDUNDANT — neighbouring threads share pixels!
 * 
 * Solution: All 256 threads COOPERATIVELY load a (TILE+2)x(TILE+2) = 18x18 region
 *           into fast __shared__ memory (5-cycle latency vs 400-cycle global).
 *           Then each thread reads its 9 neighbours from shared memory.
 * 
 * The "halo" concept:
 *   The 16x16 tile of output pixels needs a 1-pixel border (halo) on all sides
 *   for the 3x3 convolution to have all its neighbours. So we load 18x18 total.
 * 
 *   +---------+---------+---------+
 *   | halo    | halo    | halo    |   ← row of halo pixels (from adjacent tiles)
 *   +---------+---------+---------+
 *   | halo    | 16x16   | halo    |   ← actual tile with halo border
 *   |         | tile    |         |
 *   +---------+---------+---------+
 *   | halo    | halo    | halo    |
 *   +---------+---------+---------+
 * 
 * Memory efficiency:
 *   Global reads per block:  18 × 18 = 324  (loaded cooperatively)
 *   Shared reads per block:  256 × 9 = 2304 (each thread reads 9 from shared)
 *   Ratio: 324 / 2304 = 0.14 — we reduced global reads by ~7x!
 * 
 * Tile size choice (TILE_W=16, TILE_H=16):
 *   - Matches block dimensions for simple thread-to-tile mapping
 *   - 18x18 shared memory = 324 floats = 1296 bytes — well within 48KB limit
 *   - Allows 32+ blocks per SM for high occupancy
 * =========================================================================*/

// Tile and halo dimensions
#define TILE_W 16    // tile width (matches blockDim.x)
#define TILE_H 16    // tile height (matches blockDim.y)
#define RADIUS  2    // max halo radius for 5x5 kernel (kernel_size/2 = 5/2 = 2)
#define SHARED_W (TILE_W + 2*RADIUS)  // = 20 — shared memory width
#define SHARED_H (TILE_H + 2*RADIUS)  // = 20 — shared memory height

__global__ void convolve_tiled_kernel(unsigned char* input, unsigned char* output,
                                      int W, int H, int mode) {

    // Allocate shared memory — visible to all 256 threads in THIS block
    // __shared__ memory is on-chip SRAM: ~5 cycle latency vs ~400 for global
    __shared__ float tile[SHARED_H][SHARED_W];

    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * TILE_W + tx;  // global pixel x
    int y = blockIdx.y * TILE_H + ty;  // global pixel y

    // ---- STEP 1: Cooperative tile loading ----
    // All 256 threads in the block WORK TOGETHER to load the 18x18 shared region.
    // The loop handles cases where 18x18 > 16x16 (the extra halo elements).
    for (int sy = ty; sy < SHARED_H; sy += TILE_H) {
        for (int sx = tx; sx < SHARED_W; sx += TILE_W) {
            // Map shared memory coordinates to global image coordinates
            // The "-RADIUS" offset accounts for the halo: shared[0][0] maps
            // to one pixel BEFORE the tile's top-left corner in global memory
            int gx = blockIdx.x * TILE_W + sx - RADIUS;
            int gy = blockIdx.y * TILE_H + sy - RADIUS;

            // Load pixel (with zero-padding for out-of-bounds)
            tile[sy][sx] = (gx >= 0 && gx < W && gy >= 0 && gy < H)
                           ? input[gy*W+gx] : 0.0f;
        }
    }

    // ---- STEP 2: Synchronization barrier ----
    // CRITICAL: All threads must finish loading BEFORE any thread reads.
    // Without this, a thread might read from shared memory that hasn't
    // been loaded yet by another thread → race condition → wrong results.
    __syncthreads();

    // ---- STEP 3: Compute convolution from fast shared memory ----
    if (x >= W || y >= H) return;

    int R = d_ksize / 2;

    if (mode == 1) {  // Sobel — 3×3, stored in slots [0..8] and [9..17]
        float Gx=0, Gy=0;
        int ki=0;
        for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++) {
            float p = tile[ty+ky][tx+kx];
            Gx += p * d_filter[ki];
            Gy += p * d_filter[9+ki];
            ki++;
        }
        float mag = sqrtf(Gx*Gx + Gy*Gy);
        // Normalize gradient to [0,255]
        output[y*W+x] = (unsigned char)fminf(mag, 255.0f);

    } else if (mode == 0) {  // Gaussian — 5×5 from constant memory
        float sum = 0;
        int ki = 0;
        for(int ky=0;ky<d_ksize;ky++) for(int kx=0;kx<d_ksize;kx++) {
            // Shared memory tile was loaded with full halo, offset by R
            sum += tile[ty+ky][tx+kx] * d_filter[ki++];
        }
        output[y*W+x] = (unsigned char)fminf(fmaxf(sum,0),255);

    } else {  // Emboss — stronger directional 3×3
        float emb[9] = {-2,-1,0,-1,1,1,0,1,2};
        float sum = 0;
        int ki = 0;
        for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++) {
            sum += tile[ty+ky][tx+kx] * emb[ki++];
        }
        sum += 128;
        output[y*W+x] = (unsigned char)fminf(fmaxf(sum,0),255);
    }
    (void)R;
}


/* ===========================================================================
 * Helper: Upload filter weights to GPU constant memory
 * ===========================================================================*/
static void upload_filter(FilterType filter) {
    float h_filter[75];
    memset(h_filter, 0, sizeof(h_filter));
    int ksize = 3;

    if (filter == GAUSSIAN) {
        // 5×5 Gaussian with sigma=2.0 for strong, visible smoothing
        ksize = 5;
        make_gaussian(h_filter, 5, 2.0f);

    } else if (filter == SOBEL) {
        // Sobel Gx in [0..8], Gy in [9..17]
        float gx[9] = {-1,0,1, -2,0,2, -1,0,1};
        float gy[9] = {-1,-2,-1, 0,0,0, 1,2,1};
        memcpy(h_filter,   gx, 9*sizeof(float));
        memcpy(h_filter+9, gy, 9*sizeof(float));

    } else { // EMBOSS — stronger directional kernel
        float e[9] = {-2,-1,0, -1,1,1, 0,1,2};
        memcpy(h_filter, e, 9*sizeof(float));
    }

    cudaMemcpyToSymbol(d_filter, h_filter, sizeof(h_filter));
    cudaMemcpyToSymbol(d_ksize, &ksize, sizeof(int));
}


/* ===========================================================================
 * GPU WRAPPER — Tiled convolution (optimized, public API)
 * ===========================================================================*/
void convolve_gpu(unsigned char* h_input, unsigned char* h_output,
                  int W, int H, FilterType filter) {

    int size = W * H;

    // Upload filter weights to GPU constant memory
    upload_filter(filter);

    // Allocate device memory
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);
    cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

    // Launch tiled kernel
    // Block = 16x16, Grid = enough tiles to cover the image
    dim3 block(TILE_W, TILE_H);
    dim3 grid((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H);

    int mode = (filter == GAUSSIAN) ? 0 : (filter == SOBEL) ? 1 : 2;
    convolve_tiled_kernel<<<grid, block>>>(d_input, d_output, W, H, mode);
    cudaDeviceSynchronize();

    // Copy result back and clean up
    cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost);
    cudaFree(d_input);
    cudaFree(d_output);
}


/* ===========================================================================
 * GPU WRAPPER — Naive convolution (for benchmarking comparison)
 * ===========================================================================*/
void convolve_gpu_naive(unsigned char* h_input, unsigned char* h_output,
                        int W, int H, FilterType filter) {

    int size = W * H;

    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);
    cudaMemcpy(d_input, h_input, size, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16);

    int mode = (filter == GAUSSIAN) ? 0 : (filter == SOBEL) ? 1 : 2;
    convolve_naive_kernel<<<grid, block>>>(d_input, d_output, W, H, mode);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost);
    cudaFree(d_input);
    cudaFree(d_output);
}
