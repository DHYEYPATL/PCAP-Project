/*******************************************************************************
 * adaptive_filter.cu
 * Gradient-Adaptive Blending — The Novel Contribution
 *
 * Author:  Anugrah Mamgain (Roll No. 230962276)
 *
 * KEY IMPROVEMENTS (v2):
 *   - Gradient normalized to [0,1] by dividing raw magnitude by 255
 *   - alpha increased to 5.0 for strong, clearly visible edge emphasis
 *   - Blending: sketch = (1-w) × blurred + w × (1 - grad_norm) × 255
 *     This keeps smooth regions near-white (paper) and edges near-black (strokes)
 *   - Contrast stretching on final output ensures full 0–255 dynamic range
 *   - Added grad_magnitude_gpu() for separate gradient vis output
 ******************************************************************************/

#include "adaptive_filter.h"
#include <math.h>
#include <cuda_runtime.h>

/* ===========================================================================
 * CPU VERSION — Sequential reference implementation (v2)
 * ===========================================================================
 * Formula (v2):
 *   grad_norm  = sqrt(Gx^2 + Gy^2) / 255        -- normalized to [0,1]
 *   w          = tanh(alpha * grad_norm)          -- alpha = 5.0
 *   sketch     = (1-w) * blurred + w * (1 - grad_norm) * 255
 *
 *   Smooth region: grad_norm~0 -> w~0 -> output~blurred (paper texture)
 *   Strong edge:   grad_norm~1 -> w~1 -> output~0        (dark pencil stroke)
 * =========================================================================*/
void adaptive_filter_cpu(unsigned char* input, unsigned char* blurred,
                         unsigned char* output, int W, int H,
                         float alpha, int mode) {

    float gx_k[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    float gy_k[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};

    // First pass: compute min/max for contrast stretching
    float out_min = 1e9f, out_max = -1e9f;
    float* raw = (float*)malloc(W*H*sizeof(float));

    for(int y=0; y<H; y++) {
        for(int x=0; x<W; x++) {

            float Gx=0, Gy=0;
            for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
                int ix=x+kx, iy=y+ky;
                float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0;
                Gx += p * gx_k[ky+1][kx+1];
                Gy += p * gy_k[ky+1][kx+1];
            }

            float grad     = sqrtf(Gx*Gx + Gy*Gy);
            float grad_norm = grad / 255.0f;  // normalize to [0,1]
            if (grad_norm > 1.0f) grad_norm = 1.0f;

            if (mode == 0) {  // PENCIL SKETCH
                // Blend weight: tanh with alpha=5 gives strong edge response
                float w = tanhf(alpha * grad_norm);
                float blur_val = (float)blurred[y*W+x];
                // Corrected formula:
                //   smooth areas (w~0) -> output~blurred (paper)
                //   edges      (w~1) -> output~(1-grad_norm)*255 (dark stroke)
                float result = (1.0f - w) * blur_val + w * (1.0f - grad_norm) * 255.0f;
                raw[y*W+x] = result;
                if (result < out_min) out_min = result;
                if (result > out_max) out_max = result;

            } else {  // EMBOSS
                float result = Gx + 128.0f;
                raw[y*W+x] = result;
                if (result < out_min) out_min = result;
                if (result > out_max) out_max = result;
            }
        }
    }

    // Contrast stretch: map [out_min,out_max] -> [0,255]
    float range = out_max - out_min;
    if (range < 1.0f) range = 1.0f;
    for (int i=0; i<W*H; i++) {
        float v = (raw[i] - out_min) / range * 255.0f;
        output[i] = (unsigned char)fminf(fmaxf(v,0),255);
    }
    free(raw);
}


/* ===========================================================================
 * GPU KERNEL — Pencil sketch / Emboss (v2, one thread per pixel)
 * ===========================================================================
 * v2 improvements:
 *   - grad_norm = grad / 255 -> [0,1]
 *   - w = tanh(alpha * grad_norm)   alpha=5 recommended
 *   - sketch = (1-w)*blur + w*(1-grad_norm)*255
 *   - Emboss: Gx + 128, clamped
 * =========================================================================*/
__global__ void adaptive_filter_kernel(unsigned char* input, unsigned char* blurred,
                                       unsigned char* output,
                                       int W, int H, float alpha, int mode) {

    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float gx_k[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    float gy_k[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};

    float Gx=0, Gy=0;
    for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
        int ix=x+kx, iy=y+ky;
        float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0.0f;
        Gx+=p*gx_k[ky+1][kx+1]; Gy+=p*gy_k[ky+1][kx+1];
    }

    float grad      = sqrtf(Gx*Gx + Gy*Gy);
    float grad_norm = fminf(grad / 255.0f, 1.0f);  // normalize to [0,1]

    if (mode == 0) {
        // Pencil sketch: tanh adaptive blend
        float w        = tanhf(alpha * grad_norm);
        float blur_val = (float)blurred[y*W+x];
        // Corrected formula:
        //   (1-w)*blurred  -> smooth/paper regions stay light
        //   w*(1-grad_norm)*255 -> edges become dark strokes
        float result = (1.0f - w) * blur_val + w * (1.0f - grad_norm) * 255.0f;
        output[y*W+x] = (unsigned char)fminf(fmaxf(result, 0.0f), 255.0f);
    } else {
        // Emboss: horizontal gradient + 128 offset
        output[y*W+x] = (unsigned char)fminf(fmaxf(Gx + 128.0f, 0.0f), 255.0f);
    }
}

/* ===========================================================================
 * GPU KERNEL — Gradient magnitude visualization (separate output image)
 * ===========================================================================
 * Computes raw Sobel gradient magnitude and writes as a grayscale image.
 * Useful for demonstrating WHERE the adaptive blending acts.
 * =========================================================================*/
__global__ void grad_magnitude_kernel(unsigned char* input, unsigned char* output,
                                      int W, int H) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float gx_k[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    float gy_k[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};
    float Gx=0, Gy=0;
    for(int ky=-1;ky<=1;ky++) for(int kx=-1;kx<=1;kx++) {
        int ix=x+kx, iy=y+ky;
        float p=(ix>=0&&ix<W&&iy>=0&&iy<H)?input[iy*W+ix]:0.0f;
        Gx+=p*gx_k[ky+1][kx+1]; Gy+=p*gy_k[ky+1][kx+1];
    }
    // Scale: multiply norm by 255 to visualize full range
    float mag = sqrtf(Gx*Gx+Gy*Gy);
    output[y*W+x] = (unsigned char)fminf(mag, 255.0f);
}


/* ===========================================================================
 * GPU WRAPPER — Adaptive filter (pencil sketch / emboss)
 * =========================================================================*/
void adaptive_filter_gpu(unsigned char* h_in, unsigned char* h_blur,
                         unsigned char* h_out, int W, int H,
                         float alpha, int mode) {
    int sz = W*H;
    unsigned char *d_in, *d_blur, *d_out;
    cudaMalloc(&d_in,   sz); cudaMalloc(&d_blur, sz); cudaMalloc(&d_out, sz);
    cudaMemcpy(d_in,   h_in,  sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_blur, h_blur, sz, cudaMemcpyHostToDevice);
    dim3 block(16,16), grid((W+15)/16,(H+15)/16);
    adaptive_filter_kernel<<<grid,block>>>(d_in,d_blur,d_out,W,H,alpha,mode);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sz, cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_blur); cudaFree(d_out);
}

/* ===========================================================================
 * GPU WRAPPER — Gradient magnitude visualization
 * Outputs a grayscale image showing edge strength at every pixel.
 * =========================================================================*/
void grad_magnitude_gpu(unsigned char* h_in, unsigned char* h_out, int W, int H) {
    int sz = W*H;
    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, sz); cudaMalloc(&d_out, sz);
    cudaMemcpy(d_in, h_in, sz, cudaMemcpyHostToDevice);
    dim3 block(16,16), grid((W+15)/16,(H+15)/16);
    grad_magnitude_kernel<<<grid,block>>>(d_in, d_out, W, H);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sz, cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out);
}
