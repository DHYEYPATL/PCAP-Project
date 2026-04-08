// rotation.h
// Declares the rotation functions for both CPU and GPU.
// Module Author: Rayansh Shukla (230962240)
//
// This header provides the interface for GPU-accelerated image rotation
// using bilinear interpolation. Both CPU (reference) and GPU (CUDA)
// implementations are available for correctness verification and
// performance benchmarking.

#ifndef ROTATION_H
#define ROTATION_H

// GPU version — runs on NVIDIA GPU using CUDA
// input:     grayscale image pixels (values 0-255), stored as 1D array in row-major order
// output:    rotated image pixels, same dimensions as input
// width:     image width in pixels
// height:    image height in pixels
// angle_deg: rotation angle in degrees (e.g. 45.0f for 45° clockwise rotation)
//
// The function handles all GPU memory management internally:
//   1. Allocates device memory
//   2. Copies input to GPU
//   3. Launches the rotation kernel
//   4. Copies result back to host
//   5. Frees device memory
void rotate_gpu(unsigned char* input, unsigned char* output,
                int width, int height, float angle_deg);

// CPU version — same rotation logic but runs on regular processor (for comparison)
// Uses identical bilinear interpolation math as the GPU version.
// This serves as the ground-truth reference for PSNR validation.
void rotate_cpu(unsigned char* input, unsigned char* output,
                int width, int height, float angle_deg);

#endif
