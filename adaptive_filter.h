// adaptive_filter.h
// Declares gradient-adaptive blending functions for CPU and GPU.
// Module Author: Anugrah Mamgain (230962276)
//
// This is the novel contribution of the project: a tanh-based
// gradient-adaptive blend function that produces pencil-sketch
// and emboss artistic effects.
//
// The pencil-sketch effect uses:
//   w(x,y) = tanh(alpha * |gradient(x,y)|)
//   output = w * edge_image + (1 - w) * blurred_image
//
// This produces smooth tonal transitions unlike binary thresholding.

#ifndef ADAPTIVE_FILTER_H
#define ADAPTIVE_FILTER_H

// GPU version
// input:   original grayscale image
// blurred: Gaussian-blurred version of the image (from convolution module)
// output:  final pencil-sketch or emboss result
// width:   image width in pixels
// height:  image height in pixels
// alpha:   edge sensitivity parameter (default: 0.05)
//          higher alpha = more edges detected, lower = smoother
// mode:    0 = pencil-sketch (tanh blending),  1 = emboss (directional Sobel)
void adaptive_filter_gpu(unsigned char* input, unsigned char* blurred,
                         unsigned char* output,
                         int width, int height,
                         float alpha, int mode);

// Gradient magnitude visualization — outputs Sobel |grad| as a grayscale image
void grad_magnitude_gpu(unsigned char* input, unsigned char* output, int width, int height);

// CPU reference version (same logic, for correctness check via PSNR)
void adaptive_filter_cpu(unsigned char* input, unsigned char* blurred,
                         unsigned char* output,
                         int width, int height,
                         float alpha, int mode);

#endif
