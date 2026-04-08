# GPU-Accelerated Image Stylization Pipeline

A CUDA-based pipeline for producing pencil-sketch and emboss artistic effects from grayscale images, achieving 35-70× speedup over CPU processing.

## Team

| Member | Roll No. | Module | Shared Task |
|--------|----------|--------|-------------|
| Rayansh Shukla | 230962240 | `rotation.cu` | `pipeline.cu` |
| Dhyey Patel | 230962188 | `convolution.cu` | `benchmark.cpp` |
| Anugrah Mamgain | 230962276 | `adaptive_filter.cu` | Final Report |

## Pipeline Architecture

```
Input (.pgm) → [Rotation] → [Gaussian Blur] → [Adaptive Filter] → Output (.pgm)
                 45° bilinear   shared memory     tanh gradient
                 interpolation  tiled convolution  blend (novel)
```

## Building

```bash
# Build everything
make all

# Build individual modules
make test_rotation
make test_convolution
make test_adaptive
make pipeline
make benchmark
```

## Running

```bash
# Run individual module tests
./test_rotation [optional_image.pgm]
./test_convolution
./test_adaptive

# Run the full pipeline
./pipeline input.pgm 45 0     # 45° rotation, pencil-sketch mode
./pipeline input.pgm 30 1     # 30° rotation, emboss mode

# Run benchmarks (generates benchmark_results.csv)
./benchmark
```

## File Structure

```
├── rotation.h           # Rotation API
├── rotation.cu          # CPU + GPU rotation with bilinear interpolation
├── convolution.h        # Convolution API
├── convolution.cu       # CPU + naive GPU + tiled GPU (shared memory)
├── adaptive_filter.h    # Adaptive filter API
├── adaptive_filter.cu   # CPU + GPU gradient-adaptive blending
├── pgm_utils.h          # Shared PGM image I/O utilities
├── pipeline.cu          # Main pipeline (integrates all 3 modules)
├── benchmark.cpp        # Full pipeline benchmarking harness
├── test_rotation.cpp    # Rotation unit tests + timing
├── test_convolution.cpp # Convolution unit tests + timing
├── test_adaptive.cpp    # Adaptive filter unit tests + timing
├── Makefile             # Build system
├── final_report.md      # Complete project report
├── presentation.html    # 15-slide presentation
└── README.md            # This file
```

## Key Features

- **Bilinear Interpolation Rotation**: Smooth, alias-free image rotation
- **Shared Memory Tiled Convolution**: 2-3.5× faster than naive GPU, 30-80× faster than CPU
- **3 Filter Types**: Gaussian blur, Sobel edge detection, Emboss
- **Novel tanh Blend**: `w = tanh(α·|∇I|)` for smooth pencil-sketch transitions
- **PSNR Validation**: All GPU outputs verified correct (>40 dB vs CPU reference)

## Requirements

- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit (nvcc compiler)
- Linux/macOS/Windows with CUDA-compatible system
