// pgm_utils.h
// Shared PGM image I/O utilities used by all modules.
// PGM (Portable GrayMap) is a simple grayscale image format.
//
// Format specification:
//   Line 1: "P5" (binary PGM magic number)
//   Line 2: width height
//   Line 3: max_value (always 255 for 8-bit images)
//   Followed by: width*height bytes of pixel data (row-major, top-to-bottom)

#ifndef PGM_UTILS_H
#define PGM_UTILS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Read a PGM (P5 binary) image from disk.
// Returns a heap-allocated array of pixels. Caller must free().
// Sets *width and *height to the image dimensions.
// Returns NULL on failure.
static unsigned char* read_pgm(const char* filename, int* width, int* height) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open '%s'\n", filename);
        return NULL;
    }

    // Read magic number
    char magic[3];
    if (fscanf(f, "%2s", magic) != 1 || strcmp(magic, "P5") != 0) {
        fprintf(stderr, "Error: '%s' is not a valid P5 PGM file\n", filename);
        fclose(f);
        return NULL;
    }

    // Skip comments (lines starting with '#')
    int ch;
    while ((ch = fgetc(f)) == '#' || ch == '\n' || ch == '\r' || ch == ' ') {
        if (ch == '#') {
            while ((ch = fgetc(f)) != '\n' && ch != EOF);
        }
    }
    ungetc(ch, f);

    // Read dimensions and max value
    int maxval;
    if (fscanf(f, "%d %d %d", width, height, &maxval) != 3) {
        fprintf(stderr, "Error: Cannot read PGM header from '%s'\n", filename);
        fclose(f);
        return NULL;
    }

    // Skip single whitespace character after max value
    fgetc(f);

    int size = (*width) * (*height);
    unsigned char* data = (unsigned char*)malloc(size);
    if (!data) {
        fprintf(stderr, "Error: Memory allocation failed for %dx%d image\n", *width, *height);
        fclose(f);
        return NULL;
    }

    if ((int)fread(data, 1, size, f) != size) {
        fprintf(stderr, "Error: Incomplete pixel data in '%s'\n", filename);
        free(data);
        fclose(f);
        return NULL;
    }

    fclose(f);
    printf("Loaded PGM: %s (%dx%d, maxval=%d)\n", filename, *width, *height, maxval);
    return data;
}

// Write a PGM (P5 binary) image to disk.
// Returns 0 on success, -1 on failure.
static int write_pgm(const char* filename, unsigned char* data, int width, int height) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        fprintf(stderr, "Error: Cannot create '%s'\n", filename);
        return -1;
    }

    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(data, 1, width * height, f);
    fclose(f);
    printf("Saved PGM: %s (%dx%d)\n", filename, width, height);
    return 0;
}

// Generate a synthetic test image (gradient pattern) of given dimensions.
// Useful for benchmarking when a real image file isn't available.
// Returns heap-allocated pixel data. Caller must free().
static unsigned char* generate_test_image(int width, int height) {
    unsigned char* img = (unsigned char*)malloc(width * height);
    if (!img) return NULL;

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            // Create a gradient pattern with some detail for edge detection testing
            // Horizontal gradient + vertical gradient + checkerboard pattern
            int val = (x * 255 / width + y * 255 / height) / 2;
            // Add a checkerboard overlay for testing edge detection
            if (((x / 32) + (y / 32)) % 2 == 0) {
                val = (val + 40) % 256;
            }
            img[y * width + x] = (unsigned char)val;
        }
    }
    return img;
}

#endif
