@echo off
REM =====================================================================
REM  build_and_run.bat
REM  One-click build and test script for Windows (Command Prompt)
REM  Run this from the PCAP Project folder after installing CUDA Toolkit
REM =====================================================================

echo.
echo === GPU Image Stylization Pipeline - Build Script ===
echo.

REM Check CUDA
nvcc --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvcc not found!
    echo Please install CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads
    echo After install, open a NEW Command Prompt and run this script again.
    pause
    exit /b 1
)
echo [OK] CUDA found. Building...
echo.

REM ---- Step 1: Generate test images ----
echo [1/5] Generating test images...
gcc gen_test_image.c -o gen_test_image.exe -lm 2>nul
if exist gen_test_image.exe (
    gen_test_image.exe
) else (
    echo Skipping image generation (gcc not found, images may already exist)
)
echo.

REM ---- Step 2: Compile rotation test ----
echo [2/5] Compiling test_rotation...
nvcc -O2 -o test_rotation.exe test_rotation.cpp rotation.cu -lm
if errorlevel 1 ( echo [FAILED] test_rotation & goto :error )
echo [OK] test_rotation compiled.

REM ---- Step 3: Compile convolution test ----
echo [3/5] Compiling test_convolution...
nvcc -O2 -o test_convolution.exe test_convolution.cpp convolution.cu -lm
if errorlevel 1 ( echo [FAILED] test_convolution & goto :error )
echo [OK] test_convolution compiled.

REM ---- Step 4: Compile adaptive filter test ----
echo [4/5] Compiling test_adaptive...
nvcc -O2 -o test_adaptive.exe test_adaptive.cpp adaptive_filter.cu convolution.cu -lm
if errorlevel 1 ( echo [FAILED] test_adaptive & goto :error )
echo [OK] test_adaptive compiled.

REM ---- Step 5: Compile full pipeline ----
echo [5/5] Compiling pipeline...
nvcc -O2 -o pipeline.exe pipeline.cu rotation.cu convolution.cu adaptive_filter.cu -lm
if errorlevel 1 ( echo [FAILED] pipeline & goto :error )
echo [OK] pipeline compiled.

echo.
echo =====================================================
echo  Build Complete! Running tests with test_512.pgm...
echo =====================================================
echo.

REM Run tests (use test image if it exists)
if exist test_512.pgm (
    echo Running rotation test...
    test_rotation.exe test_512.pgm
    echo.
    echo Running full pipeline (pencil-sketch)...
    pipeline.exe test_512.pgm 45 0
) else (
    echo Running rotation test (synthetic image)...
    test_rotation.exe
    echo.
    echo Running full pipeline (synthetic image, pencil-sketch)...
    pipeline.exe
)

echo.
echo Check the .pgm output files in this folder!
echo Use IrfanView or any image viewer that supports PGM.
echo.
pause
exit /b 0

:error
echo.
echo Build failed. Check error messages above.
pause
exit /b 1
