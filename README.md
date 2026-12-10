# CPE 4420 Final Project

This project compares four multithreaded implementations of grayscale conversion and Sobel edge detection on video frames:

- `reference_implementation`: baseline processing with synchronization between phases.
- `vectorized`: loop and buffer changes intended to help the compiler vectorize the baseline.
- `no_barrier`: workers use private grayscale buffers and halo rows so they can begin Sobel without waiting for other workers to finish grayscale.
- `combined`: combines the vectorization-oriented loops with the no-barrier approach.

## Usage

```bash
./reference_implementation --input video.mp4 --threads 4 --iterations 500 --no-display
```

Replace `reference_implementation` with any of the other implementation names. `--input` is required; `--threads` selects the number of worker threads, and `--iterations` selects the number of frames or benchmark iterations. Use `--iterations all` to process the whole video in display mode.

With `--no-display`, the program reads video frame 1000 (zero-based), resizes it to 3840 × 2160, and processes that same frame repeatedly. It prints a checksum for checking results across implementations; the input video must contain that frame. In display mode, the program processes video frames, displays the result, and writes the final Sobel image to a PNG file.

Compare two saved single-channel output images with:

```bash
./comparison reference_final_sobel.png vectorized_final_sobel.png
```

## Performance reports

The `*_cycles_instructions.txt` and `*_cache.txt` files contain Linux `perf stat` results for each implementation. The recorded benchmarks use four threads, 500 iterations, and five runs. The cycles/instructions and cache measurements were collected in separate runs. The reports also record temperature and throttling status before and after each benchmark.

## Compiler reports

`*report.txt` files contain information about compiler optimizations. The corresponding files for reference and no_barrier show vectorization misses for the computation loops. The reports for vectorized and combined show vectorization success.
