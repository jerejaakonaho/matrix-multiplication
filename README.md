# matmul

Header-only GEMM (`C = alpha*A*B + beta*C`) for row-major `float` and `double` in C++20. It follows the Goto/BLIS algorithm: three levels of cache blocking, packed panels, a register-blocked micro-kernel with AVX-512 or AVX2 + FMA, and a pinned worker pool.

```cpp
#include "matmul.hpp"

mm::matmul(A, B, C, M, N, K);                            // C = A * B
mm::gemm(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);  // C = alpha*A*B + beta*C
```

`matmul.hpp` has a long comment at the top that explains every loop level and why each block size fits its cache level.

## How it was made

I wanted to see how close a single-header implementation can get to OpenBLAS. I directed the design based on talks about matrix multiplication and hardware-friendly C++, mainly Aliaksei Sala's C++Now 2025 talk "Achieving Peak Performance for Matrix Multiplication". The code was written by Claude, following my direction. I measured the results against OpenBLAS.

## Results

Measured on 2026-12-06 on an Intel Core i5-11400F (6 cores / 12 threads, AVX-512, L2 512 KiB/core, L3 12 MiB). GCC 16.1.1, `-O3 -march=native`. The OpenBLAS used was 0.3.29, Fedora's OpenMP build. Square n × n matrices, best time over repeated runs, GFLOPS = 2n³/t.

**6 threads** (`mm` with 6 threads, OpenBLAS with `OMP_NUM_THREADS=6`):

| n | type | mm GFLOPS | OpenBLAS GFLOPS |
|---|---|---|---|
| 512 | f64 | 279 | 166 |
| 1024 | f64 | 260 | 166 |
| 2880 | f64 | 272–306 | 172–186 |
| 2880 | f32 | 656 | 369 |
| 4096 | f64 | 234 | 197 |
| 4096 | f32 | 564 | 564 |

**1 thread** (OpenBLAS with `OMP_NUM_THREADS=1`):

| n | type | mm GFLOPS | OpenBLAS GFLOPS |
|---|---|---|---|
| 512 | f64 | 58.7 | 59.5 |
| 1024 | f64 | 57.5 | 60.6 |
| 2880 | f64 | 59.6 | 63.1 |
| 2880 | f32 | 118.0 | 127.2 |

With one thread, OpenBLAS is about 5–7 % faster. With 6 threads, `mm` was 1.2–1.7× faster for n = 512–2880, and the two tied at n = 4096 f32.

Limits of these numbers:
- They come from one machine and one OpenBLAS build, using square matrices only.
- Runs varied (f64 n = 2880 ranged from 272 to 306 GFLOPS).
- `mm` pins its threads to cores and the OpenMP OpenBLAS build does not, so part of the multithreaded gap may come from scheduling rather than the kernel. I have not separated the two.

## Build and run

```sh
g++ -std=c++20 -O3 -march=native bench.cpp -o bench -ldl
./bench [threads] [n]      # default: physical cores, n = 2880
MM_NOBLAS=1 ./bench 6 2880 # skip the OpenBLAS comparison
```

`bench` first runs a correctness test. It compares against a `long double` reference over 12 × 4 × 4 shape combinations (odd sizes, alpha/beta, non-default leading dimensions) with 1 and 5 threads. Then it times `mm` and OpenBLAS, which is loaded at runtime with `dlopen` (`libopenblaso.so.0` or `libopenblas.so.0`).

Requires x86-64 with AVX2 + FMA. AVX-512 is used when the compiler targets it.
