// g++ -std=c++20 -O3 -march=native bench.cpp -o bench -ldl
#include "matmul.hpp"

#include <dlfcn.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

template <class T>
static void reference(std::size_t M, std::size_t N, std::size_t K, T alpha, const T* A,
                      std::size_t lda, const T* B, std::size_t ldb, T beta, T* C,
                      std::size_t ldc) {
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < N; ++j) {
            long double s = 0;
            for (std::size_t k = 0; k < K; ++k) s += (long double)A[i * lda + k] * B[k * ldb + j];
            C[i * ldc + j] = T(alpha * s + (beta == T(0) ? 0 : beta * C[i * ldc + j]));
        }
}

template <class T>
static bool check(std::size_t M, std::size_t N, std::size_t K, T alpha, T beta, unsigned th) {
    std::mt19937 rng(M * 131 + N * 7 + K);
    std::uniform_real_distribution<T> d(-1, 1);
    const std::size_t lda = K + 3, ldb = N + 5, ldc = N + 1;
    std::vector<T> A(M * lda), B(K * ldb), C(M * ldc), R;
    for (auto& x : A) x = d(rng);
    for (auto& x : B) x = d(rng);
    for (auto& x : C) x = d(rng);
    R = C;
    mm::gemm<T>(M, N, K, alpha, A.data(), lda, B.data(), ldb, beta, C.data(), ldc, th);
    reference<T>(M, N, K, alpha, A.data(), lda, B.data(), ldb, beta, R.data(), ldc);
    double err = 0;
    for (std::size_t i = 0; i < M; ++i)
        for (std::size_t j = 0; j < N; ++j)
            err = std::max(err, std::abs(double(C[i * ldc + j]) - double(R[i * ldc + j])));
    const double tol = (sizeof(T) == 4 ? 1e-5 : 1e-13) * std::sqrt(double(K) + 1) * 4;
    if (err > tol) {
        std::printf("FAIL %s M=%zu N=%zu K=%zu a=%g b=%g th=%u err=%g\n",
                    sizeof(T) == 4 ? "f32" : "f64", M, N, K, double(alpha), double(beta), th, err);
        return false;
    }
    return true;
}

using dgemm_t = void (*)(int, int, int, int, int, int, double, const double*, int, const double*,
                         int, double, double*, int);
using sgemm_t = void (*)(int, int, int, int, int, int, float, const float*, int, const float*,
                         int, float, float*, int);

template <class F>
static double best_seconds(F&& f, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best;
}

template <class T>
static void bench(std::size_t n, unsigned th, void* blas) {
    std::vector<T> A(n * n), B(n * n), C(n * n);
    std::mt19937 rng(1);
    std::uniform_real_distribution<T> d(-1, 1);
    for (auto& x : A) x = d(rng);
    for (auto& x : B) x = d(rng);
    const double gf = 2.0 * n * n * n * 1e-9;
    const int reps = n <= 512 ? 50 : 7;
    const char* name = sizeof(T) == 4 ? "f32" : "f64";

    mm::matmul(A.data(), B.data(), C.data(), n, n, n, th);  // warm-up
    double t = best_seconds([&] { mm::matmul(A.data(), B.data(), C.data(), n, n, n, th); }, reps);
    std::printf("%s n=%5zu th=%2u  mm      %10.6f s  %7.1f GFLOPS\n", name, n, th, t, gf / t);

    if (blas) {
        int ni = int(n);
        double tb;
        if constexpr (sizeof(T) == 8) {
            auto f = (dgemm_t)dlsym(blas, "cblas_dgemm");
            auto run = [&] { f(101, 111, 111, ni, ni, ni, 1.0, A.data(), ni, B.data(), ni, 0.0, C.data(), ni); };
            run();
            tb = best_seconds(run, reps);
        } else {
            auto f = (sgemm_t)dlsym(blas, "cblas_sgemm");
            auto run = [&] { f(101, 111, 111, ni, ni, ni, 1.f, A.data(), ni, B.data(), ni, 0.f, C.data(), ni); };
            run();
            tb = best_seconds(run, reps);
        }
        std::printf("%s n=%5zu        openblas %10.6f s  %7.1f GFLOPS\n", name, n, tb, gf / tb);
    }
}

int main(int argc, char** argv) {
    unsigned th = argc > 1 ? unsigned(std::atoi(argv[1])) : 0;
    std::size_t n = argc > 2 ? std::size_t(std::atoll(argv[2])) : 2880;
    bool only_bench = argc > 3;

    if (!only_bench) {
        bool ok = true;
        const std::size_t sizes[] = {1, 2, 7, 8, 13, 24, 31, 64, 97, 200, 389, 513};
        for (auto M : sizes)
            for (auto N : {std::size_t(1), std::size_t(17), std::size_t(48), std::size_t(301)})
                for (auto K : {std::size_t(1), std::size_t(9), std::size_t(400), std::size_t(777)})
                    for (unsigned t : {1u, 5u}) {
                        ok &= check<double>(M, N, K, 1.0, 0.0, t);
                        ok &= check<float>(M, N, K, 1.f, 0.f, t);
                    }
        ok &= check<double>(300, 301, 302, 0.5, 1.0, 4);
        ok &= check<double>(300, 301, 302, -1.5, 0.25, 4);
        ok &= check<float>(300, 301, 302, 2.f, -1.f, 3);
        ok &= check<double>(1000, 1100, 900, 1.0, 0.0, 12);
        std::printf("correctness: %s\n", ok ? "OK" : "FAILED");
        if (!ok) return 1;
    }

    void* blas = std::getenv("MM_NOBLAS") ? nullptr : dlopen("libopenblaso.so.0", RTLD_NOW);
    if (!blas && !std::getenv("MM_NOBLAS")) blas = dlopen("libopenblas.so.0", RTLD_NOW);
    bench<double>(n, th, blas);
    bench<float>(n, th, blas);
}
