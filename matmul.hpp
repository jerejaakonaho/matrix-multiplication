// matmul.hpp - header-only, high performance GEMM for row-major float/double.
//
//   mm::matmul(A, B, C, M, N, K);                            // C = A * B
//   mm::gemm(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);  // C = alpha*A*B
//                                                            //     + beta*C
// Shapes: A is M x K, B is K x N, C is M x N, all row-major.
// Requires C++20. Compile with e.g. -O3 -march=native.
//
// ---------------------------------------------------------------------------
// How it works
// ---------------------------------------------------------------------------
// This is the Goto/BLIS algorithm, following "Achieving Peak Performance for
// Matrix Multiplication" (Aliaksei Sala, C++Now 2025). A naive triple loop
// spends most of its time waiting on memory. The fix is to cut the matrices
// into nested pieces where each piece fits in one level of cache, and to copy
// ("pack") the pieces into a layout the inner loop can read sequentially.
//
//   jc loop, step Nc : take Nc columns of B and C
//    pc loop, step Kc: take Kc rows of those B columns and pack them into
//                      the "B panel" (Kc x Nc, sized for L3, shared by all
//                      threads)
//     ic loop        : take a block of A's rows and pack it into the
//                      "A block" (about Mc x Kc, sized for L2, one per thread)
//      jr loop, step Nr: one "B sliver" of the panel (Kc x Nr, stays in L1)
//       ir loop, step Mr: one "A sliver" of the block (Mr x Kc)
//        micro-kernel: computes one Mr x Nr tile of C, keeping the whole
//                      tile in SIMD registers until it is done
//
// Naming used throughout:
//   Mr, Nr, Kc, Mc, Nc  configured (maximum) sizes, see default_config
//   mc, nc, kc          actual size of the current piece; smaller at edges
//   jc, pc, ic, jr, ir  starting offset of the current piece (BLIS names)
//   lda, ldb, ldc       row stride of A, B, C in elements ("leading dim")
//
// File layout:
//   1. SIMD wrapper            one register type per scalar type and ISA
//   2. Blocking parameters     the sizes above, per ISA
//   3. Small utilities         compile-time loops, rounding, aligned memory
//   4. Threads                 core detection, pinning, the worker pool
//   5. Micro-kernel            the innermost Mr x Nr computation
//   6. Packing                 copying A and B into kernel-friendly layout
//   7. Driver                  splits the work and runs the loops above
//   8. Public API              mm::gemm and mm::matmul
#pragma once

#if __cplusplus < 202002L && (!defined(_MSVC_LANG) || _MSVC_LANG < 202002L)
#error "matmul.hpp requires C++20 (compile with -std=c++20)"
#endif

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fstream>
#include <sched.h>
#endif

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__) ||          \
    defined(_M_X64)
#include <immintrin.h>
#define MM_HAS_X86 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define MM_INLINE inline __attribute__((always_inline))
#define MM_INLINE_LAMBDA __attribute__((always_inline))
#define MM_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define MM_INLINE __forceinline
#define MM_INLINE_LAMBDA
#define MM_RESTRICT __restrict
#else
#define MM_INLINE inline
#define MM_INLINE_LAMBDA
#define MM_RESTRICT
#endif

#if defined(MM_HAS_X86)
#define MM_PREFETCH(p)                                                         \
  _mm_prefetch(reinterpret_cast<const char *>(p), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
#define MM_PREFETCH(p) __builtin_prefetch(p)
#else
#define MM_PREFETCH(p) ((void)0)
#endif

namespace mm {

namespace detail {

// ---------------------------------------------------------------------------
// 1. SIMD wrapper: simd<T>::reg holds `width` values of T. The kernel is
//    written against this interface so it works for AVX-512, AVX2 and plain
//    C++.
// ---------------------------------------------------------------------------
template <class T> struct simd;

#if defined(__AVX512F__)
template <> struct simd<double> {
  using reg = __m512d;
  static constexpr int width = 8;
  static MM_INLINE reg zero() { return _mm512_setzero_pd(); }
  static MM_INLINE reg set1(double x) { return _mm512_set1_pd(x); }
  static MM_INLINE reg load(const double *p) { return _mm512_load_pd(p); }
  static MM_INLINE reg loadu(const double *p) { return _mm512_loadu_pd(p); }
  static MM_INLINE void storeu(double *p, reg v) { _mm512_storeu_pd(p, v); }
  static MM_INLINE reg fma(reg a, reg b, reg c) {
    return _mm512_fmadd_pd(a, b, c);
  }
  static MM_INLINE reg mul(reg a, reg b) { return _mm512_mul_pd(a, b); }
  static MM_INLINE reg add(reg a, reg b) { return _mm512_add_pd(a, b); }
};
template <> struct simd<float> {
  using reg = __m512;
  static constexpr int width = 16;
  static MM_INLINE reg zero() { return _mm512_setzero_ps(); }
  static MM_INLINE reg set1(float x) { return _mm512_set1_ps(x); }
  static MM_INLINE reg load(const float *p) { return _mm512_load_ps(p); }
  static MM_INLINE reg loadu(const float *p) { return _mm512_loadu_ps(p); }
  static MM_INLINE void storeu(float *p, reg v) { _mm512_storeu_ps(p, v); }
  static MM_INLINE reg fma(reg a, reg b, reg c) {
    return _mm512_fmadd_ps(a, b, c);
  }
  static MM_INLINE reg mul(reg a, reg b) { return _mm512_mul_ps(a, b); }
  static MM_INLINE reg add(reg a, reg b) { return _mm512_add_ps(a, b); }
};
inline constexpr int simd_registers = 32;
#elif defined(__AVX2__) && defined(__FMA__)
template <> struct simd<double> {
  using reg = __m256d;
  static constexpr int width = 4;
  static MM_INLINE reg zero() { return _mm256_setzero_pd(); }
  static MM_INLINE reg set1(double x) { return _mm256_broadcast_sd(&x); }
  static MM_INLINE reg load(const double *p) { return _mm256_load_pd(p); }
  static MM_INLINE reg loadu(const double *p) { return _mm256_loadu_pd(p); }
  static MM_INLINE void storeu(double *p, reg v) { _mm256_storeu_pd(p, v); }
  static MM_INLINE reg fma(reg a, reg b, reg c) {
    return _mm256_fmadd_pd(a, b, c);
  }
  static MM_INLINE reg mul(reg a, reg b) { return _mm256_mul_pd(a, b); }
  static MM_INLINE reg add(reg a, reg b) { return _mm256_add_pd(a, b); }
};
template <> struct simd<float> {
  using reg = __m256;
  static constexpr int width = 8;
  static MM_INLINE reg zero() { return _mm256_setzero_ps(); }
  static MM_INLINE reg set1(float x) { return _mm256_broadcast_ss(&x); }
  static MM_INLINE reg load(const float *p) { return _mm256_load_ps(p); }
  static MM_INLINE reg loadu(const float *p) { return _mm256_loadu_ps(p); }
  static MM_INLINE void storeu(float *p, reg v) { _mm256_storeu_ps(p, v); }
  static MM_INLINE reg fma(reg a, reg b, reg c) {
    return _mm256_fmadd_ps(a, b, c);
  }
  static MM_INLINE reg mul(reg a, reg b) { return _mm256_mul_ps(a, b); }
  static MM_INLINE reg add(reg a, reg b) { return _mm256_add_ps(a, b); }
};
inline constexpr int simd_registers = 16;
#else
// Portable fallback: fixed-size array the compiler auto-vectorises
// (NEON, SSE2, ...). Correct everywhere, fast where the vectoriser cooperates.
template <class T> struct simd {
  static constexpr int width = 16 / sizeof(T);
  struct reg {
    T v[width];
  };
  static MM_INLINE reg zero() { return reg{}; }
  static MM_INLINE reg set1(T x) {
    reg r;
    for (int i = 0; i < width; ++i)
      r.v[i] = x;
    return r;
  }
  static MM_INLINE reg load(const T *p) {
    reg r;
    std::memcpy(r.v, p, sizeof r.v);
    return r;
  }
  static MM_INLINE reg loadu(const T *p) { return load(p); }
  static MM_INLINE void storeu(T *p, reg v) { std::memcpy(p, v.v, sizeof v.v); }
  static MM_INLINE reg fma(reg a, reg b, reg c) {
    for (int i = 0; i < width; ++i)
      c.v[i] += a.v[i] * b.v[i];
    return c;
  }
  static MM_INLINE reg mul(reg a, reg b) {
    for (int i = 0; i < width; ++i)
      a.v[i] *= b.v[i];
    return a;
  }
  static MM_INLINE reg add(reg a, reg b) {
    for (int i = 0; i < width; ++i)
      a.v[i] += b.v[i];
    return a;
  }
};
inline constexpr int simd_registers = 16;
#endif

// ---------------------------------------------------------------------------
// 2. Blocking parameters.
//   Mr, Nr  size of the C tile the micro-kernel keeps in registers. Nr is
//           Nv registers wide. The Mr * Nv accumulators, Nv registers of B
//           and one broadcast register of A must all fit in the register file.
//   Kc * Nr * sizeof(T)  ~ fraction of L1  (B sliver, reused for every A sliver)
//   Mc * Kc * sizeof(T)  ~ fraction of L2  (packed A block, one per core)
//   Kc * Nc * sizeof(T)  ~ fraction of L3  (packed B panel, shared)
// ---------------------------------------------------------------------------
template <class T> struct default_config {
#if defined(__AVX512F__)
  static constexpr int Mr = 12, Nv = 2; // 24 acc + 2 B + 1 A = 27 zmm
  static constexpr int Kc = sizeof(T) == 8 ? 384 : 512;
  static constexpr int Mc = 96;
  static constexpr int Nc = sizeof(T) == 8 ? 3072 : 6144;
#elif defined(__AVX2__) && defined(__FMA__)
  static constexpr int Mr = 4,
                       Nv = 3; // 12 acc + 3 B + 1 A = 16 ymm (as in the talk)
  static constexpr int Kc = sizeof(T) == 8 ? 384 : 512;
  static constexpr int Mc = 96;
  static constexpr int Nc = sizeof(T) == 8 ? 3072 : 4032;
#else
  static constexpr int Mr = 4, Nv = 2;
  static constexpr int Kc = 256;
  static constexpr int Mc = 64;
  static constexpr int Nc = 2048;
#endif
  static constexpr int Nr = Nv * simd<T>::width;
};

// ---------------------------------------------------------------------------
// 3. Small utilities.
// ---------------------------------------------------------------------------

// static_for<N>(f) calls f(0), f(1), ..., f(N-1), fully unrolled at compile
// time. Each index arrives as a std::integral_constant, so it can be used
// as a constant inside f. Equivalent to a plain for loop, but guarantees the
// compiler keeps array elements like acc[i][j] in registers.
template <class F, int... I>
MM_INLINE void static_for_impl(F &&f, std::integer_sequence<int, I...>) {
  (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F> MM_INLINE void static_for(F &&f) {
  static_for_impl(f, std::make_integer_sequence<int, N>{});
}

constexpr std::size_t ceil_div(std::size_t a, std::size_t b) {
  return (a + b - 1) / b;
}
constexpr std::size_t round_up(std::size_t a, std::size_t b) {
  return ceil_div(a, b) * b;
}

inline constexpr std::size_t cache_line = 64;

// Heap array of n Ts aligned to a cache line, freed automatically.
template <class T> struct aligned_buffer {
  struct deleter {
    void operator()(T *p) const {
      ::operator delete[](p, std::align_val_t{cache_line});
    }
  };
  std::unique_ptr<T[], deleter> ptr;
  explicit aligned_buffer(std::size_t n)
      : ptr(static_cast<T *>(
            ::operator new[](round_up(n * sizeof(T), cache_line),
                             std::align_val_t{cache_line}))) {}
  T *get() const { return ptr.get(); }
};

// ---------------------------------------------------------------------------
// 4. Threads.
//
// Core detection and pinning: GEMM keeps the floating-point units of every
// core busy, so a second hyperthread on the same core adds no speed, only
// cache pressure. By default we use one thread per physical core and pin
// each thread to its own core (Linux). Define MM_NO_PIN to leave placement
// to the OS.
// ---------------------------------------------------------------------------
#if defined(__linux__)
// One CPU id per physical core, among the CPUs this process may run on.
inline const std::vector<int> &core_cpus() {
  static const std::vector<int> cpus = [] {
    std::vector<int> out;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0)
      return out;
    std::vector<bool> taken(CPU_SETSIZE, false);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (!CPU_ISSET(cpu, &allowed) || taken[cpu])
        continue;
      out.push_back(cpu);
      // Mark all SMT siblings of this core as taken. Format: "0,6" or "0-1".
      std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                      "/topology/thread_siblings_list");
      int lo, hi;
      char sep;
      while (f >> lo) {
        hi = lo;
        if (f.peek() == '-')
          f >> sep >> hi;
        for (int x = lo; x <= hi && x < CPU_SETSIZE; ++x)
          taken[x] = true;
        if (f.peek() == ',')
          f >> sep;
      }
    }
    return out;
  }();
  return cpus;
}

inline unsigned physical_cores() {
  const auto n = core_cpus().size();
  return n ? unsigned(n) : std::max(1u, std::thread::hardware_concurrency());
}

// Pins the calling thread to core `slot` until destroyed, then restores the
// thread's previous affinity.
class core_pin {
public:
  explicit core_pin(unsigned slot) {
#if !defined(MM_NO_PIN)
    const auto &cpus = core_cpus();
    if (cpus.empty() || sched_getaffinity(0, sizeof saved_, &saved_) != 0)
      return;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpus[slot % cpus.size()], &one);
    pinned_ = sched_setaffinity(0, sizeof one, &one) == 0;
#else
    (void)slot;
#endif
  }
  ~core_pin() {
    if (pinned_)
      sched_setaffinity(0, sizeof saved_, &saved_);
  }
  core_pin(const core_pin &) = delete;
  core_pin &operator=(const core_pin &) = delete;

private:
  cpu_set_t saved_;
  bool pinned_ = false;
};
#else
inline unsigned physical_cores() {
  return std::max(1u, std::thread::hardware_concurrency());
}
struct core_pin {
  explicit core_pin(unsigned) {}
};
#endif

// Thread pool: creating a thread costs tens of microseconds, which can be
// more than a whole small GEMM, so worker threads are created once and reused.
//
// How a job is handed to the workers:
//   1. The caller stores the job, sets pending_ = n - 1, and publishes a new
//      state_ (a new generation number plus the thread count n). This wakes
//      all workers.
//   2. Each worker sees the new generation. Workers with id < n run the job
//      and decrement pending_; the rest go straight back to waiting.
//   3. The caller runs its own share (id 0), then waits for pending_ == 0.
//
// Waiting workers first spin for a moment and then sleep, so back-to-back
// calls are picked up without paying for a full sleep and wake-up.
//
// If another call is already using the pool (from another thread, or a GEMM
// called from inside a GEMM), the new call starts temporary threads instead
// of waiting.
class thread_pool {
public:
  using job = std::function<void(unsigned thread_id)>;

  static thread_pool &instance() {
    static thread_pool pool;
    return pool;
  }

  // Runs f(0), f(1), ..., f(n-1) concurrently. f(0) runs on the calling
  // thread. Returns when all of them are finished.
  void run(unsigned n, const job &f) {
    std::unique_lock lock(busy_, std::try_to_lock);
    if (!lock.owns_lock()) {
      run_on_temporary_threads(n, f);
      return;
    }

    // A new worker starts out waiting for the state *after* the current one,
    // i.e. for the job published below.
    const std::uint64_t before_this_job = state_.load(std::memory_order_relaxed);
    while (workers_.size() + 1 < n) {
      const unsigned id = unsigned(workers_.size()) + 1;
      workers_.emplace_back([this, id, before_this_job] {
        core_pin pin(id); // for the worker's whole life
        worker_loop(id, before_this_job);
      });
    }

    job_ = &f;
    pending_.store(int(n) - 1, std::memory_order_relaxed);
    publish(n);
    {
      core_pin pin(0); // the caller gets its own affinity back afterwards
      f(0);
    }
    // Acquire pairs with the workers' release in worker_loop: once pending_
    // is 0, everything the workers wrote (i.e. C) is visible to the caller.
    while (pending_.load(std::memory_order_acquire) != 0)
      spin_pause();
    job_ = nullptr;
  }

  ~thread_pool() {
    stop_.store(true);
    publish(0);
    for (auto &w : workers_)
      w.join();
  }

private:
  // state_ holds the job generation in the high 32 bits and the number of
  // threads taking part in the job in the low 32 bits. They have to live in
  // one atomic so a worker always reads both from the same job. If they were
  // separate, a worker that sat out one job could wake up late, read that
  // job's generation but the next job's thread count, and run the next job
  // twice.
  static std::uint64_t generation_of(std::uint64_t state) { return state >> 32; }
  static unsigned threads_in_job(std::uint64_t state) {
    return unsigned(state & 0xffffffffu);
  }

  // Starts a new generation with `threads` participants and wakes workers.
  // Release makes job_ and pending_ visible to workers that see the new state.
  void publish(unsigned threads) {
    const std::uint64_t gen =
        generation_of(state_.load(std::memory_order_relaxed)) + 1;
    state_.store(gen << 32 | threads, std::memory_order_release);
    state_.notify_all();
  }

  // Blocks until state_ differs from `seen` and returns the new value.
  std::uint64_t wait_for_new_state(std::uint64_t seen) {
    for (int i = 0;
         i < 4000 && state_.load(std::memory_order_acquire) == seen; ++i)
      spin_pause();
    state_.wait(seen, std::memory_order_acquire); // sleeps if still unchanged
    return state_.load(std::memory_order_acquire);
  }

  void worker_loop(unsigned id, std::uint64_t seen) {
    for (;;) {
      seen = wait_for_new_state(seen);
      if (stop_.load())
        return;
      if (id < threads_in_job(seen)) {
        // job_ can't change under us: the caller won't publish another job
        // until this worker has decremented pending_.
        (*job_)(id);
        pending_.fetch_sub(1, std::memory_order_release);
      }
    }
  }

  static void run_on_temporary_threads(unsigned n, const job &f) {
    std::vector<std::jthread> threads; // jthread joins on destruction
    for (unsigned id = 1; id < n; ++id)
      threads.emplace_back(f, id);
    f(0);
  }

  static MM_INLINE void spin_pause() {
#if defined(MM_HAS_X86)
    _mm_pause(); // tells the CPU we're in a spin loop
#endif
  }

  std::mutex busy_;                  // held by whichever call uses the pool
  std::vector<std::thread> workers_; // workers_[i] has thread id i + 1
  const job *job_ = nullptr;         // the job being run
  std::atomic<int> pending_{0};      // workers that haven't finished it yet
  std::atomic<std::uint64_t> state_{0}; // generation + thread count, see above
  std::atomic<bool> stop_{false};       // set by the destructor
};

// Per-thread scratch memory that only grows, so repeated calls don't pay for
// allocation and page faults. Because each thread allocates and first writes
// its own buffer, the OS places that memory close to the thread's core.
// `Slot` keeps independent buffers of the same type apart.
enum scratch_slot : int { b_panel_slot, a_block_slot };

template <class T, int Slot> T *scratch(std::size_t n) {
  thread_local std::unique_ptr<aligned_buffer<T>> buf;
  thread_local std::size_t cap = 0;
  if (cap < n) {
    buf.reset();
    buf = std::make_unique<aligned_buffer<T>>(n);
    cap = n;
  }
  return buf->get();
}

// ---------------------------------------------------------------------------
// 5. Micro-kernel: computes one tile of C,
//      C[m x n] = alpha * (A sliver * B sliver) + beta * C[m x n]
//    where the tile is at most Mr x Nr.
//
//   a  packed A sliver: for each k, Mr values (one per row)    a[k*Mr + i]
//   b  packed B sliver: for each k, Nr values (one per column) b[k*Nr + j],
//      64-byte aligned
//   c  top-left corner of the tile inside C
//
// For each k, the tile receives the outer product of column k of the A
// sliver with row k of the B sliver. The whole tile stays in registers
// (acc) for all kc steps, so C is touched only once, at the end.
//
// Edge tiles (m < Mr or n < Nr) are computed at full size; packing filled
// the missing rows/columns with zeros. Only the valid m x n part is written.
// ---------------------------------------------------------------------------
template <class T, int Mr, int Nv>
MM_INLINE void micro_kernel(std::size_t kc, const T *MM_RESTRICT a,
                            const T *MM_RESTRICT b, T *MM_RESTRICT c,
                            std::ptrdiff_t ldc, T alpha, T beta, std::size_t m,
                            std::size_t n) {
  using S = simd<T>;
  using V = typename S::reg;
  constexpr int W = S::width; // values per register
  constexpr int Nr = Nv * W;  // tile width: Nv registers per tile row
  const bool full_tile = (m == Mr) & (n == Nr);

  // Start fetching the C tile now; it is needed only after the k loop.
  if (full_tile) {
    constexpr int lines_per_row = (Nr * sizeof(T) + cache_line - 1) / cache_line;
    static_for<Mr>([&](auto i) {
      static_for<lines_per_row>([&](auto l) {
        MM_PREFETCH(c + i * ldc + l * (cache_line / sizeof(T)));
      });
    });
  }

  // acc[i][j] holds row i, columns j*W .. j*W+W-1 of the tile.
  V acc[Mr][Nv];
  static_for<Mr>([&](auto i) {
    static_for<Nv>([&](auto j) { acc[i][j] = S::zero(); });
  });

  // One k step: acc += (column k of A sliver) x (row k of B sliver).
  // Each A value is broadcast to a full register and multiplied against the
  // B row with fused multiply-add.
  auto rank1_update = [&](const T *a_col, const T *b_row) MM_INLINE_LAMBDA {
    V b_regs[Nv];
    static_for<Nv>([&](auto j) { b_regs[j] = S::load(b_row + j * W); });
    static_for<Mr>([&](auto i) {
      const V a_bcast = S::set1(a_col[i]);
      static_for<Nv>(
          [&](auto j) { acc[i][j] = S::fma(a_bcast, b_regs[j], acc[i][j]); });
    });
  };

  // The k loop, unrolled 4x to cut loop overhead.
  std::size_t k = 0;
  for (; k + 4 <= kc; k += 4) {
    MM_PREFETCH(a + 16 * Mr);
    rank1_update(a + 0 * Mr, b + 0 * Nr);
    rank1_update(a + 1 * Mr, b + 1 * Nr);
    rank1_update(a + 2 * Mr, b + 2 * Nr);
    rank1_update(a + 3 * Mr, b + 3 * Nr);
    a += 4 * Mr;
    b += 4 * Nr;
  }
  for (; k < kc; ++k, a += Mr, b += Nr)
    rank1_update(a, b);

  // Write the tile: C = alpha * acc + beta * C.
  if (full_tile) {
    // beta 0 and 1 are the common cases (overwrite C / accumulate into C),
    // so they get their own loops without the extra multiply.
    const V alpha_v = S::set1(alpha);
    const V beta_v = S::set1(beta);
    static_for<Mr>([&](auto i) {
      static_for<Nv>([&](auto j) {
        T *p = c + i * ldc + j * W;
        if (beta == T(0))
          S::storeu(p, S::mul(alpha_v, acc[i][j]));
        else if (beta == T(1))
          S::storeu(p, S::fma(alpha_v, acc[i][j], S::loadu(p)));
        else
          S::storeu(p, S::fma(alpha_v, acc[i][j], S::mul(beta_v, S::loadu(p))));
      });
    });
  } else {
    // Edge tile: spill the registers to a buffer, then copy only m x n.
    alignas(cache_line) T tile[Mr * Nr];
    static_for<Mr>([&](auto i) {
      static_for<Nv>([&](auto j) { S::storeu(tile + i * Nr + j * W, acc[i][j]); });
    });
    for (std::size_t i = 0; i < m; ++i) {
      T *c_row = c + i * ldc;
      const T *tile_row = tile + i * Nr;
      for (std::size_t j = 0; j < n; ++j)
        c_row[j] = beta == T(0) ? alpha * tile_row[j]
                                : alpha * tile_row[j] + beta * c_row[j];
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Packing: copy pieces of A and B into the exact order the micro-kernel
//    reads them, so it walks memory strictly sequentially. Rows/columns past
//    the edge of the matrix are filled with zeros so every sliver is full
//    size.
// ---------------------------------------------------------------------------

// A block (mc x kc, row-major with stride lda) -> ceil(mc/Mr) slivers, each
// stored column by column: for k in 0..kc, the Mr values A[ir..ir+Mr][k].
template <class T, int Mr>
void pack_A(std::size_t mc, std::size_t kc, const T *MM_RESTRICT A,
            std::ptrdiff_t lda, T *MM_RESTRICT buf) {
  for (std::size_t ir = 0; ir < mc; ir += Mr, buf += kc * Mr) {
    const std::size_t m = std::min<std::size_t>(Mr, mc - ir);
    const T *src = A + ir * lda;
    if (m == Mr) {
      std::size_t k = 0;
      // Process 8 k at a time so each source row is read in cache-line runs.
      for (; k + 8 <= kc; k += 8) {
        static_for<Mr>([&](auto i) {
          const T *s = src + i * lda + k;
          static_for<8>([&](auto kk) { buf[(k + kk) * Mr + i] = s[kk]; });
        });
      }
      for (; k < kc; ++k)
        static_for<Mr>([&](auto i) { buf[k * Mr + i] = src[i * lda + k]; });
    } else {
      for (std::size_t k = 0; k < kc; ++k) {
        for (std::size_t i = 0; i < m; ++i)
          buf[k * Mr + i] = src[i * lda + k];
        for (std::size_t i = m; i < Mr; ++i)
          buf[k * Mr + i] = T(0);
      }
    }
  }
}

// One B sliver (kc x n with n <= Nr, row-major with stride ldb) -> kc rows
// of exactly Nr values each.
template <class T, int Nr>
void pack_B_sliver(std::size_t n, std::size_t kc, const T *MM_RESTRICT B,
                   std::ptrdiff_t ldb, T *MM_RESTRICT buf) {
  using S = simd<T>;
  constexpr int W = S::width;
  if (n == Nr) {
    for (std::size_t k = 0; k < kc; ++k, B += ldb, buf += Nr)
      static_for<Nr / W>(
          [&](auto j) { S::storeu(buf + j * W, S::loadu(B + j * W)); });
  } else {
    for (std::size_t k = 0; k < kc; ++k, B += ldb, buf += Nr) {
      std::memcpy(buf, B, n * sizeof(T));
      std::memset(buf + n, 0, (Nr - n) * sizeof(T));
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Driver.
// ---------------------------------------------------------------------------

// Uses the requested thread count (0 = one per physical core), but no more
// than one thread per ~200k floating-point operations. Below that, starting
// threads costs more than it saves.
inline unsigned choose_thread_count(unsigned requested, std::size_t M,
                                    std::size_t N, std::size_t K) {
  if (requested == 0)
    requested = physical_cores();
  const double flops = 2.0 * double(M) * double(N) * double(K);
  return unsigned(std::min<double>(requested, std::max(1.0, flops / 2e5)));
}

// How the work for one B panel is divided between threads.
//
// The rows of C are cut into `row_blocks` blocks, each a whole number of
// Mr-row slivers and as equal in size as possible. Each block is one unit of
// work: pack that part of A and multiply it with the panel.
//
// The block count is rounded to a multiple of the thread count, so every
// thread gets the same number of blocks and none sits idle at the barrier.
// If C has fewer slivers of rows than there are threads (short and wide), the
// panel's columns are also split into `col_parts` pieces, and a unit of work
// becomes one (row block, column part) pair, called a task.
struct work_split {
  std::size_t M, Mr;
  std::size_t row_slivers; // ceil(M / Mr)
  std::size_t row_blocks;
  std::size_t col_parts = 1;

  std::size_t tasks() const { return row_blocks * col_parts; }

  // First row of block b; block_begin(row_blocks) == M.
  std::size_t block_begin(std::size_t b) const {
    return std::min(M, b * row_slivers / row_blocks * Mr);
  }
  // Largest number of rows in any block.
  std::size_t max_block_rows() const {
    return ceil_div(row_slivers, row_blocks) * Mr;
  }
};

inline work_split split_work(std::size_t M, std::size_t Mr, std::size_t Mc,
                             unsigned nthreads) {
  work_split s{M, Mr, ceil_div(M, Mr), ceil_div(M, Mc)};
  if (nthreads <= 1)
    return s;
  if (s.row_slivers < nthreads) {
    // Too few rows to go around: one sliver per block, split columns too.
    s.row_blocks = s.row_slivers;
    s.col_parts = ceil_div(nthreads, s.row_blocks);
  } else {
    s.row_blocks = round_up(s.row_blocks, nthreads);
    if (s.row_blocks > s.row_slivers) // can't have empty blocks
      s.row_blocks = s.row_slivers / nthreads * nthreads;
  }
  return s;
}

// Multiplies a packed A block (mc rows) by B slivers [first, last) of the
// packed panel, updating the matching mc x (slivers * Nr) part of C.
// This is the jr and ir loops from the overview.
template <class T, class Cfg>
void multiply_block(std::size_t mc, std::size_t nc, std::size_t kc,
                    const T *a_block, const T *b_panel, std::size_t first,
                    std::size_t last, T *c, std::ptrdiff_t ldc, T alpha,
                    T beta) {
  constexpr std::size_t Mr = Cfg::Mr, Nr = Cfg::Nr;
  for (std::size_t s = first; s < last; ++s) {
    const std::size_t jr = s * Nr;
    const T *b_sliver = b_panel + s * kc * Nr;
    for (std::size_t ir = 0; ir < mc; ir += Mr) {
      const T *a_sliver = a_block + ir * kc;
      micro_kernel<T, Cfg::Mr, Cfg::Nv>(kc, a_sliver, b_sliver,
                                        c + ir * ldc + jr, ldc, alpha, beta,
                                        std::min(Mr, mc - ir),
                                        std::min(Nr, nc - jr));
    }
  }
}

template <class T, class Cfg>
void gemm_impl(std::size_t M, std::size_t N, std::size_t K, T alpha, const T *A,
               std::ptrdiff_t lda, const T *B, std::ptrdiff_t ldb, T beta, T *C,
               std::ptrdiff_t ldc, unsigned nthreads) {
  constexpr std::size_t Mr = Cfg::Mr, Nr = Cfg::Nr, Kc = Cfg::Kc,
                        Mc = Cfg::Mc, Nc = Cfg::Nc;
  static_assert(Cfg::Nr % simd<T>::width == 0);
  static_assert(Cfg::Mr * Cfg::Nv + Cfg::Nv + 1 <= simd_registers,
                "micro-kernel would spill registers");
  static_assert(Mc % Mr == 0 && Nc % Nr == 0);

  // Trivial cases: nothing to do, or C = beta * C.
  if (M == 0 || N == 0)
    return;
  if (K == 0 || alpha == T(0)) {
    for (std::size_t i = 0; i < M; ++i)
      for (std::size_t j = 0; j < N; ++j)
        C[i * ldc + j] = beta == T(0) ? T(0) : beta * C[i * ldc + j];
    return;
  }

  nthreads = choose_thread_count(nthreads, M, N, K);
  const work_split split = split_work(M, Mr, Mc, nthreads);
  nthreads = unsigned(std::min<std::size_t>(nthreads, split.tasks()));

  // The B panel is shared by all threads, so it lives in the caller's
  // scratch memory. Each thread gets its own A block inside `worker`.
  const std::size_t kc_max = std::min(K, Kc);
  const std::size_t nc_max = std::min(round_up(N, Nr), Nc);
  T *const b_panel = scratch<T, b_panel_slot>(kc_max * nc_max);

  std::barrier sync(std::ptrdiff_t(nthreads), []() noexcept {});
  auto wait_for_all_threads = [&] {
    if (nthreads > 1)
      sync.arrive_and_wait();
  };

  // Every thread runs this with its own id. The jc and pc loops run in
  // lockstep across threads: inside each step, the threads first pack the
  // panel together, then each works on its own tasks.
  auto worker = [&](unsigned tid) {
    T *const a_block =
        scratch<T, a_block_slot>(split.max_block_rows() * kc_max);

    for (std::size_t jc = 0; jc < N; jc += Nc) {
      const std::size_t nc = std::min(Nc, N - jc);
      const std::size_t n_slivers = ceil_div(nc, Nr);
      const std::size_t slivers_per_part = ceil_div(n_slivers, split.col_parts);

      for (std::size_t pc = 0; pc < K; pc += Kc) {
        const std::size_t kc = std::min(Kc, K - pc);
        // C is scaled by beta only on the first pass over K; later passes
        // add their contribution to what is already there.
        const T beta_this_pass = pc == 0 ? beta : T(1);

        // Step 1: pack the B panel. Threads take slivers in turn.
        for (std::size_t s = tid; s < n_slivers; s += nthreads) {
          const std::size_t jr = s * Nr;
          pack_B_sliver<T, Nr>(std::min(Nr, nc - jr), kc,
                               B + pc * ldb + jc + jr, ldb,
                               b_panel + s * kc * Nr);
        }
        wait_for_all_threads(); // the panel must be complete before use

        // Step 2: each thread works through its own tasks, taken in turn.
        // Different tasks write to different parts of C, so no locking.
        constexpr std::size_t none = std::size_t(-1);
        std::size_t packed_block = none;
        for (std::size_t t = tid; t < split.tasks(); t += nthreads) {
          const std::size_t block = t / split.col_parts;
          const std::size_t part = t % split.col_parts;
          const std::size_t ic = split.block_begin(block);
          const std::size_t mc = split.block_begin(block + 1) - ic;

          // Consecutive tasks can share a row block; pack it only once.
          if (block != packed_block) {
            pack_A<T, Mr>(mc, kc, A + ic * lda + pc, lda, a_block);
            packed_block = block;
          }
          const std::size_t first = part * slivers_per_part;
          const std::size_t last = std::min(n_slivers, first + slivers_per_part);
          multiply_block<T, Cfg>(mc, nc, kc, a_block, b_panel, first, last,
                                 C + ic * ldc + jc, ldc, alpha, beta_this_pass);
        }
        wait_for_all_threads(); // the next step overwrites the panel
      }
    }
  };

  if (nthreads == 1)
    worker(0);
  else
    thread_pool::instance().run(nthreads, worker);
}

} // namespace detail

// ---------------------------------------------------------------------------
// 8. Public API (row-major).
// ---------------------------------------------------------------------------

// C[M x N] = alpha * A[M x K] * B[K x N] + beta * C
// lda/ldb/ldc are row strides in elements. If beta == 0, C is not read.
// nthreads == 0 -> one thread per physical core.
template <class T, class Cfg = detail::default_config<T>>
  requires std::is_same_v<T, float> || std::is_same_v<T, double>
void gemm(std::size_t M, std::size_t N, std::size_t K, T alpha, const T *A,
          std::ptrdiff_t lda, const T *B, std::ptrdiff_t ldb, T beta, T *C,
          std::ptrdiff_t ldc, unsigned nthreads = 0) {
  detail::gemm_impl<T, Cfg>(M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
                            nthreads);
}

// C = A * B for contiguous row-major matrices.
template <class T>
  requires std::is_same_v<T, float> || std::is_same_v<T, double>
void matmul(const T *A, const T *B, T *C, std::size_t M, std::size_t N,
            std::size_t K, unsigned nthreads = 0) {
  gemm<T>(M, N, K, T(1), A, std::ptrdiff_t(K), B, std::ptrdiff_t(N), T(0), C,
          std::ptrdiff_t(N), nthreads);
}

} // namespace mm
