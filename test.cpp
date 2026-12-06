#include "matmul.hpp"
#include <vector>

int main() {
  const std::size_t M = 1000, K = 800, N = 1200;

  std::vector<double> A(M * K, 1.0);
  std::vector<double> B(K * N, 2.0);
  std::vector<double> C(M * N);

  mm::matmul(A.data(), B.data(), C.data(), M, N, K);
}
