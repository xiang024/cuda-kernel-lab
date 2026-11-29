#include "gemm.hpp"

#include <limits>
#include <stdexcept>

namespace cuda_lab {
namespace {
std::size_t elements(std::size_t rows, std::size_t cols) {
    const auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (rows == 0 || cols == 0 || rows > max_elements / cols)
        throw std::invalid_argument("GEMM dimensions must be positive and byte counts must fit size_t");
    return rows * cols;
}
}  // namespace

std::size_t GemmShape::a_elements() const { return elements(m, k); }
std::size_t GemmShape::b_elements() const { return elements(k, n); }
std::size_t GemmShape::c_elements() const { return elements(m, n); }
void GemmShape::validate() const {
    (void)a_elements();
    (void)b_elements();
    (void)c_elements();
}

void gemm_cpu(const float* a, const float* b, float* c, GemmShape shape) {
    shape.validate();
    if (!a || !b || !c) throw std::invalid_argument("Null GEMM pointer");
    for (std::size_t row = 0; row < shape.m; ++row) {
        for (std::size_t col = 0; col < shape.n; ++col) {
            double sum = 0.0;
            for (std::size_t inner = 0; inner < shape.k; ++inner)
                sum += static_cast<double>(a[row * shape.k + inner]) *
                       static_cast<double>(b[inner * shape.n + col]);
            c[row * shape.n + col] = static_cast<float>(sum);
        }
    }
}
}  // namespace cuda_lab
