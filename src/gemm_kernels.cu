#include "gemm_kernels.hpp"
#include "cuda_utils.cuh"

#include <cstdint>
#include <stdexcept>

namespace cuda_lab {
namespace {

dim3 checked_grid(const float* a, const float* b, float* c, GemmShape s, int bm, int bn) {
    s.validate();
    if (!a || !b || !c) {
        throw std::invalid_argument("Null GEMM pointer");
    }
    const auto x = (s.n - 1) / bn + 1;
    const auto y = (s.m - 1) / bm + 1;
    if (x > 2147483647u || y > 65535u) {
        throw std::invalid_argument("GEMM grid exceeds CUDA limits");
    }
    return dim3(static_cast<unsigned>(x), static_cast<unsigned>(y));
}

template <bool Strided>
__global__ void access_kernel(const float* a, const float* b, float* c,
                              std::size_t m, std::size_t n, std::size_t k) {
    const unsigned lane = threadIdx.x;
    // Identical 32x8 output tiles and 256 threads: only thread/output mapping changes.
    const std::size_t row = blockIdx.y * std::size_t(8) + (Strided ? lane % 8 : lane / 32);
    const std::size_t col = blockIdx.x * std::size_t(32) + (Strided ? lane / 8 : lane % 32);
    if (row < m && col < n) {
        float sum = 0.0f;
        for (std::size_t p = 0; p < k; ++p) {
            sum = fmaf(a[row * k + p], b[p * n + col], sum);
        }
        c[row * n + col] = sum;
    }
}

template <bool Strided>
void launch_access(const float* a, const float* b, float* c, GemmShape s, cudaStream_t stream) {
    const auto grid = checked_grid(a, b, c, s, 8, 32);
    access_kernel<Strided><<<grid, 256, 0, stream>>>(a, b, c, s.m, s.n, s.k);
    CUDA_CHECK(cudaGetLastError());
}

template <int Tile>
__global__ void shared_kernel(const float* a, const float* b, float* c,
                              std::size_t m, std::size_t n, std::size_t k) {
    __shared__ float sa[Tile][Tile];
    __shared__ float sb[Tile][Tile];
    const unsigned x = threadIdx.x;
    const unsigned y = threadIdx.y;
    const std::size_t row = blockIdx.y * std::size_t(Tile) + y;
    const std::size_t col = blockIdx.x * std::size_t(Tile) + x;

    float sum = 0.0f;
    for (std::size_t base = 0; base < k; base += Tile) {
        sa[y][x] = (row < m && base + x < k) ? a[row * k + base + x] : 0.0f;
        sb[y][x] = (base + y < k && col < n) ? b[(base + y) * n + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < Tile; ++p) {
            sum = fmaf(sa[y][p], sb[p][x], sum);
        }
        // All threads participate, including threads outside the output boundary.
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

template <int Tile>
void launch_shared(const float* a, const float* b, float* c, GemmShape s, cudaStream_t stream) {
    const auto grid = checked_grid(a, b, c, s, Tile, Tile);
    shared_kernel<Tile><<<grid, dim3(Tile, Tile), 0, stream>>>(a, b, c, s.m, s.n, s.k);
    CUDA_CHECK(cudaGetLastError());
}

template <int BN>
__global__ void reg1d_kernel(const float* a, const float* b, float* c,
                             std::size_t m, std::size_t n, std::size_t k) {
    constexpr int BM = 64;
    constexpr int BK = 8;
    constexpr int TM = 8;
    constexpr int Threads = BN * (BM / TM);

    __shared__ float sa[BM][BK];
    __shared__ float sb[BK][BN];

    const int tid = threadIdx.x;
    const int row_thread = tid / BN;
    const int col_thread = tid % BN;
    const std::size_t row_base = blockIdx.y * std::size_t(BM);
    const std::size_t col_base = blockIdx.x * std::size_t(BN);

    float acc[TM]{};
    for (std::size_t base = 0; base < k; base += BK) {
        for (int i = tid; i < BM * BK; i += Threads) {
            const int r = i / BK;
            const int p = i % BK;
            sa[r][p] = (row_base + r < m && base + p < k) ? a[(row_base + r) * k + base + p] : 0.0f;
        }
        for (int i = tid; i < BK * BN; i += Threads) {
            const int p = i / BN;
            const int col = i % BN;
            sb[p][col] =
                (base + p < k && col_base + col < n) ? b[(base + p) * n + col_base + col] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            const float bv = sb[p][col_thread];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                acc[i] = fmaf(sa[row_thread * TM + i][p], bv, acc[i]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const auto row = row_base + row_thread * TM + i;
        const auto col = col_base + col_thread;
        if (row < m && col < n) {
            c[row * n + col] = acc[i];
        }
    }
}

template <int BN>
void launch_reg1d(const float* a, const float* b, float* c, GemmShape s, cudaStream_t stream) {
    const auto grid = checked_grid(a, b, c, s, 64, BN);
    reg1d_kernel<BN><<<grid, BN * 8, 0, stream>>>(a, b, c, s.m, s.n, s.k);
    CUDA_CHECK(cudaGetLastError());
}

__device__ float4 load4(const float* matrix, std::size_t row, std::size_t col,
                        std::size_t rows, std::size_t cols) {
    if (row < rows && col + 3 < cols) {
        return *reinterpret_cast<const float4*>(matrix + row * cols + col);
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

template <int BM, int BN, int BK, int TM, int TN, bool Vector = false, bool Bank = false>
__global__ void reg2d_kernel(const float* a, const float* b, float* c,
                             std::size_t m, std::size_t n, std::size_t k) {
    constexpr int ColThreads = BN / TN;
    constexpr int Threads = (BM / TM) * ColThreads;

    // Transpose A and pad its leading dimension to distribute shared stores.
    __shared__ __align__(16) float sa[Bank ? BK * (BM + 1) : BM * BK];
    __shared__ __align__(16) float sb[BK * BN];

    const int tid = threadIdx.x;
    const int rt = tid / ColThreads;
    const int ct = tid % ColThreads;
    const auto row_base = blockIdx.y * std::size_t(BM);
    const auto col_base = blockIdx.x * std::size_t(BN);

    float acc[TM][TN]{};
    for (std::size_t base = 0; base < k; base += BK) {
        if constexpr (Vector) {
            for (int i = tid * 4; i < BM * BK; i += Threads * 4) {
                const auto value = load4(a, row_base + i / BK, base + i % BK, m, k);
                if constexpr (Bank) {
                    const int r = i / BK;
                    const int p = i % BK;
                    sa[(p + 0) * (BM + 1) + r] = value.x;
                    sa[(p + 1) * (BM + 1) + r] = value.y;
                    sa[(p + 2) * (BM + 1) + r] = value.z;
                    sa[(p + 3) * (BM + 1) + r] = value.w;
                } else {
                    *reinterpret_cast<float4*>(sa + i) = value;
                }
            }
            for (int i = tid * 4; i < BK * BN; i += Threads * 4) {
                *reinterpret_cast<float4*>(sb + i) =
                    load4(b, base + i / BN, col_base + i % BN, k, n);
            }
        } else {
            for (int i = tid; i < BM * BK; i += Threads) {
                const int r = i / BK;
                const int p = i % BK;
                sa[Bank ? p * (BM + 1) + r : i] =
                    (row_base + r < m && base + p < k) ? a[(row_base + r) * k + base + p] : 0.0f;
            }
            for (int i = tid; i < BK * BN; i += Threads) {
                const int p = i / BN;
                const int col = i % BN;
                sb[i] = (base + p < k && col_base + col < n) ? b[(base + p) * n + col_base + col]
                                                             : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            float av[TM];
            float bv[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                av[i] = sa[Bank ? p * (BM + 1) + rt * TM + i : (rt * TM + i) * BK + p];
            }
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                bv[j] = sb[p * BN + ct + j * ColThreads];
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const auto row = row_base + rt * TM + i;
            const auto col = col_base + ct + j * ColThreads;
            if (row < m && col < n) {
                c[row * n + col] = acc[i][j];
            }
        }
    }
}

template <int BM, int BN, int BK, int TM, int TN, bool Vector = false, bool Bank = false>
void launch_reg2d(const float* a, const float* b, float* c, GemmShape s, cudaStream_t stream) {
    const auto grid = checked_grid(a, b, c, s, BM, BN);
    if constexpr (Vector) {
        if (!gemm_vector_eligible(a, b, s)) {
            launch_reg2d<BM, BN, BK, TM, TN, false, Bank>(a, b, c, s, stream);
            return;
        }
    }
    reg2d_kernel<BM, BN, BK, TM, TN, Vector, Bank>
        <<<grid, (BM / TM) * (BN / TN), 0, stream>>>(a, b, c, s.m, s.n, s.k);
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int Threads, bool Vector>
__device__ void load_warp_tile(const float* a, const float* b, float* sa, float* sb,
                               std::size_t row, std::size_t col, std::size_t base,
                               std::size_t m, std::size_t n, std::size_t k) {
    const int tid = threadIdx.x;
    if constexpr (Vector) {
        for (int i = tid * 4; i < BM * BK; i += Threads * 4) {
            const float4 value = load4(a, row + i / BK, base + i % BK, m, k);
            const int r = i / BK;
            const int p = i % BK;
            sa[(p + 0) * (BM + 1) + r] = value.x;
            sa[(p + 1) * (BM + 1) + r] = value.y;
            sa[(p + 2) * (BM + 1) + r] = value.z;
            sa[(p + 3) * (BM + 1) + r] = value.w;
        }
        for (int i = tid * 4; i < BK * BN; i += Threads * 4) {
            *reinterpret_cast<float4*>(sb + i) = load4(b, base + i / BN, col + i % BN, k, n);
        }
    } else {
        for (int i = tid; i < BM * BK; i += Threads) {
            const int r = i / BK;
            const int p = i % BK;
            sa[p * (BM + 1) + r] =
                (row + r < m && base + p < k) ? a[(row + r) * k + base + p] : 0.0f;
        }
        for (int i = tid; i < BK * BN; i += Threads) {
            const int p = i / BN;
            const int c = i % BN;
            sb[i] = (base + p < k && col + c < n) ? b[(base + p) * n + col + c] : 0.0f;
        }
    }
}

template <int BM, int BN, int WM, int WN, bool Vector, bool Double = false>
__global__ void warp_kernel(const float* a, const float* b, float* c,
                            std::size_t m, std::size_t n, std::size_t k) {
    constexpr int BK = 16;
    constexpr int Threads = (BM / WM) * (BN / WN) * 32;
    constexpr int RM = WM / 4;
    constexpr int CN = WN / 8;
    static_assert(!Double || Vector, "Prefetch path requires aligned vector loads");

    __shared__ __align__(16) float sa[Double ? 2 : 1][BK * (BM + 1)];
    __shared__ __align__(16) float sb[Double ? 2 : 1][BK * BN];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wr = (warp / (BN / WN)) * WM;
    const int wc = (warp % (BN / WN)) * WN;
    const auto row = blockIdx.y * std::size_t(BM);
    const auto col = blockIdx.x * std::size_t(BN);

    float acc[RM][CN]{};
    if constexpr (Double) {
        load_warp_tile<BM, BN, BK, Threads, Vector>(a, b, sa[0], sb[0], row, col, 0, m, n, k);
        __syncthreads();
    }

    for (std::size_t base = 0; base < k; base += BK) {
        const int buffer = Double ? static_cast<int>((base / BK) % 2) : 0;
        float4 next_a[(BM * BK) / (Threads * 4)];
        float4 next_b[(BK * BN) / (Threads * 4)];

        if constexpr (Double) {
            // Issue independent global loads before the current tile's FMAs.
            // This is software prefetch, not an asynchronous-copy instruction.
            if (base + BK < k) {
                #pragma unroll
                for (int q = 0; q < (BM * BK) / (Threads * 4); ++q) {
                    const int i = threadIdx.x * 4 + q * Threads * 4;
                    next_a[q] = load4(a, row + i / BK, base + BK + i % BK, m, k);
                }
                #pragma unroll
                for (int q = 0; q < (BK * BN) / (Threads * 4); ++q) {
                    const int i = threadIdx.x * 4 + q * Threads * 4;
                    next_b[q] = load4(b, base + BK + i / BN, col + i % BN, k, n);
                }
            }
        } else {
            load_warp_tile<BM, BN, BK, Threads, Vector>(a, b, sa[0], sb[0], row, col, base, m, n, k);
            __syncthreads();
        }

        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            float av[RM];
            float bv[CN];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                av[i] = sa[buffer][p * (BM + 1) + wr + lane / 8 + i * 4];
            }
            #pragma unroll
            for (int j = 0; j < CN; ++j) {
                bv[j] = sb[buffer][p * BN + wc + lane % 8 + j * 8];
            }
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < CN; ++j) {
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }

        if constexpr (Double) {
            if (base + BK < k) {
                #pragma unroll
                for (int q = 0; q < (BM * BK) / (Threads * 4); ++q) {
                    const int i = threadIdx.x * 4 + q * Threads * 4;
                    const int r = i / BK;
                    const int p = i % BK;
                    const auto value = next_a[q];
                    sa[1 - buffer][(p + 0) * (BM + 1) + r] = value.x;
                    sa[1 - buffer][(p + 1) * (BM + 1) + r] = value.y;
                    sa[1 - buffer][(p + 2) * (BM + 1) + r] = value.z;
                    sa[1 - buffer][(p + 3) * (BM + 1) + r] = value.w;
                }
                #pragma unroll
                for (int q = 0; q < (BK * BN) / (Threads * 4); ++q) {
                    const int i = threadIdx.x * 4 + q * Threads * 4;
                    *reinterpret_cast<float4*>(sb[1 - buffer] + i) = next_b[q];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < CN; ++j) {
            const auto r = row + wr + lane / 8 + i * 4;
            const auto cj = col + wc + lane % 8 + j * 8;
            if (r < m && cj < n) {
                c[r * n + cj] = acc[i][j];
            }
        }
    }
}

template <int BM, int BN, int WM, int WN, bool Double = false>
void launch_warp(const float* a, const float* b, float* c, GemmShape s, cudaStream_t stream) {
    const auto grid = checked_grid(a, b, c, s, BM, BN);
    constexpr int Threads = (BM / WM) * (BN / WN) * 32;
    if (gemm_vector_eligible(a, b, s)) {
        warp_kernel<BM, BN, WM, WN, true, Double><<<grid, Threads, 0, stream>>>(
            a, b, c, s.m, s.n, s.k);
    } else {
        warp_kernel<BM, BN, WM, WN, false><<<grid, Threads, 0, stream>>>(a, b, c, s.m, s.n, s.k);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

bool gemm_vector_eligible(const float* a, const float* b, GemmShape s) {
    return a && b && reinterpret_cast<std::uintptr_t>(a) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(b) % 16 == 0 && s.k % 4 == 0 && s.n % 4 == 0;
}

const std::vector<GemmKernel>& gemm_kernels() {
    static const std::vector<GemmKernel> kernels{
        {"naive", "phase1", gemm_naive, 16, 16, 16, 16, 0, 1, 1, false, false},
        {"strided", "01_access", launch_access<true>, 256, 1, 8, 32, 0, 1, 1, false, false},
        {"coalesced", "01_access", launch_access<false>, 256, 1, 8, 32, 0, 1, 1, false, false},
        {"shared16", "02_shared", launch_shared<16>, 16, 16, 16, 16, 16, 1, 1, true, false},
        {"shared32", "02_shared", launch_shared<32>, 32, 32, 32, 32, 32, 1, 1, true, false},
        {"reg1d32", "03_reg1d", launch_reg1d<32>, 256, 1, 64, 32, 8, 8, 1, true, false},
        {"reg1d64", "03_reg1d", launch_reg1d<64>, 512, 1, 64, 64, 8, 8, 1, true, false},
        {"reg2d64", "04_reg2d", launch_reg2d<64, 64, 16, 8, 4>, 128, 1, 64, 64, 16, 8, 4, true, false},
        {"reg2d128", "04_reg2d", launch_reg2d<128, 128, 16, 8, 8>, 256, 1, 128, 128, 16, 8, 8, true, false},
        {"vector64", "05_vector", launch_reg2d<64, 64, 16, 8, 4, true>, 128, 1, 64, 64, 16, 8, 4, true, true},
        {"vector128", "05_vector", launch_reg2d<128, 128, 16, 8, 8, true>, 256, 1, 128, 128, 16, 8, 8, true, true},
        {"bank64", "06_banks", launch_reg2d<64, 64, 16, 8, 4, true, true>, 128, 1, 64, 64, 16, 8, 4, true, true},
        {"bank128", "06_banks", launch_reg2d<128, 128, 16, 8, 8, true, true>, 256, 1, 128, 128, 16, 8, 8, true, true},
        {"warp64", "07_warp", launch_warp<64, 128, 32, 32>, 256, 1, 64, 128, 16, 8, 4, true, true},
        {"warp128", "07_warp", launch_warp<128, 128, 64, 32>, 256, 1, 128, 128, 16, 16, 4, true, true},
        {"double128", "08_double", launch_warp<128, 128, 64, 32, true>, 256, 1, 128, 128, 16, 16, 4, true, true},
        {"bank128_k8", "09_tuning", launch_reg2d<128, 128, 8, 8, 8, true, true>, 256, 1, 128, 128, 8, 8, 8, true, true},
        {"bank128_k32", "09_tuning", launch_reg2d<128, 128, 32, 8, 8, true, true>, 256, 1, 128, 128, 32, 8, 8, true, true},
        {"bank64x128", "09_tuning", launch_reg2d<64, 128, 16, 4, 8, true, true>, 256, 1, 64, 128, 16, 4, 8, true, true},
    };
    return kernels;
}

const GemmKernel& find_gemm_kernel(const std::string& name) {
    for (const auto& kernel : gemm_kernels()) {
        if (name == kernel.name) {
            return kernel;
        }
    }
    throw std::invalid_argument("Unknown CUDA GEMM kernel: " + name);
}

}  // namespace cuda_lab
