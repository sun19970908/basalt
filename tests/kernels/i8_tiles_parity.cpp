// Exercise the one- and two-matrix int8 tiles, including unequal row counts and partial tiles.
// Small codes with power-of-two activation scales keep the double reference exact in float.
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace basalt::kernels;
constexpr int cols = 16;
void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    std::exit(1);
}
template <class T> T* allocate(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
struct Block {
    uint16_t d, sum;
    int8_t q[32];
};
static_assert(sizeof(Block) == 36);

void run(cudaStream_t cs, int width, int count, int rows, int second) {
    std::mt19937 rng(2719 + width + count);
    const int blocks = width / 32;
    std::vector<Block> x(blocks * cols);
    std::vector<float> scales(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const int shift = 8 + (int)(rng() % 4);
        x[i].d = (uint16_t)((15 - shift) << 10);
        x[i].sum = 0;
        scales[i] = std::ldexp(1.f, -shift);
        for (auto& v : x[i].q)
            v = (int)(rng() % 63) - 31;
    }
    Block* dx = allocate<Block>(x.size());
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(Block), cudaMemcpyHostToDevice));
    I8RowMat test[2]{}, ref[2]{};
    std::vector<float> oracle[2];
    for (int m = 0; m < count; m++) {
        const int n = m == 0 ? rows : second;
        std::vector<int8_t> w((size_t)n * (width + 4));
        std::vector<float> gain(n);
        for (int r = 0; r < n; r++) {
            for (int k = 0; k < width; k++)
                w[r * width + k] = (int)(rng() % 63) - 31;
            gain[r] = float(1 + rng() % 256) / 32768;
        }
        std::memcpy(w.data() + n * width, gain.data(), n * 4);
        auto dw = allocate<int8_t>(w.size());
        check(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        test[m] = {dw, allocate<float>((size_t)n * cols), n};
        ref[m] = {dw, allocate<float>((size_t)n * cols), n};
        oracle[m].resize((size_t)n * cols);
        for (int t = 0; t < cols; t++)
            for (int r = 0; r < n; r++) {
                double value = 0;
                for (int b = 0; b < blocks; b++) {
                    const int offset = t * blocks + b;
                    double dot = 0;
                    for (int j = 0; j < 32; j++)
                        dot += (double)w[r * width + b * 32 + j] * x[offset].q[j];
                    value += dot * scales[offset];
                }
                oracle[m][t * n + r] = (float)(value * gain[r]);
            }
    }
    size_t checked = 0;
    for (int t = 1; t <= cols; t++) {
        std::rotate(x.begin(), x.begin() + blocks, x.end());
        check(cudaMemcpy(dx, x.data(), x.size() * sizeof(Block), cudaMemcpyHostToDevice));
        native_i8row_tiles(test, count, dx, width, t, cs);
        native_i8row_mmvq_multi(ref, count, dx, width, t, cs);
        check(cudaStreamSynchronize(cs));
        for (int m = 0; m < count; m++) {
            const int n = test[m].n_out;
            std::vector<float> a(t * n), b(t * n);
            check(cudaMemcpy(a.data(), test[m].y, a.size() * 4, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(), ref[m].y, b.size() * 4, cudaMemcpyDeviceToHost));
            for (int j = 0; j < t * n; j++) {
                const float expected = oracle[m][((t + j / n) % cols) * n + j % n];
                if (std::memcmp(&a[j], &b[j], 4) || a[j] != expected) {
                    std::fprintf(stderr, "T=%d, matrix %d, index %d: tile %.9g reference %.9g CPU %.9g\n", t, m, j,
                                 a[j], b[j], expected);
                    std::exit(1);
                }
            }
            checked += a.size();
        }
    }
    std::printf("K=%d, matrices %d, T=1..16: %zu values checked; CPU and GPU max absolute and relative errors 0\n",
                width, count, checked);
    check(cudaFree(dx));
    for (int j = 0; j < count; j++) {
        check(cudaFree(const_cast<void*>(test[j].w)));
        check(cudaFree(test[j].y));
        check(cudaFree(ref[j].y));
    }
}
} // namespace
int main() {
    int count = 0;
    cudaDeviceProp d{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1 || cudaGetDeviceProperties(&d, 0) != cudaSuccess ||
        d.major < 12)
        return 77;
    cudaStream_t cs;
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    run(cs, 2048, 2, 512, 512);
    run(cs, 512, 1, 2048, 0);
    run(cs, 2048, 2, 515, 503);
    check(cudaStreamDestroy(cs));
}
