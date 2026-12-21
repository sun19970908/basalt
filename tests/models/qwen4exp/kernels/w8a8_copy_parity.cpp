// Compare all vocabulary rows to the original integer path, including the two halves of a 64-row tile.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <random>
using namespace basalt::kernels;
#define CK(x)                                                                                                          \
    do {                                                                                                               \
        auto ce = (x);                                                                                                 \
        if (ce != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "CUDA line %d %s\n", __LINE__, cudaGetErrorString(ce));                               \
            std::exit(2);                                                                                              \
        }                                                                                                              \
    } while (false)
static std::vector<void*> bufs;
template <class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    bufs.push_back(p);
    return p;
}
template <class T> void copy(T* p, const std::vector<T>& v) {
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class F> double time_us(F f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i)
        f();
    CK(cudaEventRecord(a));
    for (int i = 0; i < 60; ++i)
        f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms * 1000. / 60;
}
int main() {
    int n = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        prop.major < 12)
        return 77;

    constexpr int K = 2048, N = 248320, T = 64;
    std::mt19937 rng(72);
    std::vector<int8_t> w((size_t)K * N);
    for (size_t i = 0; i < w.size(); i += 4) {
        uint32_t v = rng();
        std::memcpy(w.data() + i, &v, 4);
    }
    std::vector<float> x(K * T), sc(N);
    for (auto& v : x)
        v = float(int(rng() % 255) - 127);
    for (int i = 0; i < T; ++i)
        x[i * K] = 127;
    std::fill_n(x.data(), K, 0.f);
    std::fill_n(x.data() + K, K, -127.f);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) x[t * K + k] = std::ldexp(x[t * K + k], t % 13 - 10);
    for (auto& v : sc)
        v = (1 + rng() % 1024) / 131072.f;
    std::vector<int32_t> ids(N);
    std::iota(ids.begin(), ids.end(), 0);
    auto* iw = alloc<int8_t>(w8a8_plane_bytes(N, K));
    auto* xx = alloc<float>(K * T);
    auto* di = alloc<int32_t>(N);
    auto* rn = alloc<float>(2 * N);
    auto* y = alloc<float>(N * T);
    auto* ref = alloc<float>(N * T);
    copy(iw, w);
    copy(basalt::prefill::i8::plane_scales(iw, N, K), sc);
    copy(xx, x);
    copy(di, ids);
    auto* scr = alloc<unsigned char>(w8a8_vhead_scratch_bytes());
    CK(cudaMemset(scr, 0, w8a8_vhead_scratch_bytes()));
    int* keep = alloc<int>(1);
    copy(keep, std::vector<int>{20});
    w8a8_vhead_pack(iw, K, N, rn, nullptr);
    w8a8_quantize(xx, xx, K, T, nullptr);
    auto test = [&] { w8a8_vhead(iw, rn, K, N, xx, T, keep, scr, y, nullptr); };
    auto full = [&] { w8a8_vhead_rows(iw, K, N, di, N, xx, T, ref, nullptr); };
    test();
    full();
    CK(cudaDeviceSynchronize());
    std::vector<float> h(N * T), baseline(N * T);
    CK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(baseline.data(), ref, h.size() * 4, cudaMemcpyDeviceToHost));
    double maxabs = 0, maxrel = 0;
    int diffs = 0;
    long cpucount = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < N; ++r) {
            int i = t * N + r;
            if (!std::isfinite(h[i]) || std::memcmp(&h[i], &baseline[i], sizeof(float))) {
                if (diffs++ < 4) std::printf("diff %d %d %.9g %.9g\n", t, r, h[i], baseline[i]);
            }
            if (r % 241 == t || r == N - 1 || r < 32) {
                double d = 0;
                for (int k = 0; k < K; ++k)
                    d += (double)w[r * K + k] * x[t * K + k];
                float want = (float)d * sc[r];
                maxabs = std::max(maxabs, std::abs((double)want - h[i]));
                maxrel = std::max(maxrel, std::abs((double)want - h[i]) / std::max(1e-12, std::abs((double)want)));
                ++cpucount;
            }
        }
    std::printf("GPU reference: %d differences / %d; CPU: %ld checked max abs %.9g max rel %.9g\n", diffs, T * N,
                cpucount, maxabs, maxrel);
    if (diffs || maxabs > 0) return 1;
    auto a = time_us(full), b = time_us(test);
    std::printf("reference %.2f us; tested %.2f us, %.1f GB/s of weights\n", a, b, (double)N * K / b / 1000.);
    // Rotate token rows through the second half of the MMA tile and compare the entire vocabulary.
    std::rotate(x.begin(), x.begin() + K * 17, x.end());
    copy(xx, x);
    w8a8_quantize(xx, xx, K, T, nullptr);
    test();
    CK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t)
        if (std::memcmp(h.data() + t * N, baseline.data() + ((t + 17) % T) * N, N * 4)) return 1;
    std::printf("Rotated rows: all results bitwise equal, max absolute and relative GPU error 0\n");
    for (int offset : {0, 32}) {
        copy(xx, std::vector<float>(x.begin() + offset * K, x.begin() + (offset + 32) * K));
        w8a8_quantize(xx, xx, K, 32, nullptr);
        w8a8_vhead(iw, rn, K, N, xx, 32, keep, scr, y, nullptr);
        std::vector<float> tile(32 * N);
        CK(cudaMemcpy(tile.data(), y, tile.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(h.data() + offset * N, tile.data(), tile.size() * 4)) return 1;
    }
    std::printf("Two 32-row tiles match the rotated 64-row tile exactly.\n");
    for (auto p : bufs)
        CK(cudaFree(p));
    return 0;
}
