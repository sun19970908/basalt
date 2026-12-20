// GDN at 32 rows against two 16-row calls, a stepwise commit, and a double-precision CPU replay.
#include "basalt/kernels/gdn_window.hpp"
#include <cuda_runtime.h>
#include <random>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <bit>
#include <cstdlib>
using namespace basalt::kernels;
constexpr int S = 128, H = 32, K = 16, N = 2048, C = (H + 2 * K) * S, V = H * S, T = 32;
constexpr size_t ST = S * V + 3 * C, Q = V / 32 * 36;
#define GPU(call)                                                                                                      \
    do {                                                                                                               \
        auto e = (call);                                                                                               \
        if (e != cudaSuccess) {                                                                                        \
            std::fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e));                                          \
            std::exit(2);                                                                                              \
        }                                                                                                              \
    } while (false)
static std::mt19937 rng(42);
static std::vector<void*> bufs;
template <class A> A* dev(size_t n) {
    A* p;
    GPU(cudaMalloc(&p, n * sizeof(A)));
    bufs.push_back(p);
    return p;
}
template <class A> std::vector<A> read(const A* p, size_t n) {
    std::vector<A> v(n);
    GPU(cudaMemcpy(v.data(), p, n * sizeof(A), cudaMemcpyDeviceToHost));
    return v;
}
template <class A> A* put(std::vector<A> v) {
    auto p = dev<A>(v.size());
    GPU(cudaMemcpy(p, v.data(), v.size() * sizeof(A), cudaMemcpyHostToDevice));
    return p;
}
float* rnd(size_t n, float base = 0, float dx = .15f) {
    std::vector<float> x(n);
    for (auto& v : x)
        v = base + std::uniform_real_distribution<float>(-dx, dx)(rng);
    return put(x);
}
uint16_t* weight(size_t n) {
    std::vector<uint16_t> w(n);
    for (auto& v : w)
        v = std::bit_cast<uint32_t>(std::uniform_real_distribution<float>(-.04f, .04f)(rng)) >> 16;
    return put(w);
}
struct Results {
    float *h = rnd(T * C), *gate = rnd(T * H), *beta = rnd(T * H), *y = rnd(T * V);
    uint8_t* yq = dev<uint8_t>(T * Q);
};
// Independent double-precision replay. Compute both gates from the BF16 weights, including
// their activation, before folding the convolution and updating the state one row at a time.
struct Error {
    double absolute = 0, relative = 0;
    void check(float actual, double reference) {
        if (!std::isfinite(actual) || !std::isfinite(reference)) std::exit(1);
        double d = std::abs(actual - reference);
        absolute = std::max(absolute, d);
        relative = std::max(relative, d / std::max(1.e-12, std::abs(reference)));
    }
};
void replay_cpu(const DecRecArgs& a, const Results& result, float* committed) {
    auto st0 = read(a.state, ST);
    auto input = read(a.x, T * N), qkv = read(a.qkv, T * C), z = read(a.z, T * V), conv = read(a.conv_w, C * 4);
    auto wa = read(a.w_alpha, H * N), wb = read(a.w_beta, H * N);
    auto dt = read(a.dt, H), ssm = read(a.ssm_a, H), gamma = read(a.gamma, S);
    auto y = read(result.y, T * V), gates = read(result.gate, T * H), betas = read(result.beta, T * H),
         h = read(result.h, T * C);
    auto last = read(committed, ST);
    std::vector<double> st(st0.begin(), st0.end()), cv(C);
    auto bf = [](uint16_t v) { return std::bit_cast<float>(static_cast<uint32_t>(v) << 16); };
    Error internal, output, state;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < C; ++j) {
            double u = 0;
            for (int i = 0; i < 4; ++i) {
                const int r = t + i - 3;
                double val = r < 0 ? st0[S * V + 3 * j + 3 + r] : qkv[r * C + j];
                u += val * conv[j * 4 + i];
            }
            cv[j] = u / (1. + std::exp(-u));
        }
        for (int j = 0; j < 2 * K * S; j += S) {
            double sq = a.eps;
            for (int i = 0; i < S; ++i)
                sq += cv[j + i] * cv[j + i];
            for (int i = 0; i < S; ++i)
                cv[j + i] /= std::sqrt(sq);
        }
        for (int j = 0; j < C; ++j)
            internal.check(h[t * C + j], cv[j]);
        for (int head = 0; head < H; ++head) {
            double u = dt[head], v = 0;
            for (int i = 0; i < N; ++i) {
                u += double(input[t * N + i]) * bf(wa[head * N + i]);
                v += double(input[t * N + i]) * bf(wb[head * N + i]);
            }
            double g = std::log1p(std::exp(u)) * ssm[head], beta = 1. / (1. + std::exp(-v));
            internal.check(gates[t * H + head], g);
            internal.check(betas[t * H + head], beta);
            const double decay = std::exp(g);
            const int offset = (head % K) * S;
            const int v0 = head * S;
            double row[S], sq = 0;
            for (int j = 0; j < S; ++j) {
                double dot = 0;
                for (int r = 0; r < S; ++r)
                    dot += cv[K * S + offset + r] * st[r * V + v0 + j];
                double delta = (cv[2 * K * S + v0 + j] - decay * dot) * beta;
                double o = 0;
                for (int r = 0; r < S; ++r) {
                    auto& s = st[r * V + v0 + j];
                    s = s * decay + cv[K * S + offset + r] * delta;
                    o += s * cv[offset + r];
                }
                row[j] = o / std::sqrt(double(S));
                sq += row[j] * row[j];
            }
            const double scale = 1. / std::sqrt(sq / S + a.eps);
            for (int j = 0; j < S; ++j) {
                int i = t * V + v0 + j;
                const double act = (a.gate_act == GdnGate::Silu ? double(z[i]) : 1.) / (1. + std::exp(-double(z[i])));
                output.check(y[i], row[j] * gamma[j] * scale * act);
            }
        }
    }
    for (int j = 0; j < C; ++j)
        for (int i = 0; i < 3; ++i)
            st[S * V + 3 * j + i] = qkv[(T - 3 + i) * C + j];
    for (size_t i = 0; i < ST; ++i)
        state.check(last[i], st[i]);
    std::printf("CPU double: max abs / rel   intermediates %.6g / %.6g   output %.6g / %.6g   state %.6g / %.6g\n",
                internal.absolute, internal.relative, output.absolute, output.relative, state.absolute, state.relative);
    if (internal.absolute > 1.e-5 || output.absolute > 1.e-5 || state.absolute > 1.e-5) std::exit(1);
}

void run(const DecRecArgs& source, Results& dest, float* state, int offset, int len) {
    auto a = source;
    a.state = state;
    a.qkv += offset * C;
    a.x += offset * N;
    a.z += offset * V;
    a.h = dest.h + offset * C;
    a.gate = dest.gate + offset * H;
    a.beta = dest.beta + offset * H;
    a.y = dest.y + offset * V;
    a.yq = dest.yq + offset * Q;
    dec_gdn_rec(a, len, nullptr);
}
GdnCommitLayers args(const DecRecArgs& source, Results& dest, float* state, int offset, int* nkeep) {
    GdnCommitLayers a{};
    a.state = state;
    a.h = dest.h + offset * C;
    a.qkv = source.qkv + offset * C;
    a.gate = dest.gate + offset * H;
    a.beta = dest.beta + offset * H;
    a.state_stride = ST;
    a.h_stride = T * C;
    a.gb_stride = T * H;
    a.C = C;
    a.h_k = K;
    a.h_v = H;
    a.n_keep = nkeep;
    a.n_layers = 1;
    return a;
}
template <class A> void same(const char* what, A* p, A* q, size_t n) {
    auto x = read(p, n), y = read(q, n);
    if (std::memcmp(x.data(), y.data(), n * sizeof(A)) == 0) return;
    size_t bad = 0;
    double maxe = 0;
    for (size_t i = 0; i < n; i++)
        if (std::memcmp(&x[i], &y[i], sizeof(A))) {
            if (!bad) std::printf("%s index %zu %.10g vs %.10g\n", what, i, (double)x[i], (double)y[i]);
            ++bad;
            maxe = std::max(maxe, std::abs((double)x[i] - y[i]));
        }
    std::printf("FAILED %s changes %zu/%zu max %.10g\n", what, bad, n, maxe);
    std::exit(1);
}
template <class F> double timing(F f, int reps = 150) {
    cudaEvent_t a, b;
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&b));
    for (int j = 0; j < 10; j++)
        f();
    GPU(cudaEventRecord(a));
    for (int j = 0; j < reps; j++)
        f();
    GPU(cudaEventRecord(b));
    GPU(cudaEventSynchronize(b));
    float ms = 0;
    GPU(cudaEventElapsedTime(&ms, a, b));
    GPU(cudaEventDestroy(a));
    GPU(cudaEventDestroy(b));
    return ms * 1000 / reps;
}
int main() {
    int n = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        prop.major < 12)
        return 77;

    GPU(cudaSetDevice(0));
    auto keep = put<int32_t>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
    auto init = rnd(ST), s1 = rnd(ST), s2 = rnd(ST);
    DecRecArgs a{};
    a.C = C;
    a.h_k = K;
    a.h_v = H;
    a.n_embd = N;
    a.early_trigger = false;
    a.eps = 1.e-6f;
    a.qkv = rnd(T * C);
    a.x = rnd(T * N);
    a.z = rnd(T * V);
    a.conv_w = rnd(4 * C);
    a.gamma = rnd(S, 1.f);
    a.w_alpha = weight(H * N);
    a.w_beta = weight(H * N);
    a.ssm_a = rnd(H, -.1f, .07f);
    a.dt = rnd(H);
    Results small, big;
    a.state = init;
    for (auto g : {GdnGate::Sigmoid, GdnGate::Silu}) {
        a.gate_act = g;
        GPU(cudaMemcpy(s1, init, ST * 4, cudaMemcpyDeviceToDevice));
        run(a, big, init, 0, 32);
        run(a, small, s1, 0, 16);
        gdn_commit_layers(args(a, small, s1, 0, keep + 16), nullptr, 32, 16);
        run(a, small, s1, 16, 16);
        same("conv", small.h, big.h, T * C);
        same("alpha", small.gate, big.gate, T * H);
        same("beta", small.beta, big.beta, T * H);
        same("fp32", small.y, big.y, T * V);
        same("q8", small.yq, big.yq, T * Q);
        for (int n = 0; n <= T; n++) {
            GPU(cudaMemcpy(s1, init, ST * 4, cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpy(s2, init, ST * 4, cudaMemcpyDeviceToDevice));
            for (int t = 0; t < n; t++)
                gdn_commit_layers(args(a, small, s1, t, keep + 1), nullptr, 32, 8);
            gdn_commit_layers(args(a, big, s2, 0, keep + std::min(n, 16)), nullptr, 144, 16);
            if (n > 16) gdn_commit_layers(args(a, big, s2, 16, keep + n - 16), nullptr, 144, 16);
            same("state", s1, s2, ST);
        }
        replay_cpu(a, big, s2);
        std::printf("PASS gate=%d T32 vs 16+16, kept rows 0..32, max absolute and relative GPU error 0\n", (int)g);
    }
    double t32 = timing([&] { run(a, big, init, 0, 32); });
    double t16 = timing([&] { run(a, small, init, 0, 16); });
    std::printf("GDN us T16 %.3f T32 %.3f\n", t16, t32);
    const auto bytes = 4.0 * (ST + T * (C + N + V + C + 2 * H + V) + C * 4 + 2 * H + S) + 2.0 * H * N * 2 + T * Q;
    std::printf("GDN: %.2f GB/s at %d rows (logical input and output bytes)\n", bytes / (t32 * 1000), T);
    for (auto p : bufs)
        GPU(cudaFree(p));
    return 0;
}
