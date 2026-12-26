#include "basalt/models/qwen4exp/kernels/av125_plugin.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Standalone parity + CUDA Graph verifier for BOTH AV125P01 (v1 L1) and AV125P02 (v2 Dual-Point L1+L14).
// Usage:
//   v1: av125_plugin_parity <plugin.av125> <shards_dir> <tok.bin> <R1_in.bin> <R1_ref.bin> <T> <scale_l1>
//   v2: av125_plugin_parity <plugin.av125> <shards_dir> <tok.bin> <R1_in.bin> <R1_ref.bin> <T> <scale_l1> <scale_l14> <R14_in.bin> <R14_ref.bin>
int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "Usage: %s <plugin> <shards> <tok> <R1_in> <R1_ref> <T> [s1] [s14 R14_in R14_ref]\n", argv[0]);
        return 2;
    }
    const std::string plugin = argv[1];
    const std::string shards = argv[2];
    const std::string tok_p = argv[3];
    const std::string r1in_p = argv[4];
    const std::string r1ref_p = argv[5];
    const int T = std::atoi(argv[6]);
    const float s1 = argc >= 8 ? std::strtof(argv[7], nullptr) : 1.0f;
    const bool dual_args = (argc >= 11);
    const float s14 = dual_args ? std::strtof(argv[8], nullptr) : 0.0f;

    std::string err;
    if (!basalt::kernels::av125::init(plugin, shards, s1, true, s14, dual_args, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }

    auto read_all = [](const std::string& p, void* dst, size_t nbytes) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        const bool ok = std::fread(dst, 1, nbytes, f) == nbytes;
        std::fclose(f);
        return ok;
    };

    std::vector<int32_t> toks(T);
    std::vector<float> r1_in((size_t) T * 8192), r1_ref((size_t) T * 8192);
    if (!read_all(tok_p, toks.data(), toks.size() * 4) ||
        !read_all(r1in_p, r1_in.data(), r1_in.size() * 4) ||
        !read_all(r1ref_p, r1_ref.data(), r1_ref.size() * 4)) {
        std::fprintf(stderr, "failed reading L1 parity inputs\n");
        return 1;
    }
    std::vector<float> r14_in, r14_ref;
    if (dual_args) {
        r14_in.resize((size_t) T * 8192);
        r14_ref.resize((size_t) T * 8192);
        if (!read_all(argv[9], r14_in.data(), r14_in.size() * 4) ||
            !read_all(argv[10], r14_ref.data(), r14_ref.size() * 4)) {
            std::fprintf(stderr, "failed reading L14 parity inputs\n");
            return 1;
        }
    }

    std::vector<uint32_t> rows((size_t) T * 16);
    int32_t prev[2] = {-1, -1};
    for (int t = 0; t < T; ++t) {
        basalt::kernels::av125::hash_token(toks[t], prev, rows.data() + (size_t) t * 16);
        prev[0] = prev[1];
        prev[1] = toks[t];
    }
    basalt::kernels::av125::gather_verify(rows.data(), T);

    float *d_r1 = nullptr, *d_r14 = nullptr;
    cudaMalloc(&d_r1, r1_in.size() * 4);
    cudaMemcpy(d_r1, r1_in.data(), r1_in.size() * 4, cudaMemcpyHostToDevice);
    if (dual_args) {
        cudaMalloc(&d_r14, r14_in.size() * 4);
        cudaMemcpy(d_r14, r14_in.data(), r14_in.size() * 4, cudaMemcpyHostToDevice);
    }

    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamBeginCapture failed\n");
        return 1;
    }
    basalt::kernels::av125::copy_verify_and_apply(d_r1, T, cs);
    if (dual_args) basalt::kernels::av125::apply_l14_verify(d_r14, T, cs);
    if (cudaStreamEndCapture(cs, &graph) != cudaSuccess ||
        cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess ||
        cudaGraphLaunch(exec, cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) {
        std::fprintf(stderr, "CUDA Graph capture/exec failed\n");
        return 1;
    }

    auto check_err = [&](const char* tag, const float* d_buf, const std::vector<float>& ref, const std::vector<float>& inp) {
        std::vector<float> out(ref.size());
        cudaMemcpy(out.data(), d_buf, out.size() * 4, cudaMemcpyDeviceToHost);
        double max_abs = 0.0, sum_sq = 0.0, dsq = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            const double d = std::fabs((double) out[i] - (double) ref[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
            const double dl = (double) out[i] - (double) inp[i];
            dsq += dl * dl;
        }
        std::printf("[av125_parity %s] T=%d max_abs=%.6g rmse=%.6g delta_rms=%.6g\n",
                    tag, T, max_abs, std::sqrt(sum_sq / out.size()), std::sqrt(dsq / out.size()));
        return max_abs < 5e-3;
    };

    bool ok = check_err("L1", d_r1, r1_ref, r1_in);
    if (dual_args) ok = check_err("L14", d_r14, r14_ref, r14_in) && ok;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, cs);
    for (int it = 0; it < 200; ++it) cudaGraphLaunch(exec, cs);
    cudaEventRecord(e1, cs);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("[av125_parity TOTAL] CUDA_GRAPH=OK dual=%d gpu_time=%.3f ms/window\n", dual_args ? 1 : 0, ms / 200.0f);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(cs);
    cudaFree(d_r1); if (d_r14) cudaFree(d_r14);
    basalt::kernels::av125::shutdown();
    return ok ? 0 : 1;
}
