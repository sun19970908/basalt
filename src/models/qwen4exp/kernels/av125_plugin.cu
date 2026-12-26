#include "basalt/models/qwen4exp/kernels/av125_plugin.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace basalt::kernels::av125 {
namespace {

constexpr int kSubBatch = 64;
constexpr size_t kCublasWsBytes = 8ull * 1024ull * 1024ull;  // 8 MiB fixed workspace (CUDA Graph safe!)
constexpr float kRmsEps = 1e-6f;
constexpr float kInvSqrtN = 0.02209708691207961f;  // 1 / sqrt(2048)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem8) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem8[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? smem8[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) smem8[0] = tot;
    }
    __syncthreads();
    return smem8[0];
}

__global__ void copy_u16_from_mapped_kernel(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src,
                                            size_t n_vec4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vec4) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
}

__global__ void norm_v_and_ctx_kernel(const __nv_bfloat16* __restrict__ v_bf16, const float* __restrict__ R,
                                      const float* __restrict__ norm_v, const float* __restrict__ norm_ctx,
                                      __nv_bfloat16* __restrict__ x_bf16, __nv_bfloat16* __restrict__ h_ctx_bf16) {
    __shared__ float smem[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;

    if (blockIdx.y == 0) {
        const __nv_bfloat16* vp = v_bf16 + (size_t) t * kAvDim;
        __nv_bfloat16* xp = x_bf16 + (size_t) t * kAvDim;
        float vals[10];
        float s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            const int d = tid + j * 256;
            const float f = __bfloat162float(vp[d]);
            vals[j] = f;
            s2 += f * f;
        }
        const float sum2 = block_sum_256(s2, smem);
        const float inv = rsqrtf(sum2 * (1.0f / (float) kAvDim) + kRmsEps);
#pragma unroll
        for (int j = 0; j < 10; ++j) {
            const int d = tid + j * 256;
            xp[d] = __float2bfloat16_rn(vals[j] * inv * norm_v[d]);
        }
    } else {
        const float* rp = R + (size_t) t * kDHc;
        __nv_bfloat16* cp = h_ctx_bf16 + (size_t) t * kNEmbd;
        float vals[8];
        float s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 256;
            const float m = 0.25f * (rp[d] + rp[kNEmbd + d] + rp[2 * kNEmbd + d] + rp[3 * kNEmbd + d]);
            vals[j] = m;
            s2 += m * m;
        }
        const float sum2 = block_sum_256(s2, smem);
        const float inv = rsqrtf(sum2 * (1.0f / (float) kNEmbd) + kRmsEps);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = tid + j * 256;
            cp[d] = __float2bfloat16_rn(vals[j] * inv * norm_ctx[d]);
        }
    }
}

__global__ void swiglu_film_kernel(const __nv_bfloat16* __restrict__ g_bf16,
                                   const __nv_bfloat16* __restrict__ u_bf16,
                                   const __nv_bfloat16* __restrict__ film_bf16,
                                   __nv_bfloat16* __restrict__ h_mid_bf16, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = __bfloat162float(g_bf16[i]);
    const float sg = g / (1.0f + expf(-g));
    const float u = __bfloat162float(u_bf16[i]);
    const float fm = 1.0f + tanhf(__bfloat162float(film_bf16[i]));
    h_mid_bf16[i] = __float2bfloat16_rn(sg * u * fm);
}

__global__ void gate_and_add_residual_kernel(float* __restrict__ R,
                                             const __nv_bfloat16* __restrict__ k_bf16,
                                             const __nv_bfloat16* __restrict__ val4_bf16,
                                             const float* __restrict__ norm_q,
                                             const float* __restrict__ norm_k,
                                             const float* __restrict__ residual_scale,
                                             float runtime_scale) {
    __shared__ float smem_q[8];
    __shared__ float smem_k[8];
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;

    const size_t base = ((size_t) t * kHc + (size_t) s) * kNEmbd;
    float* rp = R + base;
    const __nv_bfloat16* kp = k_bf16 + base;
    const __nv_bfloat16* vp = val4_bf16 + base;
    const float* nq = norm_q + (size_t) s * kNEmbd;
    const float* nk = norm_k + (size_t) s * kNEmbd;

    float rv[8];
    float kv[8];
    float rq2 = 0.0f;
    float rk2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = tid + j * 256;
        const float r = rp[d];
        const float k = __bfloat162float(kp[d]);
        rv[j] = r;
        kv[j] = k;
        rq2 += r * r;
        rk2 += k * k;
    }

    const float sum_q2 = block_sum_256(rq2, smem_q);
    const float sum_k2 = block_sum_256(rk2, smem_k);
    const float inv_q = rsqrtf(sum_q2 * (1.0f / (float) kNEmbd) + kRmsEps);
    const float inv_k = rsqrtf(sum_k2 * (1.0f / (float) kNEmbd) + kRmsEps);

    float dot_local = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = tid + j * 256;
        const float qn = rv[j] * inv_q * nq[d];
        const float kn = kv[j] * inv_k * nk[d];
        dot_local += qn * kn;
    }

    const float dot = block_sum_256(dot_local, smem_q) * kInvSqrtN;
    const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float ss = sgn * sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float alpha = 1.0f / (1.0f + expf(-ss));
    const float mult = runtime_scale * residual_scale[s] * alpha;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = tid + j * 256;
        rp[d] = rv[j] + mult * __bfloat162float(vp[d]);
    }
}

struct ShardMap {
    basalt::platform::MappedFile file;
    const uint16_t* data = nullptr;
};

struct BranchWeights {
    int val_hidden = 0;
    int key_rank = 0;
    const __nv_bfloat16* w_gate = nullptr;      // [val_hidden, 2560]
    const __nv_bfloat16* w_up = nullptr;        // [val_hidden, 2560]
    const __nv_bfloat16* w_film = nullptr;      // [val_hidden, 2048]
    const __nv_bfloat16* w_down = nullptr;      // [8192, val_hidden]
    const __nv_bfloat16* w_key_down = nullptr;  // [key_rank, 2560]
    const __nv_bfloat16* w_key_up = nullptr;    // [8192, key_rank]
    const float* norm_v = nullptr;              // [2560]
    const float* norm_ctx = nullptr;            // [2048]
    const float* norm_q = nullptr;              // [4, 2048]
    const float* norm_k = nullptr;              // [4, 2048]
    const float* residual_scale = nullptr;      // [4]
};

struct State {
    bool ready = false;
    bool dual_l14 = false;
    float scale_l1 = 1.0f;
    float scale_l14 = 0.0f;
    uint32_t shard_rows = 2500012;
    uint32_t n_shards = kNShards;
    PleConsts av_consts{};

    std::vector<ShardMap> shards;

    // GPU weights (single contiguous allocation)
    void* d_weights_arena = nullptr;
    const __nv_bfloat16* w_val_av = nullptr;  // [2560, 2560] shared across L1 & L14
    BranchWeights b_l1{};
    BranchWeights b_l14{};

    // Fixed GPU scratch for kSubBatch = 64 tokens
    void* d_scratch_arena = nullptr;
    __nv_bfloat16* s_v = nullptr;     // [64, 2560]
    __nv_bfloat16* s_x = nullptr;     // [64, 2560]
    __nv_bfloat16* s_hctx = nullptr;  // [64, 2048]
    __nv_bfloat16* s_g = nullptr;     // [64, max_vh]
    __nv_bfloat16* s_u = nullptr;     // [64, max_vh]
    __nv_bfloat16* s_film = nullptr;  // [64, max_vh]
    __nv_bfloat16* s_hmid = nullptr;  // [64, max_vh]
    __nv_bfloat16* s_val4 = nullptr;  // [64, 8192]
    __nv_bfloat16* s_kmid = nullptr;  // [64, max_kr]
    __nv_bfloat16* s_k = nullptr;     // [64, 8192]

    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;

    // Verify mapped staging (kVerifyMaxT x 2560 BF16) + shared v cache for L14!
    uint16_t* h_verify_av = nullptr;
    uint16_t* m_verify_av = nullptr;
    uint16_t* d_verify_av = nullptr;
    __nv_bfloat16* d_verify_v = nullptr;  // [kVerifyMaxT, 2560] computed once at L1, reused at L14!

    // Prefill double-buffered host staging + 64-token device staging
    uint16_t* h_prefill[2] = {nullptr, nullptr};
    bool prefill_pinned[2] = {false, false};
    int64_t prefill_cap[2] = {0, 0};
    cudaEvent_t prefill_done[2] = {nullptr, nullptr};
    bool prefill_ev_armed[2] = {false, false};
    int prefill_active_buf = 0;
    uint16_t* d_prefill_stage = nullptr;

    // Single-token fallback staging (decode/layer.cpp)
    uint32_t single_rows[kNHeads] = {};
    uint16_t* h_single_av = nullptr;
    uint16_t* d_single_av = nullptr;
    __nv_bfloat16* d_single_v = nullptr;
};

State& state() {
    static State s;
    return s;
}

inline size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

bool parse_safetensors_data_offset(const uint8_t* bytes, uint64_t file_size, uint64_t& out_data_off,
                                   std::string& err) {
    if (file_size < 8) {
        err = "safetensors file too small";
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, bytes, sizeof(hdr_len));
    if (hdr_len == 0 || hdr_len > (1ull << 24) || 8 + hdr_len > file_size) {
        err = "invalid safetensors header length";
        return false;
    }
    std::string hdr(reinterpret_cast<const char*>(bytes + 8), (size_t) hdr_len);
    const size_t pos = hdr.find("\"data_offsets\"");
    if (pos == std::string::npos) {
        err = "safetensors header missing data_offsets";
        return false;
    }
    const size_t lb = hdr.find('[', pos);
    if (lb == std::string::npos) {
        err = "malformed data_offsets";
        return false;
    }
    char* endp = nullptr;
    const unsigned long long start = std::strtoull(hdr.c_str() + lb + 1, &endp, 10);
    if (endp == hdr.c_str() + lb + 1) {
        err = "failed parsing data_offsets start";
        return false;
    }
    out_data_off = 8ull + hdr_len + (uint64_t) start;
    return true;
}

bool gemm_bf16_tn(cublasHandle_t handle, int N, int T, int K, const __nv_bfloat16* W_NxK,
                  const __nv_bfloat16* X_TxK, __nv_bfloat16* Y_TxN) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, T, K,
        &alpha,
        W_NxK, CUDA_R_16BF, K,
        X_TxK, CUDA_R_16BF, K,
        &beta,
        Y_TxN, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS;
}

void branch_tensor_sizes(int vh, int kr, size_t out[11]) {
    out[0]  = (size_t) vh * kAvDim * 2;   // w_gate
    out[1]  = (size_t) vh * kAvDim * 2;   // w_up
    out[2]  = (size_t) vh * kNEmbd * 2;   // w_film
    out[3]  = (size_t) kDHc * vh * 2;     // w_down
    out[4]  = (size_t) kr * kAvDim * 2;   // w_key_down
    out[5]  = (size_t) kDHc * kr * 2;     // w_key_up
    out[6]  = (size_t) kAvDim * 4;        // norm_v
    out[7]  = (size_t) kNEmbd * 4;        // norm_ctx
    out[8]  = (size_t) kDHc * 4;          // norm_q
    out[9]  = (size_t) kDHc * 4;          // norm_k
    out[10] = (size_t) kHc * 4;           // residual_scale
}

void assign_branch_ptrs(BranchWeights& b, int vh, int kr, const uint8_t* base, const size_t offs[11]) {
    b.val_hidden     = vh;
    b.key_rank       = kr;
    b.w_gate         = reinterpret_cast<const __nv_bfloat16*>(base + offs[0]);
    b.w_up           = reinterpret_cast<const __nv_bfloat16*>(base + offs[1]);
    b.w_film         = reinterpret_cast<const __nv_bfloat16*>(base + offs[2]);
    b.w_down         = reinterpret_cast<const __nv_bfloat16*>(base + offs[3]);
    b.w_key_down     = reinterpret_cast<const __nv_bfloat16*>(base + offs[4]);
    b.w_key_up       = reinterpret_cast<const __nv_bfloat16*>(base + offs[5]);
    b.norm_v         = reinterpret_cast<const float*>(base + offs[6]);
    b.norm_ctx       = reinterpret_cast<const float*>(base + offs[7]);
    b.norm_q         = reinterpret_cast<const float*>(base + offs[8]);
    b.norm_k         = reinterpret_cast<const float*>(base + offs[9]);
    b.residual_scale = reinterpret_cast<const float*>(base + offs[10]);
}

void apply_branch_from_v(State& st, const BranchWeights& b, float* R, const __nv_bfloat16* v_bf16,
                         int n_tokens, float sc, cudaStream_t cs) {
    if (sc == 0.0f || n_tokens <= 0 || b.val_hidden <= 0) return;
    cublasSetStream(st.cublas, cs);
    const int vh = b.val_hidden;
    const int kr = b.key_rank;
    for (int off = 0; off < n_tokens; off += kSubBatch) {
        const int nb = std::min(kSubBatch, n_tokens - off);
        float* R_cur = R + (size_t) off * kDHc;
        const __nv_bfloat16* v_cur = v_bf16 + (size_t) off * kAvDim;

        norm_v_and_ctx_kernel<<<dim3((unsigned) nb, 2u), 256, 0, cs>>>(
            v_cur, R_cur, b.norm_v, b.norm_ctx, st.s_x, st.s_hctx);

        gemm_bf16_tn(st.cublas, vh, nb, kAvDim, b.w_gate, st.s_x, st.s_g);
        gemm_bf16_tn(st.cublas, vh, nb, kAvDim, b.w_up, st.s_x, st.s_u);
        gemm_bf16_tn(st.cublas, vh, nb, kNEmbd, b.w_film, st.s_hctx, st.s_film);

        const int n_mid = nb * vh;
        swiglu_film_kernel<<<(unsigned) ((n_mid + 255) / 256), 256, 0, cs>>>(
            st.s_g, st.s_u, st.s_film, st.s_hmid, n_mid);

        gemm_bf16_tn(st.cublas, kDHc, nb, vh, b.w_down, st.s_hmid, st.s_val4);
        gemm_bf16_tn(st.cublas, kr, nb, kAvDim, b.w_key_down, st.s_x, st.s_kmid);
        gemm_bf16_tn(st.cublas, kDHc, nb, kr, b.w_key_up, st.s_kmid, st.s_k);

        gate_and_add_residual_kernel<<<dim3((unsigned) nb, (unsigned) kHc), 256, 0, cs>>>(
            R_cur, st.s_k, st.s_val4, b.norm_q, b.norm_k, b.residual_scale, sc);
    }
}

void apply_branch_from_raw(State& st, const BranchWeights& b, float* R, const uint16_t* av_raw_dev,
                           int n_tokens, float sc, cudaStream_t cs) {
    if (sc == 0.0f || n_tokens <= 0 || b.val_hidden <= 0) return;
    cublasSetStream(st.cublas, cs);
    for (int off = 0; off < n_tokens; off += kSubBatch) {
        const int nb = std::min(kSubBatch, n_tokens - off);
        const __nv_bfloat16* av_cur = reinterpret_cast<const __nv_bfloat16*>(av_raw_dev + (size_t) off * kAvDim);
        gemm_bf16_tn(st.cublas, kAvDim, nb, kAvDim, st.w_val_av, av_cur, st.s_v);
        apply_branch_from_v(st, b, R + (size_t) off * kDHc, st.s_v, nb, sc, cs);
    }
}

bool any_active(const State& st) {
    return st.ready && (st.scale_l1 != 0.0f || (st.dual_l14 && st.scale_l14 != 0.0f));
}

}  // namespace

void shutdown() {
    State& st = state();
    st.ready = false;
    st.dual_l14 = false;
    st.shards.clear();
    if (st.cublas != nullptr) { cublasDestroy(st.cublas); st.cublas = nullptr; }
    if (st.d_cublas_ws != nullptr) { cudaFree(st.d_cublas_ws); st.d_cublas_ws = nullptr; }
    if (st.d_weights_arena != nullptr) { cudaFree(st.d_weights_arena); st.d_weights_arena = nullptr; }
    if (st.d_scratch_arena != nullptr) { cudaFree(st.d_scratch_arena); st.d_scratch_arena = nullptr; }
    if (st.d_verify_av != nullptr) { cudaFree(st.d_verify_av); st.d_verify_av = nullptr; }
    if (st.d_verify_v != nullptr) { cudaFree(st.d_verify_v); st.d_verify_v = nullptr; }
    if (st.h_verify_av != nullptr) { cudaFreeHost(st.h_verify_av); st.h_verify_av = st.m_verify_av = nullptr; }
    if (st.d_prefill_stage != nullptr) { cudaFree(st.d_prefill_stage); st.d_prefill_stage = nullptr; }
    for (int b = 0; b < 2; ++b) {
        if (st.prefill_done[b] != nullptr) { cudaEventDestroy(st.prefill_done[b]); st.prefill_done[b] = nullptr; }
        if (st.h_prefill[b] != nullptr) {
            if (st.prefill_pinned[b]) cudaFreeHost(st.h_prefill[b]);
            else delete[] st.h_prefill[b];
            st.h_prefill[b] = nullptr;
        }
        st.prefill_pinned[b] = false;
        st.prefill_cap[b] = 0;
        st.prefill_ev_armed[b] = false;
    }
    if (st.d_single_av != nullptr) { cudaFree(st.d_single_av); st.d_single_av = nullptr; }
    if (st.d_single_v != nullptr) { cudaFree(st.d_single_v); st.d_single_v = nullptr; }
    if (st.h_single_av != nullptr) { cudaFreeHost(st.h_single_av); st.h_single_av = nullptr; }
}

bool init(const std::string& plugin_path, const std::string& shards_dir,
          float scale_l1_override, bool has_s1,
          float scale_l14_override, bool has_s14,
          std::string& err) {
    shutdown();
    State& st = state();

    FILE* fp = std::fopen(plugin_path.c_str(), "rb");
    if (!fp) {
        err = "cannot open AV125 plugin file: " + plugin_path;
        return false;
    }
    uint8_t hdr[512];
    if (std::fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        std::fclose(fp);
        err = "AV125 plugin header truncated: " + plugin_path;
        return false;
    }
    const bool is_v1 = (std::memcmp(hdr, "AV125P01", 8) == 0);
    const bool is_v2 = (std::memcmp(hdr, "AV125P02", 8) == 0);
    if (!is_v1 && !is_v2) {
        std::fclose(fp);
        err = "AV125 plugin magic mismatch (expected AV125P01 or AV125P02)";
        return false;
    }

    uint32_t dims[16];
    uint64_t mult[3], vocab[16], offset[16];
    float hdr_s1 = 1.0f, hdr_s14 = 0.0f;
    std::memcpy(dims, hdr + 8, sizeof(dims));
    std::memcpy(mult, hdr + 8 + 64, sizeof(mult));
    std::memcpy(vocab, hdr + 8 + 64 + 24, sizeof(vocab));
    std::memcpy(offset, hdr + 8 + 64 + 24 + 128, sizeof(offset));
    std::memcpy(&hdr_s1, hdr + 8 + 64 + 24 + 128 + 128, sizeof(float));
    if (is_v2) std::memcpy(&hdr_s14, hdr + 8 + 64 + 24 + 128 + 128 + 4, sizeof(float));

    const uint32_t av_dim = dims[0], l1_vh = dims[1], l1_kr = dims[2], hc = dims[3], n_embd = dims[4];
    const uint32_t n_heads = dims[5], head_dim = dims[6], n_shards = dims[7], shard_rows = dims[8], eos_id = dims[9];
    const uint32_t l14_vh = is_v2 ? dims[10] : 0;
    const uint32_t l14_kr = is_v2 ? dims[11] : 0;
    if (av_dim != kAvDim || hc != kHc || n_embd != kNEmbd || n_heads != kNHeads || head_dim != kHeadDim ||
        n_shards != kNShards || shard_rows == 0 || l1_vh == 0 || l1_kr == 0 || (is_v2 && (l14_vh == 0 || l14_kr == 0))) {
        std::fclose(fp);
        err = "AV125 plugin geometry mismatch";
        return false;
    }

    st.dual_l14 = is_v2;
    st.shard_rows = shard_rows;
    st.n_shards = n_shards;
    st.scale_l1 = has_s1 ? scale_l1_override : hdr_s1;
    st.scale_l14 = is_v2 ? (has_s14 ? scale_l14_override : hdr_s14) : 0.0f;
    for (int i = 0; i < 3; ++i) st.av_consts.mult[i] = mult[i];
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        st.av_consts.vocab[i] = vocab[i];
        st.av_consts.offset[i] = offset[i];
    }
    st.av_consts.eos = (int32_t) eos_id;

    // Collect payload tensor sizes
    const size_t sz_val_av = (size_t) kAvDim * kAvDim * 2;
    size_t b1_sz[11], b14_sz[11];
    branch_tensor_sizes((int) l1_vh, (int) l1_kr, b1_sz);
    if (is_v2) branch_tensor_sizes((int) l14_vh, (int) l14_kr, b14_sz);

    std::vector<size_t> all_sz;
    all_sz.push_back(sz_val_av);
    for (int i = 0; i < 11; ++i) all_sz.push_back(b1_sz[i]);
    if (is_v2) for (int i = 0; i < 11; ++i) all_sz.push_back(b14_sz[i]);

    size_t total_file_w = 0;
    for (size_t z : all_sz) total_file_w += z;
    std::vector<uint8_t> host_w(total_file_w);
    if (std::fread(host_w.data(), 1, total_file_w, fp) != total_file_w) {
        std::fclose(fp);
        err = "AV125 plugin weight payload truncated";
        return false;
    }
    std::fclose(fp);

    // Open & map all 128 shards with random-access hint (zero extra RAM, Linux & Windows!)
    const std::filesystem::path sdir = shards_dir.empty()
                                           ? std::filesystem::path(plugin_path).parent_path()
                                           : std::filesystem::path(shards_dir);
    st.shards.resize(n_shards);
    const uint64_t expected_shard_bytes = (uint64_t) shard_rows * kHeadDim * sizeof(uint16_t);
    for (uint32_t si = 0; si < n_shards; ++si) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "shard_%03u.safetensors", si);
        const std::filesystem::path sp = sdir / "ngram_embedding" / fname;
        basalt::platform::MapOptions mopt;
        mopt.random = true;
        std::string merr;
        auto mf = basalt::platform::MappedFile::open_ro(sp.string(), &merr, mopt);
        if (!mf) {
            err = "cannot map AV125 shard: " + (merr.empty() ? sp.string() : merr);
            shutdown();
            return false;
        }
        const uint64_t fsz = mf->size();
        uint64_t doff = 0;
        std::string herr;
        if (!parse_safetensors_data_offset(mf->data(), fsz, doff, herr) || doff + expected_shard_bytes > fsz) {
            err = "bad AV125 shard " + sp.string() + ": " + herr;
            shutdown();
            return false;
        }
        st.shards[si].file = std::move(*mf);
        st.shards[si].data = reinterpret_cast<const uint16_t*>(st.shards[si].file.data() + doff);
    }

    // Allocate single aligned GPU arena for all weights
    std::vector<size_t> w_offs(all_sz.size());
    size_t arena_w = 0;
    for (size_t i = 0; i < all_sz.size(); ++i) {
        w_offs[i] = arena_w;
        arena_w += align256(all_sz[i]);
    }
    if (cudaMalloc(&st.d_weights_arena, arena_w) != cudaSuccess) {
        err = "AV125 cudaMalloc weights failed";
        shutdown();
        return false;
    }
    size_t src_off = 0;
    for (size_t i = 0; i < all_sz.size(); ++i) {
        if (cudaMemcpy(static_cast<uint8_t*>(st.d_weights_arena) + w_offs[i],
                       host_w.data() + src_off, all_sz[i], cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "AV125 cudaMemcpy weights failed";
            shutdown();
            return false;
        }
        src_off += all_sz[i];
    }
    const uint8_t* wbase = static_cast<const uint8_t*>(st.d_weights_arena);
    st.w_val_av = reinterpret_cast<const __nv_bfloat16*>(wbase + w_offs[0]);
    assign_branch_ptrs(st.b_l1, (int) l1_vh, (int) l1_kr, wbase, &w_offs[1]);
    if (is_v2) assign_branch_ptrs(st.b_l14, (int) l14_vh, (int) l14_kr, wbase, &w_offs[12]);

    // Scratch arena sized to max(l1_vh, l14_vh) & max(l1_kr, l14_kr)
    const int max_vh = (int) std::max(l1_vh, l14_vh);
    const int max_kr = (int) std::max(l1_kr, l14_kr);
    const size_t s_sizes[10] = {
        (size_t) kSubBatch * kAvDim * 2,
        (size_t) kSubBatch * kAvDim * 2,
        (size_t) kSubBatch * kNEmbd * 2,
        (size_t) kSubBatch * max_vh * 2,
        (size_t) kSubBatch * max_vh * 2,
        (size_t) kSubBatch * max_vh * 2,
        (size_t) kSubBatch * max_vh * 2,
        (size_t) kSubBatch * kDHc * 2,
        (size_t) kSubBatch * max_kr * 2,
        (size_t) kSubBatch * kDHc * 2,
    };
    size_t s_offs[10];
    size_t arena_s = 0;
    for (int i = 0; i < 10; ++i) {
        s_offs[i] = arena_s;
        arena_s += align256(s_sizes[i]);
    }
    if (cudaMalloc(&st.d_scratch_arena, arena_s) != cudaSuccess) {
        err = "AV125 cudaMalloc scratch failed";
        shutdown();
        return false;
    }
    auto sptr = [&](int idx) -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(st.d_scratch_arena) + s_offs[idx]);
    };
    st.s_v    = sptr(0);
    st.s_x    = sptr(1);
    st.s_hctx = sptr(2);
    st.s_g    = sptr(3);
    st.s_u    = sptr(4);
    st.s_film = sptr(5);
    st.s_hmid = sptr(6);
    st.s_val4 = sptr(7);
    st.s_kmid = sptr(8);
    st.s_k    = sptr(9);

    if (cudaMalloc(&st.d_cublas_ws, kCublasWsBytes) != cudaSuccess ||
        cublasCreate(&st.cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(st.cublas, st.d_cublas_ws, kCublasWsBytes) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(st.cublas, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
        err = "AV125 cuBLAS init/workspace failed";
        shutdown();
        return false;
    }

    const size_t verify_bytes = (size_t) kVerifyMaxT * kAvDim * sizeof(uint16_t);
    if (cudaHostAlloc((void**) &st.h_verify_av, verify_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &st.m_verify_av, st.h_verify_av, 0) != cudaSuccess ||
        cudaMalloc((void**) &st.d_verify_av, verify_bytes) != cudaSuccess ||
        cudaMalloc((void**) &st.d_verify_v, verify_bytes) != cudaSuccess) {
        err = "AV125 verify staging alloc failed";
        shutdown();
        return false;
    }
    std::memset(st.h_verify_av, 0, verify_bytes);
    cudaMemset(st.d_verify_av, 0, verify_bytes);
    cudaMemset(st.d_verify_v, 0, verify_bytes);

    if (cudaMalloc((void**) &st.d_prefill_stage, (size_t) kSubBatch * kAvDim * sizeof(uint16_t)) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.prefill_done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.prefill_done[1], cudaEventDisableTiming) != cudaSuccess) {
        err = "AV125 prefill staging alloc failed";
        shutdown();
        return false;
    }

    if (cudaHostAlloc((void**) &st.h_single_av, (size_t) kAvDim * sizeof(uint16_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &st.d_single_av, (size_t) kAvDim * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc((void**) &st.d_single_v, (size_t) kAvDim * sizeof(uint16_t)) != cudaSuccess) {
        err = "AV125 single-token staging alloc failed";
        shutdown();
        return false;
    }

    st.ready = true;

    // Warm up ALL cuBLAS shapes for BOTH L1 and L14 BEFORE any CUDA Graph capture starts
    float* d_warm_r = nullptr;
    if (cudaMalloc((void**) &d_warm_r, (size_t) kSubBatch * kDHc * sizeof(float)) == cudaSuccess) {
        cudaMemset(d_warm_r, 0, (size_t) kSubBatch * kDHc * sizeof(float));
        const int warm_ts[] = {1, 2, 4, 8, 16, 32, 64};
        for (int wt : warm_ts) {
            cublasSetStream(st.cublas, nullptr);
            gemm_bf16_tn(st.cublas, kAvDim, wt, kAvDim, st.w_val_av,
                         reinterpret_cast<const __nv_bfloat16*>(st.d_verify_av), st.d_verify_v);
            apply_branch_from_v(st, st.b_l1, d_warm_r, st.d_verify_v, wt, 1.0f, nullptr);
            if (st.dual_l14) apply_branch_from_v(st, st.b_l14, d_warm_r, st.d_verify_v, wt, 1.0f, nullptr);
        }
        cudaDeviceSynchronize();
        cudaFree(d_warm_r);
    }

    const double vram_mib = (double) (arena_w + arena_s + kCublasWsBytes + 2 * verify_bytes +
                                      (size_t) kSubBatch * kAvDim * 2 + (size_t) kAvDim * 4) / 1048576.0;
    if (is_v2) {
        basalt::log::info("basalt av125", "loaded v2-dual %s (128 shards, L1=%u s1=%.3f, L14=%u s14=%.3f, vram=%.1f MiB)",
                          plugin_path.c_str(), l1_vh, st.scale_l1, l14_vh, st.scale_l14, vram_mib);
    } else {
        basalt::log::info("basalt av125", "loaded v1 %s (128 shards from %s, scale=%.3f, vram=%.1f MiB)",
                          plugin_path.c_str(), sdir.c_str(), st.scale_l1, vram_mib);
    }
    return true;
}

bool init_from_env(std::string& err) {
    const char* p = std::getenv("BASALT_AV125_PLUGIN");
    if (p == nullptr || p[0] == '\0') return true;
    const char* s = std::getenv("BASALT_AV125_SHARDS");
    const char* sc = std::getenv("BASALT_AV125_SCALE");
    const char* sc1 = std::getenv("BASALT_AV125_SCALE_L1");
    const char* sc14 = std::getenv("BASALT_AV125_SCALE_L14");

    auto parse_f = [&](const char* str, const char* name, float& out, bool& has) -> bool {
        if (str == nullptr || str[0] == '\0') return true;
        char* endp = nullptr;
        out = std::strtof(str, &endp);
        if (endp == str) {
            err = std::string("invalid ") + name + ": " + str;
            return false;
        }
        has = true;
        return true;
    };

    bool has_s1 = false, has_s14 = false;
    float v1 = 1.0f, v14 = 1.0f;
    if (!parse_f(sc, "BASALT_AV125_SCALE", v1, has_s1)) return false;
    if (!parse_f(sc1, "BASALT_AV125_SCALE_L1", v1, has_s1)) return false;
    if (!parse_f(sc14, "BASALT_AV125_SCALE_L14", v14, has_s14)) return false;

    return init(std::string(p), s != nullptr ? std::string(s) : std::string(), v1, has_s1, v14, has_s14, err);
}

bool enabled() { return state().ready; }
bool has_l14() { const State& st = state(); return st.ready && st.dual_l14 && st.scale_l14 != 0.0f; }
float scale() { return state().scale_l1; }
float scale_l1() { return state().scale_l1; }
float scale_l14() { return state().scale_l14; }

void hash_token(int32_t tok, const int32_t prev[2], uint32_t out16[kNHeads]) {
    const State& st = state();
    if (!st.ready) return;
    ngram_rows(&tok, prev, 1, st.av_consts, out16);
}

void prefetch_rows(const uint32_t* rows16, size_t n_tokens) {
    const State& st = state();
    if (!st.ready || rows16 == nullptr || n_tokens == 0) return;
    const size_t total = n_tokens * (size_t) kNHeads;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    constexpr uint64_t kRowBytes = (uint64_t) kHeadDim * sizeof(uint16_t);
    size_t m = 0;
    for (size_t i = 0; i < total; ++i) {
        const uint32_t r = rows16[i];
        const uint32_t si = r / st.shard_rows;
        const uint32_t lr = r % st.shard_rows;
        if (si >= st.n_shards) continue;
        addrs[m] = st.shards[si].data + (size_t) lr * kHeadDim;
        sizes[m] = kRowBytes;
        if (++m == kBatch) {
            basalt::platform::advise_willneed(addrs, sizes, m);
            m = 0;
        }
    }
    if (m > 0) basalt::platform::advise_willneed(addrs, sizes, m);
}

void gather_rows_u16(const uint32_t* rows16, size_t n_tokens, uint16_t* out_u16) {
    const State& st = state();
    if (!st.ready || rows16 == nullptr || out_u16 == nullptr || n_tokens == 0) return;
    prefetch_rows(rows16, n_tokens);
    const size_t total = n_tokens * (size_t) kNHeads;
    constexpr size_t kRowBytes = (size_t) kHeadDim * sizeof(uint16_t);
    for (size_t i = 0; i < total; ++i) {
        const uint32_t r = rows16[i];
        const uint32_t si = r / st.shard_rows;
        const uint32_t lr = r % st.shard_rows;
        uint16_t* dst = out_u16 + i * kHeadDim;
        if (si < st.n_shards) {
            std::memcpy(dst, st.shards[si].data + (size_t) lr * kHeadDim, kRowBytes);
        } else {
            std::memset(dst, 0, kRowBytes);
        }
    }
}

void gather_verify(const uint32_t* rows16, int n_tokens) {
    State& st = state();
    if (!any_active(st) || n_tokens <= 0) return;
    const int clamped = std::min(n_tokens, kVerifyMaxT);
    gather_rows_u16(rows16, (size_t) clamped, st.h_verify_av);
}

void copy_verify_and_apply(float* R, int n_tokens, void* stream) {
    State& st = state();
    if (!any_active(st) || n_tokens <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t n_vec4 = ((size_t) n_tokens * kAvDim * sizeof(uint16_t)) / 16u;
    const unsigned blocks = (unsigned) ((n_vec4 + 255u) / 256u);
    copy_u16_from_mapped_kernel<<<blocks, 256, 0, cs>>>(st.d_verify_av, st.m_verify_av, n_vec4);

    // Compute shared v = d_verify_av @ w_val_av^T ONCE for all n_tokens (reused at Layer 14!)
    cublasSetStream(st.cublas, cs);
    gemm_bf16_tn(st.cublas, kAvDim, n_tokens, kAvDim, st.w_val_av,
                 reinterpret_cast<const __nv_bfloat16*>(st.d_verify_av), st.d_verify_v);

    if (st.scale_l1 != 0.0f) {
        apply_branch_from_v(st, st.b_l1, R, st.d_verify_v, n_tokens, st.scale_l1, cs);
    }
}

void apply_l14_verify(float* R, int n_tokens, void* stream) {
    State& st = state();
    if (!st.ready || !st.dual_l14 || st.scale_l14 == 0.0f || n_tokens <= 0) return;
    apply_branch_from_v(st, st.b_l14, R, st.d_verify_v, n_tokens, st.scale_l14, static_cast<cudaStream_t>(stream));
}

bool prefill_prepare(int buf, int64_t n_tokens, std::string& err) {
    State& st = state();
    if (!any_active(st) || n_tokens <= 0) return true;
    buf &= 1;
    if (st.prefill_ev_armed[buf]) {
        if (cudaEventSynchronize(st.prefill_done[buf]) != cudaSuccess) {
            err = "AV125 prefill event sync failed";
            return false;
        }
        st.prefill_ev_armed[buf] = false;
    }
    if (n_tokens > st.prefill_cap[buf]) {
        if (st.h_prefill[buf] != nullptr) {
            if (st.prefill_pinned[buf]) cudaFreeHost(st.h_prefill[buf]);
            else delete[] st.h_prefill[buf];
            st.h_prefill[buf] = nullptr;
        }
        const int64_t cap = std::max<int64_t>(n_tokens, 2048);
        const size_t bytes = (size_t) cap * kAvDim * sizeof(uint16_t);
        if (cudaHostAlloc((void**) &st.h_prefill[buf], bytes, cudaHostAllocDefault) == cudaSuccess) {
            st.prefill_pinned[buf] = true;
        } else {
            cudaGetLastError();
            st.h_prefill[buf] = new uint16_t[(size_t) cap * kAvDim];
            st.prefill_pinned[buf] = false;
        }
        st.prefill_cap[buf] = cap;
    }
    return true;
}

void prefill_gather_slice(int buf, const int64_t* tokens, const int32_t prev0[2], int64_t c0, int64_t a, int64_t b) {
    State& st = state();
    if (!any_active(st) || a >= b) return;
    buf &= 1;
    auto at = [&](int64_t i) -> int32_t { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };
    int32_t pv[2] = {at(c0 + a), at(c0 + a + 1)};
    constexpr int64_t kChunk = 64;
    uint32_t rows[kChunk * kNHeads];
    uint16_t* dst_base = st.h_prefill[buf];
    for (int64_t t0 = a; t0 < b; t0 += kChunk) {
        const int64_t cnt = std::min(kChunk, b - t0);
        for (int64_t j = 0; j < cnt; ++j) {
            const int32_t tok = (int32_t) tokens[c0 + t0 + j];
            ngram_rows(&tok, pv, 1, st.av_consts, rows + j * kNHeads);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        gather_rows_u16(rows, (size_t) cnt, dst_base + (size_t) t0 * kAvDim);
    }
}

void prefill_set_active_buf(int buf) {
    State& st = state();
    if (!st.ready) return;
    st.prefill_active_buf = buf & 1;
}

void apply_l1_residual_prefill(float* R_sub, int64_t s0, int nb, void* stream) {
    State& st = state();
    if (!st.ready || st.scale_l1 == 0.0f || nb <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint16_t* hsrc = st.h_prefill[st.prefill_active_buf] + (size_t) s0 * kAvDim;
    for (int off = 0; off < nb; off += kSubBatch) {
        const int cur = std::min(kSubBatch, nb - off);
        cudaMemcpyAsync(st.d_prefill_stage, hsrc + (size_t) off * kAvDim,
                        (size_t) cur * kAvDim * sizeof(uint16_t), cudaMemcpyHostToDevice, cs);
        apply_branch_from_raw(st, st.b_l1, R_sub + (size_t) off * kDHc, st.d_prefill_stage, cur, st.scale_l1, cs);
    }
}

void apply_l14_residual_prefill(float* R_sub, int64_t s0, int nb, void* stream) {
    State& st = state();
    if (!st.ready || !st.dual_l14 || st.scale_l14 == 0.0f || nb <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint16_t* hsrc = st.h_prefill[st.prefill_active_buf] + (size_t) s0 * kAvDim;
    for (int off = 0; off < nb; off += kSubBatch) {
        const int cur = std::min(kSubBatch, nb - off);
        cudaMemcpyAsync(st.d_prefill_stage, hsrc + (size_t) off * kAvDim,
                        (size_t) cur * kAvDim * sizeof(uint16_t), cudaMemcpyHostToDevice, cs);
        apply_branch_from_raw(st, st.b_l14, R_sub + (size_t) off * kDHc, st.d_prefill_stage, cur, st.scale_l14, cs);
    }
}

void prefill_mark_done(void* stream) {
    State& st = state();
    if (!any_active(st)) return;
    const int b = st.prefill_active_buf & 1;
    if (cudaEventRecord(st.prefill_done[b], static_cast<cudaStream_t>(stream)) == cudaSuccess) {
        st.prefill_ev_armed[b] = true;
    }
}

void issue_single_token(int32_t tok, const int32_t prev[2]) {
    State& st = state();
    if (!any_active(st)) return;
    ngram_rows(&tok, prev, 1, st.av_consts, st.single_rows);
    prefetch_rows(st.single_rows, 1);
}

bool finish_single_token(void* stream, std::string& err) {
    State& st = state();
    if (!any_active(st)) return true;
    gather_rows_u16(st.single_rows, 1, st.h_single_av);
    if (cudaMemcpyAsync(st.d_single_av, st.h_single_av, (size_t) kAvDim * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)) != cudaSuccess) {
        err = "AV125 single-token upload failed";
        return false;
    }
    return true;
}

void apply_l1_residual_single(float* R, void* stream) {
    State& st = state();
    if (!any_active(st)) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cublasSetStream(st.cublas, cs);
    gemm_bf16_tn(st.cublas, kAvDim, 1, kAvDim, st.w_val_av,
                 reinterpret_cast<const __nv_bfloat16*>(st.d_single_av), st.d_single_v);
    if (st.scale_l1 != 0.0f) {
        apply_branch_from_v(st, st.b_l1, R, st.d_single_v, 1, st.scale_l1, cs);
    }
}

void apply_l14_residual_single(float* R, void* stream) {
    State& st = state();
    if (!st.ready || !st.dual_l14 || st.scale_l14 == 0.0f) return;
    apply_branch_from_v(st, st.b_l14, R, st.d_single_v, 1, st.scale_l14, static_cast<cudaStream_t>(stream));
}

void apply_l1_residual_dev(float* R, const uint16_t* av_raw_dev, int n_tokens, void* stream) {
    State& st = state();
    if (!st.ready || st.scale_l1 == 0.0f || n_tokens <= 0) return;
    apply_branch_from_raw(st, st.b_l1, R, av_raw_dev, n_tokens, st.scale_l1, static_cast<cudaStream_t>(stream));
}

}  // namespace basalt::kernels::av125
