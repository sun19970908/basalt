// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp).
//
// Two-stage exact bit-planed head (w8a8_vhead): each 2048-wide int8 weight row is packed in-place into three planes
//   [hi4 (1024B) | mid2 (512B) | lo2 (512B)]
// where u = q + 128 = 4*hi6 + lo2 and hi6 = (hi4 << 2) | mid2 in [0..63], plus exact r_norm = ||lo2 - 1.5||_2 * |s_r|.
// - head_topk (dflash2) reads ONLY hi4 (1024B/row, half DRAM traffic).
// - Stage 1 (screen) reads hi4 + mid2 (1536B/row, 75% DRAM traffic), writes exact upper bounds (center + hw) into y,
//   histograms per-warp exact lower bounds (center - hw), and computes exact conservative top-keep thresholds thr[c].
// - Stage 2 (refine) scans y >= thr and computes the exact int32 dot (4*hi6 + lo2 - 128*x_sum) * s_row * x_s ONLY for
//   surviving rows (< 1-3% of vocab).
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 1024;
constexpr int kMaxIn = 8192;
constexpr int kVheadIn = 2048;
// A 32-row view follows the ordinary activation codes and their scales in the existing scratch.
constexpr int kMmaViewOffset = 64 * kVheadIn + 256;
static_assert(kMmaViewOffset + 64 * kVheadIn <= kMaxTok * kMaxIn);
constexpr int kVHist = 1024;
constexpr float kVBin = 4.0f;
constexpr int kVKeepMax = 64;
constexpr int kVMaxCols = 16;
constexpr int kVRefPerBlock = 1024;

struct W8VScratch {
    unsigned hist[kVMaxCols][kVHist];
    float thr[kVMaxCols];
    unsigned done;
    unsigned surv;
};

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Unpack 4 x 2-bit unsigned values packed in bits [0..7] of b into 4 bytes (0..3 each) in 3 integer ops.
__device__ __forceinline__ uint32_t unpack2x4(uint32_t b) {
    const uint32_t t = b | (b << 12);
    return (t | (t << 6)) & 0x03030303u;
}

__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs,
                                                            int32_t* x_sum, float* x_l2, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    __shared__ int32_t red_s[8];
    __shared__ float red_q[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (threadIdx.x == 0) xs[tok] = s;
    int32_t lsum = 0;
    float lsq = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv))),
                  q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        const uint32_t packed = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = packed;
        if ((ncols == 32 || ncols == 64) && n_in == kVheadIn) {
            const int tile = i / 128, j = (i / 8) % 4, sub = (i / 32) % 4;
            const int off = ((tile * 4 + j) * ncols + tok) * 4 + sub;
            reinterpret_cast<uint32_t*>(xo + kMmaViewOffset)[2 * off + (i / 4) % 2] = packed;
        }
        lsum += q0 + q1 + q2 + q3;
        lsq += (float) (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
    }
    lsum = warp_sum_i32(lsum);
    lsq = warp_sum_f32(lsq);
    if ((threadIdx.x & 31) == 0) {
        red_s[threadIdx.x >> 5] = lsum;
        red_q[threadIdx.x >> 5] = lsq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t ts = 0;
        float tq = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { ts += red_s[i]; tq += red_q[i]; }
        x_sum[tok] = ts;
        x_l2[tok] = sqrtf(tq);
    }
    pdl_launch_dependents();
}

// In-place pack of one 2048-wide int8 row into [hi4 (1024B) | mid2 (512B) | lo2 (512B)] + exact r_norm[row].
__global__ void __launch_bounds__(256) w8a8_vhead_pack_kernel(uint8_t* __restrict__ codes,
                                                              const float* __restrict__ scales,
                                                              float* __restrict__ r_norm, int n_out) {
    const int row = (int) blockIdx.x;
    if (row >= n_out) return;
    const int tid = (int) threadIdx.x;
    uint8_t* rp = codes + (size_t) row * kVheadIn;
    const uint2 raw = reinterpret_cast<const uint2*>(rp)[tid];
    uint32_t hi_w = 0u;
    uint32_t mid_b0 = 0u, mid_b1 = 0u, lo_b0 = 0u, lo_b1 = 0u;
    float sq = 0.0f, sq4 = 0.0f;
    const uint32_t ws[2] = {raw.x, raw.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u0 = ((ws[0] >> (8 * j)) & 0xffu) ^ 0x80u;
        const uint32_t u1 = ((ws[1] >> (8 * j)) & 0xffu) ^ 0x80u;
        const uint32_t h0 = u0 >> 4, m0 = (u0 >> 2) & 3u, l0 = u0 & 3u;
        const uint32_t h1 = u1 >> 4, m1 = (u1 >> 2) & 3u, l1 = u1 & 3u;
        hi_w |= (h0 | (h1 << 4)) << (8 * j);
        mid_b0 |= m0 << (2 * j);
        mid_b1 |= m1 << (2 * j);
        lo_b0 |= l0 << (2 * j);
        lo_b1 |= l1 << (2 * j);
        const float d0 = (float) l0 - 1.5f, d1 = (float) l1 - 1.5f;
        sq += d0 * d0 + d1 * d1;
        const float q0 = (float) ((m0 << 2) | l0) - 7.5f, q1 = (float) ((m1 << 2) | l1) - 7.5f;
        sq4 += q0 * q0 + q1 * q1;
    }
    __syncthreads();
    reinterpret_cast<uint32_t*>(rp)[tid] = hi_w;
    reinterpret_cast<uint16_t*>(rp + 1024)[tid] = (uint16_t) (mid_b0 | (mid_b1 << 8));
    reinterpret_cast<uint16_t*>(rp + 1536)[tid] = (uint16_t) (lo_b0 | (lo_b1 << 8));
    sq = warp_sum_f32(sq);
    sq4 = warp_sum_f32(sq4);
    __shared__ float s_sq[8], s_sq4[8];
    if ((tid & 31) == 0) { s_sq[tid >> 5] = sq; s_sq4[tid >> 5] = sq4; }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f, tot4 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { tot += s_sq[i]; tot4 += s_sq4[i]; }
        const float as = fabsf(scales[row]);
        r_norm[row] = sqrtf(tot) * as;
        r_norm[n_out + row] = sqrtf(tot4) * as;
    }
}

// One warp computes dot(hi6, x_smem[0..NC-1]) for one row (1024B hi4 + 512B mid2).
template <int NC>
__device__ __forceinline__ void hi6_row_dot(uint4 h0, uint4 h1, uint2 m0, uint2 m1,
                                            const int* __restrict__ x_smem, int lane, int (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0;
    const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const uint32_t mw[4] = {m0.x, m0.y, m1.x, m1.y};
    const int base0 = lane * 8;
    const int base1 = 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t mb0 = (mw[i >> 1] >> (16 * (i & 1))) & 0xffffu;
        const uint32_t mb1 = (mw[2 + (i >> 1)] >> (16 * (i & 1))) & 0xffffu;
        const int wl0 = (int) (((hw[i] & 0x0F0F0F0Fu) << 2) | unpack2x4(mb0 & 0xffu));
        const int wh0 = (int) ((((hw[i] >> 4) & 0x0F0F0F0Fu) << 2) | unpack2x4(mb0 >> 8));
        const int wl1 = (int) (((hw[4 + i] & 0x0F0F0F0Fu) << 2) | unpack2x4(mb1 & 0xffu));
        const int wh1 = (int) ((((hw[4 + i] >> 4) & 0x0F0F0F0Fu) << 2) | unpack2x4(mb1 >> 8));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int* xc = x_smem + c * (kVheadIn / 4);
            acc[c] = DP4A(wl0, xc[base0 + 2 * i], acc[c]);
            acc[c] = DP4A(wh0, xc[base0 + 2 * i + 1], acc[c]);
            acc[c] = DP4A(wl1, xc[base1 + 2 * i], acc[c]);
            acc[c] = DP4A(wh1, xc[base1 + 2 * i + 1], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = warp_sum_i32(acc[c]);
}

// One warp computes dot(lo2, x_smem[0..NC-1]) for one row (512B lo2).
template <int NC>
__device__ __forceinline__ void lo2_row_dot(uint2 l0, uint2 l1, const int* __restrict__ x_smem, int lane, int (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0;
    const uint32_t lw[4] = {l0.x, l0.y, l1.x, l1.y};
    const int base0 = lane * 8;
    const int base1 = 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t lb0 = (lw[i >> 1] >> (16 * (i & 1))) & 0xffffu;
        const uint32_t lb1 = (lw[2 + (i >> 1)] >> (16 * (i & 1))) & 0xffffu;
        const int wl0 = (int) unpack2x4(lb0 & 0xffu);
        const int wh0 = (int) unpack2x4(lb0 >> 8);
        const int wl1 = (int) unpack2x4(lb1 & 0xffu);
        const int wh1 = (int) unpack2x4(lb1 >> 8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int* xc = x_smem + c * (kVheadIn / 4);
            acc[c] = DP4A(wl0, xc[base0 + 2 * i], acc[c]);
            acc[c] = DP4A(wh0, xc[base0 + 2 * i + 1], acc[c]);
            acc[c] = DP4A(wl1, xc[base1 + 2 * i], acc[c]);
            acc[c] = DP4A(wh1, xc[base1 + 2 * i + 1], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = warp_sum_i32(acc[c]);
}

// One warp computes dot(hi4, x_smem[0..NC-1]) for one row (1024B hi4 only, zero unpack2x4).
template <int NC>
__device__ __forceinline__ void hi4_row_dot(uint4 h0, uint4 h1, const int* __restrict__ x_smem, int lane, int (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0;
    const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const int base0 = lane * 8;
    const int base1 = 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int wl0 = (int) (hw[i] & 0x0F0F0F0Fu);
        const int wh0 = (int) ((hw[i] >> 4) & 0x0F0F0F0Fu);
        const int wl1 = (int) (hw[4 + i] & 0x0F0F0F0Fu);
        const int wh1 = (int) ((hw[4 + i] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int* xc = x_smem + c * (kVheadIn / 4);
            acc[c] = DP4A(wl0, xc[base0 + 2 * i], acc[c]);
            acc[c] = DP4A(wh0, xc[base0 + 2 * i + 1], acc[c]);
            acc[c] = DP4A(wl1, xc[base1 + 2 * i], acc[c]);
            acc[c] = DP4A(wh1, xc[base1 + 2 * i + 1], acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = warp_sum_i32(acc[c]);
}

// Stage 1 (hi4): read ONLY hi4 (1024B/row = 254.3 MB, half of int8), exact Cauchy-Schwarz bounds for lo4 in [0..15].
template <int NC>
__global__ void __launch_bounds__(256) w8a8_vhead_screen4_kernel(const uint8_t* __restrict__ codes,
                                                                 const float* __restrict__ scales,
                                                                 const float* __restrict__ r_norm4,
                                                                 const int8_t* __restrict__ xo,
                                                                 const float* __restrict__ xs,
                                                                 const int32_t* __restrict__ x_sum,
                                                                 const float* __restrict__ x_l2,
                                                                 int n_out, int ncols,
                                                                 const int* __restrict__ keep_d,
                                                                 W8VScratch* __restrict__ vs,
                                                                 float* __restrict__ y) {
    constexpr int WPB = 8;
    __shared__ __align__(16) int x_smem[NC * (kVheadIn / 4)];
    __shared__ float s_xs[NC], s_xl2[NC];
    __shared__ int32_t s_xsum[NC];
    __shared__ bool s_last;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = keep_d != nullptr ? __ldg(keep_d) : 0;
    const int row0 = (int) blockIdx.x * WPB + warp;
    const int stride = (int) gridDim.x * WPB;

    uint4 cur_h0{}, cur_h1{};
    float cur_sc = 0.0f, cur_rn = 0.0f;
    if (keep > 0 && row0 < n_out) {
        const uint4* hp = reinterpret_cast<const uint4*>(codes + (size_t) row0 * kVheadIn);
        cur_h0 = __ldcs(hp + lane);
        cur_h1 = __ldcs(hp + 32 + lane);
        if (lane == 0) {
            cur_sc = __ldg(scales + row0);
            cur_rn = __ldg(r_norm4 + row0);
        }
    }

    pdl_wait();
    if (keep <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int4* xo4 = reinterpret_cast<const int4*>(xo);
    int4* xs4 = reinterpret_cast<int4*>(x_smem);
    const int total_i4 = ncols * (kVheadIn / 16);
    for (int i = tid; i < total_i4; i += 256) xs4[i] = __ldg(xo4 + i);
    for (int i = total_i4 + tid; i < NC * (kVheadIn / 16); i += 256) xs4[i] = make_int4(0, 0, 0, 0);
    if (tid < NC) {
        const bool ok = tid < ncols;
        s_xs[tid] = ok ? __ldg(xs + tid) : 0.0f;
        s_xsum[tid] = ok ? __ldg(x_sum + tid) : 0;
        s_xl2[tid] = ok ? __ldg(x_l2 + tid) : 0.0f;
    }
    __syncthreads();

    float r_xs[NC], r_hwmul[NC], r_xsum[NC], lmax[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        r_xs[c] = s_xs[c];
        r_hwmul[c] = s_xl2[c] * r_xs[c] * 1.0005f;
        r_xsum[c] = (float) s_xsum[c];
        lmax[c] = __int_as_float(0xff800000);
    }

    for (int row = row0; row < n_out; row += stride) {
        uint4 nxt_h0{}, nxt_h1{};
        float nxt_sc = 0.0f, nxt_rn = 0.0f;
        const int next_row = row + stride;
        if (next_row < n_out) {
            const uint4* hp = reinterpret_cast<const uint4*>(codes + (size_t) next_row * kVheadIn);
            nxt_h0 = __ldcs(hp + lane);
            nxt_h1 = __ldcs(hp + 32 + lane);
            if (lane == 0) {
                nxt_sc = __ldg(scales + next_row);
                nxt_rn = __ldg(r_norm4 + next_row);
            }
        }
        int acc[NC];
        hi4_row_dot<NC>(cur_h0, cur_h1, x_smem, lane, acc);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < ncols) {
                    const float sc = cur_sc * r_xs[c];
                    const float center = (16.0f * (float) acc[c] - 120.5f * r_xsum[c]) * sc;
                    const float hw = cur_rn * r_hwmul[c] + 1e-3f;
                    y[(size_t) c * n_out + row] = center + hw;
                    lmax[c] = fmaxf(lmax[c], center - hw);
                }
            }
        }
        cur_h0 = nxt_h0; cur_h1 = nxt_h1; cur_sc = nxt_sc; cur_rn = nxt_rn;
    }

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < ncols && isfinite(lmax[c])) {
                int bin = 0;
                if (lmax[c] >= -127.75f) {
                    const float m = fminf(lmax[c], 127.75f);
                    bin = min(kVHist - 1, max(1, (int) floorf(m * kVBin) + kVHist / 2));
                }
                atomicAdd(&vs->hist[c][bin], 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const unsigned want = (unsigned) min(max(keep, 1), kVKeepMax);
    for (int c = warp; c < ncols; c += WPB) {
        const bool bad = !isfinite(s_xs[c]) || !isfinite(s_xl2[c]);
        unsigned v[kVHist / 32], tot[kVHist / 32];
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = kVHist / 32 - 1; i >= 0; --i) {
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = (bin > 0 && !bad) ? (float) (bin - kVHist / 2) / kVBin : __int_as_float(0xff800000);
        for (int i = lane; i < kVHist; i += 32) vs->hist[c][i] = 0u;
    }
    __syncthreads();
    if (tid == 0) {
        vs->done = 0u;
        vs->surv = 0u;
    }
    __threadfence();
    pdl_launch_dependents();
}

// Stage 1: read hi4 + mid2 (1536B/row = 381.4 MB), write exact upper bounds (center + hw) into y,
// histogram per-warp exact lower bounds (center - hw), and derive conservative top-keep thresholds.
template <int NC>
__global__ void __launch_bounds__(256) w8a8_vhead_screen_kernel(const uint8_t* __restrict__ codes,
                                                                const float* __restrict__ scales,
                                                                const float* __restrict__ r_norm,
                                                                const int8_t* __restrict__ xo,
                                                                const float* __restrict__ xs,
                                                                const int32_t* __restrict__ x_sum,
                                                                const float* __restrict__ x_l2,
                                                                int n_out, int ncols,
                                                                const int* __restrict__ keep_d,
                                                                W8VScratch* __restrict__ vs,
                                                                float* __restrict__ y) {
    constexpr int WPB = 8;
    __shared__ __align__(16) int x_smem[NC * (kVheadIn / 4)];
    __shared__ float s_xs[NC], s_hwmul[NC], s_xsum_f[NC];
    __shared__ bool s_last;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = keep_d != nullptr ? __ldg(keep_d) : 0;
    const int row0 = (int) blockIdx.x * WPB + warp;
    const int stride = (int) gridDim.x * WPB;

    uint4 cur_h0{}, cur_h1{};
    uint2 cur_m0{}, cur_m1{};
    float cur_sc = 0.0f, cur_rn = 0.0f;
    if (keep > 0 && row0 < n_out) {
        const uint8_t* rp = codes + (size_t) row0 * kVheadIn;
        const uint4* hp = reinterpret_cast<const uint4*>(rp);
        const uint2* mp = reinterpret_cast<const uint2*>(rp + 1024);
        cur_h0 = __ldcs(hp + lane);
        cur_h1 = __ldcs(hp + 32 + lane);
        cur_m0 = __ldcs(mp + lane);
        cur_m1 = __ldcs(mp + 32 + lane);
        if (lane == 0) {
            cur_sc = __ldg(scales + row0);
            cur_rn = __ldg(r_norm + row0);
        }
    }

    pdl_wait();
    if (keep <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int4* xo4 = reinterpret_cast<const int4*>(xo);
    int4* xs4 = reinterpret_cast<int4*>(x_smem);
    const int total_i4 = ncols * (kVheadIn / 16);
    for (int i = tid; i < total_i4; i += 256) xs4[i] = __ldg(xo4 + i);
    for (int i = total_i4 + tid; i < NC * (kVheadIn / 16); i += 256) xs4[i] = make_int4(0, 0, 0, 0);
    if (tid < NC) {
        const bool ok = tid < ncols;
        const float xsv = ok ? __ldg(xs + tid) : 0.0f;
        const float xl2v = ok ? __ldg(x_l2 + tid) : 0.0f;
        s_xs[tid] = xsv;
        s_hwmul[tid] = xl2v * xsv * 1.0005f;
        s_xsum_f[tid] = ok ? (float) __ldg(x_sum + tid) : 0.0f;
    }
    __syncthreads();

    float lmax[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) lmax[c] = __int_as_float(0xff800000);

    for (int row = row0; row < n_out; row += stride) {
        uint4 nxt_h0{}, nxt_h1{};
        uint2 nxt_m0{}, nxt_m1{};
        float nxt_sc = 0.0f, nxt_rn = 0.0f;
        const int next_row = row + stride;
        if (next_row < n_out) {
            const uint8_t* rp = codes + (size_t) next_row * kVheadIn;
            const uint4* hp = reinterpret_cast<const uint4*>(rp);
            const uint2* mp = reinterpret_cast<const uint2*>(rp + 1024);
            nxt_h0 = __ldcs(hp + lane);
            nxt_h1 = __ldcs(hp + 32 + lane);
            nxt_m0 = __ldcs(mp + lane);
            nxt_m1 = __ldcs(mp + 32 + lane);
            if (lane == 0) {
                nxt_sc = __ldg(scales + next_row);
                nxt_rn = __ldg(r_norm + next_row);
            }
        }
        int acc[NC];
        hi6_row_dot<NC>(cur_h0, cur_h1, cur_m0, cur_m1, x_smem, lane, acc);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < ncols) {
                    const float sc = cur_sc * s_xs[c];
                    const float center = (4.0f * (float) acc[c] - 126.5f * s_xsum_f[c]) * sc;
                    const float hw = cur_rn * s_hwmul[c] + 1e-4f;
                    y[(size_t) c * n_out + row] = center + hw;
                    lmax[c] = fmaxf(lmax[c], center - hw);
                }
            }
        }
        cur_h0 = nxt_h0; cur_h1 = nxt_h1; cur_m0 = nxt_m0; cur_m1 = nxt_m1; cur_sc = nxt_sc; cur_rn = nxt_rn;
    }

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < ncols && isfinite(lmax[c])) {
                int bin = 0;
                if (lmax[c] >= -127.75f) {
                    const float m = fminf(lmax[c], 127.75f);
                    bin = min(kVHist - 1, max(1, (int) floorf(m * kVBin) + kVHist / 2));
                }
                atomicAdd(&vs->hist[c][bin], 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const unsigned want = (unsigned) min(max(keep, 1), kVKeepMax);
    for (int c = warp; c < ncols; c += WPB) {
        const bool bad = !isfinite(s_xs[c]) || !isfinite(s_hwmul[c]);
        unsigned v[kVHist / 32], tot[kVHist / 32];
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < kVHist / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = kVHist / 32 - 1; i >= 0; --i) {
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)
            vs->thr[c] = (bin > 0 && !bad) ? (float) (bin - kVHist / 2) / kVBin : __int_as_float(0xff800000);
        for (int i = lane; i < kVHist; i += 32) vs->hist[c][i] = 0u;
    }
    __syncthreads();
    if (tid == 0) {
        vs->done = 0u;
        vs->surv = 0u;
    }
    __threadfence();
    pdl_launch_dependents();
}

// Stage 2: scan y >= thr; compute exact int32 dot (4*hi6 + lo2 - 128*x_sum) * s_row * x_s ONLY for survivors.
template <int NC>
__global__ void __launch_bounds__(256) w8a8_vhead_refine_kernel(const uint8_t* __restrict__ codes,
                                                                const float* __restrict__ scales,
                                                                const int8_t* __restrict__ xo,
                                                                const float* __restrict__ xs,
                                                                const int32_t* __restrict__ x_sum,
                                                                int n_out, int ncols,
                                                                const int* __restrict__ keep_d,
                                                                W8VScratch* __restrict__ vs,
                                                                float* __restrict__ y) {
    constexpr int WPB = 8;
    __shared__ __align__(16) int x_smem[NC * (kVheadIn / 4)];
    __shared__ float s_xs[NC], s_thr[NC];
    __shared__ int32_t s_xsum[NC];
    __shared__ uint32_t s_list[kVRefPerBlock];
    __shared__ int s_cnt;

    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int) blockIdx.x * kVRefPerBlock;
    const int r1 = min(n_out, r0 + kVRefPerBlock);
    if (r0 >= r1) return;

    pdl_wait();
    const int keep = keep_d != nullptr ? __ldg(keep_d) : 0;
    if (tid == 0) s_cnt = 0;
    if (tid < NC) {
        const bool ok = tid < ncols;
        s_xs[tid] = ok ? __ldg(xs + tid) : 0.0f;
        s_xsum[tid] = ok ? __ldg(x_sum + tid) : 0;
        s_thr[tid] = (ok && keep > 0) ? __ldcg(&vs->thr[tid]) : __int_as_float(0xff800000);
    }
    __syncthreads();

    if (keep <= 0) {
        const int4* xo4 = reinterpret_cast<const int4*>(xo);
        int4* xs4 = reinterpret_cast<int4*>(x_smem);
        const int total_i4 = ncols * (kVheadIn / 16);
        for (int i = tid; i < total_i4; i += 256) xs4[i] = __ldg(xo4 + i);
        for (int i = total_i4 + tid; i < NC * (kVheadIn / 16); i += 256) xs4[i] = make_int4(0, 0, 0, 0);
        __syncthreads();
        for (int row = r0 + warp; row < r1; row += WPB) {
            const uint8_t* rp = codes + (size_t) row * kVheadIn;
            const uint4* hp = reinterpret_cast<const uint4*>(rp);
            const uint2* mp = reinterpret_cast<const uint2*>(rp + 1024);
            const uint2* lp = reinterpret_cast<const uint2*>(rp + 1536);
            int hi[NC], lo[NC];
            hi6_row_dot<NC>(__ldcs(hp + lane), __ldcs(hp + 32 + lane), __ldcs(mp + lane), __ldcs(mp + 32 + lane), x_smem, lane, hi);
            lo2_row_dot<NC>(__ldcs(lp + lane), __ldcs(lp + 32 + lane), x_smem, lane, lo);
            if (lane == 0) {
                const float rsc = __ldg(scales + row);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < ncols)
                        y[(size_t) c * n_out + row] = (float) (4 * hi[c] + lo[c] - 128 * s_xsum[c]) * (rsc * s_xs[c]);
            }
        }
        return;
    }

    float r_thr[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) r_thr[c] = s_thr[c];

    for (int row = r0 + tid; row < r1; row += 256) {
        unsigned mask = 0u;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < ncols && !(__ldcg(y + (size_t) c * n_out + row) < r_thr[c])) mask |= 1u << c;
        if (mask != 0u) {
            const int idx = atomicAdd(&s_cnt, 1);
            s_list[idx] = (uint32_t) (row - r0) | (mask << 16);
        }
    }
    __syncthreads();
    const int cnt = s_cnt;
    if (cnt == 0) return;

    const int4* xo4 = reinterpret_cast<const int4*>(xo);
    int4* xs4 = reinterpret_cast<int4*>(x_smem);
    const int total_i4 = ncols * (kVheadIn / 16);
    for (int i = tid; i < total_i4; i += 256) xs4[i] = __ldg(xo4 + i);
    for (int i = total_i4 + tid; i < NC * (kVheadIn / 16); i += 256) xs4[i] = make_int4(0, 0, 0, 0);
    __syncthreads();

    for (int i = warp; i < cnt; i += WPB) {
        const uint32_t ent = s_list[i];
        const int row = r0 + (int) (ent & 0xffffu);
        const unsigned mask = ent >> 16;
        const uint8_t* rp = codes + (size_t) row * kVheadIn;
        const uint4* hp = reinterpret_cast<const uint4*>(rp);
        const uint2* mp = reinterpret_cast<const uint2*>(rp + 1024);
        const uint2* lp = reinterpret_cast<const uint2*>(rp + 1536);
        int hi[NC], lo[NC];
        hi6_row_dot<NC>(__ldg(hp + lane), __ldg(hp + 32 + lane), __ldg(mp + lane), __ldg(mp + 32 + lane), x_smem, lane, hi);
        lo2_row_dot<NC>(__ldg(lp + lane), __ldg(lp + 32 + lane), x_smem, lane, lo);
        if (lane == 0) {
            const float rsc = __ldg(scales + row);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if ((mask & (1u << c)) != 0u)
                    y[(size_t) c * n_out + row] = (float) (4 * hi[c] + lo[c] - 128 * s_xsum[c]) * (rsc * s_xs[c]);
        }
    }
}

template <int NC>
__global__ void __launch_bounds__(256) w8a8_vhead_full_kernel(const uint8_t* __restrict__ codes,
                                                              const float* __restrict__ scales,
                                                              const int8_t* __restrict__ xo,
                                                              const float* __restrict__ xs,
                                                              const int32_t* __restrict__ x_sum,
                                                              const int32_t* __restrict__ ids,
                                                              int n_rows, int n_out, int ncols,
                                                              float* __restrict__ y) {
    constexpr int WPB = 8;
    __shared__ __align__(16) int x_smem[NC * (kVheadIn / 4)];
    __shared__ float s_xs[NC];
    __shared__ int32_t s_xsum[NC];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    const int4* xo4 = reinterpret_cast<const int4*>(xo);
    int4* xs4 = reinterpret_cast<int4*>(x_smem);
    const int total_i4 = ncols * (kVheadIn / 16);
    for (int i = tid; i < total_i4; i += 256) xs4[i] = __ldg(xo4 + i);
    for (int i = total_i4 + tid; i < NC * (kVheadIn / 16); i += 256) xs4[i] = make_int4(0, 0, 0, 0);
    if (tid < NC) {
        s_xs[tid] = tid < ncols ? __ldg(xs + tid) : 0.0f;
        s_xsum[tid] = tid < ncols ? __ldg(x_sum + tid) : 0;
    }
    __syncthreads();
    const int stride = (int) gridDim.x * WPB;
    for (int idx = (int) blockIdx.x * WPB + warp; idx < n_rows; idx += stride) {
        const int row = ids != nullptr ? max(0, __ldg(ids + idx)) : idx;
        const uint8_t* rp = codes + (size_t) row * kVheadIn;
        const uint4* hp = reinterpret_cast<const uint4*>(rp);
        const uint2* mp = reinterpret_cast<const uint2*>(rp + 1024);
        const uint2* lp = reinterpret_cast<const uint2*>(rp + 1536);
        int hi[NC], lo[NC];
        hi6_row_dot<NC>(__ldcs(hp + lane), __ldcs(hp + 32 + lane), __ldcs(mp + lane), __ldcs(mp + 32 + lane), x_smem, lane, hi);
        lo2_row_dot<NC>(__ldcs(lp + lane), __ldcs(lp + 32 + lane), x_smem, lane, lo);
        if (lane == 0) {
            const float rsc = __ldg(scales + row);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < ncols)
                    y[(size_t) c * n_rows + idx] = (float) (4 * hi[c] + lo[c] - 128 * s_xsum[c]) * (rsc * s_xs[c]);
        }
    }
}

struct W8HeadTile {
    uint4 high;
    uint2 mid, low;
    __device__ __forceinline__ void fetch(const uint8_t* base, int k) {
        high = __ldcs(reinterpret_cast<const uint4*>(base) + k);
        mid = __ldcs(reinterpret_cast<const uint2*>(base + 1024) + k);
        low = __ldcs(reinterpret_cast<const uint2*>(base + 1536) + k);
    }
    __device__ __forceinline__ uint2 decode(int j) const {
        const uint32_t words[4] = {high.x,high.y,high.z,high.w};
        const uint32_t m = (j < 2 ? mid.x : mid.y) >> (16 * (j & 1));
        const uint32_t l = (j < 2 ? low.x : low.y) >> (16 * (j & 1));
        const uint32_t hi = words[j];
        return make_uint2(((((hi << 4) & 0xf0f0f0f0u) | (unpack2x4(m & 255u) << 2) | unpack2x4(l & 255u)) ^ 0x80808080u),
                          (((hi & 0xf0f0f0f0u) | (unpack2x4((m >> 8) & 255u) << 2) | unpack2x4((l >> 8) & 255u)) ^ 0x80808080u));
    }
};

// A warp scores sixteen rows for all columns. The two K operands use the same permutation
// within each 128-byte strip. Every dot stays integral until the final application of scales.
template<int NC>
__global__ void __launch_bounds__(256, 2) w8a8_vhead_mma(const uint8_t* __restrict__ codes,
        const float* __restrict__ scales, const int8_t* __restrict__ xo, const float* __restrict__ xs,
        int n_out, float* __restrict__ y) {

    const auto* act = reinterpret_cast<const uint2*>(xo + kMmaViewOffset);
    const int tid = threadIdx.x, lane = tid & 31, group = lane >> 2, sub = lane & 3;
    const int r = (blockIdx.x * 8 + (tid >> 5)) * 16 + group;
    const uint8_t* row0 = codes + (size_t) r * kVheadIn;
    const uint8_t* row1 = row0 + 8 * kVheadIn;
    int d[NC / 8][4] = {};
    pdl_wait();
#pragma unroll 2
    for (int k = 0; k < kVheadIn / 128; ++k) {
        const int off = k * 4 + sub;
        W8HeadTile a,b;
        a.fetch(row0,off); b.fetch(row1,off);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 x = a.decode(j), z = b.decode(j);
#pragma unroll
            for (int c = 0; c < NC / 8; ++c) {
                const uint2 t = __ldg(act + (k*4+j)*NC*4 + c*32 + lane);
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[c][0]), "+r"(d[c][1]), "+r"(d[c][2]), "+r"(d[c][3])
                    : "r"(x.x),"r"(z.x),"r"(x.y),"r"(z.y),"r"(t.x),"r"(t.y));
            }
        }
    }
    const float sc0 = __ldg(scales + r), sc1 = __ldg(scales + r + 8);
#pragma unroll
    for (int c = 0; c < NC / 8; ++c) {
        const int t = c*8 + 2*sub;
        const float a = __ldg(xs + t), b = __ldg(xs + t + 1);
        float* y0 = y + (size_t) t * n_out + r;
        y0[0] = (float)d[c][0] * (sc0*a);
        y0[n_out] = (float)d[c][1] * (sc0*b);
        y0[8] = (float)d[c][2] * (sc1*a);
        y0[n_out + 8] = (float)d[c][3] * (sc1*b);
    }
    pdl_launch_dependents();
}

struct Plane {
    uint8_t* p = nullptr;
    int n_in = 0, ncols = 0;
};
size_t plane_meta_off() { return (basalt::prefill::i8::plane_bytes(kMaxTok, kMaxIn) + 15) & ~(size_t) 15; }
int32_t* plane_xsum(uint8_t* p) { return reinterpret_cast<int32_t*>(p + plane_meta_off()); }
float* plane_xl2(uint8_t* p) { return reinterpret_cast<float*>(plane_xsum(p) + kMaxTok); }

Plane& scratch_of(const void* key) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, Plane> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Plane& pl = all[{dev, key}];
    uint8_t*& p = pl.p;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    const size_t total = plane_meta_off() + (size_t) kMaxTok * (sizeof(int32_t) + sizeof(float));
    const bool fail = (!p && cudaMalloc(&p, total) != cudaSuccess);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) {
        basalt::log::error("basalt", "w8a8: scratch allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    return pl;
}

int screen_blocks() {
    int dev = 0, sms = 36;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return std::max(1, sms * (int) basalt::core::exp_flag("vhead_blks", 4));
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    Plane& pl = scratch_of(key);
    pl.n_in = n_in;
    pl.ncols = ncols;
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, s, x, (int8_t*) pl.p,
               i8::plane_scales(pl.p, ncols, n_in), plane_xsum(pl.p), plane_xl2(pl.p), n_in, ncols);
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }
std::size_t w8a8_vhead_scratch_bytes() { return sizeof(W8VScratch); }
bool w8a8_vhead_supported(int n_in) noexcept { return n_in == kVheadIn; }

void w8a8_vhead_pack(void* plane, int n_in, int n_out, float* r_norm, void* stream) {
    namespace i8 = basalt::prefill::i8;
    if (n_in != kVheadIn || n_out <= 0 || !plane || !r_norm) {
        basalt::log::error("basalt", "w8a8_vhead_pack: unsupported shape (%d x %d)", n_out, n_in);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    const float* scales = i8::plane_scales(plane, n_out, n_in);
    w8a8_vhead_pack_kernel<<<dim3((unsigned) n_out), dim3(256), 0, s>>>(static_cast<uint8_t*>(plane), scales, r_norm, n_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_vhead_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_vhead(const void* plane, const float* r_norm, int n_in, int n_out, const void* x_q8_1, int ncols,
                const int* keep_d, void* scratch, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    if (n_in != kVheadIn || n_out <= 0 || ncols < 1) {
        basalt::log::error("basalt", "w8a8_vhead: unsupported shape (%d x %d, ncols %d)", n_out, n_in, ncols);
        std::exit(1);
    }
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || ncols > kMaxTok) {
        basalt::log::error("basalt", "w8a8_vhead: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    const auto* codes = static_cast<const uint8_t*>(plane);
    const float* scales = i8::plane_scales(const_cast<void*>(plane), n_out, n_in);
    const auto* xo_base = reinterpret_cast<const int8_t*>(pl.p);
    const float* xs_base = i8::plane_scales(pl.p, ncols, n_in);
    const int32_t* xsum_base = plane_xsum(pl.p);
    const float* xl2_base = plane_xl2(pl.p);

    if (ncols == 64 && n_out % 128 == 0) {
        launch_pdl(w8a8_vhead_mma<64>, dim3((unsigned) n_out / 128), dim3(256), 0, s,
                   codes, scales, xo_base, xs_base, n_out, y);
    } else if (ncols == 32 && n_out % 128 == 0) {
        launch_pdl(w8a8_vhead_mma<32>, dim3((unsigned) n_out / 128), dim3(256), 0, s,
                   codes, scales, xo_base, xs_base, n_out, y);
    } else if (keep_d && scratch && r_norm && ncols <= kVMaxCols) {
        const int gb = screen_blocks();
        const int rb = (n_out + kVRefPerBlock - 1) / kVRefPerBlock;
        auto* vs = static_cast<W8VScratch*>(scratch);
        const bool use_hi4 = basalt::core::exp_flag("vhead_hi4", 0) != 0;
        auto launch = [&](auto tag) {
            constexpr int NC = decltype(tag)::value;
            if (use_hi4)
                launch_pdl(w8a8_vhead_screen4_kernel<NC>, dim3((unsigned) gb), dim3(256), 0, s,
                           codes, scales, r_norm + n_out, xo_base, xs_base, xsum_base, xl2_base, n_out, ncols, keep_d, vs, y);
            else
                launch_pdl(w8a8_vhead_screen_kernel<NC>, dim3((unsigned) gb), dim3(256), 0, s,
                           codes, scales, r_norm, xo_base, xs_base, xsum_base, xl2_base, n_out, ncols, keep_d, vs, y);
            launch_pdl(w8a8_vhead_refine_kernel<NC>, dim3((unsigned) rb), dim3(256), 0, s,
                       codes, scales, xo_base, xs_base, xsum_base, n_out, ncols, keep_d, vs, y);
        };
        if (ncols == 1) launch(std::integral_constant<int, 1>{});
        else if (ncols == 2) launch(std::integral_constant<int, 2>{});
        else if (ncols <= 4) launch(std::integral_constant<int, 4>{});
        else if (ncols <= 8) launch(std::integral_constant<int, 8>{});
        else if (ncols <= 12) launch(std::integral_constant<int, 12>{});
        else launch(std::integral_constant<int, 16>{});
    } else {
        const int gb = screen_blocks();
        for (int c0 = 0; c0 < ncols; c0 += kVMaxCols) {
            const int nc = std::min(kVMaxCols, ncols - c0);
            const auto* xo = xo_base + (size_t) c0 * n_in;
            const float* xs = xs_base + c0;
            const int32_t* xsum = xsum_base + c0;
            float* yc = y + (size_t) c0 * n_out;
            auto launch_full = [&](auto tag) {
                constexpr int NC = decltype(tag)::value;
                launch_pdl(w8a8_vhead_full_kernel<NC>, dim3((unsigned) gb), dim3(256), 0, s,
                           codes, scales, xo, xs, xsum, (const int32_t*) nullptr, n_out, n_out, nc, yc);
            };
            if (nc == 1) launch_full(std::integral_constant<int, 1>{});
            else if (nc == 2) launch_full(std::integral_constant<int, 2>{});
            else if (nc <= 4) launch_full(std::integral_constant<int, 4>{});
            else if (nc <= 8) launch_full(std::integral_constant<int, 8>{});
            else if (nc <= 12) launch_full(std::integral_constant<int, 12>{});
            else launch_full(std::integral_constant<int, 16>{});
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_vhead_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                     float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (n_in != kVheadIn || pl.p == nullptr || pl.n_in != n_in || ncols < 1 || ncols > kMaxTok) {
        basalt::log::error("basalt", "w8a8_vhead_rows: unsupported shape or unquantized buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    const auto* codes = static_cast<const uint8_t*>(plane);
    const float* scales = i8::plane_scales(const_cast<void*>(plane), n_out, n_in);
    const auto* xo_base = reinterpret_cast<const int8_t*>(pl.p);
    const float* xs_base = i8::plane_scales(pl.p, ncols, n_in);
    const int32_t* xsum_base = plane_xsum(pl.p);
    const int gb = std::min(screen_blocks(), (n_rows + 7) / 8);
    for (int c0 = 0; c0 < ncols; c0 += kVMaxCols) {
        const int nc = std::min(kVMaxCols, ncols - c0);
        auto launch_full = [&](auto tag) {
            constexpr int NC = decltype(tag)::value;
            launch_pdl(w8a8_vhead_full_kernel<NC>, dim3((unsigned) gb), dim3(256), 0, s,
                       codes, scales, xo_base + (size_t) c0 * n_in, xs_base + c0, xsum_base + c0,
                       ids, n_rows, n_out, nc, y + (size_t) c0 * n_rows);
        };
        if (nc == 1) launch_full(std::integral_constant<int, 1>{});
        else if (nc == 2) launch_full(std::integral_constant<int, 2>{});
        else if (nc <= 4) launch_full(std::integral_constant<int, 4>{});
        else if (nc <= 8) launch_full(std::integral_constant<int, 8>{});
        else if (nc <= 12) launch_full(std::integral_constant<int, 12>{});
        else launch_full(std::integral_constant<int, 16>{});
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_vhead_rows: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || ncols < 1 || ncols > kMaxTok) {
        basalt::log::error("basalt", "w8a8_head_rows: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    i8::Segment seg{plane, n_rows, y, n_rows, i8::plane_scales(const_cast<void*>(plane), n_out, n_in)};
    seg.row_ids = ids;
    i8::gemv_segmented(&seg, 1, n_in, pl.p, ncols, i8::Epilogue::Store, stream);
}

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || ncols < 1 || ncols > kMaxTok) {
        basalt::log::error("basalt", "w8a8_head: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    uint8_t* act = pl.p;
    const i8::Segment seg{plane, n_out, y, n_out, nullptr};
    i8::gemm_segmented(&seg, 1, n_in, act, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
