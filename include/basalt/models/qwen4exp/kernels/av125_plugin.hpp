#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels::av125 {

inline constexpr int kAvDim = 2560;
inline constexpr int kHc = 4;
inline constexpr int kNEmbd = 2048;
inline constexpr int kDHc = kHc * kNEmbd;  // 8192
inline constexpr int kNHeads = 16;
inline constexpr int kHeadDim = 160;
inline constexpr int kNShards = 128;

/// Initialize from environment variables (supports BOTH AV125P01 v1 L1-only and AV125P02 v2 Dual-Point L1+L14):
///   BASALT_AV125_PLUGIN    : path to packed .av125 binary (if unset/empty -> stays disabled, returns true)
///   BASALT_AV125_SHARDS    : dir containing ngram_embedding/shard_000..127.safetensors (default: parent dir of plugin)
///   BASALT_AV125_SCALE     : optional float scale override for L1 (backwards-compat with v1)
///   BASALT_AV125_SCALE_L1  : optional explicit float scale override for Layer 1
///   BASALT_AV125_SCALE_L14 : optional explicit float scale override for Layer 14
bool init_from_env(std::string& err);

/// Direct initializer (for parity tests).
bool init(const std::string& plugin_path, const std::string& shards_dir,
          float scale_l1_override, bool has_s1,
          float scale_l14_override, bool has_s14,
          std::string& err);

void shutdown();

bool enabled();
bool has_l14();
float scale();
float scale_l1();
float scale_l14();

/// Hash one token with prev[2] (oldest first, matching basalt::kernels::ngram_rows) using Agent-Venus 320M-row constants.
void hash_token(int32_t tok, const int32_t prev[2], uint32_t out16[kNHeads]);

/// Issue batched OS MADV_WILLNEED hints for n_tokens * 16 rows.
void prefetch_rows(const uint32_t* rows16, size_t n_tokens);

/// Gather n_tokens * 16 rows from 128 mmap shards into out_u16 [n_tokens, 2560] BF16.
void gather_rows_u16(const uint32_t* rows16, size_t n_tokens, uint16_t* out_u16);

// ---- Verify / speculative decode path (100% CUDA Graph capturable!) ----
void gather_verify(const uint32_t* rows16, int n_tokens);
/// Layer 1: copies mapped av_raw -> device, computes shared v = av_raw @ w_val_av^T, applies L1 residual to R.
void copy_verify_and_apply(float* R, int n_tokens, void* stream);
/// Layer 14: reuses shared v from Layer 1 (zero copy, zero extra w_val_av GEMM!), applies L14 residual to R.
void apply_l14_verify(float* R, int n_tokens, void* stream);

// ---- Prefill path (multi-threaded CPU gather + chunked GPU apply) ----
bool prefill_prepare(int buf, int64_t n_tokens, std::string& err);
void prefill_gather_slice(int buf, const int64_t* tokens, const int32_t prev0[2], int64_t c0, int64_t a, int64_t b);
void prefill_set_active_buf(int buf);
void apply_l1_residual_prefill(float* R_sub, int64_t s0, int nb, void* stream);
void apply_l14_residual_prefill(float* R_sub, int64_t s0, int nb, void* stream);
void prefill_mark_done(void* stream);

// ---- Single-token non-verify decode fallback (decode/layer.cpp) ----
void issue_single_token(int32_t tok, const int32_t prev[2]);
bool finish_single_token(void* stream, std::string& err);
void apply_l1_residual_single(float* R, void* stream);
void apply_l14_residual_single(float* R, void* stream);

// ---- Direct GPU apply (for standalone parity tests) ----
void apply_l1_residual_dev(float* R, const uint16_t* av_raw_dev, int n_tokens, void* stream);

}  // namespace basalt::kernels::av125
